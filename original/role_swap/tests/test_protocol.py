"""No model and no network. Synthetic cross effects are used only inside temp dirs."""
import csv
import io
import json
import unittest
import zipfile
import tempfile
from pathlib import Path
from contextlib import redirect_stdout
from unittest.mock import patch
import numpy as np

from design import records, DIRECTION, top8, audit, ROOT
from scoring import evaluate, result, replace_rows
from experiment import process, summarize, checkpoint, read_one
from inputs import Assets


def fixture(rec, wrong=False):
    # Ground truth lookup for native scores, with features encoding just the frame ID.
    # This independent test oracle will fail if a frame, index set or role is misrouted.
    h=[np.full((256,1),i,dtype=float) for i in range(9)]
    native={}
    sentinel={}
    for i,p in enumerate(rec.plan):
        key = p['start'],p['end'],tuple(sorted(p['indices']))
        native[(p['source_role'],key)] = p['source_ref_raw']
        sentinel[(p['target_role'],key)] = (.12 if i%3 else -.19)
    def score(role, x):
        ids,counts=np.unique(x[:,0],return_counts=True)
        if len(ids)==1:
            return rec.curves[role][int(ids[0])]
        i,j=map(int,ids)
        assert list(counts)==[248,8]
        key = role,(i,j,tuple(np.where(x[:,0]==j)[0]))
        if key in native:
            return rec.curves[role][i]+native[key]+float(wrong)
        return rec.curves[role][i]+sentinel[key]
    return h,score


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recs=records('full')

    def test_reference(self):
        result=audit(self.recs)
        self.assertEqual(result['counts'],dict(segment_ig=1280,path_ig=160,endpoint_ig=160))
        a=result['controls']
        for ax,mu,overlap in [('left_right',.98125,2.55),('above_below',.971875,1.675)]:
            self.assertAlmostEqual(a[ax+'/segment_ig']['same_success'],mu)
            self.assertAlmostEqual(a[ax+'/path_ig']['mean_overlap'],overlap)
        for rec in self.recs:
            for p in rec.plan:
                self.assertEqual(len(set(p['indices'])),8)
                q = next(x for x in rec.plan if x['method']==p['method'] and x['start']==p['start']
                         and x['source_role']==p['target_role'] and x['source_direction']==p['target_direction'])
                self.assertEqual(q['indices'],p['target_indices'])
                self.assertEqual(q['source_ref_raw'],p['same_ref_raw'])
                self.assertEqual(q['source_question'],p['target_question'])
                self.assertNotEqual(p['source_role'],p['target_role'])
                self.assertNotEqual(p['source_direction'],p['target_direction'])

    def test_ranking_and_copy(self):
        self.assertEqual(top8(np.ones(256),'lower'),list(range(8)))
        self.assertEqual(top8(np.arange(256,dtype=float),'raise'),list(range(255,247,-1)))
        a,b=np.zeros((256,4)),np.ones((256,4))
        c=replace_rows(a,b,[5,4])
        self.assertEqual(a.sum(),0)
        self.assertEqual(c.sum(),8)
        self.assertTrue(np.all(c[[4,5]]==1))
        for ids in ([0,0],[256],[-1]):
            with self.assertRaises(ValueError):
                replace_rows(a,b,ids)

    def test_all_48_archived_control_means(self):
        from report import _summaries, _normalize
        with (ROOT/'evidence/original_k8.csv').open() as f:
            means = {(r['relation'],r['scope'],r['method'],r['direction'],r['metric']):float(r['mean'])
                     for r in csv.DictReader(f) if r['experiment'] in ('coco_left_right','coco_above_below')}
        rows=[result(p,r.curves,p['source_ref_raw'],p['same_ref_raw'],0.0)
              for r in self.recs for p in r.plan]
        data,_=_summaries([_normalize(row) for row in rows])
        n=0
        for row in data:
            if (row['alignment'],row['subset'])!=('all','all'):
                continue
            local=row['method']=='segment_ig'
            scope='segment' if local else 'endpoint'
            for method,key in (('path_ig' if local else row['method'],'same'),('random','random')):
                for metric,short in [('directional_success','success'),('signed_delta','signed')]:
                    v=means[row['axis'],scope,method,row['target_direction'],metric]
                    self.assertAlmostEqual(row[key+'_'+short],v,places=9)
                    n+=1
        self.assertEqual(n,48)

    def test_scoring_runs_all_conditions_with_synthetic_cross(self):
        for rec in self.recs:
            rows,check=evaluate(rec,*fixture(rec))
            self.assertLess(check['max_native_patch_error'],1e-7)
            self.assertEqual(len(rows),40)
            for i,r in enumerate(rows):
                self.assertAlmostEqual(r['cross_raw'], .12 if i%3 else -.19)
                self.assertAlmostEqual(r['cross_signed'],-DIRECTION[r['source_direction']]*r['cross_raw'])
                self.assertEqual(r['joint_success'],r['source_success']*r['cross_success'])
                self.assertAlmostEqual(r['same_raw'],r['same_ref_raw'])

    def test_guards_and_sign(self):
        r=self.recs[0]
        with self.assertRaisesRegex(RuntimeError,"replay mismatch"):
            evaluate(r,*fixture(r,wrong=True))
        q=r.plan[0]
        row=result(q,r.curves,-1,-2,-.001)
        self.assertEqual(row['cross_success'],0)
        row=result(q,r.curves,-1,-2,-.1)
        self.assertEqual((row['source_success'],row['cross_success'],row['joint_success']),(0,1,0))

    def test_pilot_gate_resume_and_export(self):
        class Engine:
            calls=[]
            def __init__(self,cfg,snapshot): pass
            def run_one(self,r,assets,resolved):
                Engine.calls.append(r.key)
                if len(Engine.calls)==2:
                    raise RuntimeError('test pilot failure')
                return evaluate(r,*fixture(r))
            def close(self): pass
        recs=self.recs[:2]
        with tempfile.TemporaryDirectory() as t, redirect_stdout(io.StringIO()):
            root=Path(t)
            out=root/'output'
            assets=Assets(root/'original',root/'inputs',out)
            with patch('experiment.snapshot_path',return_value=root),patch.object(assets,'resolve',return_value=(None,None)):
                with self.assertRaisesRegex(RuntimeError,'pilot failure'):
                    process(out,self.recs,'full',assets,'test',None,Engine)
                self.assertEqual(len(Engine.calls),2)
                self.assertFalse((out/'results.zip').exists())
                with self.assertRaises(FileNotFoundError):
                    summarize(out,recs,'test',assets,'pilot')
                for _ in range(2):
                    process(out,recs,'pilot',assets,'test',None,Engine)
                self.assertEqual(Engine.calls,[recs[0].key,recs[1].key,recs[1].key])
            with self.assertRaisesRegex(ValueError,'Changed inputs'):
                read_one(out,recs[0],'new')
            summarize(out,recs,'test',assets,'pilot')
            with zipfile.ZipFile(out/'results.zip') as z:
                self.assertIsNone(z.testzip())
                self.assertIn('PILOT',z.read('report.html').decode())
                self.assertIn('PILOT',z.read('cases.html').decode())
                self.assertEqual(len(list(csv.DictReader(io.StringIO(z.read('interventions.csv').decode('utf-8-sig'))))),80)
            path=checkpoint(out,recs[0])
            obj=json.loads(path.read_text())
            obj['content']['rows'][0]['cross_raw']+=5
            path.write_text(json.dumps(obj))
            with self.assertRaisesRegex(ValueError,'Damaged'):
                read_one(out,recs[0],'test')


if __name__=='__main__':
    unittest.main()
