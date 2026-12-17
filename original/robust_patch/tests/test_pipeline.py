"""No real inference. Reuse measured anchors for source cells and synthesize only unknown cells."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import experiment as ex
import scoring
import study
from design import DIRECTION
from protocol import ROLES, METHODS


def standin(t,stage,src):
    """Mock visuals encode frame & row. The score function must receive exactly the right donor rows."""
    frames=[np.full((256,1),i,dtype=int) for i in range(9)]
    known={}
    if stage=='source':
        rng=np.random.default_rng(777)
        grad={r:rng.normal(size=(8,256)).tolist() for r in ROLES}
        norms=rng.random(size=(8,256)).tolist()
        pools=study.make_pools(t,grad,norms)
        curves={'source':t.rec.curves,'source_rev':t.reversed_curves}
        for p,c,old,rev in zip(t.rec.plan,pools,t.rec.original,t.reversed_rows,strict=True):
            i=p['start']
            for k,fields in [(0,('aa','ab')),(8,('ba','bb'))]:
                for r,f in zip(ROLES,fields):
                    goal=p[r.upper()+'goal']
                    known['source',r,study.at(c['ig'],k)]=old['orig_'+f]*DIRECTION[goal]
                    known['source_rev',r,study.at(c['ig'],k)]=rev[f]*DIRECTION[goal]
                r='ab' if k==0 else 'ba'
                known['source',r,study.at(c['grad'],k)]=t.controls['grad',i,r,p[r.upper()+'goal']]
            for n,key in enumerate(c['random']):
                known['source','ab',key]=t.controls['random',i,n]
    else:
        pools=src['pools']
        curves={o:{r:[.13*i for i in range(9)] for r in ROLES} for o in study.TEST}
    def score(o,r,h):
        i=int(h.min())
        ch=np.flatnonzero(h[:,0]!=i).tolist()
        base=curves[o][r][i]
        if not ch:
            return base
        assert len(ch)==8 and (h[ch]==i+1).all()
        signal=(sum(ch)%23-10)*.03*(1 if r=='ab' else -1)
        return base+known.get((o,r,study.key(i,ch)),signal)
    data=scoring.evaluate(t,frames,score,stage,pools)
    if stage=='source':
        data.update(grad=grad,norms=norms)
    data['checks']['features_sha256']='fixture'
    return data


class Selection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks=study.load('pilot')
        cls.t=cls.tasks[0]
        cls.src=standin(cls.t,'source',None)
        cls.tar=standin(cls.t,'test',cls.src)

    def test_mask_integrity(self):
        h0=np.zeros((256,2))
        h1=np.arange(512).reshape((256,2))+1
        self.assertTrue((scoring.replace_rows(h0,h1,list(range(256)))==h1).all())
        x=scoring.replace_rows(h0,h1,[4,6])
        self.assertEqual(np.count_nonzero(x),4)
        self.assertFalse(h0.any())
        with self.assertRaises(ValueError):
            scoring.replace_rows(h0,h1,[5,5])
        with self.assertRaises(ValueError):
            study.key(1,[0]*8)
        with self.assertRaises(RuntimeError):
            scoring.compare(.02,0,'drift')

    def test_sources_and_random_pool(self):
        self.assertEqual(self.src['pools'][0]['random'][0],'0:5,35,50,82,90,184,221,239')
        for p,c,d in zip(self.t.rec.plan,self.src['pools'],self.src['picks']):
            self.assertEqual(set(d),set(METHODS)-{'oracle'})
            self.assertEqual(d['uniform'],[study.key(p['start'],p['K_AB']),study.key(p['start'],p['K_BA'])])
            self.assertEqual(d['random'],c['random'])
            self.assertEqual(len(d['random']),10)
            m=len(c['ig'])
            self.assertEqual(sorted(x for v in c['ig'].values() for x in v['grid']),list(range(9)))
            self.assertEqual(d['random_search'],[max(c['random'][:m],key=lambda k:min(study.effects(self.src,p,k)))])
            self.assertEqual(d['mean'],[max(c['ig'],key=lambda k:sum(study.effects(self.src,p,k)))])
            self.assertEqual(d['robust'],[max(c['ig'],key=lambda k:min(study.effects(self.src,p,k)))])
        self.assertEqual(self.src['checks']['n_grad_replayed'],32)
        self.assertEqual(self.src['checks']['n_random_replayed'],80)
        self.assertEqual(self.src['checks']['n_ig_replayed'],128)
        with self.assertRaises(ValueError):
            study.choose(self.t,self.tar)

    def test_directions_and_oracle(self):
        rows=list(study.summarize_task(self.t,self.src,self.tar))
        self.assertEqual(len(rows),16*28)
        for i in range(8):
            a,b=[rows[(2*i+j)*28:(2*i+j+1)*28] for j in (0,1)]
            def score(r):
                return min(r[o+'_'+x] for o in study.TEST for x in ROLES)
            for u,v in zip(a,b):
                self.assertEqual(u['method'],v['method'])
                if u['method'] in ('random','feature'):
                    self.assertEqual(u['mask'],v['mask'])
                    self.assertEqual(u['test_ab'],-v['test_ab'])
                    self.assertEqual(u['test_ba'],-v['test_ba'])

            for cond in (a,b):
                best=score(next(r for r in cond if r['method']=='oracle'))
                self.assertTrue(all(score(r)<=best for r in cond if r['method'] in ('robust','mean','measured_two','max_min','sum_ig','predicted_pool')))

    def test_matched_random_null(self):
        for p,c in zip(self.t.rec.plan,self.src['pools']):
            i=p['start']
            rank=np.argsort(np.argsort(-np.asarray(self.src['norms'][i]),kind='stable'))//16
            def profile(keys):
                ids=[study.parse(k)[1] for k in keys]
                return ([sorted(rank[ix].tolist()) for ix in ids],
                        [len(set(x)&set(y)) for x in ids for y in ids])
            self.assertEqual(len(c['ig']),len(c['matched']))
            self.assertEqual(profile(c['ig']),profile(c['matched']))
            self.assertNotEqual(list(c['ig']),c['matched'])

    def test_grid_deduplication(self):
        h=np.zeros((8,256))
        c=study.pool(0,1,{'ab':h,'ba':h})
        self.assertEqual(list(c),['0:0,1,2,3,4,5,6,7'])
        self.assertEqual(c[study.at(c,4)]['grid'],list(range(9)))

    def test_resume_and_cpu_publish(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            out=Path(tmp)/'work'
            trace=[]
            def stop(t,stage,src):
                trace.append(stage)
                if stage=='test':
                    self.assertTrue((out/'frozen.json').is_file())
                    self.assertEqual(len(list((out/'source').glob('*.json'))),2)
                    raise InterruptedError
                return standin(t,stage,src)
            with self.assertRaises(InterruptedError):
                ex.passes(self.tasks,out,'pilot',stop)
            self.assertEqual(trace,['source','source','test'])
            with self.assertRaises(ValueError):
                ex.passes(self.tasks,out,'pilot',None)
            def again(t,stage,src):
                self.assertEqual(stage,'test')
                return standin(t,stage,src)
            data=ex.passes(self.tasks,out,'pilot',again)
            reused=ex.passes(self.tasks,out,'pilot',None)
            self.assertEqual(reused,data)
            assets=ex.Assets(Path(tmp)/'original',Path(tmp)/'archive',out)
            ex.publish(out,'pilot',self.tasks,assets,*reused)
            with zipfile.ZipFile(out/'results.zip') as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(len(z.read('selections.csv').splitlines()),897)
                self.assertEqual(len(z.read('curves.csv').splitlines()),145)
                self.assertEqual(len(z.read('main.csv').splitlines()),19)
                self.assertEqual(json.loads(z.read('run.json'))['source_freeze'],data[-1])
            fp=out/'frozen.json'
            previous=fp.read_bytes()
            fp.write_text('{}')
            with self.assertRaisesRegex(ValueError,'Incompatible'):
                ex.passes(self.tasks,out,'pilot',None)
            fp.write_bytes(previous)
            f=next((out/'source').glob('*.json'))
            packet=json.loads(f.read_text())
            packet['payload']['scores'][next(iter(packet['payload']['scores']))][0]+=1
            ex.save(f,packet)
            with self.assertRaisesRegex(ValueError,'Damaged'):
                ex.passes(self.tasks,out,'pilot',again)

    def test_replay_failure(self):
        t=self.t
        with patch.dict(t.controls,{('random',0,1):99}):
            with self.assertRaisesRegex(RuntimeError,'rand'):
                scoring.replay(t,self.src)


if __name__=='__main__':
    unittest.main()
