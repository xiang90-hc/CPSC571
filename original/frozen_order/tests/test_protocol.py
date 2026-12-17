"""No Qwen weights or network required. Fixtures remain inside temporary directories."""
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import design
import experiment
from inputs import Assets
from scoring import evaluate, replace_rows, result


def fixture(rec, drift=False):
    """Recover mask, frame and role from the actual feature tensor passed by evaluate."""
    frames = [np.full((256,1), i, dtype=float) for i in range(9)]
    lookup = {}
    for p,c in zip(rec.plan, rec.original):
        for mask, left, right in [('K_AB','aa','ab'),('K_BA','ba','bb')]:
            for role,field in [('ab',left),('ba',right)]:
                idx = p['start'],tuple(sorted(p[mask])),role
                value = design.DIRECTION[p[role.upper()+'goal']] * c['orig_'+field]
                if idx in lookup:
                    assert lookup[idx]==value
                lookup[idx]=value
    def score(order,role,h):
        values,counts=np.unique(h[:,0],return_counts=True)
        i=int(values[0])
        base=rec.curves[role][i]
        if order=='reversed':
            base = (7+i/8) if role=='ab' else (-9+i/4)
        else:
            assert order=='original'
        if len(values)==1:
            return base
        assert len(values)==2 and values[1]==i+1 and list(counts)==[248,8]
        ids=tuple(np.nonzero(h[:,0]==i+1)[0])
        raw=lookup[i,ids,role]
        if order=='original':
            return base+raw+int(drift)
        # Different prompts can change both baseline and response. The mask
        # is inferred from the array, so reversed donors and wrong IDs fail.
        return base - raw/2
    return frames,score


class OfflineEngine:
    """Used only by these tests. The shipping CLI has no synthetic scoring mode."""
    def __init__(self,cfg,snap):
        self.calls=[]
        self.stop=False
        self.closed=False

    def run_one(self,rec,assets,resolved):
        self.calls.append(rec.key)
        if self.stop and len(self.calls)==2:
            raise RuntimeError('intentional interruption')
        rows,checks=evaluate(rec,*fixture(rec))
        checks.update(model=dict(backend='TEST_ONLY',answer_token_ids=design.ANSWERS[rec.axis][2]),
                      gpu='NO GPU, UNIT TEST ONLY')
        return rows,checks

    def close(self):
        self.closed=True


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recs=design.records()

    def test_original_anchors_and_freeze(self):
        expected=json.loads((design.ROOT/'reference_audit.json').read_text())
        self.assertEqual(design.audit(self.recs),expected)
        self.assertEqual(expected['conditions'],640)
        self.assertEqual(expected['selector_disagreements'],336)
        self.assertEqual(expected['original_order_success_counts']['max_min'],514)
        self.assertEqual(expected['original_order_success_counts']['sum_ig'],480)
        self.assertEqual(sum(c['both_valid'] for r in self.recs for c in r.original),614)
        for r in self.recs:
            pos,neg,_=design.ANSWERS[r.axis]
            for role in ('ab','ba'):
                self.assertEqual(r.questions[role],r.original_questions[role].replace(
                    f'{pos} or {neg}.', f'{neg} or {pos}.'))
            self.assertEqual([(p['start'],p['ABgoal']) for p in r.plan],
                             [(i,d) for i in range(8) for d in ('raise','lower')])
            for p in r.plan:
                self.assertNotIn('aa',p)
                self.assertEqual(len(set(p['K_AB'])),8)
                self.assertEqual(len(set(p['K_BA'])),8)
                self.assertNotEqual(p['ABgoal'],p['BAgoal'])
        self.assertEqual([r.key for r in design.records('pilot')],[r.key for r in self.recs[:2]])

    def test_tied_top8_and_selection(self):
        x=np.ones(256)
        p=design.choose(x,x,'lower')
        self.assertEqual(p['K_AB'],list(range(8)))
        self.assertEqual((p['min_pick'],p['sum_pick']),('ab','ab'))
        ax=np.zeros(256)
        bx=np.zeros(256)
        ax[:8]=10
        ax[8:16]=2
        bx[:8]=1
        bx[8:16]=-3
        p=design.choose(ax,bx,'raise')
        self.assertEqual((p['min_pick'],p['sum_pick']),('ba','ab'))
        self.assertEqual([p[k] for k in ('a','at','bt','b')],[80,-8,16,24])
        with self.assertRaises(ValueError):
            design.reverse_order('wrong prompt','left_right')

    def test_replace_rows(self):
        a,b=np.zeros((256,3)),np.ones((256,3))
        patched=replace_rows(a,b,[1,7])
        self.assertEqual(patched.sum(),6)
        self.assertEqual(a.sum(),0)
        for indices in ([0,0],[-1],[256]):
            with self.assertRaises(ValueError):
                replace_rows(a,b,indices)

    def test_all_roles_and_signs(self):
        total=0
        for r in self.recs:
            frozen=design.canonical(r.plan)
            rows,checks=evaluate(r,*fixture(r))
            self.assertEqual(design.canonical(r.plan),frozen)
            self.assertEqual(checks['patch_forwards'],64)
            self.assertEqual(checks['max_identity_error'],0)
            self.assertEqual(checks['max_baseline_error'],0)
            self.assertLess(checks['max_native_patch_error'],1e-10)
            for row in rows:
                for field in ('aa','ab','ba','bb'):
                    self.assertAlmostEqual(row[field],-.5*row['orig_'+field],places=11)
                    total+=1
                self.assertEqual(row['both_align'],'mixed')
                self.assertEqual(row['max_min_success'],row['joint_'+row['min_pick']])
        self.assertEqual(total,2560)

    def test_qwen_engine_dispatch_with_stub_contexts(self):
        # Cover the actual production run_one control flow, substituting only
        # Torch and the GPU model. Different score offsets catch reused contexts.
        from contextlib import nullcontext
        from types import SimpleNamespace
        from scoring import QwenEngine
        from unittest.mock import Mock
        class Tensor:
            def __init__(self,v): self.v=v
            def detach(self): return self
            def cpu(self): return self
            def tolist(self): return self.v
            def __float__(self): return float(self.v)
        for rec in self.recs[:2]:
            frames,score=fixture(rec)
            pos,neg,ids=design.ANSWERS[rec.axis]
            engine=QwenEngine.__new__(QwenEngine)
            engine.torch=SimpleNamespace(no_grad=nullcontext,cuda=SimpleNamespace(get_device_name=lambda _: 'test'))
            model=engine.scorer=Mock()
            model.processor.tokenizer.encode.side_effect=lambda word,**kw: [ids[(pos,neg).index(word)]]
            model.encode_image.side_effect=lambda index:frames[index]
            def context(path,q):
                self.assertEqual(path,0)
                order='original' if q in rec.original_questions.values() else 'reversed'
                prompts=rec.original_questions if order=='original' else rec.questions
                role=next(k for k in prompts if prompts[k]==q)
                return SimpleNamespace(order=order,role=role,inputs={'input_ids':[Tensor(list(map(ord,q)))]})
            model.prepare_prompt.side_effect=context
            model.score.side_effect=lambda h,c:Tensor(score(c.order,c.role,h))
            model.normal_score.side_effect=lambda c:score(c.order,c.role,frames[0])
            model.metadata.return_value=dict(answer_token_ids=ids)
            rows,checks=engine.run_one(rec,None,(list(range(9)),None))
            self.assertEqual((model.positive,model.negative,model.answer_ids),(pos,neg,ids))
            self.assertEqual(model.prepare_prompt.call_count,4)
            self.assertEqual(checks['normal_score_error'],0)
            self.assertEqual(len(rows),16)
            self.assertEqual(model.score.call_count,106)
            self.assertEqual(model.normal_score.call_count,4)
            self.assertEqual(rows[0]['f0_ab'],7.)
            self.assertEqual(rows[0]['f0_ba'],-9.)

    def test_guards(self):
        r=self.recs[0]
        with self.assertRaisesRegex(RuntimeError,'replay mismatch'):
            evaluate(r,*fixture(r,drift=True))
        with self.assertRaises(ValueError):
            result(r.plan[0],r.original[0],r.curves,dict(aa=float('nan'),ab=1,ba=2,bb=3))
        p=r.plan[0]
        curves={'ab':[0]*9,'ba':[0]*9}
        row=result(p,r.original[0],curves,dict(aa=.001,ab=-2,ba=1,bb=-.002))
        self.assertEqual((row['joint_ab'],row['joint_ba'],row['both_align']),(0,1,'flat'))

    def test_full_export_resume_and_corruption(self):
        with TemporaryDirectory() as tmp,redirect_stdout(io.StringIO()):
            out=Path(tmp)/'full'
            out.mkdir()
            assets=Assets(Path(tmp)/'original',Path(tmp)/'exps',out)
            sig='test-only'
            engine=OfflineEngine(None,None)
            def process():
                experiment.process(out,self.recs,'full',assets,sig,None,lambda *_:engine)
            experiment.save(out/'plan.json',dict(mode='full',signature=sig,frozen=design.selections(self.recs)))
            with patch.object(assets,'resolve',return_value=(None,None)),patch('experiment.snapshot_path',return_value=out):
                engine.stop=True
                with self.assertRaisesRegex(RuntimeError,'intentional interruption'):
                    process()
                self.assertTrue(engine.closed)
                self.assertEqual(len(engine.calls),2)
                self.assertFalse((out/'results.zip').exists())
                with self.assertRaises(FileNotFoundError):
                    experiment.summarize(out,self.recs,sig,assets,'full')
                engine.stop=False
                process()
                self.assertEqual(len(engine.calls),41)
            process()  # no snapshot, images or engine needed after completion
            self.assertEqual(len(engine.calls),41)
            experiment.summarize(out,self.recs,sig,assets,'full')
            with ZipFile(out/'results.zip') as z:
                self.assertIsNone(z.testzip())
                def read(name):
                    return list(csv.DictReader(io.StringIO(z.read(name+'.csv').decode('utf-8-sig'))))
                for name,n in [('main',12),('summary',360),('contrasts',216),('pairs',640),
                               ('interventions',2560),('baselines',720),('frozen_plan',640)]:
                    self.assertEqual(len(read(name)),n)
                old={r['method']:float(r['joint_success']) for r in read('main') if r['order']=='original'}
                for name,value in [('max_min',514/640),('sum_ig',480/640),('oracle',545/640),
                                   ('frozen_ab',473/640),('frozen_ba',454/640),('uniform',927/1280)]:
                    self.assertAlmostEqual(old[name],value)
                self.assertTrue(all(row['order']=='reversed' for row in read('interventions')))
                uniform=next(row for row in read('main') if row['order']=='original' and row['method']=='uniform')
                self.assertAlmostEqual(float(uniform['source_success']),1250/1280)
                self.assertAlmostEqual(float(uniform['cross_success']),936/1280)
                contrast=next(row for row in read('contrasts') if row['order']=='original'
                              and row['axis']==row['alignment']==row['subset']=='all'
                              and row['contrast']=='max_min_minus_sum_ig')
                self.assertAlmostEqual(float(contrast['joint_success']),34/640)
                self.assertAlmostEqual(float(contrast['joint_success_lo']),.0203125)
                self.assertAlmostEqual(float(contrast['joint_success_hi']),.0875)
                self.assertIn(b'cases.html',z.read('report.html'))
            path=experiment.checkpoint(out,self.recs[0])
            obj=json.loads(path.read_text())
            with self.assertRaisesRegex(ValueError,'Changed inputs'):
                experiment.validate(self.recs[0],obj,'bad')
            obj['content']['rows'][0]['aa']+=1
            with self.assertRaisesRegex(ValueError,'Damaged'):
                experiment.validate(self.recs[0],obj,sig)
            obj['sha256']=design.canonical(obj['content'])
            with self.assertRaisesRegex(ValueError,'Inconsistent response'):
                experiment.validate(self.recs[0],obj,sig)


if __name__=='__main__':
    unittest.main()
