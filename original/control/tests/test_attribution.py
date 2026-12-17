"""CPU mathematical/contract regressions; the tiny scorer never produces research data."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from endpoint import attribution as ig


class PathMathTests(unittest.TestCase):
    def test_bounded_pava_clips_after_pooling_and_unchanged_tokens_get_clock(self):
        # Clipping observations before pooling would give 1/2 here.
        np.testing.assert_array_equal(ig._bounded_isotonic([3.0, -0.6]), [1., 1.])
        steps = np.asarray(ig.DISPLACEMENTS) / 84.
        h = np.zeros((6, 2, 1))
        h[:, 0, 0] = [0., .6, .2, .7, .6, 1.]
        h[:, 1, 0] = [0., 7., 8., 9., 11., 0.]
        a, diag = ig.progress_schedule(h)
        np.testing.assert_allclose(a[:,0], [0., .4, .4, .65, .65, 1.])
        np.testing.assert_allclose(a[:,1], steps)
        self.assertEqual(diag['fallback_tokens'], [1])

    def test_path_completeness_does_not_guarantee_correct_top_token(self):
        # f(x,y)=x+2y+4xy. Toy example in the protocol.
        def grad(v):
            x,y = v.ravel()
            return np.array([[1.+4*y],[2.+4*x]])
        h0, delta = np.zeros((2,1)), np.ones((2,1))
        start, end, turn = np.zeros(2), np.ones(2), np.array([0.,1.])
        straight = ig.integral_segment(h0, delta, start, end, 8, grad)
        via_y = (ig.integral_segment(h0, delta, start, turn, 8, grad)
                 + ig.integral_segment(h0, delta, turn, end, 8, grad))
        np.testing.assert_allclose(straight, [3.,4.])
        np.testing.assert_allclose(via_y, [5.,2.])
        self.assertEqual(ig.top_signed(straight,1), [1])
        self.assertEqual(ig.top_signed(via_y,1), [0])
        self.assertEqual(ig.top_signed([-8.,1.,1.,3.],3), [3,1,2])

    def test_recovery_rejects_valid_file_copied_into_wrong_segment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            class Evaluator:
                counts = ig.Counts()
                def gradient(self, z, objective):
                    self.counts.single_question_gradient_evaluations += 1
                    return np.ones_like(z)
            clock = np.repeat((np.asarray(ig.DISPLACEMENTS)/84.)[:,None], 2, axis=1)
            args = (Evaluator(), 'contrast', 'endpoint_ig', 40, np.zeros((2,1)),
                    np.ones((2,1)), clock, root, 'fixture-signature')
            np.testing.assert_allclose(ig._integral(*args), [1.,1.])
            a=root/'contrast-endpoint_ig-40-seg0.json'
            b=root/'contrast-endpoint_ig-40-seg1.json'
            b.write_bytes(a.read_bytes())
            with self.assertRaisesRegex(ValueError, 'Inconsistent'):
                ig._integral(*args)


try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'PyTorch required for differentiable CPU scorer')
class FrozenInterventionTests(unittest.TestCase):
    def test_forward_reverse_transfer_freeze_and_model_binding(self):
        class Scorer:
            n_tokens=16
            dtype=torch.float32
            device=torch.device('cpu')
            endpoint_model_identity = dict(weights='synthetic-a')
            def __init__(self):
                self.encodes=0
            def metadata(self):
                return {'model_id':'synthetic-test-only', 'dtype':'float32','n_visual_tokens':16}
            def features_for(self,image):
                t=int(Path(image).stem)
                grid=torch.arange(16,dtype=self.dtype)
                progress=(t/5.)**(1 + grid.remainder(3))
                return torch.stack((progress, .1*grid),dim=-1)
            def encode_image(self,image):
                self.encodes+=1
                return self.features_for(image)
            def prepare_prompt(self,image,prompt):
                return image,prompt
            def score(self,h,ctx):
                _,prompt=ctx
                mover='cup' in prompt
                weight=torch.arange(1,17,dtype=self.dtype)
                first=(weight*h[:,0]).sum()/50.
                second=(weight.flip((0,))*h[:,0]).sum()/45.
                order=-.5 if 'reverse' in prompt else 1.
                return order*(first + .2*h[0,0]*h[-1,0] if mover else second)
            def normal_score(self,ctx):
                return self.score(self.features_for(ctx[0]),ctx).item()

        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            out=base/'attribution'
            scorer=Scorer()
            frames=[]
            for t,disp in enumerate(ig.DISPLACEMENTS):
                image=base/f'{t}.png'
                # Tiny scorer reads deterministic coordinates from filenames; no real image or model is claimed.
                image.write_bytes(f'synthetic-fixture-{t}'.encode())
                regions=np.repeat([[0.,1-t/5.,t/5.,0.]],16,axis=0)
                frames.append(dict(image=str(image),scene_id=f'fixture-{t}',displacement_px=disp,
                                   region_fractions=regions,layout='cup_above',questions={
                                    'above_below':{'cup':'cup canonical','bottle':'bottle canonical'},
                                    'below_above':{'cup':'cup reverse','bottle':'bottle reverse'}}))
            r=ig.run_trajectory(scorer,frames,'cup','down',out,single_target=True)
            self.assertEqual(r['status'],'complete')
            self.assertEqual(r['grid_shape'], [4,4])
            self.assertEqual(set(r['objectives']),{'contrast','single'})
            frozen=json.loads((out/'candidates.json').read_text())
            self.assertEqual(scorer.encodes,6)
            for objective,record in r['objectives'].items():
                self.assertEqual(record['precision_per_path'],40)
                for method,item in record['methods'].items():
                    self.assertNotIn('effects', frozen['objectives'][objective]['methods'][method])
                    self.assertEqual(item['top8'], frozen['objectives'][objective]['methods'][method]['top8'])
                    self.assertEqual(len(item['top8']),8)
                    for order,eff in item['effects'].items():
                        ids=item['top8']
                        h0=scorer.features_for(frames[0]['image'])
                        h1=scorer.features_for(frames[-1]['image'])
                        def F(h):
                            scores=[scorer.score(h,(None,frames[0]['questions'][order][ref])).item()
                                    for ref in ('cup','bottle')]
                            return scores[0] if objective=='single' else scores[0]-scores[1]
                        with torch.no_grad():
                            forward,reverse=h0.clone(),h1.clone()
                            forward[ids]=h1[ids]
                            reverse[ids]=h0[ids]
                            self.assertAlmostEqual(eff['forward'],F(forward)-F(h0),places=6)
                            self.assertAlmostEqual(eff['reverse'],F(h1)-F(reverse),places=6)
                    if method != 'endpoint_change':
                        self.assertAlmostEqual(sum(item['token_scores']),record['F_change'],places=5)
            # A receipt allows reuse of identical inputs without recomputing; changed weights fail closed.
            second=ig.run_trajectory(scorer,frames,'cup','down',out,single_target=True)
            self.assertEqual(second,r)
            self.assertEqual(scorer.encodes,6)
            scorer.endpoint_model_identity=copy.copy(scorer.endpoint_model_identity)
            scorer.endpoint_model_identity['weights']='synthetic-b'
            with self.assertRaisesRegex(ValueError, 'Frozen record differs'):
                ig.run_trajectory(scorer,frames,'cup','down',out,single_target=True)


if __name__ == '__main__':
    unittest.main()
