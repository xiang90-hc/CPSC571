"""Post-merger fixed-position transfer. Only QwenEngine imports PyTorch."""
from __future__ import annotations
import math
import os
from pathlib import Path
from design import ANSWERS, DIRECTION, REVISION, TOL, require, alignment, agreement

# Independent of the success threshold. These guard reproduction of saved FP32 scores.
REPLAY_ATOL = .005
REPLAY_RTOL = .0005


def compare(actual, ref, name):
    err = abs(actual-ref)
    if not math.isfinite(err) or err > REPLAY_ATOL + REPLAY_RTOL*abs(ref):
        raise RuntimeError(f"{name} replay mismatch: got {actual}, expected {ref}, error {err}. "
                           "Check snapshot, PyTorch, attention implementation and original visual features.")
    return err


def replace_rows(recipient, donor, indices):
    """Copy specified rows only. Works with CPU test arrays and torch tensors."""
    require(recipient.shape == donor.shape and len(recipient.shape)==2, "Bad feature shape")
    require(len(set(indices))==len(indices) and all(0<=i<recipient.shape[0] for i in indices),
            "Duplicate or out-of-range token")
    out = recipient.clone() if hasattr(recipient,"clone") else recipient.copy()
    if indices:
        out[indices] = donor[indices]
    return out


ROLES = ('ab','ba')
# Each matrix cell is (name, mask supplier, role asked).
CELLS = (('aa','ab','ab'), ('ab','ab','ba'), ('ba','ba','ab'), ('bb','ba','ba'))


def result(plan, original, curves, patched):
    """Create one pair. Always subtract the unpatched *new* question's own score."""
    i, j = plan['start'], plan['end']
    row = dict(plan, **original)
    for role in ROLES:
        s0, s1 = curves[role][i], curves[role][j]
        require(math.isfinite(s0) and math.isfinite(s1), 'Nonfinite unpatched score')
        row['f0_'+role], row['f1_'+role] = s0, s1
        row['align_'+role] = alignment(s1-s0, DIRECTION[plan[role.upper()+'goal']])
    row['both_align'] = agreement(row['align_ab'], row['align_ba'])
    for name, _, role in CELLS:
        val = float(patched[name])
        diff = val - row['f0_'+role]
        require(math.isfinite(diff), 'Nonfinite intervention score')
        signed = DIRECTION[plan[role.upper()+'goal']] * diff
        row['patched_'+name], row['raw_'+name], row[name] = val, diff, signed
    row['joint_ab'] = int(min(row['aa'],row['ab'])>TOL)
    row['joint_ba'] = int(min(row['ba'],row['bb'])>TOL)
    row['max_min_success'] = row['joint_'+plan['min_pick']]
    row['sum_ig_success'] = row['joint_'+plan['sum_pick']]
    return row


def evaluate(rec, features, score):
    """Validate original scores. For reversed prompts measure all four cells for each fixed plan."""
    require(len(features)==9 and all(len(h)==256 for h in features), 'Expected 9 frames x 256 tokens')
    orig = {r:[float(score('original',r,h)) for h in features] for r in ROLES}
    base_err = max(compare(orig[r][i], rec.curves[r][i], f'{rec.key}/{r}/frame{i}')
                   for r in ROLES for i in range(9))
    # Old native K_AB and K_BA at the first step. This check never changes any choice.
    p, old = rec.plan[0], rec.original[0]
    drift = []
    for r, field in (('ab','orig_aa'), ('ba','orig_bb')):
        h = replace_rows(features[0], features[1], p['K_'+r.upper()])
        effect = (float(score('original',r,h))-orig[r][0])*DIRECTION[p[r.upper()+'goal']]
        drift.append(compare(effect, old[field], rec.key+'/replay/'+r))
    curves = {r:[float(score('reversed',r,h)) for h in features] for r in ROLES}
    control = []
    for r in ROLES:
        for ids, dest in (([], 0), (list(range(256)), 1)):
            h = replace_rows(features[0], features[1], ids)
            control.append(compare(float(score('reversed',r,h)),curves[r][dest],rec.key+'/identity/'+r))
    # All 64 changed-order measurements are taken even when the two selectors agree.
    rows = []
    for p, old in zip(rec.plan, rec.original):
        i,j = p['start'], p['end']
        patched = {}
        for mask in ROLES:
            h = replace_rows(features[i], features[j], p['K_'+mask.upper()])
            for name, supplier, role in CELLS:
                if supplier==mask:
                    patched[name] = float(score('reversed',role,h))
        rows.append(result(p,old,curves,patched))
    checks = dict(max_baseline_error=base_err, max_native_patch_error=max(drift),
                  max_identity_error=max(control), reversed_baselines=curves,
                  original_replay=orig, patch_forwards=len(rows)*4)
    return rows, checks


def snapshot_path(original, explicit):
    snap = (Path(explicit) if explicit else original/'work/data/huggingface/hub' /
            'models--Qwen--Qwen2.5-VL-3B-Instruct'/'snapshots'/REVISION)
    required = ('config.json','preprocessor_config.json','tokenizer_config.json')
    if not all((snap/name).is_file() for name in required) or not any(p.is_file() for p in snap.glob('*.safetensors')):
        raise FileNotFoundError(f'Missing local Qwen snapshot at {snap}. Set ORDER_SNAPSHOT to the original '
                                f'Qwen2.5-VL-3B-Instruct snapshot {REVISION}. Downloads disabled.')
    return snap


class QwenEngine:
    def __init__(self, cfg, snapshot):
        os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        import torch
        from frozen.model import QwenScorer
        self.torch = torch
        torch.manual_seed(42)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required to run the VLM. Use bash run.sh all on Bouchet.")
        torch.cuda.manual_seed_all(42)
        # Preserve the original runner's Torch defaults for FP32 kernels.
        self.scorer = QwenScorer(dict(cfg['model'], model_id=str(snapshot),
                                     local_files_only=True, math_sdpa=True))
        require(self.scorer.n_tokens==256 and self.scorer.hidden_size==2048,
                'Expected post-merger features of shape 256 x 2048')

    def run_one(self, rec, assets, resolved):
        torch, model = self.torch,self.scorer
        paths,feature_file = resolved
        pos,neg,ids = ANSWERS[rec.axis]
        # The two axes share the language and vision weights. Only the two answers change.
        token_ids = [model.processor.tokenizer.encode(w,add_special_tokens=False) for w in (pos,neg)]
        require(token_ids==[[i] for i in ids], f'Candidate tokenization differs: {token_ids}')
        model.positive,model.negative,model.answer_ids = pos,neg,list(ids)
        with torch.no_grad():
            if paths is not None:
                context_image=paths[0]
                features=[model.encode_image(path) for path in paths]
                kind='verified_png'
            else:
                # The processor needs a grid to form the position IDs. The model receives
                # only the cached original features, never the placeholder pixel values.
                from PIL import Image
                context_image=assets.out/'cache'/'grid_for_prompt_only.png'
                context_image.parent.mkdir(parents=True,exist_ok=True)
                Image.new('RGB',(448,448),(128,128,128)).save(context_image)
                features = assets.load_cache(rec,feature_file)
                kind='fingerprinted_features'
            contexts = {
                order: {r:model.prepare_prompt(context_image,q) for r,q in prompts.items()}
                for order,prompts in [('original',rec.original_questions), ('reversed',rec.questions)]
            }
            tokens = {o:{r:c.inputs['input_ids'][0].detach().cpu().tolist() for r,c in ctx.items()}
                      for o,ctx in contexts.items()}
            for r in ROLES:
                require(tokens['original'][r]!=tokens['reversed'][r], 'Answer order did not change')
            def score(order,role,h):
                return float(model.score(h,contexts[order][role]).detach().cpu())
            rows, checks = evaluate(rec,features,score)
            if paths is not None:
                checks['normal_score_error'] = max(
                    compare(model.normal_score(contexts[o][r]),
                            checks[key][r][0],f'{rec.key}/{o}/{r}/image vs injection')
                    for o,key in [('original','original_replay'),('reversed','reversed_baselines')]
                    for r in ROLES)
            else:
                checks['normal_score_error'] = None
        return rows, dict(checks,input_kind=kind, model=model.metadata(), prompt_token_ids=tokens,
                          gpu=torch.cuda.get_device_name(0))

    def close(self):
        self.scorer.close()
