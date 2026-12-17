"""Post-merger fixed-position transfer. Only QwenEngine imports PyTorch."""
from __future__ import annotations
import math
import os
from pathlib import Path
from design import ANSWERS, DIRECTION, REVISION, TOL, require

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


def result(p, curves, src, same, cross):
    """source/target raw effect = patched score minus that role's unmodified score."""
    sd, td = DIRECTION[p['source_direction']], DIRECTION[p['target_direction']]
    require(td == -sd and p['target_role'] != p['source_role'], 'Bad transfer')
    i,j = p['start'], p['end']
    a,b = curves[p['source_role']],curves[p['target_role']]
    row=dict(p,source_f0=a[i], source_f1=a[j], target_f0=b[i], target_f1=b[j],
             source_raw=src, same_raw=same, cross_raw=cross)
    for key, sign, raw in (('source',sd,src),('same',td,same),('cross',td,cross)):
        require(math.isfinite(raw), f"Nonfinite {key} patch")
        row[key+'_signed'] = sign*raw
        row[key+'_success'] = int(sign*raw>TOL)
    row['joint_success'] = row['source_success'] * row['cross_success']
    row['same_ref_success'] = int(td*p['same_ref_raw']>TOL)
    return row


def evaluate(rec, features, score):
    """Reproduce every source and same-question intervention before scoring the transfers."""
    require(len(features)==9, 'Nine frames required')
    curves = {role:[float(score(role,h)) for h in features] for role in ('ab','ba')}
    max_base = max(compare(curves[r][i], rec.curves[r][i], f'{rec.key}/{r}/frame{i}')
                   for r in curves for i in range(9))
    cache = {}

    def effect(role, i, j, ids):
        key = role,i,j,tuple(sorted(ids))
        if key not in cache:
            h = replace_rows(features[i], features[j], ids)
            cache[key] = float(score(role,h)) - curves[role][i]
        return cache[key]

    for r in curves:
        compare(effect(r,0,8,[]),0,'No-op')
        compare(effect(r,0,8,list(range(256))),curves[r][8]-curves[r][0],'All-token patch')
    native, drift = [], []
    for p in rec.plan:
        i,j = p['start'],p['end']
        src = effect(p['source_role'],i,j,p['indices'])
        same = effect(p['target_role'],i,j,p['target_indices'])
        drift += [compare(src,p['source_ref_raw'],rec.key+'/source'),
                  compare(same,p['same_ref_raw'],rec.key+'/target')]
        native.append((src,same))
    rows=[]
    for p,(src,same) in zip(rec.plan,native):
        # Never re-rank under the target prompt. Keep the exact source indices and donor.
        x = effect(p['target_role'],p['start'],p['end'],p['indices'])
        rows.append(result(p,curves,src,same,x))
    return rows, dict(max_baseline_error=max_base, max_native_patch_error=max(drift),
                      replay_threshold_changes=sum(r['same_success']!=r['same_ref_success'] for r in rows),
                      unique_patch_forwards=len(cache))


def snapshot_path(original, explicit):
    snap = (Path(explicit) if explicit else original/'work/data/huggingface/hub' /
            'models--Qwen--Qwen2.5-VL-3B-Instruct'/'snapshots'/REVISION)
    required = ('config.json','preprocessor_config.json','tokenizer_config.json')
    if not all((snap/name).is_file() for name in required) or not any(p.is_file() for p in snap.glob('*.safetensors')):
        raise FileNotFoundError(f'Missing local Qwen snapshot at {snap}. Set ROLE_SNAPSHOT to the original '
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
            ctx={r:model.prepare_prompt(context_image,q) for r,q in rec.questions.items()}
            if paths is not None:
                for r,c in ctx.items():
                    compare(model.normal_score(c),rec.curves[r][0],f'{rec.key}/{r}/normal_frame0')
            def score(role,h):
                return float(model.score(h,ctx[role]).detach().cpu())
            rows, checks = evaluate(rec,features,score)
        return rows, dict(checks,input_kind=kind, model=model.metadata(),gpu=torch.cuda.get_device_name(0))

    def close(self):
        self.scorer.close()
