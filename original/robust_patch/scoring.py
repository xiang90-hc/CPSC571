"""Post-merger fixed-position transfer. Only QwenEngine imports PyTorch."""
from __future__ import annotations
import math
import os
from pathlib import Path
import hashlib
import numpy as np
import study
from design import ANSWERS, REVISION, require
from protocol import ROLES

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


def snapshot_path(original, explicit):
    snap = (Path(explicit) if explicit else original/'work/data/huggingface/hub' /
            'models--Qwen--Qwen2.5-VL-3B-Instruct'/'snapshots'/REVISION)
    required = ('config.json','preprocessor_config.json','tokenizer_config.json')
    if not all((snap/name).is_file() for name in required) or not any(p.is_file() for p in snap.glob('*.safetensors')):
        raise FileNotFoundError(f'Missing local Qwen snapshot at {snap}. Set RP_SNAPSHOT to the original '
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

    def run_one(self, t, assets, stage, source):
        torch, model = self.torch,self.scorer
        rec=t.rec
        paths,cache=assets.resolve(rec)
        pos,neg,ids=ANSWERS[rec.axis]
        require([model.processor.tokenizer.encode(w,add_special_tokens=False) for w in (pos,neg)]
                ==[[j] for j in ids], 'Answer tokenization differs')
        model.positive,model.negative,model.answer_ids=pos,neg,list(ids)
        if paths is not None:
            image=paths[0]
            features=[model.encode_image(path) for path in paths]
            kind='verified_png'
        else:
            # Placeholder supplies only the fixed 448px grid for processor position IDs.
            # Injection always uses the original project's fingerprinted real features.
            from PIL import Image
            image=assets.out/'cache'/'grid_for_prompt_only.png'
            image.parent.mkdir(parents=True,exist_ok=True)
            Image.new('RGB',(448,448),(128,128,128)).save(image)
            features=assets.load_cache(rec,cache)
            kind='fingerprinted_features'
        feature_sha=hashlib.sha256()
        for h in features:
            feature_sha.update(h.contiguous().numpy().tobytes())
        if stage=='test':
            require(feature_sha.hexdigest()==source['checks']['features_sha256'],'Visual features changed between stages')
        orders=study.SOURCE if stage=='source' else study.TEST
        contexts={o:{r:model.prepare_prompt(image,t.prompts[o][r]) for r in ROLES} for o in orders}
        tokens={o:{r:c.inputs['input_ids'][0].detach().cpu().tolist() for r,c in ctx.items()}
                for o,ctx in contexts.items()}
        past=[] if source is None else list(source['checks']['prompt_token_ids'].values())
        all_prompts=[tuple(row[r]) for row in past+list(tokens.values()) for r in ROLES]
        require(len(set(all_prompts))==len(all_prompts),'Duplicated tokenized prompt')
        def score(o,r,h):
            with torch.no_grad():
                return float(model.score(h,contexts[o][r]).detach().cpu())
        if stage=='source':
            grad={r:[] for r in ROLES}
            norms=[]
            for i in range(8):
                a,b=features[i:i+2]
                norms.append(np.linalg.norm(b.numpy().astype(np.float64)-a.numpy().astype(np.float64),axis=1).tolist())
                h0=a.detach().to(device=model.device,dtype=torch.float32)
                h1=b.detach().to(device=model.device,dtype=torch.float32)
                for r in ROLES:
                    point=h0.detach().clone().requires_grad_(True)
                    with torch.enable_grad():
                        value=model.score(point,contexts['source'][r])
                        require(torch.isfinite(value.detach()).item(),'Nonfinite gradient anchor')
                        (g,)=torch.autograd.grad(value,point,create_graph=False,retain_graph=False)
                    grad[r].append(((h1-h0)*g.detach()).sum(dim=-1).detach().cpu().tolist())
                    del g, point, value
            pools=study.make_pools(t,grad,norms)
        else:
            pools=source['pools']
        data=evaluate(t,features,score,stage,pools)
        if stage=='source':
            data.update(grad=grad,norms=norms)
        error=None
        if paths is not None:
            error=max(compare(model.normal_score(contexts[o][r]),data['curves'][o][r][0],
                              f'{t.key}/{o}/{r}/image vs injection') for o in orders for r in ROLES)
        data['checks'].update(normal_score_error=error,input_kind=kind,model=model.metadata(),
                              prompt_token_ids=tokens,gpu=torch.cuda.get_device_name(0),
                              features_sha256=feature_sha.hexdigest())
        return data

    def close(self):
        self.scorer.close()


def replay(t,data):
    """Check archival baselines and the actual effects under the two OLD orders only."""
    cur=data['curves']
    base=max(compare(cur[o][r][j],old[r][j],f'{t.key}/{o}/{r}/frame{j}')
             for o,old in [('source',t.rec.curves),('source_rev',t.reversed_curves)]
             for r in ROLES for j in range(9))
    ig,grad,random=[],[],[]
    for p,c,old,rev in zip(t.rec.plan,data['pools'],t.rec.original,t.reversed_rows,strict=True):
        i=p['start']
        for k,r,fields in [(0,'ab',('aa','ab')),(8,'ba',('ba','bb'))]:
            ef=study.effects(data,p,study.at(c['ig'],k))
            for j,field in enumerate(fields):
                ig.append(compare(ef[j],old['orig_'+field],f'{t.key}/{i}/{field}/orig'))
                ig.append(compare(ef[2+j],rev[field],f'{t.key}/{i}/{field}/rev'))
            goal=p[r.upper()+'goal']
            observed=data['scores'][study.at(c['grad'],k)][ROLES.index(r)]-cur['source'][r][i]
            grad.append(compare(observed,t.controls['grad',i,r,goal],f'{t.key}/{i}/{r}/{goal}/grad'))
        if p['ABgoal']=='raise':
            for rep,key in enumerate(c['random']):
                observed=data['scores'][key][0]-cur['source']['ab'][i]
                random.append(compare(observed,t.controls['random',i,rep],f'{t.key}/{i}/rand{rep}'))
    return dict(max_baseline_error=base,max_ig_error=max(ig),max_grad_error=max(grad),
                max_random_error=max(random),n_ig_replayed=len(ig),n_grad_replayed=len(grad),
                n_random_replayed=len(random))


def evaluate(t,features,score,stage,pools):
    require(stage in ('source','test') and len(features)==9 and all(len(x)==256 for x in features),
            'Invalid stage or visual shape')
    orders=study.SOURCE if stage=='source' else study.TEST
    def measure(o,r,h):
        val=float(score(o,r,h))
        require(math.isfinite(val),'Nonfinite patch score')
        return val
    cur={o:{r:[measure(o,r,h) for h in features] for r in ROLES} for o in orders}
    identity=max(compare(measure(o,r,replace_rows(features[0],features[1],ids)),cur[o][r][j],
                         f'{t.key}/{stage}/identity')
                 for o in orders for r in ROLES for ids,j in [([],0),(list(range(256)),1)])
    # Identical masks always get one cached forward per prompt, across methods and signs.
    scores={}
    for k in study.all_keys(pools):
        i,ids=study.parse(k)
        patched=replace_rows(features[i],features[i+1],ids)
        scores[k]=[measure(o,r,patched) for o in orders for r in ROLES]
    data=dict(stage=stage,curves=cur,scores=scores,
              checks=dict(max_identity_error=identity,patch_forwards=4*len(scores)))
    if stage=='source':
        data['pools']=pools
        data['checks'].update(replay(t,data))
        data['picks']=study.choose(t,data)
    return data
