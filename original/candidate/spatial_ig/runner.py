from __future__ import annotations
import csv
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import time
import traceback
import numpy as np
from .config import atomic_json, canonical_hash, file_hash, source_hash

PATCH_COLUMNS = ['task_id','dataset','split','pair_id','sequence_id','role','prompt_id','scope','segment_index','method','direction','k','repeat','raw_delta','signed_delta','success','baseline_delta','alignment','ig_passed']
CURVE_COLUMNS = ['task_id','dataset','split','pair_id','sequence_id','role','prompt_id','frame_index','score','label','prediction','correct']


def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def csv_write(path, rows, columns):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        w.writeheader(); w.writerows(rows)
    os.replace(temp, path)


def scalar_score(scorer, h, context):
    import torch
    with torch.no_grad():
        value = float(scorer.score(h, context).detach().cpu())
    if not np.isfinite(value): raise RuntimeError('Nonfinite model score')
    return value


def ig_summary(result):
    return {k:v for k,v in result.items() if k != 'scores'}


def cancellation(scores):
    a = np.asarray(scores, dtype=float)
    denominator = float(np.abs(a).sum())
    return None if denominator < 1e-12 else float(np.clip(1 - abs(a.sum()) / denominator, 0, 1))


def patch_rows(scorer, h0, h1, context, rankings, base, e, seed, passed):
    import torch
    from .attribution import patch_delta, signed_topk
    f0 = scalar_score(scorer, h0, context)
    f1 = scalar_score(scorer, h1, context)
    total = f1 - f0
    tol = float(e['score_tolerance'])
    n = h0.shape[0]
    rng = np.random.default_rng(seed)
    # Same random subsets in the two directions: a paired, direction-neutral null.
    permutations = [rng.permutation(n) for _ in range(e['random_repeats'])]
    memo = {}
    rows = []
    for method in list(rankings) + ['random']:
        repeats = e['random_repeats'] if method == 'random' else 1
        for repeat in range(repeats):
            for direction in ['raise','lower']:
                sign = 1 if direction == 'raise' else -1
                alignment = 'flat' if abs(total) <= tol else ('with' if sign*total > 0 else 'against')
                for k in e['k_values']:
                    if method == 'random': indices = permutations[repeat][:k].tolist()
                    elif method == 'delta_norm': indices = torch.argsort(rankings[method], descending=True, stable=True)[:k].tolist()
                    else: indices = signed_topk(rankings[method], k, direction).tolist()
                    key = tuple(sorted(indices))
                    if key not in memo:
                        memo[key] = float(patch_delta(scorer,h0,h1,context,indices,f0=f0))
                    raw = memo[key]
                    if not np.isfinite(raw): raise RuntimeError('Nonfinite patch score')
                    signed = sign * raw
                    rows.append({**base,'method':method,'direction':direction,'k':k,'repeat':repeat,
                                 'raw_delta':raw,'signed_delta':signed,'success':int(signed>tol),
                                 'baseline_delta':total,'alignment':alignment,'ig_passed':bool(passed)})
    return rows


def _atomic_torch_save(path, obj):
    import torch
    path=Path(path); temp=path.with_suffix('.tmp')
    torch.save(obj,temp); os.replace(temp,path)


def _piece(path, fingerprint, compute):
    import torch
    path=Path(path)
    if path.exists():
        obj=torch.load(path,map_location='cpu',weights_only=False)
        if obj.get('fingerprint') != fingerprint: raise RuntimeError(f'Checkpoint mismatch: {path}')
        return obj['payload']
    obj=compute()
    _atomic_torch_save(path, {'fingerprint':fingerprint,'payload':obj})
    return obj


def run_task(run_dir, task_index):
    import torch
    from .model import QwenScorer, MockScorer
    from .attribution import segment_ig, grad_x_delta, patch_delta
    root=Path(run_dir).resolve()
    cfg=json.loads((root/'config.json').read_text())
    ready=json.loads((root/'ready.json').read_text())
    if ready['config_hash'] != canonical_hash(cfg): raise RuntimeError('Resolved config changed; start a new run')
    if ready['source_hash'] != source_hash(): raise RuntimeError('Source differs from prepared run; use frozen run/source')
    if ready['tasks_hash'] != file_hash(root/'tasks.jsonl'): raise RuntimeError('Task manifest changed')
    tasks=read_jsonl(root/'tasks.jsonl')
    if task_index < 0 or task_index >= len(tasks): raise IndexError('Task index outside manifest')
    task=tasks[task_index]
    for name, expected in task['frame_hashes'].items():
        if file_hash(name) != expected: raise RuntimeError(f'Input image changed: {name}')
    fingerprint=canonical_hash({'config':ready['config_hash'],'source':ready['source_hash'],'task':task})
    out=root/'tasks'/task['task_id']; out.mkdir(parents=True,exist_ok=True)
    lock=(out/'.lock').open('a')
    try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: raise RuntimeError(f'Task {task["task_id"]} is already running')
    done=out/'.done.json'
    try:
        if done.exists():
            mark=json.loads(done.read_text())
            if not isinstance(mark, dict) or mark.get('fingerprint') != fingerprint:
                raise RuntimeError('Completed-task fingerprint mismatch')
            required_outputs = {'patches.csv', 'curves.csv', 'attributions.npz', 'diagnostics.json'}
            outputs = mark.get('outputs')
            valid_outputs = isinstance(outputs, dict) and required_outputs <= outputs.keys()
            if valid_outputs:
                try:
                    for filename, digest in outputs.items():
                        if not isinstance(filename, str) or Path(filename).name != filename:
                            valid_outputs = False
                            break
                        if file_hash(out / filename) != digest:
                            valid_outputs = False
                            break
                except OSError:
                    valid_outputs = False
            if valid_outputs:
                print(f'SKIP completed {task["task_id"]}', flush=True)
                fcntl.flock(lock, fcntl.LOCK_UN)
                lock.close()
                return out
            preserved = out / f'.done.invalid-{time.time_ns()}-{os.getpid()}.json'
            done.rename(preserved)
            print(f'REBUILD incomplete or modified outputs for {task["task_id"]}; preserved {preserved.name}', flush=True)
    except BaseException:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
        raise
    started=time.time()
    atomic_json(out/'.running.json',{'fingerprint':fingerprint,'started_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'pid':os.getpid()})
    scorer=None
    try:
        seed=int(cfg['statistics']['seed'])
        torch.manual_seed(seed); np.random.seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
        scorer=(MockScorer if cfg['model']['backend']=='mock' else QwenScorer)(cfg['model'])
        cp=out/'checkpoints'; cp.mkdir(exist_ok=True)
        hs=_piece(cp/'features.pt',fingerprint,lambda:[scorer.encode_image(p).detach().cpu().float() for p in task['frames']])
        if len({tuple(h.shape) for h in hs}) != 1: raise RuntimeError('Visual token grid changed across frames')
        expected=(cfg['data']['size']//28)**2
        if hs[0].shape[0]!=expected: raise RuntimeError(f'Expected {expected} tokens, got {hs[0].shape[0]}')
        e=cfg['experiment']; ig=cfg['ig']; photo=task['dataset']=='whatsup'
        positive = cfg['model']['answer_positive'].lower()
        negative = cfg['model']['answer_negative'].lower()
        inverse_labels = {positive: negative, negative: positive}
        common={k:task[k] for k in ['task_id','dataset','split','pair_id']}
        common['sequence_id']=task['id']
        diagnostics={**common,'movement':task['movement'],'status':'running','injection':[], 'segments':[], 'endpoint':[], 'cancellation':[], 'metadata':scorer.metadata()}
        patches=[]; curves=[]; arrays={}
        for pi,template in enumerate(e['prompts']):
            for role in e['roles']:
                a,b=(task['object_a'],task['object_b']) if role=='ab' else (task['object_b'],task['object_a'])
                question=template.format(A=a,B=b)
                contexts=[scorer.prepare_prompt(p,question) for p in task['frames']]
                context=contexts[0]
                base={**common,'role':role,'prompt_id':pi}
                prefix=f'p{pi}_{role}'
                fs=[scalar_score(scorer,h,context) for h in hs]
                for fi,(h,ctx) in enumerate(zip(hs,contexts)):
                    normal=float(scorer.normal_score(ctx))
                    tolerance=cfg['runtime']['injection_atol'] + cfg['runtime']['injection_rtol']*abs(normal)
                    difference=abs(normal-fs[fi]); passed=difference<=tolerance
                    diagnostics['injection'].append({'role':role,'prompt_id':pi,'frame_index':fi,'normal':normal,'injected':fs[fi],'abs_error':difference,'passed':passed})
                    if not passed: raise RuntimeError(f'Feature injection mismatch {difference:.6g} > {tolerance:.6g}')
                    label=task['labels_ab'][fi]
                    if role=='ba' and label is not None: label=inverse_labels[label]
                    pred=positive if fs[fi]>e['score_tolerance'] else (negative if fs[fi]<-e['score_tolerance'] else 'tie')
                    curves.append({**base,'frame_index':fi,'score':fs[fi],'label':label or '', 'prediction':pred,'correct':'' if label is None else int(pred==label)})
                d0=patch_delta(scorer,hs[0],hs[-1],context,[],f0=fs[0])
                dall=patch_delta(scorer,hs[0],hs[-1],context,list(range(expected)),f0=fs[0])
                if abs(d0)>cfg['runtime']['injection_atol'] or abs(dall-(fs[-1]-fs[0]))>cfg['runtime']['injection_atol']:
                    raise RuntimeError('Zero/all-token patch sanity check failed')
                segments=[]; segment_diags=[]
                if not photo:
                    for si in range(len(hs)-1):
                        def compute_segment(si=si):
                            res=segment_ig(scorer,hs[si],hs[si+1],context,steps=ig['steps'],max_steps=ig['max_steps'],rtol=ig['rtol'],atol=ig['atol'])
                            rankings={'path_ig':res['scores'],'grad_x_delta':grad_x_delta(scorer,hs[si],hs[si+1],context)}
                            if e['delta_norm']: rankings['delta_norm']=(hs[si+1]-hs[si]).norm(dim=-1)
                            rowbase={**base,'scope':'segment','segment_index':si}
                            rseed=int(canonical_hash([seed,task['task_id'],pi,role,si])[:8],16)
                            rows=patch_rows(scorer,hs[si],hs[si+1],context,rankings,rowbase,e,rseed,res['passed'])
                            return {'ig':res,'rows':rows}
                        piece=_piece(cp/f'{prefix}_segment_{si}.pt',fingerprint,compute_segment)
                        res=piece['ig']; segments.append(res['scores']); patches.extend(piece['rows'])
                        diag={**base,'segment_index':si,**ig_summary(res)}; segment_diags.append(diag); diagnostics['segments'].append(diag)
                        atomic_json(out/'diagnostics.json',diagnostics)
                        print(f'{task["task_id"]} {prefix} segment {si+1}/{len(hs)-1} completeness={res["passed"]}',flush=True)
                    path_scores=torch.stack(segments).sum(0)
                    budget=sum(int(x.get('gradient_evaluations',x['steps'])) for x in segment_diags)
                else:
                    path_scores=None; budget=ig['photo_steps']
                def compute_endpoint():
                    res=segment_ig(scorer,hs[0],hs[-1],context,steps=budget,max_steps=ig['photo_max_steps'] if photo else budget,rtol=ig['rtol'],atol=ig['atol'])
                    rankings={'endpoint_ig':res['scores'],'grad_x_delta':grad_x_delta(scorer,hs[0],hs[-1],context)}
                    if path_scores is not None: rankings={'path_ig':path_scores,**rankings}
                    if e['delta_norm']: rankings['delta_norm']=(hs[-1]-hs[0]).norm(dim=-1)
                    rowbase={**base,'scope':'endpoint','segment_index':-1}
                    rseed=int(canonical_hash([seed,task['task_id'],pi,role,'endpoint'])[:8],16)
                    ok=res['passed'] and all(x['passed'] for x in segment_diags)
                    rows=patch_rows(scorer,hs[0],hs[-1],context,rankings,rowbase,e,rseed,ok)
                    return {'ig':res,'rows':rows}
                piece=_piece(cp/f'{prefix}_endpoint.pt',fingerprint,compute_endpoint)
                res=piece['ig']; patches.extend(piece['rows'])
                diagnostics['endpoint'].append({**base,'segment_index':-1,**ig_summary(res),'matched_path_budget':not photo})
                if path_scores is None: path_scores=res['scores']
                arrays[prefix+'_path']=path_scores.numpy(); arrays[prefix+'_endpoint']=res['scores'].numpy()
                arrays[prefix+'_segments']=torch.stack(segments).numpy() if segments else res['scores'].numpy()[None,:]
                diagnostics['cancellation'].append({**base,'ratio':cancellation(path_scores.numpy()),'segment_ratio':cancellation(arrays[prefix+'_segments'])})
                atomic_json(out/'diagnostics.json',diagnostics)
        all_ig=diagnostics['segments']+diagnostics['endpoint']
        diagnostics['ig_failed_count']=sum(not x['passed'] for x in all_ig)
        if cfg['runtime']['fail_on_completeness'] and diagnostics['ig_failed_count']:
            raise RuntimeError(f'{diagnostics["ig_failed_count"]} IG checks failed; increase steps or audit precision in a new config')
        csv_write(out/'patches.csv',patches,PATCH_COLUMNS); csv_write(out/'curves.csv',curves,CURVE_COLUMNS)
        temp=out/'attributions.tmp.npz'; np.savez_compressed(temp,**arrays); os.replace(temp,out/'attributions.npz')
        diagnostics.update(status='complete',elapsed_seconds=time.time()-started)
        if torch.cuda.is_available(): diagnostics['peak_gpu_memory_gb']=torch.cuda.max_memory_allocated()/2**30
        atomic_json(out/'diagnostics.json',diagnostics)
        outputs={name:file_hash(out/name) for name in ['patches.csv','curves.csv','attributions.npz','diagnostics.json']}
        atomic_json(done,{'fingerprint':fingerprint,'outputs':outputs,'completed_utc':dt.datetime.now(dt.timezone.utc).isoformat()})
        for name in ['.failed.json','.running.json']:
            (out/name).unlink(missing_ok=True)
        print(f'DONE {task["task_id"]} {time.time()-started:.1f}s; IG failures={diagnostics["ig_failed_count"]}',flush=True)
    except BaseException as exc:
        atomic_json(out/'.failed.json',{'fingerprint':fingerprint,'error':str(exc),'traceback':traceback.format_exc(),'elapsed_seconds':time.time()-started})
        raise
    finally:
        if scorer is not None and hasattr(scorer,'close'): scorer.close()
        fcntl.flock(lock,fcntl.LOCK_UN); lock.close()
    return out
