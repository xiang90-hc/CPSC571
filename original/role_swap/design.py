"""Rebuild the fixed selection and matched controls from immutable original records."""
from __future__ import annotations
import csv
import hashlib
import io
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / 'reference.zip'
REFERENCE_HASH = '1b3908cf34f9d20227f37af613827cc674269b4d13b70edba2a538859a17d523'
REVISION = '66285546d2b821cf421d4f5eb2576359d3770cd3'
ANSWERS = {'left_right': ('left', 'right', [2359, 1291]),
           'above_below': ('above', 'below', [48432, 53177])}
DIRECTION = {'raise': 1, 'lower': -1}
K = 8
TOL = .001


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(item):
    return digest(json.dumps(item, sort_keys=True, ensure_ascii=False, allow_nan=False).encode())


def top8(arr, direction):
    require(arr.shape == (256,) and np.isfinite(arr).all(), "Bad visual token scores")
    return np.argsort(-DIRECTION[direction] * arr, kind="stable")[:K].tolist()


def alignment(delta, sign):
    return 'flat' if abs(delta) <= TOL else ('with' if sign * delta > 0 else 'against')


@dataclass
class Record:
    axis: str
    task: dict
    cfg: dict
    fingerprint: str
    curves: dict
    questions: dict
    plan: list[dict]

    @property
    def key(self):
        return self.axis + '_' + self.task['task_id']


def read_task(archive, axis, cfg, ready, task):
    tid = task["task_id"]
    prefix = f"{axis}/tasks/{tid}/"
    marker = json.loads(archive.read(prefix + ".done.json"))
    fp = canonical(dict(config=ready['config_hash'], source=ready['source_hash'], task=task))
    require(fp == marker['fingerprint'], f'{tid}: task fingerprint mismatch')

    def read(name):
        data = archive.read(prefix + name)
        require(digest(data) == marker['outputs'][name], f'{tid}: {name} checksum failed')
        return data

    require(task['dataset']=='coco' and task['split']=='test' and len(task['frames'])==9 and
            task.get('relation','left_right')==axis and task['size']==448, tid)
    diag = json.loads(read("diagnostics.json"))
    meta = diag['metadata']
    require(diag['task_id']==tid and diag["status"]=="complete" and
            meta["answer_token_ids"] == ANSWERS[axis][2] and meta['n_visual_tokens']==256
            and meta['resolved_revision']==REVISION and meta['dtype']=='torch.float32'
            and meta['math_sdpa'] and meta['hidden_size']==2048 and meta['backend']=='qwen', tid)
    with np.load(io.BytesIO(read('attributions.npz')), allow_pickle=False) as a:
        scores = dict(a)
    prompt = cfg['experiment']['prompts'][0]
    questions = {}
    curves = {r:[None]*9 for r in ("ab","ba")}
    for r in csv.DictReader(io.StringIO(read("curves.csv").decode())):
        require(r['task_id']==tid and r['prompt_id']=='0', tid)
        seq, frame = curves[r['role']], int(r['frame_index'])
        require(seq[frame] is None, f'{tid}: duplicate score')
        seq[frame] = float(r['score'])
    for role, seq in curves.items():
        require(all(f is not None and math.isfinite(f) for f in seq), tid)
        questions[role] = prompt.format(A=task['object_' + role[0]], B=task['object_' + role[1]])
        seg = scores[f'p0_{role}_segments']
        require(seg.shape==(8,256) and np.allclose(seg.sum(0), scores[f'p0_{role}_path'],
                atol=5e-6,rtol=1e-5), f'{tid}: invalid path sum')
    patch = {}
    for r in csv.DictReader(io.StringIO(read('patches.csv').decode())):
        if int(r['k']) != K or r['method'] not in ('random','path_ig','endpoint_ig'):
            continue
        role, si, direction = r['role'], int(r['segment_index']), r['direction']
        j, h = (0,8) if si==-1 else (si,si+1)
        delta = curves[role][h]-curves[role][j]
        sign = DIRECTION[direction]
        key = (role,si,r['method'],direction,int(r['repeat']))
        val = float(r['raw_delta'])
        require(r["task_id"]==tid and r['prompt_id']=='0' and key not in patch and
                r['scope']==('endpoint' if si==-1 else 'segment') and
                r['alignment']==alignment(delta, sign) and
                abs(float(r["baseline_delta"])-delta)<1e-6 and
                abs(float(r['signed_delta'])-sign*val)<1e-8 and
                int(r['success'])==int(sign*val>TOL), f'{tid}: invalid reference {key}')
        patch[key] = val, r['ig_passed']=='True'

    plan = []
    for method, suffix, steps in (('segment_ig','segments',range(8)),('path_ig','path',[-1]),
                                   ('endpoint_ig','endpoint',[-1])):
        orig_method = 'endpoint_ig' if method=='endpoint_ig' else 'path_ig'
        for si in steps:
            start,end = (0,8) if si==-1 else (si,si+1)
            for src,tgt in (('ab','ba'),('ba','ab')):
                for sd,td in (('raise','lower'),('lower','raise')):
                    def select(role,d):
                        arr = scores[f'p0_{role}_{suffix}']
                        return top8(arr[si] if si>=0 else arr, d)
                    indices, own = select(src,sd), select(tgt,td)
                    raw,svalid = patch[src,si,orig_method,sd,0]
                    same,tvalid = patch[tgt,si,orig_method,td,0]
                    ts = DIRECTION[td]
                    random = [ts * patch[tgt,si,'random',td,i][0] for i in range(10)]
                    sf,tf = curves[src],curves[tgt]
                    plan.append(dict(axis=axis, task_id=tid, pair_id=task['pair_id'], movement=task['movement'],
                        source_role=src, target_role=tgt, source_question=questions[src], target_question=questions[tgt],
                        source_direction=sd, target_direction=td, method=method, start=start, end=end,
                        indices=indices, target_indices=own, overlap=len(set(indices)&set(own)),
                        source_valid=svalid, target_valid=tvalid, both_valid=svalid and tvalid,
                        source_ref_f0=sf[start], source_ref_f1=sf[end], target_ref_f0=tf[start], target_ref_f1=tf[end],
                        source_ref_raw=raw, same_ref_raw=same, alignment=alignment(tf[end]-tf[start],ts),
                        random_signed=sum(random)/10, random_success=sum(x>TOL for x in random)/10,
                        random_repeats=10))
    require(len(plan)==40,tid)
    return Record(axis,task,cfg,fp,curves,questions,plan)


def records(mode='full'):
    require(mode in ('full','pilot'), 'Unknown mode')
    require(digest(REFERENCE.read_bytes())==REFERENCE_HASH, 'reference.zip differs from frozen final suite')
    by_axis = []
    with ZipFile(REFERENCE) as z:
        for axis, (pos,neg,_) in ANSWERS.items():
            cfg = json.loads(z.read(axis+'/config.json'))
            ready = json.loads(z.read(axis+'/ready.json'))
            raw = z.read(axis+'/tasks.jsonl')
            require(canonical(cfg)==ready['config_hash'] and digest(raw)==ready['tasks_hash'], axis)
            model,exp = cfg['model'],cfg['experiment']
            require([model['answer_positive'],model['answer_negative']]==[pos,neg] and
                    model['revision']==REVISION and model['dtype']=='float32' and
                    model['model_id']=='Qwen/Qwen2.5-VL-3B-Instruct' and exp['main_k']==8 and
                    exp['score_tolerance']==TOL and exp['random_repeats']==10 and len(exp['prompts'])==1,axis)
            ts = [json.loads(line) for line in raw.splitlines() if line.strip()]
            ts = [t for t in ts if t["movement"] in ('a_move','b_move')]
            require(len(ts)==20 and len(set(t['task_id'] for t in ts))==20 and
                    len(set(t['pair_id'] for t in ts))==10 and
                    len(set((t['pair_id'],t['movement']) for t in ts))==20, axis)
            by_axis.append([read_task(z,axis,cfg,ready,t) for t in (ts[:1] if mode=='pilot' else ts)])
    # The full run checks the same first two trajectories as the pilot before continuing.
    return [r for group in zip(*by_axis) for r in group]


def audit(recs):
    rows = [p for rec in recs for p in rec.plan]
    stats = dict(reference_sha256=REFERENCE_HASH, trajectories=len(recs), planned_conditions=len(rows),
                 counts=dict(Counter(p['method'] for p in rows)), reference_only=True, controls={})
    for axis in ANSWERS:
        for method in ('segment_ig','path_ig','endpoint_ig'):
            g=[p for p in rows if p['axis']==axis and p['method']==method]
            stats['controls'][axis+'/'+method] = dict(n=len(g), both_valid=sum(p['both_valid'] for p in g),
                mean_overlap=sum(p['overlap'] for p in g)/len(g),
                same_success=sum(DIRECTION[p['target_direction']]*p['same_ref_raw']>TOL for p in g)/len(g),
                random_success=sum(p['random_success'] for p in g)/len(g))
    return stats
