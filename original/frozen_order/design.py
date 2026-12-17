"""Freeze the two candidates using original segment IG only. No GPU or changed-order scores."""
from __future__ import annotations
import csv
import hashlib
import io
import gzip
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
ROLE_FILE = ROOT / 'role_swap_37104590.csv.gz'
ROLE_HASH = 'c743b226f02ec4a2cad5a7c803f4651db38ac30312c988007d47575b7ffb3923'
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
    original_questions: dict
    original: list[dict]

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
    # Keep original effects separate from all selection code.
    changed = {k: reverse_order(q, axis) for k, q in questions.items()}
    plan = []
    for j in range(8):
        for goal in DIRECTION:
            selection = choose(scores['p0_ab_segments'][j], scores['p0_ba_segments'][j], goal)
            plan.append(dict(axis=axis, task_id=tid, pair_id=task['pair_id'], movement=task['movement'],
                             start=j, end=j+1, ABgoal=goal, BAgoal=opposite(goal),
                             original_ab=questions['ab'], original_ba=questions['ba'],
                             question_ab=changed['ab'], question_ba=changed['ba'], **selection))
    return Record(axis, task, cfg, fp, curves, changed, plan, questions, [])


def opposite(goal):
    return {'raise':'lower', 'lower':'raise'}[goal]


def reverse_order(question, axis):
    # Never replace text in object names, never swap the output token IDs.
    pos, neg, _ = ANSWERS[axis]
    suffix = f'Answer with one word: {pos} or {neg}.'
    require(question.endswith(suffix), 'Unexpected original template: ' + question)
    return question[:-len(suffix)] + f'Answer with one word: {neg} or {pos}.'


def choose(ig_ab, ig_ba, goal):
    """Candidate rows = K_AB, K_BA. Columns = signed prediction on AB, BA."""
    sign = DIRECTION[goal]
    ka, kb = top8(ig_ab, goal), top8(ig_ba, opposite(goal))

    def predictions(ids):
        return (sign * math.fsum(float(ig_ab[k]) for k in ids),
                -sign * math.fsum(float(ig_ba[k]) for k in ids))

    a, at = predictions(ka)
    bt, b = predictions(kb)
    return dict(K_AB=ka, K_BA=kb, overlap=len(set(ka) & set(kb)), a=a, at=at, bt=bt, b=b,
                min_pick='ab' if min(a,at) >= min(bt,b) else 'ba',
                sum_pick='ab' if a+at >= bt+b else 'ba')


def agreement(aa, bb):
    return aa if aa == bb else "mixed"


def attach_original(recs):
    """Join observed original-order controls after the entire selection is fixed."""
    data = gzip.decompress(ROLE_FILE.read_bytes())
    require(digest(data)==ROLE_HASH, 'Damaged 37104590 reference CSV')
    index = {}
    for row in csv.DictReader(io.StringIO(data.decode('utf-8-sig'))):
        if row['method']!='segment_ig':
            continue
        key = row['axis'],row['task_id'],int(row['start']),row['source_role'],row['source_direction']
        require(key not in index,'Duplicate original intervention')
        index[key] = row
    require(len(index)==1280, 'Incomplete original interventions')
    for r in recs:
        for p in r.plan:
            i = p['start']
            x = index[r.axis, p['task_id'], i, 'ab', p['ABgoal']]
            y = index[r.axis, p['task_id'], i, 'ba', p['BAgoal']]
            for row, other in ((x,y),(y,x)):
                sr, tr = row['source_role'], row['target_role']
                require(row['source_question']==r.original_questions[sr] and
                        row['target_question']==r.original_questions[tr] and
                        row['pair_id']==p['pair_id'] and row['movement']==p['movement'] and
                        int(row['end'])==i+1 and row['target_direction']==other['source_direction'] and
                        json.loads(row['indices'])==p['K_'+sr.upper()] and
                        json.loads(row['target_indices'])==p['K_'+tr.upper()] and
                        row['both_valid']==other['both_valid'], f'Original condition mismatch {r.key}/{i}')
                for role, prefix in ((sr,'source'),(tr,'target')):
                    for off in (0,1):
                        require(float(row[f'{prefix}_f{off}'])==r.curves[role][i+off],
                                f'Wrong original frame {r.key}/{i}')
                for label, role in (('source',sr),('cross',tr)):
                    val = float(row[label+'_raw'])*DIRECTION[p[role.upper()+'goal']]
                    require(val==float(row[label+'_signed']) and math.isfinite(val),'Original effect sign')
                require(float(row['same_raw'])==float(other['source_raw']),'Inconsistent original controls')
            r.original.append(dict(both_valid=x['both_valid']=='True',
                                   orig_aa=float(x['source_signed']),orig_ab=float(x['cross_signed']),
                                   orig_ba=float(y['cross_signed']),orig_bb=float(y['source_signed']),
                                   orig_align_ab=y['alignment'],orig_align_ba=x['alignment'],
                                   orig_both_align=agreement(x['alignment'], y['alignment'])))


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
    recs = [r for group in zip(*by_axis) for r in group]
    attach_original(recs)
    return recs


def selections(recs):
    return [row for r in recs for row in r.plan]


def audit(recs):
    plans = selections(recs)
    by_pair = Counter(p['pair_id'] for p in plans)
    for r in recs:
        require(len(r.plan)==len(r.original)==16, 'Need 16 conditions per trajectory')
    full = len(recs)==40
    require((full and len(by_pair)==10 and set(by_pair.values())=={64}) or
            (len(recs)==2 and len(by_pair)==1 and len(plans)==32), 'Bad condition counts')
    old = [row for r in recs for row in r.original]
    counts = dict(max_min=0, sum_ig=0, frozen_ab=0, frozen_ba=0, oracle=0)
    for p,o in zip(plans,old):
        ok={'ab':min(o['orig_aa'],o['orig_ab'])>TOL,'ba':min(o['orig_ba'],o['orig_bb'])>TOL}
        counts['max_min']+=ok[p['min_pick']]
        counts['sum_ig']+=ok[p['sum_pick']]
        counts['frozen_ab']+=ok['ab']
        counts['frozen_ba']+=ok['ba']
        counts['oracle']+=any(ok.values())
    valid = sum(o['both_valid'] for o in old)
    if full:
        require(counts==dict(max_min=514,sum_ig=480,frozen_ab=473,frozen_ba=454,oracle=545)
                and valid==614, 'Original-order replication failed')
    expected_hash = ('50fdd472ba9f1ab56781f3064ecd5b16568defb157e36fa1a7fe37a67f818c31' if full
                     else '5e4f0b3f7d1873af0a99e20ae749ab864525fef3d42c441607ec7704d24493a8')
    require(canonical(plans)==expected_hash, 'Prespecified candidates, prompts or selectors changed')
    return dict(original_job=37104590, reference_sha256=REFERENCE_HASH, original_csv_sha256=ROLE_HASH,
                frozen_plan_sha256=canonical(plans), trajectories=len(recs), unique_object_pairs=len(by_pair),
                conditions=len(plans), reversed_interventions=4*len(plans), reversed_baselines=18*len(recs),
                both_valid=valid, split_by_axis=dict(Counter(p['axis'] for p in plans)),
                selector_disagreements=sum(p['min_pick']!=p['sum_pick'] for p in plans),
                original_order_success_counts=counts, new_scores_used_to_select=False)
