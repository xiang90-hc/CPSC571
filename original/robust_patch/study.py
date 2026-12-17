"""One position budget, two source orders for selection and two new orders for evaluation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
import io
import math
import csv
import json
import numpy as np

import design
from design import ROOT, REFERENCE, ANSWERS, DIRECTION, require, top8, canonical, digest, alignment, agreement
from protocol import METHODS, PROMPTS, ROLES

ARCHIVE = ROOT/'frozen_37106022.zip'
ARCHIVE_HASH = '0361df0bd5af2e1c52e3ccfdfc90a773ff0bd32008e9872539c319df68f61e64'
SOURCE = PROMPTS[:2]
TEST = PROMPTS[2:]


@dataclass
class Task:
    rec: design.Record
    prompts: dict
    ig: dict
    reversed_curves: dict
    reversed_rows: list
    controls: dict

    @property
    def key(self):
        return self.rec.key


def templates(rec):
    pos, neg, _ = ANSWERS[rec.axis]
    target = {}
    for role in ROLES:
        a, b = (rec.task['object_'+v] for v in role)
        target[role] = f'Relative to the {b}, where is the {a}? Answer with one word: {pos} or {neg}.'
    out = dict(source=rec.original_questions, source_rev=rec.questions, test=target,
               test_rev={k:design.reverse_order(v,rec.axis) for k,v in target.items()})
    require(len({q for group in out.values() for q in group.values()})==8, 'Duplicated prompt')
    return out


def _csv(data):
    return csv.DictReader(io.StringIO(data.decode('utf-8-sig')))


def load(mode='full'):
    recs = design.records(mode)
    design.audit(recs)
    require(digest(ARCHIVE.read_bytes())==ARCHIVE_HASH,'Damaged Frozen Order controls')
    with ZipFile(ARCHIVE) as arch:
        run = json.loads(arch.read('run.json'))
        require(run['complete'] and set(run['task_jobs'].values())=={'37106022'},'Wrong source run')
        anchors = {(r['axis'],r['task_id'],r['role'],int(r['frame'])):r for r in _csv(arch.read('baselines.csv'))}
        orig = {(r['axis'],r['task_id'],int(r['start']),r['ABgoal']):r for r in _csv(arch.read('pairs.csv'))}
    require(len(anchors)==720 and len(orig)==640, 'Wrong size of source run')
    tasks=[]
    with ZipFile(REFERENCE) as z:
        for r in recs:
            axis,tid = r.axis,r.task['task_id']
            prefix = f'{axis}/tasks/{tid}/'
            check = json.loads(z.read(prefix+'.done.json'))['outputs']
            def get(f):
                v=z.read(prefix+f)
                require(digest(v)==check[f], f'Bad {prefix+f}')
                return v
            with np.load(io.BytesIO(get('attributions.npz')),allow_pickle=False) as arr:
                ig={ro:arr[f'p0_{ro}_segments'].astype(np.float64) for ro in ROLES}
            # Archived random masks differ between roles. Reproduce ONLY the AB
            # mask generator, and explicitly evaluate every mask on both roles.
            ctrl={}
            for raw in _csv(get('patches.csv')):
                if raw['scope']!='segment' or int(raw['k'])!=8:
                    continue
                i,ro,goal=int(raw['segment_index']),raw['role'],raw['direction']
                if raw['method']=='grad_x_delta' and int(raw['repeat'])==0:
                    key='grad',i,ro,goal
                elif raw['method']=='random' and ro=='ab' and goal=='raise':
                    key='random',i,int(raw['repeat'])
                else:
                    continue
                require(key not in ctrl and raw['task_id']==tid,'Bad control')
                ctrl[key]=float(raw['raw_delta'])
            require(len(ctrl)==112 and r.cfg['statistics']['seed']==42, 'Bad gradient/random controls')
            rc={ro:[] for ro in ROLES}
            for ro in ROLES:
                for i in range(9):
                    v=anchors[axis,tid,ro,i]
                    require(float(v['original'])==r.curves[ro][i] and v['reversed_question']==r.questions[ro],tid)
                    rc[ro].append(float(v['reversed']))
            reversed_rows=[]
            for p in r.plan:
                v=orig[axis,tid,p['start'],p['ABgoal']]
                require(all(json.loads(v[k])==p[k] for k in ['K_AB','K_BA']) and
                        all(p[x]==v[x] for x in ['min_pick','sum_pick']), 'Frozen candidates mismatch')
                reversed_rows.append({k:float(v[k]) for k in ('aa','ab','ba','bb')})
            tasks.append(Task(r,templates(r),ig,rc,reversed_rows,ctrl))
    return tasks


def key(i, ids):
    """Stable identity for an unordered intervention on a particular step."""
    require(0<=i<8 and len(ids)==8 and len(set(ids))==8 and
            all(isinstance(x,int) and 0<=x<256 for x in ids), 'Invalid patch')
    return str(i)+':'+','.join(map(str,sorted(ids)))


def parse(k):
    i,ids=k.split(':')
    return int(i),[int(j) for j in ids.split(',')]


def random_masks(tid,i):
    seed=int(canonical([42,tid,0,'ab',i])[:8],16)
    rng=np.random.default_rng(seed)
    out=[key(i,rng.permutation(256)[:8].tolist()) for _ in range(10)]
    require(len(set(out))==10,'Nonunique random candidates')
    return out


def pool(i,sign,channels):
    """9 weights, 8 positions each. λ=(8-k)/8 on AB. The common divisor does not change ranks."""
    x=sign*np.asarray(channels['ab'][i],np.float64)
    y=-sign*np.asarray(channels['ba'][i],np.float64)
    out={}
    for k in range(9):
        ids=top8((8-k)*x+k*y,'raise')
        name=key(i,ids)
        if name not in out:
            out[name]=dict(grid=[],ab=math.fsum(x[j] for j in sorted(ids)),
                           ba=math.fsum(y[j] for j in sorted(ids)))
        out[name]['grid'].append(k)
    return out


def at(candidates,k):
    return next(name for name,v in candidates.items() if k in v['grid'])


def ig_candidates(t,p):
    i=p['start']
    c=pool(i,DIRECTION[p['ABgoal']],t.ig)
    require(at(c,0)==key(i,p['K_AB']) and at(c,8)==key(i,p['K_BA']), 'IG endpoints mismatch')
    return c


def stratified_masks(tid,i,norm,ig):
    """One common within-bin permutation preserves set overlaps and rank-bin counts.
    Fixed points are allowed. Both goals use the same bijection of visual positions."""
    seed=int(canonical([4710,'feature_strata',tid,i])[:8],16)
    rng=np.random.default_rng(seed)
    permutation=np.empty(256,dtype=int)
    for block in np.argsort(-np.asarray(norm,dtype=float),kind='stable').reshape(16,16):
        permutation[block]=rng.permutation(block)
    out=[key(i,permutation[parse(k)[1]].tolist()) for k in ig]
    require(len(set(out))==len(ig),'Stratified candidate count mismatch')
    return out


def make_pools(t, grad, norms):
    """Only original source gradients and features are accessible here."""
    require(all(np.asarray(grad[r]).shape==(8,256) and np.isfinite(grad[r]).all() for r in ROLES),
            'Invalid gradients')
    require(np.asarray(norms).shape==(8,256) and np.isfinite(norms).all() and np.min(norms)>=0,
            'Invalid delta norms')
    pools=[]
    for p in t.rec.plan:
        i=p['start']
        g=pool(i,DIRECTION[p['ABgoal']],grad)
        ig=ig_candidates(t,p)
        pools.append(dict(ig=ig, matched=stratified_masks(p['task_id'],i,norms[i],ig),grad=g, random=random_masks(p['task_id'],i),
                          feature=key(i,top8(np.asarray(norms[i]),'raise'))))
    return pools


def all_keys(pools):
    return sorted({mask for c in pools for mask in [*c['ig'],*c['grad'],*c['matched'],*c['random'],c['feature']]})


def effects(stage,p,k):
    """Source/test stage contains raw patched scores; order-major, then AB, BA."""
    i=p['start']
    require(k.startswith(str(i)+':'),'Mask has wrong recipient frame')
    orders=SOURCE if stage['stage']=='source' else TEST
    signs=(DIRECTION[p['ABgoal']],DIRECTION[p['BAgoal']])
    raw=stage['scores'][k]
    return tuple(signs[j]*(raw[h*2+j]-stage['curves'][o][r][i])
                 for h,o in enumerate(orders) for j,r in enumerate(ROLES))


def choose(t,stage):
    """All prospective decisions. No target scores, prompts or questions used for ranking."""
    require(stage['stage']=='source' and set(stage['curves'])==set(SOURCE),'Selection requires source only')
    out=[]
    for p,c in zip(t.rec.plan,stage['pools'],strict=True):
        ig,g=c['ig'],c['grad']
        pair=[at(ig,0),at(ig,8)]
        def measured(cands,criterion=min):
            return max(cands,key=lambda k:criterion(effects(stage,p,k)))
        def pred(cands,scores):
            return max(cands,key=lambda k:min(scores[k]['ab'],scores[k]['ba']))
        # max() keeps the first grid entry on ties; duplicate sets retain all aliases.
        picks=dict(robust=measured(ig),mean=measured(ig,math.fsum),
                   measured_two=measured(pair),predicted_pool=pred(ig,ig),
                   max_min=pair[int(p['min_pick']=='ba')],sum_ig=pair[int(p['sum_pick']=='ba')],
                   ig_joint=at(ig,4),ig_ab=pair[0],ig_ba=pair[1],
                   grad_robust=measured(g),grad_max_min=pred([at(g,0),at(g,8)],g),
                   grad_joint=at(g,4),feature=c['feature'],matched_search=measured(c['matched']),
                   random_search=measured(c['random'][:len(ig)]))
        result={m:[k] for m,k in picks.items()}
        result.update(random=c['random'], uniform=pair)
        require(set(result)==set(METHODS)-{'oracle'},'Missing selector')
        out.append(result)
    return out


def summarize_task(t,source,target):
    """Oracle is a descriptive upper bound only, added AFTER test scoring."""
    require(target['stage']=='test' and source['picks']==choose(t,source),'Source selection changed')
    for p,old,c,frozen in zip(t.rec.plan,t.rec.original,source['pools'],source['picks'],strict=True):
        core={k:p[k] for k in ('axis','task_id','pair_id','movement','start','end','ABgoal','BAgoal')}
        core.update(both_valid=old['both_valid'],n_ig=len(c['ig']),n_grad=len(c['grad']))
        for order in PROMPTS:
            s=source if order in SOURCE else target
            labels=[]
            for role in ROLES:
                core[f'{order}_question_{role}']=t.prompts[order][role]
                cur=s['curves'][order][role]
                labels.append(alignment(cur[p['end']]-cur[p['start']],DIRECTION[p[role.upper()+'goal']]))
            core[order+'_align']=agreement(*labels)
        oracle=max(c['ig'],key=lambda k:min(effects(target,p,k)))
        for method,keys in {**frozen,'oracle':[oracle]}.items():
            for repeat,k in enumerate(keys):
                numbers=effects(source,p,k)+effects(target,p,k)
                yield dict(core,method=method,repeat=repeat,mask=k,indices=parse(k)[1],
                           **dict(zip([o+'_'+r for o in PROMPTS for r in ROLES],numbers,strict=True)))


def audit(tasks):
    counts=Counter()
    compact=[]
    for t in tasks:
        for p in t.rec.plan:
            c=ig_candidates(t,p)
            counts[len(c)]+=1
            compact.append([t.key,p['start'],p['ABgoal'],c,random_masks(p['task_id'],p['start'])])
    n=len(tasks)
    if n==40:
        require(sum(k*v for k,v in counts.items())==4056, 'IG grid mismatch')
    return dict(trajectories=n,conditions=16*n,distinct_pairs=len({t.rec.task['pair_id'] for t in tasks}),
                random_sets=80*n,gradients=16*n,ig_pool_sizes={str(k):counts[k] for k in sorted(counts)},
                ig_sets_including_across_goals=sum(k*v for k,v in counts.items()),
                ig_and_random_sha256=canonical(compact),prompts_sha256=canonical([t.prompts for t in tasks]),
                original=design.audit([t.rec for t in tasks]),frozen_order_sha256=ARCHIVE_HASH)
