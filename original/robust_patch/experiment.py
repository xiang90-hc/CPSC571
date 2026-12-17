#!/usr/bin/env python3
"""Two-pass, resumable Qwen experiment. Source choices are committed before any test forward."""
from __future__ import annotations
import argparse
import csv
import datetime
import fcntl
import json
import os
from pathlib import Path
import tempfile
import time
import zipfile
import numpy as np

import study
import scoring
from design import ROOT, REVISION, require, canonical, digest
from inputs import Assets
from protocol import METHODS, PRIMARY, PROMPTS, ROLES, THRESHOLDS, SAMPLES, SEED

ORIGINAL=Path('/nfs/roberts/project/cpsc4710/cpsc4710_hx259/spatial_path_ig')
SUITE=Path('work/runs/final-suite-20261103T202613Z-dev-3506435/experiments')
JOB=os.environ.get('SLURM_JOB_ID','local')


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def version():
    files=['experiment.py','design.py','scoring.py','inputs.py','study.py','protocol.py',
           'frozen/model.py','frozen/data.py','frozen/__init__.py']
    return canonical({name:digest((ROOT/name).read_bytes()) for name in files})


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    # Preserve insertion order of the candidate grids. Do not sort mask keys.
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
    os.replace(tmp,path)


def write_csv(path, rows):
    rows=iter(rows)
    first=next(rows)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(first))
        def add(row):
            require(row.keys()==first.keys(),'CSV schema mismatch')
            w.writerow({k:json.dumps(v,ensure_ascii=False,allow_nan=False)
                        if isinstance(v,(dict,list,tuple)) else v for k,v in row.items()})
        w.writeheader()
        add(first)
        for row in rows:
            add(row)


def verify(t,data,stage,sig,src,frozen):
    require(data['signature']==sig and data['key']==t.key and data['stage']==stage and
            data['frozen']==frozen and data['task_hash']==t.rec.fingerprint, 'Mismatched checkpoint '+t.key)
    orders=study.SOURCE if stage=='source' else study.TEST
    require(set(data['curves'])==set(orders) and all(set(data['curves'][o])==set(ROLES)
            for o in orders),'Unexpected prompt')
    arr=np.array([data['curves'][o][r] for o in orders for r in ROLES],dtype=float)
    require(arr.shape==(4,9) and np.isfinite(arr).all(),'Incomplete baseline grid')
    if stage=='source':
        require(src is None and frozen is None,'Unexpected source dependency')
        pools=study.make_pools(t,data['grad'],data['norms'])
        require(pools==data['pools'] and all(list(saved[m])==list(c[m])
                for saved,c in zip(data['pools'],pools,strict=True) for m in ('ig','grad')),
                'Candidate order or indices changed')
    else:
        require(frozen and src and 'picks' not in data and 'pools' not in data and
                data['checks']['features_sha256']==src['checks']['features_sha256'],'Invalid held-out stage')
        pools=src['pools']
    keys=study.all_keys(pools)
    require(sorted(data['scores'])==keys and data['checks']['patch_forwards']==4*len(keys),
            'Missing, extra or invalid mask scores')
    arr=np.array(list(data['scores'].values()),dtype=float)
    require(arr.shape==(len(keys),4) and np.isfinite(arr).all(),'Incomplete patch scores')
    if stage=='source':
        require(data['picks']==study.choose(t,data),'Choices changed')
        require(all(data['checks'][k]==v for k,v in scoring.replay(t,data).items()),'Replay changed')


def commit(path,body):
    if path.exists():
        value=json.loads(path.read_text(encoding='utf8'))
        require(value==body,'Incompatible inputs or source freeze. Preserve this run and use a fresh directory.')
    else:
        save(path,body)


def checkpoint(path,t,stage,sig,src,frozen,evaluate):
    if not path.exists():
        require(evaluate is not None, f'Missing {path}. Resume the GPU run.')
        start=time.monotonic()
        data=evaluate(t,stage,src)
        data.update(key=t.key,task_hash=t.rec.fingerprint,signature=sig,frozen=frozen,
                    submitted_job=JOB,created=utc(),seconds=time.monotonic()-start)
        verify(t,data,stage,sig,src,frozen)
        save(path,dict(payload=data,sha256=canonical(data)))
    packet=json.loads(path.read_text(encoding='utf8'))
    data=packet['payload']
    require(packet['sha256']==canonical(data),f'Damaged checkpoint {path}')
    verify(t,data,stage,sig,src,frozen)
    return data


def passes(tasks,out,mode,evaluate):
    """All source tasks finish before the first target prompt is processed, including on resume."""
    audit=study.audit(tasks)
    plan=dict(mode=mode,runner=version(),revision=REVISION,audit=audit,
              primary=list(PRIMARY),thresholds=list(THRESHOLDS),samples=SAMPLES,seed=SEED,
              methods=METHODS,templates={t.key:t.prompts for t in tasks})
    sig=canonical(plan)
    frozen_path=out/'frozen.json'
    existing={folder:{path.stem for path in (out/folder).glob('*.json')} for folder in ('source','tasks')}
    keys={t.key for t in tasks}
    require(len(keys)==len(tasks) and all(v<=keys for v in existing.values()),'Unexpected task files')
    if existing['tasks'] or frozen_path.exists():
        require(existing['source']==keys and frozen_path.is_file() and (out/'plan.json').is_file(),
                'Missing source files or freeze record. Cannot mix runs.')
    if not evaluate:
        require(existing['tasks']==keys,'CPU report requires every held-out checkpoint')
    commit(out/'plan.json',plan)
    src,test={},{}
    def run(stage,folder,dest,frozen=None):
        for n,t in enumerate(tasks,1):
            path=out/folder/(t.key+'.json')
            existed=path.exists()
            dest[t.key]=checkpoint(path,t,stage,sig,src.get(t.key),frozen,evaluate)
            data=dest[t.key]
            print(f"{stage} {n}/{len(tasks)} {'verified' if existed else 'completed'} {t.key} | "
                  f"{len(data['scores'])} masks | {data['seconds']:.1f}s",flush=True)
    run('source','source',src)
    seal=dict(signature=sig,source_files={k:digest((out/'source'/(k+'.json')).read_bytes()) for k in src},
              picks={k:d['picks'] for k,d in src.items()})
    commit(frozen_path,seal)
    frozen=canonical(seal)
    print(f'Source choices frozen for all {len(src)} trajectories. SHA256 {frozen}',flush=True)
    run('test','tasks',test,frozen)
    return src,test,sig,frozen


def csv_tables(folder,tasks,src,test,rows):
    write_csv(folder/'selections.csv',rows)
    def frames():
        for t in tasks:
            for o in PROMPTS:
                cur=(src if o in study.SOURCE else test)[t.key]['curves'][o]
                for r in ROLES:
                    for i,f in enumerate(cur[r]):
                        yield dict(key=t.key,order=o,role=r,question=t.prompts[o][r],frame=i,score=f)
    def scores():
        for t in tasks:
            for k in sorted(src[t.key]['scores']):
                i,ids=study.parse(k)
                vals=src[t.key]['scores'][k]+test[t.key]['scores'][k]
                yield dict(key=t.key,start=i,mask=k,indices=ids,
                           **dict(zip([o+'_'+r for o in PROMPTS for r in ROLES],vals,strict=True)))
    def candidates():
        for t in tasks:
            for p,c in zip(t.rec.plan,src[t.key]['pools'],strict=True):
                def row(method,mask,grid=None,ab=None,ba=None,repeat=None,used=None):
                    return dict(key=t.key,start=p['start'],ABgoal=p['ABgoal'],pool=method,mask=mask,
                                grid=grid,pred_ab=ab,pred_ba=ba,repeat=repeat,in_random_search=used)
                for method in ('ig','grad'):
                    for k,v in c[method].items():
                        yield row(method,k,**v)
                for j,k in enumerate(c['random']):
                    yield row('random',k,repeat=j,used=j<len(c['ig']))
                for j,k in enumerate(c['matched']):
                    yield row('matched',k,repeat=j)
                yield row('feature',c['feature'])
    write_csv(folder/'curves.csv',frames())
    write_csv(folder/'patch_scores.csv',scores())
    write_csv(folder/'candidates.csv',candidates())


def publish(out,mode,tasks,assets,src,test,sig,frozen):
    from report import make_report
    from cases import make_cases
    from diagnostics import make_diagnostics
    rows=[row for t in tasks for row in study.summarize_task(t,src[t.key],test[t.key])]
    require(len(rows)==len(tasks)*16*28,'Incorrect selection count')
    index={(t.rec.axis,t.rec.task['task_id']):t.rec for t in tasks}
    def images(axis,task_id):
        return assets.existing_frames(index[axis,task_id])
    with tempfile.TemporaryDirectory(prefix='writing-',dir=out) as temp:
        folder=Path(temp)
        csv_tables(folder,tasks,src,test,rows)
        make_report(rows,folder,mode)
        make_cases(rows,folder,images,mode)
        make_diagnostics(rows,folder,tasks,src,test,mode)
        # Keep the source-only scores used to regenerate grad and feature rankings.
        np.savez_compressed(folder/'attributions.npz',**{
            t.key+'__'+label:np.asarray(v) for t in tasks
            for label,v in [('grad_ab',src[t.key]['grad']['ab']),('grad_ba',src[t.key]['grad']['ba']),
                            ('ig_ab',t.ig['ab']),('ig_ba',t.ig['ba']),('feature_norm',src[t.key]['norms'])]})
        for name in ('frozen.json','plan.json'):
            (folder/name).write_bytes((out/name).read_bytes())
        info={k:{t.key:{x:stage[t.key][x] for x in ['submitted_job','created','seconds','checks']}
                 for t in tasks} for k,stage in [('source',src),('test',test)]}
        save(folder/'verification.json',info)
        save(folder/'run.json',dict(mode=mode,complete=True,created=utc(),report_job=JOB,
             signature=sig,source_freeze=frozen,backend='Qwen2.5-VL-3B-Instruct',revision=REVISION,
             num_rows=len(rows),conditions=len(tasks)*16,gradients=len(tasks)*16,
             patch_forwards=sum(x['checks']['patch_forwards'] for stage in (src,test) for x in stage.values()),
             test_files={k:digest((out/'tasks'/(k+'.json')).read_bytes()) for k in test},
             replay_atol=scoring.REPLAY_ATOL,replay_rtol=scoring.REPLAY_RTOL,
             report_code={f:digest((ROOT/f).read_bytes()) for f in ('report.py','cases.py','diagnostics.py')}))
        for name in ('README.md','Robust_Patch_Study_EN.html','old_diagnostics.json'):
            if (ROOT/name).exists():
                (folder/name).write_bytes((ROOT/name).read_bytes())
        files=sorted(folder.iterdir())
        archive=out/'results.zip.tmp'
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for f in files:
                z.write(f,arcname=f.name)
        with zipfile.ZipFile(archive) as z:
            require(z.testzip() is None and {'report.html','cases.html','diagnostics.html','contrasts.csv','main.csv'}<=set(z.namelist()),
                    'Incomplete results archive')
        report=out/'report'
        report.mkdir(exist_ok=True)
        for f in files:
            os.replace(f,report/f.name)
        os.replace(archive,out/'results.zip')
    print('Download',out/'results.zip',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('audit','run','report'))
    p.add_argument('--mode',choices=('pilot','full'),default='full')
    for name in ('output','original','experiments','snapshot'):
        p.add_argument('--'+name,type=Path)
    args=p.parse_args()
    tasks=study.load(args.mode)
    if args.command=='audit':
        print(json.dumps(study.audit(tasks),ensure_ascii=False,indent=2))
        return
    orig=(args.original or ORIGINAL).resolve()
    exp=(args.experiments or orig/SUITE).resolve()
    out=(args.output or ROOT/'work'/args.mode).resolve()
    require(not any(out.is_relative_to(x) for x in (orig,exp,ROOT/'frozen')) and
            out!=ROOT and (not args.snapshot or not out.is_relative_to(args.snapshot.resolve())),
            'Use a separate output directory')
    out.mkdir(parents=True,exist_ok=True)
    assets=Assets(orig,exp,out)
    engine=None
    def evaluate(t,stage,source):
        nonlocal engine
        if engine is None:
            engine=scoring.QwenEngine(tasks[0].rec.cfg,scoring.snapshot_path(orig,args.snapshot))
        return engine.run_one(t,assets,stage,source)
    with (out/'python.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            data=passes(tasks,out,args.mode,evaluate if args.command=='run' else None)
        finally:
            if engine is not None:
                engine.close()
        publish(out,args.mode,tasks,assets,*data)


if __name__=='__main__':
    main()
