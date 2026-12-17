#!/usr/bin/env python3
"""Frozen attribution transfer under reversed answer options. Offline audit, GPU run or CPU report."""
from __future__ import annotations
import argparse
import csv
import datetime
import json
import os
from pathlib import Path
import tempfile
import zipfile

from design import (ROOT, REFERENCE_HASH, REVISION, ROLE_HASH, ANSWERS, TOL, audit, canonical, digest, records, require, selections)
from scoring import QwenEngine, REPLAY_ATOL, REPLAY_RTOL, snapshot_path, CELLS, result, compare
from inputs import Assets

ORIGINAL = Path('/nfs/roberts/project/cpsc4710/cpsc4710_hx259/spatial_path_ig')
SUITE = Path('work/runs/final-suite-20261103T202613Z-dev-3506435/experiments')


def version():
    files = ['design.py','inputs.py','scoring.py','experiment.py','frozen/model.py',
             'frozen/data.py','frozen/__init__.py']
    return canonical({p:digest((ROOT/p).read_bytes()) for p in files})


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def save(path, obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8')
    os.replace(tmp,path)


def write_csv(path, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as file:
        w = csv.DictWriter(file,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def checkpoint(out, rec):
    return out/'tasks'/(rec.key+'.json')


def validate(rec, obj, signature):
    require(obj['sha256']==canonical(obj['content']),f'Damaged checkpoint: {rec.key}')
    body = obj['content']
    require(body['plan_hash']==canonical(rec.plan) and body['signature']==signature
            and body['fingerprint']==rec.fingerprint, f'Changed inputs or scorer: {rec.key}')
    require(len(body['rows'])==len(rec.plan)==16, f'Incomplete checkpoint: {rec.key}')
    checks = body['checks']
    require(checks['patch_forwards']==64, 'Incomplete patch scores')
    for role in ('ab','ba'):
        require(len(checks['original_replay'][role])==len(checks['reversed_baselines'][role])==9,
                'Incomplete natural scores')
        for old,ref in zip(checks['original_replay'][role], rec.curves[role]):
            compare(old, ref, rec.key+'/saved baseline')
    require(checks['model']['answer_token_ids']==ANSWERS[rec.axis][2], 'Answer ids changed')
    for row,plan,original in zip(body['rows'],rec.plan,rec.original):
        measured = {name:row['patched_'+name] for name,_,_ in CELLS}
        expected = result(plan,original,checks['reversed_baselines'],measured)
        require(row==expected,f'Inconsistent response in {rec.key}')
    return body


def read_one(out, rec, signature):
    path = checkpoint(out,rec)
    return validate(rec,json.loads(path.read_text('utf8')),signature)


def write_one(out, rec, signature, rows, checks):
    body=dict(signature=signature,plan_hash=canonical(rec.plan),fingerprint=rec.fingerprint,
              submitted_job=os.environ.get("SLURM_JOB_ID"),completed=utc(),checks=checks,rows=rows)
    obj=dict(content=body,sha256=canonical(body))
    validate(rec,obj,signature)
    save(checkpoint(out,rec),obj)


def long_rows(rows):
    for row in rows:
        for name, supplier, role in CELLS:
            d={k:row[k] for k in ('axis','task_id','pair_id','movement','start','end','ABgoal','both_valid')}
            yield dict(d, order='reversed', supplier=supplier, indices=row['K_'+supplier.upper()],
                       role=role, question=row['question_'+role], goal=row[role.upper()+'goal'],
                       baseline=row['f0_'+role], donor_score=row['f1_'+role], patched=row['patched_'+name],
                       raw_delta=row['raw_'+name], signed_delta=row[name], success=int(row[name]>TOL),
                       alignment=row['align_'+role], original_signed_delta=row['orig_'+name],
                       max_min_uses=int(supplier==row['min_pick']), sum_ig_uses=int(supplier==row['sum_pick']))


def summarize(out, recs, signature, assets, mode):
    from cases import make_cases
    from report import make_report
    bodies=[read_one(out,rec,signature) for rec in recs]
    rows=[row for body in bodies for row in body['rows']]
    require(len(rows)==(640 if mode=='full' else 32),'Incomplete result set')
    checks = {rec.key:body['checks'] for rec,body in zip(recs,bodies)}
    metadata = audit(recs)
    meta = dict(metadata, mode=mode,complete=True,backend='Qwen2.5-VL-3B-Instruct',revision=REVISION,
                created=utc(),signature=signature,tolerance=TOL,
                replay_atol=REPLAY_ATOL,replay_rtol=REPLAY_RTOL,
                original_order_source='Role Swap job 37104590, same frames and K, archived controls only',
                reversed_order_source='New measured scores. Each delta uses its own reversed prompt baseline.',
                primary='reversed joint_success: max_min minus sum_ig',
                task_jobs={r.key:b['submitted_job'] for r,b in zip(recs,bodies)},
                report_code=canonical({p:digest((ROOT/p).read_bytes()) for p in ['cases.py','report.py']}),
                max_baseline_error=max(c['max_baseline_error'] for c in checks.values()),
                max_native_patch_error=max(c['max_native_patch_error'] for c in checks.values()),
                max_identity_error=max(c['max_identity_error'] for c in checks.values()))
    idx={(r.axis,r.task['task_id']):r for r in recs}
    def frames(axis,tid):
        return assets.existing_frames(idx[axis,tid])

    natural = []
    for rec in recs:
        check=checks[rec.key]
        for role in ('ab','ba'):
            for j, value in enumerate(check['reversed_baselines'][role]):
                natural.append(dict(axis=rec.axis,task_id=rec.task['task_id'],pair_id=rec.task['pair_id'],
                                    role=role,frame=j,original_question=rec.original_questions[role],
                                    reversed_question=rec.questions[role], original=rec.curves[role][j],
                                    original_replay=check['original_replay'][role][j], reversed=value,
                                    order_delta=value-rec.curves[role][j], flip=int(value*rec.curves[role][j]<0),
                                    strict_flip=int(value*rec.curves[role][j]<0 and
                                                    min(abs(value),abs(rec.curves[role][j]))>TOL)))
    with tempfile.TemporaryDirectory(dir=out,prefix='.report-') as tmp:
        d=Path(tmp)
        write_csv(d/'pairs.csv',rows)
        write_csv(d/'interventions.csv',list(long_rows(rows)))
        write_csv(d/'baselines.csv',natural)
        write_csv(d/'frozen_plan.csv',selections(recs))
        save(d/'run.json',meta)
        save(d/'verification.json',checks)
        (d/'plan.json').write_bytes((out/'plan.json').read_bytes())
        make_cases(rows,d,frames,mode)
        make_report(rows,d,mode)
        (d/'README.md').write_bytes((ROOT/'README_report.md').read_bytes())
        if (out/'jobs.tsv').is_file():
            (d/'jobs.tsv').write_bytes((out/'jobs.tsv').read_bytes())
        files=sorted(d.iterdir())
        tmpzip=d/'results.zip'
        with zipfile.ZipFile(tmpzip,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for f in files:
                z.write(f,f.name)
        with zipfile.ZipFile(tmpzip) as z:
            require(z.testzip() is None and {'main.csv','by_pair.csv','summary.csv','cases.html',
                    'report.html','interventions.csv','run.json','pairs.csv','contrasts.csv',
                    'baselines.csv','verification.json','frozen_plan.csv','plan.json'} <= set(z.namelist()),
                    'Incomplete export')
        report_dir=out/'report'
        report_dir.mkdir(exist_ok=True)
        for f in files:
            os.replace(f,report_dir/f.name)
        os.replace(tmpzip,out/'results.zip')
    print(f"COMPLETE {mode} | {len(rows)} pairs | {len(rows)*4} patches | {out/'results.zip'}", flush=True)


def process(out, recs, mode, assets, signature, explicit, engine_cls=QwenEngine):
    pending = []
    for r in recs:
        if checkpoint(out,r).exists():
            read_one(out,r,signature)
        else:
            pending.append(r)
    print(f"Verified {len(recs)-len(pending)}/{len(recs)} saved trajectories. {len(pending)} pending.",flush=True)
    if not pending:
        return
    snap = snapshot_path(assets.original,explicit)
    print(f'Offline snapshot: {snap}',flush=True)
    resolved = {r.key:assets.resolve(r) for r in pending}
    print(f"Inputs ready: {len(resolved)} trajectories, "
          f"{sum(v[0] is None for v in resolved.values())} using original feature checkpoints.",flush=True)
    model=engine_cls(recs[0].cfg,snap)
    try:
        for i,r in enumerate(recs):
            if i==2:
                print("Both axis pilots passed; continuing full set.", flush=True)
            if r.key not in resolved:
                continue
            rows,checks = model.run_one(r,assets,resolved[r.key])
            write_one(out,r,signature,rows,checks)
            print(f"[{i+1}/{len(recs)}] {r.key} | native max drift {checks['max_native_patch_error']:.6g} "
                  f"| 16 pairs / 64 reversed-order patches saved",flush=True)
    finally:
        model.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['audit','run','report'])
    parser.add_argument('--mode',choices=['pilot','full'],default='full')
    parser.add_argument('--original',type=Path,default=ORIGINAL)
    parser.add_argument('--experiments',type=Path)
    parser.add_argument('--snapshot',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    recs=records(args.mode)
    if args.action=='audit':
        print(json.dumps(audit(recs),indent=2))
        return
    old=args.original.resolve()
    exps=(args.experiments or old/SUITE).resolve()
    out=(args.output or ROOT/'work'/args.mode).resolve()
    for r in [old,exps]+([args.snapshot.resolve()] if args.snapshot else []):
        require(not out.is_relative_to(r),'Use a separate output directory outside inputs')
    out.mkdir(parents=True,exist_ok=True)
    # A second lock protects direct CLI calls as well as shell submissions.
    import fcntl
    with (out/'experiment.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assets=Assets(old,exps,out)
        sig=canonical(dict(mode=args.mode,reference=REFERENCE_HASH,original=ROLE_HASH,runner=version(),revision=REVISION))
        manifest=dict(mode=args.mode,signature=sig,audit=audit(recs), frozen=selections(recs))
        old_manifest=out/'plan.json'
        if old_manifest.exists():
            require(json.loads(old_manifest.read_text())==manifest, "Existing run has a different protocol. Use a fresh output directory.")
        elif args.action=='run':
            save(old_manifest,manifest)
        else:
            raise FileNotFoundError('No saved plan. Submit the GPU run first.')
        print(f"Verified pre-scoring plan: {manifest['audit']['frozen_plan_sha256']}",flush=True)
        if args.action=='run':
            process(out,recs,args.mode,assets,sig,args.snapshot)
        summarize(out,recs,sig,assets,args.mode)


if __name__=='__main__':
    main()
