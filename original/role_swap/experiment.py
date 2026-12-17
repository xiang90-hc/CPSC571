#!/usr/bin/env python3
"""Role swap experiment. Use 'audit' for the original inputs, 'run' for real VLM data."""
from __future__ import annotations
import argparse
import csv
import datetime
import json
import os
from pathlib import Path
import tempfile
import zipfile

from design import (ROOT, REFERENCE_HASH, REVISION, TOL, audit, canonical, digest, records, require)
from scoring import QwenEngine, REPLAY_ATOL, REPLAY_RTOL, snapshot_path
from inputs import Assets

ORIGINAL = Path('/nfs/roberts/project/cpsc4710/cpsc4710_hx259/spatial_path_ig')
SUITE = Path('work/runs/final-suite-20261103T202613Z-dev-3506435/experiments')


def version():
    files = ['design.py','inputs.py','scoring.py','experiment.py','frozen/model.py',
             'frozen/data.py','frozen/download.py']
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
    require(len(body['rows'])==len(rec.plan)==40, f'Incomplete checkpoint: {rec.key}')
    for row,plan in zip(body['rows'],rec.plan):
        require(all(row[k]==v for k,v in plan.items()), f'Unexpected condition in {rec.key}')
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


def summarize(out, recs, signature, assets, mode):
    from cases import make_cases
    from report import make_report
    bodies=[read_one(out,rec,signature) for rec in recs]
    rows=[row for body in bodies for row in body['rows']]
    require(len(rows)==(1600 if mode=='full' else 80),'Incomplete result set')
    checks = {rec.key:body['checks'] for rec,body in zip(recs,bodies)}
    meta = dict(mode=mode,complete=True,backend='Qwen2.5-VL-3B-Instruct',revision=REVISION,
                role_swap_conditions=len(rows),trajectories=len(recs),created=utc(),
                reference_sha256=REFERENCE_HASH,signature=signature,tolerance=TOL,
                replay_atol=REPLAY_ATOL,replay_rtol=REPLAY_RTOL,
                max_baseline_error=max(c['max_baseline_error'] for c in checks.values()),
                max_native_patch_error=max(c['max_native_patch_error'] for c in checks.values()),
                same_success_changes_vs_archive=sum(c['replay_threshold_changes'] for c in checks.values()),
                controls='same and source re-scored with drift checks; target random from 10 original patches',
                both_valid='original ig_passed for both roles, conservative shared validity at endpoints')
    idx={(r.axis,r.task['task_id']):r for r in recs}
    def frames(axis,tid):
        return assets.existing_frames(idx[axis,tid])
    # Only publish a fully assembled, checked archive.
    with tempfile.TemporaryDirectory(dir=out,prefix='.report-') as tmp:
        d=Path(tmp)
        write_csv(d/'interventions.csv',rows)
        save(d/'run.json',meta)
        save(d/'verification.json',checks)
        save(d/'reference_audit.json',audit(recs))
        make_cases(rows,d,frames)
        make_report(rows,d)
        for html in ('report.html','cases.html'):
            page=d/html
            if mode=='pilot':
                import re
                content=re.sub(r'(<body[^>]*>)',r'\1<div style="padding:20px;background:#ffedba;color:#4b3113"><b>PILOT · Two trajectories for software validation only. Do not draw research conclusions from this pilot.</b></div>',page.read_text('utf8'),count=1)
                page.write_text(content,encoding='utf8')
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
                    'report.html','interventions.csv','run.json'} <= set(z.namelist()), 'Incomplete export')
        report_dir=out/'report'
        report_dir.mkdir(exist_ok=True)
        for f in files:
            os.replace(f,report_dir/f.name)
        os.replace(tmpzip,out/'results.zip')
    print(f"COMPLETE {mode} | {len(rows)} conditions | {out/'results.zip'}", flush=True)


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
                  f"| 40 conditions saved",flush=True)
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
        sig=canonical(dict(mode=args.mode,reference=REFERENCE_HASH,runner=version(),revision=REVISION))
        manifest=dict(mode=args.mode,signature=sig,audit=audit(recs))
        old_manifest=out/'plan.json'
        if old_manifest.exists():
            require(json.loads(old_manifest.read_text())==manifest, "Existing run has a different protocol. Use a fresh output directory.")
        elif args.action=='run':
            save(old_manifest,manifest)
        if args.action=='run':
            process(out,recs,args.mode,assets,sig,args.snapshot)
        summarize(out,recs,sig,assets,args.mode)


if __name__=='__main__':
    main()
