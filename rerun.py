#!/usr/bin/env python3
"""Reproduce the five experiments in the spatial token replacement report. See README.md."""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))
sys.dont_write_bytecode = True
from inputs import (COCO, GROUPS, PHOTO, REF, collect, export_frames, make_complete_zip, inventory, model_path, require,
                    save_json, sha, tasks, write)
from suite_driver import initialize, validate_run
from run_control import summarize as control_summary, csv_bytes

EXPECTED = {"n":96, "moved_toward_final":96, "both_correct":13, "unchanged":83}
STAGES = ("all","core","coco","photos","role","joint","greedy","control","smoke")


def call(script,*args,cwd=ROOT,capture=False):
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
               TOKENIZERS_PARALLELISM="false",MPLBACKEND="Agg")
    result = subprocess.run([sys.executable,"-B",str(script),*map(str,args)],env=env,cwd=cwd,
                            stdout=subprocess.PIPE if capture else None,check=True)
    return result.stdout


def safe_dir(directory):
    directory = directory.expanduser().resolve()
    for area in (REF,ROOT/"original",ROOT/"report",TOOLS,ROOT/"verified", ROOT/"datasets"):
        require(not directory.is_relative_to(area), f"Keep outputs outside {area}")
    require(directory != ROOT, "Choose a dedicated run directory.")
    return directory


def verify():
    markers = (ROOT/"SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for line in markers:
        digest, name = line.split("  ",1)
        path = ROOT/name
        require(path.is_file() and sha(path.read_bytes()) == digest, f"File missing or changed: {name}")
    print(f"SHA-256 OK for {len(markers)} package files.")
    from inputs import inputs as all_frames, verified
    from run_control import design
    from rebuild_dataset import check_sources
    check_sources()
    all_images = {}
    for group,t,rel,digest in all_frames():
        image=REF/"suite/experiments"/rel
        require(verified(image,digest) is not None, f"Missing input: {rel}")
        all_images[image.relative_to(ROOT).as_posix()] = digest
    for pair in design():
        for t in pair:
            all_images["reference/control/"+t["image"]]=t["image_sha256"]
            require(verified(REF/"control"/t["mask"],t["mask_sha256"]) is not None,"Missing control mask")
    with (ROOT/"datasets/model_inputs.csv").open(encoding="utf-8",newline="") as fp:
        listing={r["path_from_package"]:r["original_sha256"] for r in csv.DictReader(fp)}
    require(len(all_images)==532 and all_images==listing, "Model input index differs from original manifests")
    print("SHA-256 verified: 144 raw JPEGs and 532 model input paths, including 72 control images.")
    counts = {g:validate_run(REF/"suite/experiments"/g,g) for g in GROUPS}
    print("Original task fingerprints and outputs verified:",counts)
    require(control_summary()[0]==EXPECTED, "Control differs from archived result")
    print("Archived extra control (outside the paper): 72 input images, 192 selected scores, 96 comparisons verified.")


def save_diagnostics(source,dest):
    records = []
    for g in GROUPS:
        folder=source/"suite/experiments"/g/"tasks"
        for t in tasks(g):
            d=json.loads((folder/t["task_id"]/"diagnostics.json").read_bytes())
            for scope in ("segments","endpoint"):
                for x in d[scope]:
                    exp=3 if g==PHOTO else (1 if scope=="segments" else 2)
                    records.append(dict(experiment=exp,condition=g,scope=scope,
                        **{k:x[k] for k in ("task_id","role","segment_index","f0","f1","steps",
                                              "gradient_evaluations","abs_error","rel_error","passed")}))
    require(len(records)==820,"Missing IG diagnostic records.")
    write(dest/"ig_diagnostics.csv",csv_bytes(records))
    print(f"IG numerical flags: {sum(not x['passed'] for x in records)}/820, retained in the main estimates.")


def summarize(source, dest, strict):
    """Evaluate saved continuous effects under the final report definitions."""
    for g in GROUPS:
        validate_run(source/"suite/experiments"/g,g)
    dest.mkdir(parents=True, exist_ok=True)
    save_diagnostics(source, dest)
    # The readers first produce complete comparison reports. Apply strict mode
    # here so that a difference in one table does not hide the other tables.
    for mod in ("audit_main", "check_appendix"):
        call(TOOLS/(mod+".py"), "--input", source, "--out", dest, "--allow-differences")
    main = json.loads((dest/"main_validation.json").read_bytes())
    with (dest/"appendix_checks.csv").open(encoding="utf-8-sig",newline="") as stream:
        items = list(csv.DictReader(stream))
    misses = [r["Metric"] for r in items if r["Match"] != "True"]
    tables = ["table%d.csv" % i for i in range(1,9)]
    require(all((dest/t).is_file() for t in tables), "Incomplete table export")
    require(main["check_groups"] == 64 and len(items) == 132, "Incomplete report checks")
    failures = main["failures"] + misses
    summary = dict(source="archived" if source==REF else "rerun",
                   experiments=5, tables=tables, directional_threshold=0.1,
                   reproduction="Strict sign change among discordant original answers",
                   main_groups_passed=main["passed"], main_groups_total=main["check_groups"],
                   appendix_passed=len(items)-len(misses), appendix_total=len(items),
                   discrepancies=failures)
    save_json(dest/"validation.json",summary)
    print(f"Main checks: {main['passed']}/{main['check_groups']} groups. "
          f"Appendix checks: {len(items)-len(misses)}/{len(items)}.")
    print("Tables 1-8 and diagnostic files:", dest)
    require(not strict or not failures, "Report values differ. See validation.json.")


def selected(stage,index):
    if stage=="smoke":
        return [(COCO[0],0)]
    if index is not None:
        require(stage=="core" and 0<=index<90, "Use --stage core --index 0..89")
        return [(COCO[0],index)] if index<20 else ([(COCO[1],index-20)] if index<40 else [(PHOTO,index-40)])
    groups = {"all":GROUPS,"core":GROUPS,"coco":COCO,"photos":(PHOTO,)}.get(stage,())
    return [(g,None) for g in groups]


def gpu(args):
    stage, out = args.stage, args.output
    is_run = args.cmd=="gpu"
    if is_run:
        if sys.platform!="linux":
            raise RuntimeError("GPU workers need Linux. Use replay for Windows or run on Bouchet.")
        import torch
        require(torch.cuda.is_available(),"No CUDA GPU. Use replay for offline results, prepare for inputs.")
    batches = selected(stage,args.index)
    if stage in ("role","joint"):
        for g in COCO:
            validate_run(out/"suite/experiments"/g,g)
    if stage=="greedy":
        validate_run(out/"suite/experiments"/PHOTO,PHOTO)
    raw=None
    for group,index in batches:
        selected_task = None if index is None else tasks(group)[index]["task_id"]
        raw=collect(args, (group,), only=selected_task)
    model=model_path(args)
    for group,index in batches:
        initialize(out,group,model,raw)
    if not is_run:
        print("Prepared and hash-verified. Keep paths fixed while resuming this run.")
        return
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    for group,index in batches:
        call(TOOLS/"suite_driver.py","run","--output",out,"--group",group,
             *(["--index",index] if index is not None else []))
    if stage in ("all","greedy"):
        call(TOOLS/"suite_driver.py","greedy","--output",out,*(["--all-photos"] if args.all_photos else []))
    for choice,num in (("role",4),("joint",5)):
        if stage in ("all",choice):
            call(TOOLS/"run_role_joint.py","--experiment",num,"--suite",out/"suite","--model",model,"--output",out)
    if stage=="control":
        call(TOOLS/"run_control.py","--output",out,"--model",model)
    if stage=="all":
        summarize(out,out/"analysis",False)
    elif stage=="smoke":
        print("One complete real COCO task finished. Resume with gpu --stage all using this output.")


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    commands=p.add_subparsers(dest="cmd",required=True)
    commands.add_parser("verify",help="check ZIP contents, raw task signatures and control images")
    for action,desc,default in (
            ("paper","recompute the five experiments with NumPy, skipping the file inventory","paper"),
            ("replay","recompute five experiments from archived outputs, no inference","replay"),
            ("status","count available verified frames without downloading anything","gpu"),
            ("rebuild","regenerate all 532 images from the included source JPEGs, offline","rebuilt_inputs"),
            ("collect","prepare 460 exact PNGs and create Spatial_Inputs.zip without model weights","gpu"),
            ("prepare","prepare images, manifests and pinned model without a GPU","gpu"),
            ("gpu","run original experiments on a CUDA Linux machine","gpu"),
            ("summarize","recalculate all tables from a fresh full GPU output","gpu")):
        s=commands.add_parser(action,help=desc)
        s.add_argument("--output",type=Path,default=ROOT/"runs"/default,help=f"run root (default runs/{default})")
        if action=="collect":
            s.add_argument("--bundle",action="store_true",help="create the full code+results ZIP with all input frames")
        if action=="summarize":
            s.add_argument("--strict",action="store_true",help="require all published checks to match")
        if action in ("collect","status","prepare","gpu"):
            s.add_argument("--project",type=Path,help="original spatial_path_ig folder containing work/")
            s.add_argument("--data",type=Path,help="raw cache containing coco/ and whatsup/")
            s.add_argument("--frames",type=Path,help="original experiments/, its suite, or extracted inputs/ folder")
            if action!="status":
                s.add_argument("--offline",action="store_true",help="require local inputs and model, no downloads")
        if action in ("prepare","gpu"):
            s.add_argument("--model",type=Path,help="verified local Qwen snapshot directory")
            s.add_argument("--stage",choices=STAGES,default="all")
            s.add_argument("--index",type=int,help="single core task index 0-89, with --stage core")
            s.add_argument("--all-photos",action="store_true",help="run greedy search for all 50 pairs instead of Appendix B only")
    return p


def main():
    args=parser().parse_args()
    if args.cmd=="verify":
        return verify()
    args.output=safe_dir(args.output)
    if args.cmd=="replay":
        verify()
        summarize(REF,args.output,True)
    elif args.cmd=="rebuild":
        call(TOOLS/"rebuild_dataset.py","--output",args.output)
    elif args.cmd=="paper":
        summarize(REF,args.output,True)
    elif args.cmd=="summarize":
        summarize(args.output,args.output/"analysis",args.strict)
    elif args.cmd=="status":
        write(args.output/"input_status.csv",inventory(args))
        print(args.output/"input_status.csv")
    elif args.cmd=="collect":
        collect(args)
        (make_complete_zip if args.bundle else export_frames)(args)
    else:
        gpu(args)


if __name__=="__main__":
    if hasattr(sys.stdout,"reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    try:
        main()
    except (OSError,ValueError,RuntimeError,ImportError,subprocess.CalledProcessError) as exc:
        print(f"Stopped: {exc}",file=sys.stderr)
        if isinstance(exc,ImportError):
            print("For replay install requirements.txt. For image preparation or inference see README.md.",file=sys.stderr)
        sys.exit(1)
