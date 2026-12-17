"""Execute the archived scorer unchanged in a fresh, relocated run directory."""
from __future__ import annotations
import argparse
import copy
import json
import os
from pathlib import Path
import sys
from inputs import (CODE, BASE, PHOTO, GROUPS, archive, canonical, config,
                    tasks, paths, sha, write, require, save_json, SNAPSHOT)

OUTPUTS = {"attributions.npz","curves.csv","patches.csv","diagnostics.json"}


def code_digest():
    return canonical({p.name:sha(p.read_bytes()) for p in sorted((CODE/"spatial_ig").glob("*.py"))})


def validate_run(folder, group):
    cfg = json.loads((folder/"config.json").read_bytes())
    ready = json.loads((folder/"ready.json").read_bytes())
    lines = (folder/"tasks.jsonl").read_bytes()
    require(ready["source_hash"] == code_digest(), "Wrong source version")
    require(canonical(cfg) == ready["config_hash"] and sha(lines) == ready["tasks_hash"],
            f"Task manifest or configuration changed: {folder}")
    selected = [json.loads(line) for line in lines.splitlines() if line.strip()]
    selected = [t for t in selected if t["movement"] != "both_move"]
    expected = tasks(group)
    require([t["task_id"] for t in selected]==[t["task_id"] for t in expected], "Task set differs")
    failed, peak = 0, 0
    for t, old in zip(selected, expected):
        require(list(paths(group,t)) == list(paths(group,old)),f"Frame hash list changed for {t['id']}")
        dest = folder/"tasks"/t["task_id"]
        marker = json.loads((dest/".done.json").read_bytes())
        fp = canonical(dict(config=ready["config_hash"],source=ready["source_hash"],task=t))
        require(marker["fingerprint"] == fp and set(marker["outputs"]) == OUTPUTS,f"Bad marker {dest}")
        for name, digest in marker["outputs"].items():
            require(sha((dest/name).read_bytes()) == digest, f"Changed output: {dest/name}")
        diag = json.loads((dest/"diagnostics.json").read_bytes())
        require(diag["status"]=="complete" and all(d["passed"] for d in diag["injection"]),
                f"Injection error: {dest}")
        meta = diag["metadata"]
        require(meta["backend"]=="qwen" and meta["requested_revision"]==SNAPSHOT["revision"]
                and meta["dtype"]=="torch.float32" and meta["n_visual_tokens"]==256, f"Bad model in {dest}")
        peak = max(peak,diag.get("peak_gpu_memory_gb",0))
        failed += diag["ig_failed_count"]
    return dict(tasks=len(selected),files=len(selected)*4,ig_diagnostic_failures=failed,peak_GiB=peak)


def initialize(output, group, model, data):
    """Keep IDs (including original numbering gaps), random seeds and image hashes unchanged."""
    folder = output / "suite/experiments" / group
    cfg = config(group)
    cfg["model"].update(model_id=str(model), snapshot_path=str(model), local_files_only=True)
    for key in ("coco","whatsup"):
        cfg["data"][key].update(root=str(data/key),download=False)
    cfg["data"]["coco"]["selection_json"] = str(CODE/"configs/coco_selection.json")
    items = tasks(group)
    manifest = []
    for t in items:
        new = copy.deepcopy(t)
        frames = {str(output/"suite/experiments"/p):h for p,h in paths(group,t)}
        new.update(frames=list(frames),frame_hashes=frames)
        # The runner never reads masks. Do not advertise nonexistent mask paths.
        for k in ("masks_a","masks_b","masks_are_visible"):
            new.pop(k,None)
        manifest.append(new)
    lines = "".join(json.dumps(t, ensure_ascii=False)+"\n" for t in manifest).encode()
    archived = json.loads((archive(group)/"ready.json").read_bytes())
    require(code_digest()==archived["source_hash"], "Archived runner hash mismatch.")
    ready = dict(config_hash=canonical(cfg),source_hash=code_digest(),tasks_hash=sha(lines),
                 task_count=len(items),counts={items[0]["dataset"]:len(items)},split=archived["split"],
                 request_hash=canonical(dict(group=group,original=archived,model=str(model),base=str(output))))
    # Identical manifests are safe across array workers. Never retag existing results.
    target = folder/"ready.json"
    if target.exists():
        require(json.loads(target.read_bytes())==ready and (folder/"tasks.jsonl").read_bytes()==lines
                and canonical(json.loads((folder/"config.json").read_bytes()))==ready["config_hash"],
                f"Run identity changed in {folder}. Use a different --output.")
    else:
        require(not (folder/"tasks").exists(), f"Unexpected existing results: {folder}")
        save_json(folder/"config.json",cfg)
        write(folder/"tasks.jsonl",lines)
        save_json(target,ready)
    return folder


def greedy(output, all_photos):
    """Run the original 16-candidate search and export the schema used by Appendix B."""
    sys.path.insert(0,str(BASE/"original/candidate"))
    from spatial_ig import candidate_search as search, candidate_report as report
    from spatial_ig.suite import write_csv
    run = output/"suite/experiments"/PHOTO
    root = output/"candidate"
    out = root/"experiments"/PHOTO
    cfg = json.loads((run/"config.json").read_bytes())
    selected = search.read_jsonl(run/"tasks.jsonl")
    recipe = search.run_recipe(run,cfg)
    sys.argv = ["candidate_search", "--run-dir",str(run),"--output",str(out)]
    if not all_photos:
        index, = [i for i,t in enumerate(selected) if t["id"]=="whatsup-B-bowl_flower"]
        sys.argv += ["--task-index",str(index)]
    search.main()
    rows, complete = [], []
    for t in selected:
        if not (out/(t["task_id"]+".json")).is_file():
            continue
        doc = search.check_result(run,out,t,recipe)
        for key, methods in report.case_values(doc,cfg,PHOTO):
            for name,(delta,ok) in methods.items():
                rows.append(dict(**key,method=name,signed_delta=delta,directional_success=ok))
        complete.append(t["id"])
    require("whatsup-B-bowl_flower" in complete, "Missing Appendix B example.")
    require(not all_photos or len(complete)==50, "Missing greedy records")
    dest = root/"report"
    dest.mkdir(parents=True,exist_ok=True)
    write_csv(dest/"cases.csv", rows, report.CASE_KEYS + ["method", *report.METRICS])
    save_json(dest/"status.json",{"photo_pairs":complete,"all_photos":len(complete)==50})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=("run","greedy"))
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--group",choices=GROUPS)
    parser.add_argument("--index",type=int)
    parser.add_argument("--all-photos",action="store_true")
    args=parser.parse_args()
    if args.job=="greedy":
        return greedy(args.output,args.all_photos)
    sys.path.insert(0,str(CODE))
    from spatial_ig.runner import run_task
    run = args.output / "suite/experiments" / args.group
    count = len(tasks(args.group))
    for i in (range(count) if args.index is None else (args.index,)):
        run_task(run,i)
    if args.index is None:
        print(args.group, validate_run(run,args.group),flush=True)


if __name__=="__main__":
    main()
