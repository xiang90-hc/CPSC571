"""Launch the image and endpoint-intervention experiments without an agent service."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _hash_stream(stream)


def _hash_stream(stream):
    hasher = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        hasher.update(chunk)
    return hasher.hexdigest()


def encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def read(path):
    return json.loads(Path(path).read_bytes())


def commit(path, value):
    """Publish complete content once; concurrent or repeated callers must agree."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = encoded(value)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".staging-", delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(blob)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        try:
            os.link(temp, path)
        except FileExistsError:
            if path.read_bytes() != blob:
                raise ValueError(f"Conflicting or corrupted existing record {path}. Use a separate run for a different protocol.")
    finally:
        temp.unlink(missing_ok=True)


@contextlib.contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def verify_images(run, rows):
    seen = {}
    for row in rows:
        for kind in ("image", "mask"):
            rel = row[kind]
            expected = row[kind + "_sha256"]
            path = (run / rel).resolve()
            if not path.is_relative_to(run):
                raise ValueError(f"Registered {kind} escapes the run: {rel}")
            if path not in seen:
                seen[path] = digest(path)
            if seen[path] != expected:
                raise ValueError(f"Registered {kind} changed: {rel}")


def bind_run(run, mode, model=None):
    inputs = {"mode": mode, "manifest_sha256": digest(run / "manifest.json")}
    if mode == "model":
        inputs.update(model=model.endpoint_model_identity,
                      code={p.name: digest(p) for p in [Path(__file__), ROOT / "endpoint/qwen.py",
                            ROOT / "endpoint/stimuli.py", ROOT / "endpoint/attribution.py"]})
    commit(run / "run_identity.json", inputs)
    return hashlib.sha256(encoded(inputs)).hexdigest()


def selected_groups(manifest, group_index):
    groups = manifest["triplets"]
    if group_index is None:
        return groups
    if group_index < 0:
        raise ValueError("group-index must be nonnegative")
    return groups[group_index:group_index+1]


def workloads(manifest):
    jobs = []
    for gid in manifest["triplets"]:
        rows = manifest["groups"][gid]["trials"]
        base = {r["layout"]: r for r in rows if r["mover"] == "none"}
        if len(base) != 2:
            raise ValueError(f"Missing one of the two layouts for {gid}")
        for layout, row in sorted(base.items()):
            for direction, role in (("down", "baseline_upper_object"), ("up", "baseline_lower_object")):
                jobs.append((gid, layout, row[role], direction))
    return jobs


def measure(run, manifest, model_path, phase, group_index):
    from .stimuli import native_row
    groups = selected_groups(manifest, group_index)
    if not groups:
        print("No enrolled group at this array index")
        return
    def applicable(row):
        return phase == "all" or (row["phase"] == "endpoint40") == (phase == "endpoint")
    from .qwen import make_scorer
    scorer = make_scorer(model_path)
    run_key = bind_run(run, "model", scorer)
    for gid in groups:
        group = manifest["groups"][gid]
        trials = [r for r in group["trials"] if applicable(r)]
        verify_images(run, trials)
        for row in trials:
            uid = row["trial_id"]
            out = run / "scores" / f"{uid}.json"
            with locked(run / "locks" / (uid + ".lock")):
                if out.exists():
                    prior = read(out)
                    row_hash = prior.pop("record_sha256", None)
                    if (prior.get("run_key") != run_key or prior.get("trial_id") != uid
                            or row_hash != hashlib.sha256(encoded(prior)).hexdigest()):
                        raise ValueError(f"Score cache failed validation: {out}")
                    continue
                values = native_row(run / row["image"], row["prompt"], scorer)
                result = {**row, **values, "object_names":group["object_names"], "run_key":run_key,
                          "job_id": os.environ.get("SLURM_JOB_ID")}
                result["record_sha256"] = hashlib.sha256(encoded(result)).hexdigest()
                commit(out, result)
        print(f"{gid}: {len(trials)} native scores present ({phase})", flush=True)


def trajectory_frames(run, rows, layout, mover, direction):
    from .stimuli import region_fractions
    frames = []
    for distance in (0, 28, 42, 56, 70, 84):
        batch = [r for r in rows if r["layout"] == layout and int(r["displacement_px"]) == distance
                 and ((distance == 0 and r["mover"] == "none") or
                      (r["mover"] == mover and r["direction"] == direction))]
        if len(batch) != 4 or len({r["scene_id"] for r in batch}) != 1:
            raise ValueError(f"Incomplete crossing at {layout}/{mover}/{distance}")
        verify_images(run, batch)
        r = batch[0]
        questions = {order:{row["referent"]:row["prompt"] for row in batch if row["answer_order"] == order}
                     for order in ("above_below", "below_above")}
        frames.append(dict(scene_id=r["scene_id"], layout=layout, target=r["target"],
                           image=run / r["image"], mask=run / r["mask"], image_sha256=r["image_sha256"],
                           region_fractions=region_fractions(run / r["mask"]), questions=questions,
                           displacement_px=distance))
    return frames


def attribute(run, manifest, model_path, index=None, lane=None):
    from .attribution import run_trajectory
    jobs = workloads(manifest)
    if lane is None:
        if index is None or index < 0:
            raise ValueError("index must be nonnegative")
        selected = jobs[index:index+1]
    else:
        if lane not in range(4):
            raise ValueError("lane must be 0 through 3")
        selected = jobs[lane::4]
    if not selected:
        print(f"No enrolled crossing for this worker. Enrolled crossings: {len(jobs)}")
        return
    from .qwen import make_scorer
    scorer = make_scorer(model_path)
    bind_run(run, "model", scorer)
    for gid, layout, mover, direction in selected:
        frames = trajectory_frames(run, manifest["groups"][gid]["trials"], layout, mover, direction)
        target = run / "attribution" / gid / layout / direction
        result = run_trajectory(scorer, frames, mover, direction, target, single_target=True)
        print(f"{gid} {layout} {direction}: {result['status']}", flush=True)


def export_results(run):
    """Bundle the portable report, verified measurement tables, manifest and runtime identity."""
    import zipfile
    from .report import generate
    generate(run)
    target = run / "results.zip"
    with locked(run / "report/.report.lock"):
        paths = sorted(p for p in (run / "report").rglob("*") if p.is_file() and not p.name.startswith("."))
        for name in ("manifest.json","run_identity.json","coverage.json","frozen_confirm.json","slurm/jobs.tsv"):
            if (run/name).is_file():
                paths.append(run/name)
        temp = run / ".results.zip.partial"
        try:
            with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as output:
                for file in paths:
                    output.write(file, file.relative_to(run))
            os.replace(temp,target)
        finally:
            temp.unlink(missing_ok=True)
    print(f"Open report/index.html after extracting {target}")


def replay(run):
    """Rebuild the dev report from the sealed historical scores; never record a new inference."""
    from .preparation import prepare
    from .report import generate
    archive = ROOT / "reference"
    receipt = read(archive / "evidence_receipt.json")
    ref_fingerprint = read(ROOT / "data/dev_sources.json")["historical_evidence_receipt_sha256"]
    if digest(archive / "evidence_receipt.json") != ref_fingerprint:
        raise ValueError("Archived receipt changed")
    for rel, expected in receipt["files"].items():
        parts = Path(rel).parts
        if parts[0] in ("images", "masks"):
            file = ROOT / "data" / ("dev_" + parts[0]) / parts[1]
        else:
            file = archive / rel
        if digest(file) != expected:
            raise ValueError(f"Historic file failed validation: {rel}")
    prepare(run, "dev", None, None, None)
    manifest = read(run / "manifest.json")
    gid, = manifest["triplets"]
    spec = {r["trial_id"]:r for r in manifest["groups"][gid]["trials"]}
    key = bind_run(run, "archived-dev-replay")
    for old in read(archive / "scores.json"):
        row = spec[old["trial_id"]]
        if any(row[k] != old[k] for k in ("image_sha256", "mask_sha256", "prompt", "correct_word")):
            raise ValueError(f"Archived design differs for {old['trial_id']}")
        output = {**old, **row, "run_key":key, "job_id":str(receipt["slurm_job_id"])}
        output["record_sha256"] = hashlib.sha256(encoded(output)).hexdigest()
        commit(run / "scores" / (row["trial_id"] + ".json"), output)
    for group in sorted((archive / "attributions").iterdir()):
        result = read(group / "trajectory.json")
        out = run / "attribution" / gid / result["layout"] / result["direction"]
        out.mkdir(parents=True, exist_ok=True)
        for file in sorted(group.glob("*.json")):
            target = out / file.name
            if target.exists() and digest(target) != digest(file):
                raise ValueError(f"Archived attribution conflicts at {target}")
            if not target.exists():
                from .stimuli import atomic_bytes
                atomic_bytes(target, file.read_bytes())
    summary = generate(run, "full")
    print(f"Archived job {receipt['slurm_job_id']}, {summary['native_valid']} scores. Open {run/'report/index.html'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("prepare","score","attribute","report","replay","status","export"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--run", required=True, type=Path)
        if name == "prepare":
            cmd.add_argument("--split", choices=("dev","confirm"),required=True)
            for arg in ("assets","triplets","project","extra-exclusions"):
                cmd.add_argument("--"+arg, type=Path)
        elif name in ("score","attribute"):
            cmd.add_argument("--model",required=True)
            if name == "score":
                cmd.add_argument("--phase",choices=("endpoint","rest","all"),default="all")
                cmd.add_argument("--group-index",type=int)
            else:
                where = cmd.add_mutually_exclusive_group(required=True)
                where.add_argument("--index",type=int)
                where.add_argument("--lane",type=int)
        elif name == "report":
            cmd.add_argument("--strict",choices=("endpoint","behavior","full"))
    args = parser.parse_args(argv)
    run = args.run.resolve()
    if args.action == "prepare":
        from .preparation import prepare
        prepare(run,args.split,args.assets,args.triplets,args.project,extra_exclusions=args.extra_exclusions)
    elif args.action == "export":
        export_results(run)
    elif args.action == "replay":
        replay(run)
    elif args.action == "report":
        from .report import generate
        result = generate(run,args.strict)
        print(f"Report: {run/'report/index.html'}; {result['native_valid']} native scores, "
              f"{result['trajectories_verified']} sealed trajectories")
    else:
        manifest = read(run / "manifest.json")
        if args.action == "score":
            measure(run,manifest,args.model,args.phase,args.group_index)
        elif args.action == "attribute":
            attribute(run,manifest,args.model,args.index,args.lane)
        else:
            print(json.dumps({"split":manifest["split"],"triplets":manifest["triplets"],
                "native_scores_on_disk":sum(1 for _ in (run/"scores").glob("*.json")),
                "expected_native":sum(len(g["trials"]) for g in manifest["groups"].values()),
                "sealed_crossings_on_disk":sum(1 for _ in (run/"attribution").glob("*/*/*/trajectory_receipt.json")),
                "expected_crossings":len(workloads(manifest))},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError,ValueError) as exc:
        sys.exit(str(exc))
