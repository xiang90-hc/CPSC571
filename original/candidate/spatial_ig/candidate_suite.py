"""Run the saved endpoint-candidate experiments as one throttled Slurm array."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

from .config import atomic_json, canonical_hash, file_hash


EXPERIMENTS = ("coco_left_right", "coco_above_below", "coco_background",
               "coco_wording", "whatsup_left_right")
CLUSTER_KEYS = ("ENV_PREFIX ENV_NAME HF_HOME DATA_ROOT RUN_ROOT ACCOUNT CONDA_MODULE "
                "FULL_PARTITION FULL_CPUS FULL_MEM FULL_TIME FULL_GPUS REPORT_PARTITION "
                "REPORT_CPUS REPORT_MEM REPORT_TIME ARRAY_CONCURRENCY").split()


def load(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def catalog(source, preflight):
    plan = []
    for name in EXPERIMENTS:
        run = source / "experiments" / name
        tasks = rows(run / "tasks.jsonl")
        expected = {"photo_pair"} if name == "whatsup_left_right" else {"a_move", "b_move"}
        eligible = [(i, t) for i, t in enumerate(tasks) if t["movement"] in expected]
        if not eligible:
            raise ValueError(f"No eligible endpoint tasks in {run}")
        if preflight:
            for path in (run / "config.json", run / "ready.json"):
                if not path.is_file():
                    raise FileNotFoundError(path)
        for i, task in eligible:
            if preflight:
                folder = run / "tasks" / task["task_id"]
                for filename in ("attributions.npz", "patches.csv", ".done.json"):
                    if not (folder / filename).is_file():
                        raise FileNotFoundError(folder / filename)
                for recorded in (task["frames"][0], task["frames"][-1]):
                    local = run / "data" / task["dataset"] / "sequences" / task["id"] / Path(recorded).name
                    if not (Path(recorded).is_file() or local.is_file()):
                        raise FileNotFoundError(f"Original PNG missing: {recorded} (also checked {local})")
            plan.append(dict(experiment=name, task_index=i, task_id=task["task_id"]))
    return plan


def initialize(source, out, plan):
    manifest = out / "suite.json"
    source_inputs = {name: {f: file_hash(source / "experiments" / name / f)
                            for f in ("tasks.jsonl", "config.json", "ready.json")}
                     for name in EXPERIMENTS}
    spec = dict(source_suite=str(source), task_hash=canonical_hash(plan), inputs=source_inputs)
    if manifest.exists():
        if load(manifest) != spec or rows(out / "tasks.jsonl") != plan:
            raise ValueError(f"Different source suite or changed inputs at {out}; use a new output directory.")
        return
    package = Path(__file__).resolve().parents[1]
    frozen = out / "source"
    if not frozen.exists():
        with tempfile.TemporaryDirectory(dir=out) as stage:
            dest = Path(stage) / "source"
            shutil.copytree(package / "spatial_ig", dest / "spatial_ig",
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            (dest / "scripts").mkdir()
            for filename in ("common.sh", "candidate_suite.sh"):
                shutil.copy2(package / "scripts" / filename, dest / "scripts" / filename)
            dest.rename(frozen)
    (out / "cluster.env").write_text("".join(
        f"{key}={shlex.quote(os.environ.get(key, ''))}\n" for key in CLUSTER_KEYS))
    (out / "tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in plan))
    (out / "logs").mkdir(exist_ok=True)
    atomic_json(manifest, spec)


def missing_tasks(source, out, plan):
    from .candidate_search import check_result, run_recipe
    missing = []
    recipes = {}
    for index, row in enumerate(plan):
        exp = row["experiment"]
        run = source / "experiments" / exp
        if exp not in recipes:
            recipes[exp] = (rows(run / "tasks.jsonl"), run_recipe(run, load(run / "config.json")))
        tasks, recipe = recipes[exp]
        try:
            check_result(run, out / "experiments" / exp, tasks[row["task_index"]], recipe)
        except (FileNotFoundError, ValueError, KeyError, TypeError, OSError):
            missing.append(index)
    return missing


def active_jobs():
    reply = subprocess.run(["squeue", "--me", "--noheader", "--format=%i|%j|%r"],
                           text=True, stdout=subprocess.PIPE, check=True)
    found = {}
    for line in reply.stdout.splitlines():
        fields = line.strip().split("|")
        if len(fields) == 3:
            job_id, name, reason = (s.strip() for s in fields)
            found.setdefault(name, {})[job_id.split("_")[0]] = reason
    return found


def array_expression(indices):
    spans = []
    for index in indices:
        if spans and index == spans[-1][-1] + 1:
            spans[-1][-1] = index
        else:
            spans.append([index, index])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in spans)


def submit_stage(stage, name, source, out, extra):
    prefix = "FULL" if stage == "worker" else "REPORT"
    log = stage + ("-%A_%a" if stage == "worker" else "-%j")
    args = ["sbatch", "--parsable", "--hold", "--job-name=" + name,
            "--partition=" + os.environ[prefix + "_PARTITION"],
            "--cpus-per-task=" + os.environ[prefix + "_CPUS"],
            "--mem=" + os.environ[prefix + "_MEM"], "--time=" + os.environ[prefix + "_TIME"],
            "--output=" + str(out / "logs" / (log + ".out")),
            "--error=" + str(out / "logs" / (log + ".err"))]
    if os.environ.get("ACCOUNT"):
        args.append("--account=" + os.environ["ACCOUNT"])
    if stage == "worker":
        args.append("--gpus=" + os.environ["FULL_GPUS"])
    args += extra + [str(out / "source/scripts/candidate_suite.sh"), stage, str(source), str(out)]
    reply = subprocess.run(args, text=True, stdout=subprocess.PIPE, check=True)
    job_id = reply.stdout.strip().split(";")[0]
    if not job_id.isdigit():
        raise ValueError(f"Unexpected sbatch response: {reply.stdout!r}")
    return job_id


def queue(source, out, plan, resume):
    history = out / "jobs.json"
    batches = load(history) if history.exists() else []
    live = active_jobs()
    if batches and batches[-1]["ready"]:
        prev = batches[-1]
        if any(live.get(s["name"]) for s in prev["stages"].values()):
            print("Jobs already active:", {k: v["id"] for k, v in prev["stages"].items()})
            return
        if not resume:
            print("Already submitted. Use status or resume.")
            return
    if not batches or batches[-1]["ready"]:
        missing = missing_tasks(source, out, plan) if batches else list(range(len(plan)))
        status = out / "report/status.json"
        if not missing and status.is_file() and load(status).get("complete") and (out / "candidate_results.zip").is_file():
            print("Already complete.")
            return
        prefix = "igc-" + hashlib.sha256(os.fsencode(out)).hexdigest()[:10] + "-" + str(len(batches) + 1)
        stages = {s: {"name": prefix + "-" + s} for s in (["worker", "report"] if missing else ["report"])}
        batches.append({"indices": missing, "stages": stages, "ready": False})
        atomic_json(history, batches)
    batch = batches[-1]
    stages = batch["stages"]
    for stage, record in stages.items():
        if record.get("id"):
            continue
        previous = live.get(record["name"], {})
        if len(previous) > 1:
            raise RuntimeError(f"Multiple jobs named {record['name']}: {previous}")
        extra = []
        if stage == "worker":
            concurrency = min(4, max(1, int(os.environ.get("ARRAY_CONCURRENCY") or 4)))
            extra = [f"--array={array_expression(batch['indices'])}%{concurrency}"]
        elif "worker" in stages:
            extra = ["--dependency=afterany:" + stages["worker"]["id"]]
        record["id"] = next(iter(previous)) if previous else submit_stage(stage, record["name"], source, out, extra)
        atomic_json(history, batches)
    # Hold accepted jobs until their IDs and afterany dependency are durable. A
    # retry can recover a held job by its unique name even if sbatch was interrupted.
    for stage in reversed(stages):
        record = stages[stage]
        if record.get("released"):
            continue
        job_id = record["id"]
        release = subprocess.run(["scontrol", "release", job_id], text=True, capture_output=True)
        if release.returncode:
            reason = active_jobs().get(record["name"], {}).get(job_id)
            if reason is not None and "Held" in reason:
                raise RuntimeError(f"Could not release {job_id}: {release.stderr.strip()}")
            # A previous release may have succeeded before the receipt was written.
        record["released"] = True
        atomic_json(history, batches)
    batch["ready"] = True
    atomic_json(history, batches)
    print("Slurm jobs:", {s: r["id"] for s, r in stages.items()})


def status(out):
    if not (out / "suite.json").is_file():
        print("No run initialized at", out)
        return
    plan = rows(out / "tasks.jsonl")
    count = sum((out / "experiments" / r["experiment"] / (r["task_id"] + ".json")).is_file() for r in plan)
    print(f"Task result files: {count}/{len(plan)}")
    if (out / "jobs.json").exists():
        batch = load(out / "jobs.json")[-1]
        live = active_jobs()
        for stage, record in batch["stages"].items():
            print(stage, record.get("id", "submission pending"), live.get(record["name"], "not in queue"))
    if (out / "report/status.json").is_file():
        print("Last report complete:", load(out / "report/status.json").get("complete"))
    print("Results:", out / "candidate_results.zip")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "submit", "resume", "status", "worker", "report"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    source, out = args.source.resolve(), args.output.resolve()
    if source == out or source in out.parents:
        parser.error("Choose an output directory outside the original suite.")
    if args.action == "worker":
        row = rows(out / "tasks.jsonl")[int(os.environ["SLURM_ARRAY_TASK_ID"])]
        exp = row["experiment"]
        cmd = [sys.executable, "-m", "spatial_ig.candidate_search", "--run-dir", str(source / "experiments" / exp),
               "--output", str(out / "experiments" / exp), "--task-index", str(row["task_index"])]
        failure = out / "errors" / exp / (row["task_id"] + ".json")
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as exc:
            atomic_json(failure, {"task_id": row["task_id"], "returncode": exc.returncode,
                                  "array_job": os.getenv("SLURM_ARRAY_JOB_ID"), "array_index": os.getenv("SLURM_ARRAY_TASK_ID")})
            raise
        failure.unlink(missing_ok=True)
        return
    if args.action == "report":
        subprocess.run([sys.executable, "-m", "spatial_ig.candidate_report",
                        "--source-suite", str(source), "--output", str(out)], check=True)
        return
    print("Source:", source, "\nOutput:", out)
    if args.action == "status":
        status(out)
        return
    plan = catalog(source, preflight=True)
    print("Eligible sequences:", len(plan), {e: sum(t["experiment"] == e for t in plan) for e in EXPERIMENTS})
    if args.action == "plan":
        return
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        initialize(source, out, plan)
        queue(source, out, plan, args.action == "resume")


if __name__ == "__main__":
    main()
