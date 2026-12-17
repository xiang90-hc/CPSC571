"""Frozen final experiments sharing one bounded Slurm array and portable reports."""
from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
import zipfile

from .config import atomic_json, canonical_hash, file_hash, load_config, source_hash, validate


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path, rows, fields):
    temporary = Path(path).with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def experiments(base):
    """One factor per run. Selection seed, object sources and token budgets stay paired."""
    coco = copy.deepcopy(base)
    coco["data"]["relation"] = "left_right"
    coco["data"]["coco"]["enabled"] = True
    coco["data"]["whatsup"]["enabled"] = False
    coco["experiment"]["roles"] = ["ab", "ba"]
    # Each wording has its own report rather than being averaged in one run.
    coco["experiment"]["prompts"] = [base["experiment"]["prompts"][0]]
    specs = []

    def add(name, config, split, purpose):
        validate(config)
        data = config["data"]
        count = (data["whatsup"]["max_pairs"] if split == "whatsup" else
                 2 * data["coco"][f"{split}_pairs"] + data["coco"][f"{split}_controls"])
        specs.append({"name": name, "config": config, "split": split,
                      "expected_tasks": count, "purpose": purpose})

    add("coco_left_right", coco, "test", "Held-out primary interventions and endpoint ablation")
    vertical = copy.deepcopy(coco)
    vertical["data"]["relation"] = "above_below"
    vertical["model"].update(answer_positive="above", answer_negative="below")
    vertical["experiment"]["prompts"] = [
        "Where is the {A} relative to the {B}? Answer with one word: above or below."]
    add("coco_above_below", vertical, "test", "Second spatial relation on matched object pairs")
    background = copy.deepcopy(coco)
    original_background = coco["data"].get("background", [192, 192, 192])
    if isinstance(original_background, int):
        original_background = [original_background] * 3
    background["data"]["background"] = [64, 64, 64] if original_background != [64, 64, 64] else [224, 224, 224]
    add("coco_background", background, "test", "Matched pairs on an alternate solid background")
    wording = copy.deepcopy(coco)
    wording["experiment"]["prompts"] = [
        "Is the {A} to the left or to the right of the {B}? Reply with only left or right."]
    add("coco_wording", wording, "test", "Matched pairs with an alternate question")
    photos = copy.deepcopy(coco)
    photos["data"]["coco"]["enabled"] = False
    photos["data"]["whatsup"]["enabled"] = True
    add("whatsup_left_right", photos, "whatsup", "Real-photo endpoint interventions")
    dense_path = copy.deepcopy(coco)
    dense_path["data"]["frames"] = 2 * (coco["data"]["frames"] - 1) + 1
    add("dev_dense_path", dense_path, "dev", "Development-only anchor-density sensitivity")
    dense_ig = copy.deepcopy(coco)
    for key in ("steps", "max_steps", "photo_steps", "photo_max_steps"):
        dense_ig["ig"][key] *= 2
    add("dev_dense_ig", dense_ig, "dev", "Development-only quadrature-density sensitivity")
    return specs


def initialize(baseline):
    baseline = Path(baseline).resolve()
    status = read_json(baseline / "report/report_status.json")
    if not status.get("complete") or status.get("mock"):
        raise ValueError("Choose a completed real-model development run as the baseline.")
    base = read_json(baseline / "config.json")
    validate(base)
    if base["model"]["backend"] != "qwen" or base["data"]["kind"] != "real":
        raise ValueError("Final experiments require the real Qwen and image configuration.")
    if base["model"].get("answer_positive", "left") != "left":
        raise ValueError("Use the validated left/right development run as the baseline.")
    root = Path(os.environ["RUN_ROOT"]) / ("final-suite-" + baseline.name)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".init.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (root / "suite.json").exists():
            return root
        package = Path(__file__).resolve().parents[1]
        frozen = root / "source"
        frozen.mkdir(exist_ok=True)
        for name in ("spatial_ig", "scripts", "configs", "docs", "tests",
                     "pyproject.toml", "requirements.txt", "README.md"):
            item = package / name
            if item.is_dir():
                shutil.copytree(item, frozen / name, dirs_exist_ok=True,
                                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            elif item.is_file():
                shutil.copy2(item, frozen / name)
        shutil.copy2(baseline / "cluster.env", root / "cluster.env")
        (root / "logs").mkdir(exist_ok=True)
        specs = experiments(base)
        for spec in specs:
            run = root / "experiments" / spec["name"]
            run.mkdir(parents=True, exist_ok=True)
            (run / "logs").mkdir(exist_ok=True)
            if not (run / "source").exists():
                (run / "source").symlink_to(frozen, target_is_directory=True)
            shutil.copy2(root / "cluster.env", run / "cluster.env")
            atomic_json(run / "config.yaml", spec.pop("config"))
            (run / "split.txt").write_text(spec["split"] + "\n")
            (run / "jobs.tsv").write_text("stage\tjob_id\n")
            spec["run_dir"] = str(run)
        manifest = {"baseline_run": str(baseline), "baseline_config_hash": canonical_hash(base),
                    "source_hash": source_hash(), "concurrency": 4, "experiments": specs,
                    "expected_tasks": sum(s["expected_tasks"] for s in specs),
                    "created_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
        atomic_json(root / "suite.json", manifest)
        write_csv(root / "experiment_plan.csv", specs,
                  ["name", "split", "expected_tasks", "purpose", "run_dir"])
        (root / "jobs.tsv").write_text("stage\tjob_id\n")
    return root


def job_prefix(root):
    return "sp-" + hashlib.sha256(str(root).encode()).hexdigest()[:10]


def active_jobs(root):
    result = subprocess.run(["squeue", "--me", "--noheader", "--format=%A|%j"],
                            text=True, capture_output=True, check=True)
    return [line for line in result.stdout.splitlines() if "|" + job_prefix(root) in line]


def submit_job(root, stage, kind, extra=(), script_args=()):
    prefix = {"prepare": "PREP", "worker": "FULL", "report": "REPORT"}[kind]
    args = ["sbatch", "--parsable", "--partition=" + os.environ[prefix + "_PARTITION"],
            "--cpus-per-task=" + os.environ[prefix + "_CPUS"],
            "--mem=" + os.environ[prefix + "_MEM"], "--time=" + os.environ[prefix + "_TIME"],
            "--job-name=" + job_prefix(root) + "-" + stage,
            "--output=" + str(root / "logs" / (stage + "-%A_%a.out")),
            "--error=" + str(root / "logs" / (stage + "-%A_%a.err"))]
    if os.environ.get("ACCOUNT"):
        args.append("--account=" + os.environ["ACCOUNT"])
    if kind == "worker":
        args.append("--gpus=" + os.environ["FULL_GPUS"])
    args.extend(extra)
    args.extend([str(root / "source/scripts/suite_job.sh"), kind, str(root), *map(str, script_args)])
    result = subprocess.run(args, capture_output=True, text=True, check=True)
    job_id = result.stdout.strip().split(";")[0]
    if not job_id.isdigit():
        raise RuntimeError("Unexpected sbatch output: " + result.stdout)
    with (root / "jobs.tsv").open("a") as stream:
        stream.write(f"{stage}\t{job_id}\n")
    print(f"Submitted {stage}: {job_id}", flush=True)
    return job_id


def start(root, resume=False):
    with (root / ".submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if active_jobs(root):
            print("Suite has active Slurm jobs.\nSuite directory: " + str(root))
            return
        jobs = (root / "jobs.tsv").read_text().splitlines()
        if len(jobs) > 1 and not resume:
            print("Suite already submitted. Use status or resume.\nSuite directory: " + str(root))
            return
        if (root / "suite_status.json").exists() and read_json(root / "suite_status.json").get("complete"):
            print("Suite complete.\nSuite directory: " + str(root))
            return
        submit_job(root, "prepare", "prepare")
    print("Suite directory: " + str(root))
    print("Monitor: bash scripts/final_suite.sh status " + str(root))


def task_is_complete(run, task, ready):
    out = run / "tasks" / task["task_id"]
    marker = out / ".done.json"
    if not marker.exists():
        return False
    record = read_json(marker)
    expected = canonical_hash({"config": ready["config_hash"], "source": ready["source_hash"], "task": task})
    required_outputs = {"patches.csv", "curves.csv", "attributions.npz", "diagnostics.json"}
    return (record.get("fingerprint") == expected and
            required_outputs.issubset(record.get("outputs", {})) and
            all((out / name).is_file() and file_hash(out / name) == digest
                for name, digest in record.get("outputs", {}).items()) and bool(record.get("outputs")))


def prepare_suite(root):
    from .cli import prepare
    from .runner import read_jsonl
    manifest = read_json(root / "suite.json")
    if manifest["source_hash"] != source_hash():
        raise RuntimeError("Use the frozen suite source for preparation and recovery.")
    pending, failures = [], []
    for spec in manifest["experiments"]:
        run = Path(spec["run_dir"])
        try:
            prepare(load_config(run / "config.yaml"), run, spec["split"])
            ready = read_json(run / "ready.json")
            tasks = read_jsonl(run / "tasks.jsonl")
            if len(tasks) != spec["expected_tasks"]:
                raise ValueError(f"Expected {spec['expected_tasks']} tasks, prepared {len(tasks)}")
            (run / "prepare_error.json").unlink(missing_ok=True)
            for index, task in enumerate(tasks):
                if not task_is_complete(run, task, ready):
                    pending.append({"experiment": spec["name"], "run_dir": str(run), "task_index": index})
        except Exception as exc:
            error = {"experiment": spec["name"], "error": str(exc), "traceback": traceback.format_exc()}
            atomic_json(run / "prepare_error.json", error)
            failures.append(error)
            print(f"Preparation failed for {spec['name']}: {exc}", flush=True)
    atomic_json(root / "preparation_status.json", {"failures": failures, "pending_tasks": len(pending)})
    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    mapping = root / ("tasks-" + timestamp + ".json")
    atomic_json(mapping, pending)
    dependencies = []
    if pending:
        worker = submit_job(root, "workers", "worker",
                            [f"--array=0-{len(pending)-1}%{manifest['concurrency']}"], [mapping])
        dependencies = ["--dependency=afterany:" + worker]
    report = submit_job(root, "report", "report", dependencies)
    for spec in manifest["experiments"]:
        with (Path(spec["run_dir"]) / "jobs.tsv").open("a") as stream:
            if pending:
                stream.write(f"suite_workers\t{worker}\n")
            stream.write(f"suite_report\t{report}\n")
    print(f"Prepared suite: {len(pending)} pending tasks, {len(failures)} preparation failures", flush=True)


def run_worker(root, mapping):
    from .runner import run_task
    tasks = read_json(mapping)
    index = int(os.environ["SLURM_ARRAY_TASK_ID"])
    task = tasks[index]
    run = Path(task["run_dir"])
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True)
    (run / "logs" / f"environment-{os.environ.get('SLURM_JOB_ID', 'local')}-{index}.txt").write_text(freeze.stdout)
    print(json.dumps(task), flush=True)
    run_task(run, task["task_index"])


def report_suite(root):
    from .report import build_report
    manifest = read_json(root / "suite.json")
    statuses, tables, errors = [], {}, []
    for spec in manifest["experiments"]:
        run = Path(spec["run_dir"])
        state = {"experiment": spec["name"], "split": spec["split"],
                 "expected_tasks": spec["expected_tasks"], "completed_tasks": 0,
                 "complete": False, "ig_failed": "", "run_dir": str(run), "error": ""}
        if (run / "prepare_error.json").exists():
            state["error"] = read_json(run / "prepare_error.json")["error"]
        elif (run / "ready.json").exists():
            try:
                relation = load_config(run / "config.yaml")["data"].get("relation", "left_right")
                build_report(run)
                status = read_json(run / "report/report_status.json")
                state.update(completed_tasks=status["completed_tasks"],
                             complete=status["complete"] and status["expected_tasks"] == spec["expected_tasks"])
                with (run / "report/completeness_summary.csv").open() as stream:
                    state["ig_failed"] = sum(int(row["n_failed"]) for row in csv.DictReader(stream))
                for path in sorted((run / "report").glob("*.csv")):
                    with path.open(newline="") as stream:
                        rows = [{"experiment": spec["name"], "relation": relation, **row}
                                for row in csv.DictReader(stream)]
                    tables.setdefault(path.name, []).extend(rows)
            except Exception as exc:
                state["error"] = str(exc)
                state["complete"] = False
                errors.append(traceback.format_exc())
        else:
            state["error"] = "Preparation has not completed"
        statuses.append(state)
    output = root / "summary"
    output.mkdir(exist_ok=True)
    for previous in output.glob("*.csv"):
        previous.unlink()
    write_csv(output / "experiment_status.csv", statuses, list(statuses[0]))
    for name, rows in tables.items():
        if rows:
            fields = list(dict.fromkeys(key for row in rows for key in row))
            write_csv(output / name, rows, fields)
    result = {"complete": all(row["complete"] for row in statuses),
              "expected_tasks": manifest["expected_tasks"],
              "completed_tasks": sum(row["completed_tasks"] for row in statuses),
              "experiments": statuses, "report_errors": errors,
              "baseline_run": manifest["baseline_run"]}
    atomic_json(root / "suite_status.json", result)
    baseline_report = Path(manifest["baseline_run"]) / "report"
    if baseline_report.is_dir():
        shutil.copytree(baseline_report, root / "development_reference", dirs_exist_ok=True)
    bundle = root / "final_results.zip"
    temporary = bundle.with_suffix(".zip.tmp")
    report_errors = {row["experiment"] for row in statuses if row["error"]}
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in ("suite.json", "suite_status.json", "experiment_plan.csv", "jobs.tsv", "preparation_status.json"):
            path = root / name
            if path.is_file():
                archive.write(path, name)
        for directory in (root / "summary", root / "development_reference", root / "logs", root / "source"):
            for path in sorted(directory.rglob("*")):
                if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                    archive.write(path, path.relative_to(root))
        for spec in manifest["experiments"]:
            run = Path(spec["run_dir"])
            for name in ("config.yaml", "config.json", "ready.json", "tasks.jsonl", "jobs.tsv", "prepare_error.json"):
                path = run / name
                if path.is_file():
                    archive.write(path, path.relative_to(root))
            for folder in ("report", "logs"):
                if folder == "report" and spec["name"] in report_errors:
                    continue
                for path in sorted((run / folder).rglob("*")):
                    if path.is_file():
                        archive.write(path, path.relative_to(root))
            for path in sorted((run / "tasks").glob("*/*")):
                if path.is_file() and path.suffix in (".csv", ".npz", ".json"):
                    archive.write(path, path.relative_to(root))
    temporary.replace(bundle)
    print(json.dumps(result, indent=2))
    print("Results bundle: " + str(bundle))


def status_suite(root):
    manifest = read_json(root / "suite.json")
    print("Suite directory: " + str(root))
    print(f"Planned {len(manifest['experiments'])} experiments, {manifest['expected_tasks']} tasks, maximum {manifest['concurrency']} concurrent GPUs")
    print((root / "jobs.tsv").read_text())
    print("Active jobs:\n" + "\n".join(active_jobs(root)))
    if (root / "suite_status.json").exists():
        print((root / "suite_status.json").read_text())
    else:
        print("Final report pending. Logs: " + str(root / "logs"))
    if (root / "preparation_status.json").exists():
        print((root / "preparation_status.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["submit", "resume", "prepare", "worker", "report", "queue-report", "status"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("mapping", nargs="?", type=Path)
    args = parser.parse_args()
    root = args.directory.resolve()
    if args.action == "submit":
        start(initialize(root))
    elif args.action == "resume":
        start(root, resume=True)
    elif args.action == "prepare":
        prepare_suite(root)
    elif args.action == "worker":
        run_worker(root, args.mapping)
    elif args.action == "report":
        report_suite(root)
    elif args.action == "queue-report":
        with (root / ".submit.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if active_jobs(root):
                raise RuntimeError("Suite jobs are active; their scheduled report will summarize the results.")
            submit_job(root, "report", "report")
    else:
        status_suite(root)


if __name__ == "__main__":
    main()
