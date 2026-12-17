"""Final-suite orchestration tests without network, Slurm, or model downloads."""
from __future__ import annotations

import copy
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

from spatial_ig import suite
from spatial_ig.config import atomic_json, canonical_hash, file_hash, load_config, source_hash


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_NAMES = ("patches.csv", "curves.csv", "attributions.npz", "diagnostics.json")


@pytest.fixture
def base_config(tmp_path):
    config = load_config(ROOT / "configs/full.yaml")
    config["model"].update(dtype="float32", revision="pinned-model-revision", local_files_only=True)
    config["ig"].update(steps=32, max_steps=128)
    config["data"]["coco"]["root"] = str(tmp_path / "shared-data" / "coco")
    config["data"]["whatsup"]["root"] = str(tmp_path / "shared-data" / "whatsup")
    return config


@pytest.fixture
def fake_slurm(tmp_path, monkeypatch):
    bindir = tmp_path / "fake-bin"
    bindir.mkdir()
    log = tmp_path / "sbatch.jsonl"
    sbatch = bindir / "sbatch"
    sbatch.write_text(
        f"#!{sys.executable}\n"
        "import fcntl, json, os, sys, time\n"
        "with open(os.environ['FAKE_SBATCH_LOG'], 'a+') as stream:\n"
        "    fcntl.flock(stream, fcntl.LOCK_EX)\n"
        "    stream.seek(0)\n"
        "    job_id = 9000 + len(stream.readlines())\n"
        "    stream.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "    stream.flush()\n"
        "    time.sleep(0.03)\n"
        "print(job_id)\n"
    )
    sbatch.chmod(0o755)
    squeue = bindir / "squeue"
    squeue.write_text(
        f"#!{sys.executable}\n"
        "import os\n"
        "print(os.environ.get('FAKE_ACTIVE_JOBS', ''), end='')\n"
    )
    squeue.chmod(0o755)
    monkeypatch.setenv("PATH", str(bindir) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("FAKE_SBATCH_LOG", str(log))
    monkeypatch.setenv("ACCOUNT", "course-account")
    for prefix in ("PREP", "FULL", "REPORT"):
        for key, value in {"PARTITION": "gpu" if prefix == "FULL" else "day",
                           "CPUS": "2", "MEM": "8G", "TIME": "01:00:00"}.items():
            monkeypatch.setenv(prefix + "_" + key, value)
    monkeypatch.setenv("FULL_GPUS", "a40:1")
    return log


def slurm_calls(log):
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def make_suite(tmp_path, base_config, names=("success", "failed"), counts=(2, 2)):
    root = tmp_path / "suite with spaces"
    (root / "logs").mkdir(parents=True)
    (root / "jobs.tsv").write_text("stage\tjob_id\n")
    baseline = tmp_path / "baseline"
    (baseline / "report").mkdir(parents=True)
    (baseline / "report" / "reference.csv").write_text("metric,value\nbaseline,1\n")
    specs = []
    for name, count in zip(names, counts):
        run = root / "experiments" / name
        (run / "logs").mkdir(parents=True)
        atomic_json(run / "config.yaml", base_config)
        (run / "jobs.tsv").write_text("stage\tjob_id\n")
        specs.append({"name": name, "run_dir": str(run), "split": "test", "expected_tasks": count})
    atomic_json(root / "suite.json", {"experiments": specs, "expected_tasks": sum(counts),
                                      "source_hash": source_hash(), "concurrency": 4,
                                      "baseline_run": str(baseline)})
    return root, specs


def make_prepared(run, config, count):
    tasks = [{"task_id": f"task-{index}", "frames": []} for index in range(count)]
    atomic_json(run / "config.json", config)
    (run / "tasks.jsonl").write_text("".join(json.dumps(task) + "\n" for task in tasks))
    ready = {"config_hash": canonical_hash(config), "source_hash": source_hash(),
             "tasks_hash": file_hash(run / "tasks.jsonl"), "task_count": count}
    atomic_json(run / "ready.json", ready)
    return tasks, ready


def complete_task(run, task, ready):
    output = run / "tasks" / task["task_id"]
    output.mkdir(parents=True)
    for name in OUTPUT_NAMES:
        (output / name).write_bytes(b"sample-output\n")
    fingerprint = canonical_hash({"config": ready["config_hash"], "source": ready["source_hash"], "task": task})
    atomic_json(output / ".done.json", {"fingerprint": fingerprint,
                                       "outputs": {name: file_hash(output / name) for name in OUTPUT_NAMES}})
    return output


def test_matrix_preserves_validated_parameters_and_changes_one_factor(base_config):
    before = copy.deepcopy(base_config)
    specs = suite.experiments(base_config)
    configs = {spec["name"]: spec["config"] for spec in specs}
    assert base_config == before
    assert len(specs) == 7
    assert sum(spec["expected_tasks"] for spec in specs) == 156
    primary = configs["coco_left_right"]
    for name, config in configs.items():
        assert config["model"]["dtype"] == "float32"
        assert config["model"]["revision"] == "pinned-model-revision"
        assert config["experiment"]["k_values"] == before["experiment"]["k_values"]
        assert config["experiment"]["roles"] == ["ab", "ba"]
        assert len(config["experiment"]["prompts"]) == 1
        assert config["data"]["coco"]["selection_json"] == before["data"]["coco"]["selection_json"]
        assert config["ig"]["atol"] == before["ig"]["atol"]
        assert config["ig"]["rtol"] == before["ig"]["rtol"]
        if name != "dev_dense_ig":
            assert config["ig"] == before["ig"]
    assert configs["coco_above_below"]["data"]["relation"] == "above_below"
    assert configs["coco_above_below"]["model"]["answer_positive"] == "above"
    assert configs["coco_background"]["data"]["background"] != primary["data"].get("background", [192] * 3)
    assert configs["coco_wording"]["experiment"]["prompts"] != primary["experiment"]["prompts"]
    assert configs["dev_dense_path"]["data"]["frames"] == 17
    assert configs["dev_dense_ig"]["ig"]["steps"] == 64
    assert configs["dev_dense_ig"]["ig"]["max_steps"] == 256
    assert configs["whatsup_left_right"]["data"]["whatsup"]["enabled"]
    assert not configs["whatsup_left_right"]["data"]["coco"]["enabled"]


def test_initialize_is_idempotent_and_freezes_configuration(tmp_path, base_config, monkeypatch):
    baseline = tmp_path / "development"
    atomic_json(baseline / "report/report_status.json", {"complete": True, "mock": False})
    atomic_json(baseline / "config.json", base_config)
    (baseline / "cluster.env").write_text("ACCOUNT=course-account\n")
    monkeypatch.setenv("RUN_ROOT", str(tmp_path / "runs"))
    root = suite.initialize(baseline)
    manifest = suite.read_json(root / "suite.json")
    before = (root / "suite.json").read_bytes()
    assert suite.initialize(baseline) == root
    assert (root / "suite.json").read_bytes() == before
    assert manifest["baseline_config_hash"] == canonical_hash(base_config)
    assert manifest["expected_tasks"] == 156
    assert (root / "source/spatial_ig/suite.py").is_file()
    for spec in manifest["experiments"]:
        run = Path(spec["run_dir"])
        assert (run / "source").resolve() == root / "source"
        assert suite.read_json(run / "config.yaml")["model"]["revision"] == "pinned-model-revision"


def test_background_variant_changes_supported_scalar_background(base_config):
    base_config["data"]["background"] = 64
    configs = {spec["name"]: spec["config"] for spec in suite.experiments(base_config)}
    assert configs["coco_background"]["data"]["background"] != [64, 64, 64]


def test_concurrent_submit_creates_one_preparation_job(tmp_path, base_config, fake_slurm):
    root, _ = make_suite(tmp_path, base_config)
    code = "from pathlib import Path; from spatial_ig.suite import start; import sys; start(Path(sys.argv[1]))"
    processes = [subprocess.Popen([sys.executable, "-c", code, str(root)], cwd=ROOT,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(2)]
    for process in processes:
        stdout, stderr = process.communicate(timeout=20)
        assert process.returncode == 0, stdout + stderr
    assert len(slurm_calls(fake_slurm)) == 1
    assert (root / "jobs.tsv").read_text().splitlines() == ["stage\tjob_id", "prepare\t9000"]
    suite.start(root)
    assert len(slurm_calls(fake_slurm)) == 1


def test_resume_is_blocked_only_while_suite_jobs_are_active(tmp_path, base_config, fake_slurm, monkeypatch):
    root, _ = make_suite(tmp_path, base_config)
    (root / "jobs.tsv").write_text("stage\tjob_id\nprepare\t8999\n")
    monkeypatch.setenv("FAKE_ACTIVE_JOBS", "8999|" + suite.job_prefix(root) + "-prepare\n")
    suite.start(root, resume=True)
    assert not slurm_calls(fake_slurm)
    monkeypatch.delenv("FAKE_ACTIVE_JOBS")
    suite.start(root, resume=True)
    assert len(slurm_calls(fake_slurm)) == 1


def test_preparation_failure_isolated_and_pending_mapping_bounded(tmp_path, base_config, fake_slurm, monkeypatch):
    root, specs = make_suite(tmp_path, base_config)
    preparation_order = []

    def fake_prepare(config, run, split):
        preparation_order.append(run.name)
        if run.name == "failed":
            raise RuntimeError("Photo source unavailable")
        tasks, ready = make_prepared(run, config, 2)
        complete_task(run, tasks[0], ready)

    monkeypatch.setattr("spatial_ig.cli.prepare", fake_prepare)
    suite.prepare_suite(root)
    assert preparation_order == ["success", "failed"]
    status = suite.read_json(root / "preparation_status.json")
    assert status["pending_tasks"] == 1
    assert status["failures"][0]["experiment"] == "failed"
    mappings = list(root.glob("tasks-*.json"))
    assert len(mappings) == 1
    assert suite.read_json(mappings[0]) == [{"experiment": "success", "run_dir": specs[0]["run_dir"], "task_index": 1}]
    calls = slurm_calls(fake_slurm)
    assert len(calls) == 2
    assert "--array=0-0%4" in calls[0]
    assert "--gpus=a40:1" in calls[0]
    assert str(mappings[0]) == calls[0][-1]
    assert "--dependency=afterany:9000" in calls[1]
    assert not any(argument.startswith("--array=") for argument in calls[1])


def test_global_worker_index_dispatches_local_index(tmp_path, base_config, monkeypatch):
    root, specs = make_suite(tmp_path, base_config, names=("first", "second"), counts=(2, 2))
    mapping = root / "tasks.json"
    atomic_json(mapping, [{"experiment": spec["name"], "run_dir": spec["run_dir"], "task_index": index}
                          for spec in specs for index in range(2)])
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "3")
    monkeypatch.setenv("SLURM_JOB_ID", "9123")
    monkeypatch.setattr(suite.subprocess, "run", lambda *args, **kwargs:
                        subprocess.CompletedProcess(args[0], 0, stdout="torch==test\n", stderr=""))
    calls = []
    monkeypatch.setattr("spatial_ig.runner.run_task", lambda run, index: calls.append((run, index)))
    suite.run_worker(root, mapping)
    assert calls == [(Path(specs[1]["run_dir"]), 1)]
    assert (Path(specs[1]["run_dir"]) / "logs/environment-9123-3.txt").read_text() == "torch==test\n"


def test_resume_with_valid_outputs_only_regenerates_report(tmp_path, base_config, fake_slurm, monkeypatch):
    root, _ = make_suite(tmp_path, base_config, names=("finished",), counts=(1,))

    def fake_prepare(config, run, split):
        tasks, ready = make_prepared(run, config, 1)
        complete_task(run, tasks[0], ready)

    monkeypatch.setattr("spatial_ig.cli.prepare", fake_prepare)
    suite.prepare_suite(root)
    assert suite.read_json(root / "preparation_status.json")["pending_tasks"] == 0
    calls = slurm_calls(fake_slurm)
    assert len(calls) == 1
    assert calls[0][-2:] == ["report", str(root)]
    assert not any(argument.startswith("--array=") for argument in calls[0])


def test_completed_fingerprint_and_outputs_are_verified(tmp_path, base_config):
    run = tmp_path / "run"
    run.mkdir()
    tasks, ready = make_prepared(run, base_config, 1)
    task = tasks[0]
    output = complete_task(run, task, ready)
    assert suite.task_is_complete(run, task, ready)
    assert not suite.task_is_complete(run, {**task, "different_input": True}, ready)
    (output / "patches.csv").write_text("changed\n")
    assert not suite.task_is_complete(run, task, ready)


def test_incomplete_output_manifest_does_not_skip_task(tmp_path, base_config):
    run = tmp_path / "run"
    run.mkdir()
    tasks, ready = make_prepared(run, base_config, 1)
    output = complete_task(run, tasks[0], ready)
    marker = suite.read_json(output / ".done.json")
    marker["outputs"] = {"patches.csv": marker["outputs"]["patches.csv"]}
    atomic_json(output / ".done.json", marker)
    (output / "curves.csv").unlink()
    assert not suite.task_is_complete(run, tasks[0], ready)


def test_report_aggregates_separately_and_exports_portable_results(tmp_path, base_config, monkeypatch):
    root, specs = make_suite(tmp_path, base_config, counts=(1, 1))
    success = Path(specs[0]["run_dir"])
    atomic_json(success / "ready.json", {})
    atomic_json(Path(specs[1]["run_dir"]) / "prepare_error.json", {"error": "Missing photographs"})
    raw_task = success / "tasks" / "task-0"
    raw_task.mkdir(parents=True)
    (raw_task / "patches.csv").write_text("raw,value\nrow,1\n")
    (raw_task / "checkpoints").mkdir()
    (raw_task / "checkpoints" / "features.pt").write_bytes(b"large cached features")

    def fake_report(run):
        report = run / "report"
        report.mkdir(exist_ok=True)
        atomic_json(report / "report_status.json", {"expected_tasks": 1, "completed_tasks": 1, "complete": True})
        (report / "completeness_summary.csv").write_text("scope,n_failed\nsegment,0\nendpoint,0\n")
        (report / "main_k8.csv").write_text("method,mean\npath_ig,0.9\n")
        (report / "report.html").write_text("<p>report</p>")

    monkeypatch.setattr("spatial_ig.report.build_report", fake_report)
    suite.report_suite(root)
    status = suite.read_json(root / "suite_status.json")
    assert not status["complete"]
    assert status["completed_tasks"] == 1
    assert status["expected_tasks"] == 2
    assert status["experiments"][1]["error"] == "Missing photographs"
    with (root / "summary/main_k8.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows == [{"experiment": "success", "relation": "left_right", "method": "path_ig", "mean": "0.9"}]
    with zipfile.ZipFile(root / "final_results.zip") as archive:
        names = archive.namelist()
        assert "summary/main_k8.csv" in names
        assert "development_reference/reference.csv" in names
        assert "experiments/success/report/report.html" in names
        assert "experiments/success/tasks/task-0/patches.csv" in names
        assert all("features.pt" not in name for name in names)

    # A later broken report must not silently retain an earlier successful table.
    def fail_report(run):
        raise RuntimeError("Completed output hash mismatch")

    monkeypatch.setattr("spatial_ig.report.build_report", fail_report)
    suite.report_suite(root)
    assert not (root / "summary/main_k8.csv").exists()
    with zipfile.ZipFile(root / "final_results.zip") as archive:
        assert "summary/main_k8.csv" not in archive.namelist()
        assert "experiments/success/report/report.html" not in archive.namelist()
        assert "experiments/success/report/report_status.json" not in archive.namelist()
        assert "experiments/success/tasks/task-0/patches.csv" in archive.namelist()
