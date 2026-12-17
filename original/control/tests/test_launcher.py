"""Offline integration of the exact Bash entrypoint, including array/resume behavior."""
import json
import os
from pathlib import Path
import shutil
import subprocess

import tempfile
import unittest

PKG = Path(__file__).resolve().parents[1]


def executable(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents)
    path.chmod(0o755)


def setup(tmp_path):
    pkg = tmp_path / "uploaded package"
    for path in ("bouchet.sh", "scripts/env.sh", "slurm/worker.sh", "requirements-bouchet.txt"):
        dest = pkg / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PKG / path, dest)
    (pkg / "endpoint").mkdir()
    (pkg / "endpoint/qwen_snapshot.json").write_text(json.dumps({"files": {"config.json": {"bytes": 2}}}))
    snapshot = tmp_path / "local model"
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}")
    previous = tmp_path / "old project"
    conda = previous / "work/data/envs/spatial-ig/bin/python"
    executable(conda, """#!/usr/bin/env bash
set -eu
if [[ "$1" == - ]]; then cat >/dev/null; exit 0; fi
if [[ "$1" == -c ]]; then exec python3 "$@"; fi
printf '%s\\n' "$*" >> "$TEST_CLI"
""")
    (previous / "configs").mkdir()
    (previous / "configs/cluster.env").write_text("ENV_PREFIX=/unusable/old/env\nACCOUNT=cpsc4710\nFULL_GPUS=a40:1\nREPORT_PARTITION=day\nFULL_PARTITION=gpu\n")
    binpath = tmp_path / "bin"
    calls = tmp_path / "submissions"
    calls.touch()
    queue = tmp_path / "queue"
    queue.touch()
    executable(binpath / "squeue", '#!/bin/sh\ncat "$TEST_QUEUE"\n')
    executable(binpath / "sbatch", """#!/usr/bin/env python3
import json,os,sys
from pathlib import Path
log=Path(os.environ["TEST_SUBMISSIONS"])
job=100+len(log.read_text().splitlines())
with log.open("a") as out: print(json.dumps(sys.argv[1:]),file=out)
with Path(os.environ["TEST_QUEUE"]).open("a") as out: print(f"{job}|PENDING|Resources",file=out)
print(f"{job};bouchet")
""")
    cli = tmp_path / "cli.log"
    cli.touch()
    env = {**os.environ, "ENDPOINT_PROJECT":str(previous), "ENDPOINT_MODEL":str(snapshot),
           "TEST_CLI":str(cli), "TEST_SUBMISSIONS":str(calls), "TEST_QUEUE":str(queue),
           "PATH": str(binpath) + os.pathsep + os.environ["PATH"]}
    return pkg, tmp_path / "run with spaces", env


def call(pkg, env, *args, check=True):
    return subprocess.run(["bash", str(pkg / "bouchet.sh"), *map(str, args)], env=env,
                          check=check, capture_output=True, text=True)


class TestLauncher(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.fixture = setup(Path(tmp.name))

    def test_dag_resume_and_worker_inputs(self):
        pkg, run, env = self.fixture
        assert "spatial-ig/bin/python" in call(pkg, env, "doctor").stdout
        call(pkg, env, "submit-dev", run)
        jobs = [json.loads(line) for line in Path(env["TEST_SUBMISSIONS"]).read_text().splitlines()]
        stages = ["prepare","endpoint","endpoint-report","rest","behavior-report","attribution","final-report"]
        assert [j[-1] for j in jobs] == stages
        for i, (stage, j) in enumerate(zip(stages,jobs)):
            assert "--account=cpsc4710" in j
            assert ("--partition=gpu" in j) == (stage in ("endpoint","rest","attribution"))
            assert ("--gpus=a40:1" in j) == (stage in ("endpoint","rest","attribution"))
            if i:
                assert "--dependency=afterok:" + str(99+i) in j
        assert "--array=0-3%4" in jobs[-2]
        call(pkg, env, "submit-dev", run)
        assert len(Path(env["TEST_SUBMISSIONS"]).read_text().splitlines()) == 7
        for stage in stages[:5]:
            subprocess.run(["bash", str(pkg / "slurm/worker.sh"), str(pkg), str(run), stage], check=True, env=env)
        (run / "manifest.json").write_text(json.dumps({"triplets":["a","b","c"]}))
        env["SLURM_ARRAY_TASK_ID"]="2"
        subprocess.run(["bash", str(pkg / "slurm/worker.sh"), str(pkg), str(run), "attribution"], check=True, env=env)
        log = Path(env["TEST_CLI"]).read_text()
        assert "prepare --run " + str(run) + " --split dev --project " in log
        assert "--phase endpoint" in log and "--phase rest" in log
        assert "--strict endpoint" in log and "--strict behavior" in log
        assert "--lane 2\n" in log
        subprocess.run(["bash", str(pkg / "slurm/worker.sh"), str(pkg), str(run), "final-report"], check=True, env=env)
        assert "-m endpoint.cli export --run" in Path(env["TEST_CLI"]).read_text()
        assert (run / "slurm/done/attribution.2").is_file()
        assert call(pkg, env, "submit-confirm",run,check=False).returncode != 0


    def test_scheduler_failure_does_not_duplicate_live_jobs(self):
        pkg, run, env = self.fixture
        call(pkg, env, "submit-confirm", run)
        binpath=Path(env["PATH"].split(os.pathsep)[0])
        executable(binpath / "squeue", "#!/bin/sh\nexit 1\n")
        assert call(pkg, env, "submit-confirm", run, check=False).returncode != 0
        assert len(Path(env["TEST_SUBMISSIONS"]).read_text().splitlines()) == 7

    def test_complete_coco_is_cpu_dependency_of_confirmation_preparation(self):
        pkg, run, env = self.fixture
        call(pkg, env, "submit-confirm-full", run)
        jobs = [json.loads(line) for line in Path(env["TEST_SUBMISSIONS"]).read_text().splitlines()]
        assert [j[-1] for j in jobs[:3]] == ["fetch-coco", "prepare", "endpoint"]
        assert "--partition=day" in jobs[0] and not any("--gpus=" in a for a in jobs[0])
        assert "--dependency=afterok:100" in jobs[1]
        assert "--dependency=afterok:101" in jobs[2]
        for stage in ("fetch-coco", "prepare"):
            subprocess.run(["bash", str(pkg / "slurm/worker.sh"), str(pkg), str(run), stage], check=True, env=env)
        cache = pkg / "work/runtime/coco"
        log = Path(env["TEST_CLI"]).read_text()
        assert f"-m endpoint.coco_data --root {cache}" in log
        assert f"--split confirm --project {env['ENDPOINT_PROJECT']} --assets {cache}" in log
