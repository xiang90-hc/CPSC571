"""Pair-matched evaluation and portable export of endpoint candidate searches."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import fcntl
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np

from .candidate_suite import EXPERIMENTS
from .config import atomic_json
from .report import cluster_bootstrap
from .suite import read_json, write_csv


DIRECTIONS = ("raise", "lower")
METRICS = ("signed_delta", "directional_success")
COMPARISONS = (
    ("endpoint8_path8", "endpoint16"),
    ("endpoint8_path8", "endpoint8_random8"),
    ("endpoint16", "endpoint_ig"),
    ("endpoint16", "endpoint8_random8"),
)
CASE_KEYS = ["experiment", "task_id", "pair_id", "prompt_id", "role", "direction"]
SUMMARY_KEYS = ["experiment", "direction", "method", "reference", "metric",
                "mean", "ci_low", "ci_high", "n_pairs", "n_observations"]


def case_values(document, config, experiment):
    """Keep matched roles and directions. Each random pool has one vote."""
    tolerance = config["experiment"]["score_tolerance"]
    expected = {(prompt, role, direction)
                for prompt in range(len(config["experiment"]["prompts"]))
                for role in config["experiment"]["roles"] for direction in DIRECTIONS}
    cases = []
    photo = experiment == "whatsup_left_right"
    for row in document["rows"]:
        key = (row["prompt_id"], row["role"], row["direction"])
        if key not in expected:
            raise ValueError(f"Duplicate or unexpected case {key}")
        expected.remove(key)
        methods = row["methods"]
        effects = {name: [row["baselines"][name]] for name in
                   (("endpoint_ig",) if photo else ("endpoint_ig", "path_ig"))}
        for name in (("endpoint16",) if photo else ("endpoint16", "endpoint8_path8")):
            effects[name] = [methods[name]["signed_delta"]]
        repeats = methods["endpoint8_random8"]["replicates"]
        if len(repeats) != 3 or len({r["seed"] for r in repeats}) != 3:
            raise ValueError("Expected three different random-control seeds per case")
        effects["endpoint8_random8"] = [r["signed_delta"] for r in repeats]
        values = {}
        for name, samples in effects.items():
            a = np.asarray(samples, dtype=float)
            if not np.isfinite(a).all():
                raise ValueError(f"Non-finite score in {name}")
            values[name] = (float(a.mean()), float(np.mean(a > tolerance)))
        cases.append((dict(zip(CASE_KEYS, [experiment, document["task_id"],
                                          document["pair_id"], *key])), values))
    if expected:
        raise ValueError(f"Missing {len(expected)} expected cases")
    return cases


def aggregate(cases):
    """Contrast methods on each identical intervention before resampling pairs."""
    groups = defaultdict(lambda: defaultdict(list))
    for key, values in cases:
        for method, metrics in values.items():
            group = (key["experiment"], key["direction"], method, "")
            groups[group][key["pair_id"]].append(metrics)
        for method, reference in COMPARISONS:
            if method in values:
                delta = np.subtract(values[method], values[reference])
                group = (key["experiment"], key["direction"], method, reference)
                groups[group][key["pair_id"]].append(delta)
    result = []
    for (experiment, direction, method, reference), pairs in sorted(groups.items()):
        means = np.array([np.mean(rows, axis=0) for _, rows in sorted(pairs.items())])
        for i, metric in enumerate(METRICS):
            stats = cluster_bootstrap(means[:, i], n_boot=1000, seed=42)
            for label in ("ci_low", "ci_high"):
                if not np.isfinite(stats[label]):
                    stats[label] = ""
            result.append(dict(experiment=experiment, direction=direction, method=method,
                               reference=reference, metric=metric,
                               n_observations=sum(map(len, pairs.values())), **stats))
    return result


def write_report(source, out):
    from .candidate_search import check_result, run_recipe

    report = out / "report"
    report.mkdir(parents=True, exist_ok=True)
    cases, tasks, case_rows, files = [], [], [], {}
    source_errors, backends = {}, {}
    for name in EXPERIMENTS:
        run = source / "experiments" / name
        try:
            cfg = read_json(run / "config.json")
            backends[name] = cfg.get("model", {}).get("backend", "unknown")
            movements = ("photo_pair",) if name == "whatsup_left_right" else ("a_move", "b_move")
            eligible = []
            for line in (run / "tasks.jsonl").read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                task = json.loads(line)
                if task["movement"] in movements:
                    eligible.append(task)
            if not eligible or len({t["task_id"] for t in eligible}) != len(eligible):
                raise ValueError("Empty or duplicate eligible task list")
            recipe = run_recipe(run, cfg)
            files[f"inputs/{name}/config.json"] = cfg
            files[f"inputs/{name}/eligible_tasks.json"] = [
                {k: t[k] for k in ("task_id", "pair_id", "movement", "object_a", "object_b") if k in t}
                for t in eligible
            ]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            source_errors[name] = str(exc)
            continue

        folder = out / "experiments" / name
        for t in eligible:
            tid = t["task_id"]
            record = dict(experiment=name, task_id=tid, pair_id=t["pair_id"],
                          state="missing", detail="")
            result = folder / f"{tid}.json"
            try:
                if result.is_file():
                    doc = check_result(run, folder, t, recipe)
                    if doc["task_id"] != tid or doc["pair_id"] != t["pair_id"]:
                        raise ValueError("Result identity differs from source manifest")
                    values = case_values(doc, cfg, name)
                    for key, methods in values:
                        for method, (effect, success) in methods.items():
                            case_rows.append(dict(**key, method=method,
                                                  signed_delta=effect, directional_success=success))
                    cases.extend(values)
                    files[f"experiments/{name}/{tid}.json"] = doc
                    record["state"] = "completed"
                else:
                    marker = out / "errors" / name / f"{tid}.json"
                    if marker.is_file():
                        record["state"] = "failed"
                        error = read_json(marker)
                        record["detail"] = str(error.get("error", error))
                        files[f"errors/{name}/{tid}.json"] = error
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                record.update(state="invalid", detail=str(exc))
            tasks.append(record)
    counts = Counter(t["state"] for t in tasks)
    status = dict(complete=not source_errors and bool(tasks) and counts["completed"] == len(tasks),
                  expected=len(tasks), source_errors=source_errors, backends=backends,
                  **{s: counts[s] for s in ("completed", "failed", "missing", "invalid")})
    status["experiments"] = {
        name: {s: sum(r["experiment"] == name and r["state"] == s for r in tasks)
               for s in ("completed", "failed", "missing", "invalid")}
        for name in EXPERIMENTS
    }
    rows = aggregate(cases)
    write_csv(report / "tasks.csv", tasks, ["experiment", "task_id", "pair_id", "state", "detail"])
    write_csv(report / "cases.csv", case_rows, CASE_KEYS + ["method", *METRICS])
    write_csv(report / "methods.csv", [r for r in rows if not r["reference"]], SUMMARY_KEYS)
    write_csv(report / "paired.csv", [r for r in rows if r["reference"]], SUMMARY_KEYS)
    state = "Complete" if status["complete"] else "Partial"
    readme = f"""# Endpoint candidate-search results

{state}. {status['completed']} of {status['expected']} tasks in readable source manifests passed validation.
See status.json for missing manifests and tasks.csv for individual task status.
On a partial run, tables describe only the validated tasks. status.json records the model backend
for each source experiment. Results for the mock backend only exercise the pipeline.

## Reading the tables

- paired.csv gives method minus reference on the same task, prompt, role and direction.
  The main COCO comparisons are endpoint8_path8 versus endpoint16 and versus endpoint8_random8.
  What’sUp provides endpoint-only comparisons on real photographs.
- methods.csv gives absolute method means. All methods replace eight visual tokens
  from the final image into the initial image at the same positions.
- signed_delta is the change in the requested direction, in logit-margin units.
  directional_success is the fraction exceeding the experiment’s score tolerance.
- Each of the three random pools has an equal vote. Random-control success is the fraction
  of individual pool effects above tolerance, computed before averaging over cases.
- Cases within each object-pair cluster are averaged, then pairs receive equal weight.
  The percentile 95% intervals resample object pairs 1,000 times with seed 42.
  A single pair has an undefined interval. Different pairs can share individual objects.
- cases.csv contains individual case means. Each task JSON preserves its seeds, candidate
  pools, exact token selection order, score trace and scoring costs. See inputs for model
  configuration and task identities. The greedy search evaluates 100 candidates per pool
  (16 + 15 + … + 9). The three random replicates each receive this same budget.
"""
    (report / "README.md").write_text(readme, encoding="utf-8")
    temp = tempfile.NamedTemporaryFile(dir=out, suffix=".zip", delete=False)
    temp.close()
    tmpzip = Path(temp.name)
    try:
        with zipfile.ZipFile(tmpzip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for filename in ("README.md", "tasks.csv", "cases.csv", "methods.csv", "paired.csv"):
                archive.write(report / filename, f"report/{filename}")
            archive.writestr("report/status.json", json.dumps(status, indent=2, ensure_ascii=False))
            for name, value in files.items():
                archive.writestr(name, json.dumps(value, ensure_ascii=False, allow_nan=False))
        tmpzip.replace(out / "candidate_results.zip")
        atomic_json(report / "status.json", status)
    finally:
        tmpzip.unlink(missing_ok=True)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-suite", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        status = write_report(args.source_suite.resolve(), args.output.resolve())
    print(json.dumps(status, indent=2))
    print(args.output / "candidate_results.zip")
    return 0 if status["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
