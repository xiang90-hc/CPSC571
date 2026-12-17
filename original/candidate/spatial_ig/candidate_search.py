"""Evaluate endpoint token replacements in IG-nominated candidate pools.

Run with the Python environment and completed experiment directory from the
original spatial IG suite. One array task handles one original sequence.
"""
import argparse
from collections import defaultdict
import csv
import fcntl
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np

from .config import atomic_json, canonical_hash, file_hash, source_hash
from .runner import read_jsonl, scalar_score

BUDGET = 8
POOL_SIZE = 16
RANDOM_REPEATS = 3
MOVEMENTS = {"a_move", "b_move", "photo_pair"}


def ranking(scores, sign):
    scores = np.asarray(scores)
    if scores.ndim != 1 or len(scores) < POOL_SIZE or not np.all(np.isfinite(scores)):
        raise ValueError("Expected finite per-token scores for at least 16 positions.")
    return np.argsort(-sign * scores, kind="stable").tolist()


def candidate_pools(endpoint_order, path_order, seed_key):
    head = endpoint_order[:BUDGET]
    head_ids = set(head)
    yield "endpoint16", endpoint_order[:POOL_SIZE], None
    if path_order is not None:
        extra = [i for i in path_order if i not in head_ids][:BUDGET]
        yield "endpoint8_path8", head + extra, None
    # Sample uniformly outside the common endpoint top eight. Random arms are
    # matched in size and search budget; average the three independent trials.
    for repeat in range(RANDOM_REPEATS):
        seed = int(canonical_hash([*seed_key, "candidate_pool", repeat])[:16], 16)
        rng = np.random.default_rng(seed)
        extra = rng.choice(endpoint_order[BUDGET:], BUDGET, replace=False).tolist()
        yield "endpoint8_random8", head + extra, {"repeat": repeat, "seed": seed}


def greedy(patch, candidates, sign):
    """Select eight replacements with cumulative effects measured on the same H0."""
    active = []
    remaining = sorted(candidates)
    trace = []
    for _ in range(BUDGET):
        # Every candidate starts from the same current hybrid. Comparing total
        # signed change is equivalent to comparing the incremental improvement.
        effects = [(sign * patch(tuple(sorted([*active, i]))), i) for i in remaining]
        best_value, best_id = max(effects, key=lambda pair: (pair[0], -pair[1]))
        remaining.remove(best_id)
        active.append(best_id)
        trace.append(best_value)
    return {"pool": candidates, "selection_order": active,
            "signed_delta_by_k": trace, "signed_delta": trace[-1]}


def evaluate_direction(endpoint, path, sign, patch, seed_key, expected, rtol, atol):
    endpoint_order = ranking(endpoint, sign)
    path_order = ranking(path, sign) if path is not None else None
    orders = {"endpoint_ig": endpoint_order}
    if path_order is not None:
        if len(path_order) != len(endpoint_order):
            raise ValueError("Path and endpoint attribution shapes differ.")
        orders["path_ig"] = path_order
    before = patch.cache_info()
    baselines = {}
    for name, order in orders.items():
        measured = sign * patch(tuple(sorted(order[:BUDGET])))
        if not np.isclose(measured, expected[name], atol=atol, rtol=rtol):
            raise ValueError(f"Archived {name} k=8 replay mismatch: {measured} vs {expected[name]}")
        baselines[name] = measured

    methods = {}
    replicates = []
    for name, pool, trial in candidate_pools(endpoint_order, path_order, seed_key):
        result = greedy(patch, pool, sign)
        if trial is None:
            methods[name] = result
        else:
            replicates.append({**trial, **result})
    mean_trace = np.mean([r["signed_delta_by_k"] for r in replicates], axis=0).tolist()
    methods["endpoint8_random8"] = {"replicates": replicates, "signed_delta_by_k": mean_trace,
                                     "signed_delta": mean_trace[-1]}
    after = patch.cache_info()
    actual = after.misses - before.misses
    hits = after.hits - before.hits
    return {"baselines": baselines, "methods": methods, "cost": {
        "logical_candidates": actual + hits - len(baselines),
        "baseline_replays": len(baselines), "actual_patch_forwards": actual, "cache_hits": hits}}


def resolve_frame(run_dir, task, position):
    recorded = task["frames"][position]
    path = Path(recorded)
    if not path.is_file():
        path = run_dir / "data" / task["dataset"] / "sequences" / task["id"] / path.name
    if not path.is_file() or file_hash(path) != task["frame_hashes"][recorded]:
        raise ValueError(f"Original endpoint missing or checksum differs: {path}")
    return path


def run_one(run_dir, task, config, scorer):
    from .attribution import patch_delta

    start, end = (resolve_frame(run_dir, task, i) for i in (0, -1))
    h0, h1 = (scorer.encode_image(p).to(scorer.device) for p in (start, end))
    source = run_dir / "tasks" / task["task_id"]
    references = defaultdict(dict)
    with (source / "patches.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            if r["scope"] == "endpoint" and r["k"] == str(BUDGET) and r["method"] in ("endpoint_ig", "path_ig"):
                references[int(r["prompt_id"]), r["role"], r["direction"]][r["method"]] = float(r["signed_delta"])
    runtime = config["runtime"]
    rows = []
    with np.load(source / "attributions.npz", allow_pickle=False) as arrays:
        for prompt_id, template in enumerate(config["experiment"]["prompts"]):
            for role in config["experiment"]["roles"]:
                a, b = task["object_a"], task["object_b"]
                if role == "ba":
                    a, b = b, a
                context = scorer.prepare_prompt(start, template.format(A=a, B=b))
                f0 = scalar_score(scorer, h0, context)

                @lru_cache(maxsize=None)
                def patch(indices):
                    return patch_delta(scorer, h0, h1, context, indices, f0=f0)

                key = f"p{prompt_id}_{role}"
                endpoint = arrays[key + "_endpoint"]
                path = None if task["movement"] == "photo_pair" else arrays[key + "_path"]
                if len(endpoint) != len(h0):
                    raise ValueError("Token count mismatch for saved attributions.")
                for direction, sign in [("raise", 1), ("lower", -1)]:
                    seed_key = [config["statistics"]["seed"], task["task_id"], prompt_id, role, direction]
                    result = evaluate_direction(endpoint, path, sign, patch, seed_key,
                                                references[prompt_id, role, direction],
                                                runtime["injection_rtol"], runtime["injection_atol"])
                    rows.append({"prompt_id": prompt_id, "role": role, "direction": direction, **result})
                patch.cache_clear()
    return rows


def run_recipe(run_dir, config):
    ready = json.loads((run_dir / "ready.json").read_text())
    if ready["config_hash"] != canonical_hash(config) or ready["tasks_hash"] != file_hash(run_dir / "tasks.jsonl"):
        raise ValueError(f"Original config or manifest changed: {run_dir}")
    return canonical_hash({"candidate_source": source_hash(), "original": ready})


def task_fingerprint(run_dir, task, recipe):
    source = run_dir / "tasks" / task["task_id"]
    ready = json.loads((run_dir / "ready.json").read_text())
    marker = json.loads((source / ".done.json").read_text())
    original = canonical_hash({"config": ready["config_hash"], "source": ready["source_hash"], "task": task})
    if marker["fingerprint"] != original:
        raise ValueError(f"Original task completion marker does not match: {source}")
    for name in ("attributions.npz", "patches.csv"):
        if file_hash(source / name) != marker["outputs"][name]:
            raise ValueError(f"Archived input has changed: {source / name}")
    return canonical_hash([recipe, marker])


class DamagedResult(ValueError):
    """The candidate result is incomplete or no longer matches its own digest."""


def load_result(target, fingerprint):
    try:
        doc = json.loads(target.read_text())
        digest = doc.pop("document_digest")
        intact = doc["rows_digest"] == canonical_hash(doc["rows"]) and digest == canonical_hash(doc)
        recorded = doc["fingerprint"]
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise DamagedResult(f"Damaged result: {target}") from error
    if not intact:
        raise DamagedResult(f"Damaged result: {target}")
    if recorded != fingerprint:
        raise ValueError(f"Result belongs to different inputs or code: {target}. Use a fresh output directory.")
    doc["document_digest"] = digest
    return doc


def check_result(run_dir, output, task, recipe):
    """Verify one completed worker result against its archived experimental inputs."""
    target = output / (task["task_id"] + ".json")
    if not target.is_file():
        raise FileNotFoundError(target)
    return load_result(target, task_fingerprint(run_dir, task, recipe))


def summarize(records, tolerance):
    groups = defaultdict(lambda: defaultdict(list))
    for doc in records:
        for row in doc["rows"]:
            scores = {name: [score] for name, score in row["baselines"].items()}
            for name, values in row["methods"].items():
                trials = values.get("replicates", [values])
                scores[name] = [trial["signed_delta"] for trial in trials]
            for name, effects in scores.items():
                success = np.mean(np.asarray(effects) > tolerance)
                groups[row["direction"], name][doc["pair_id"]].append([np.mean(effects), success])
    result = []
    for (direction, name), pairs in sorted(groups.items()):
        delta, success = np.mean([np.mean(x, axis=0) for x in pairs.values()], axis=0)
        result.append(dict(direction=direction, method=name, pairs=len(pairs), cases=sum(map(len, pairs.values())),
                           mean_signed_delta=float(delta), directional_success=float(success)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-pairs", type=int)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--task-index", type=int)
    group.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    run, out = args.run_dir.resolve(), args.output.resolve()
    if out == run or run in out.parents:
        parser.error("Use an output directory separate from the original experiment.")
    if args.max_pairs is not None and args.max_pairs < 1:
        parser.error("--max-pairs must be positive.")
    config = json.loads((run / "config.json").read_text())
    tasks = read_jsonl(run / "tasks.jsonl")
    if args.task_index is not None and not 0 <= args.task_index < len(tasks):
        parser.error("--task-index is outside the original task list.")
    tasks = [(i, task) for i, task in enumerate(tasks) if task["movement"] in MOVEMENTS]
    pairs = list(dict.fromkeys(task["pair_id"] for _, task in tasks))
    chosen = set(pairs[:args.max_pairs])
    tasks = [(i, task) for i, task in tasks if task["pair_id"] in chosen and
             (args.task_index is None or i == args.task_index)]
    if not tasks:
        if args.task_index is None:
            parser.error("No changing-image sequences or real photo pairs found.")
        print("Skipped task outside eligible selection.")
        return

    recipe = run_recipe(run, config)
    out.mkdir(parents=True, exist_ok=True)
    scorer = None
    docs = []
    try:
        for _, task in tasks:
            task_id = task["task_id"]
            target = out / (task_id + ".json")
            with (out / (task_id + ".lock")).open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                fingerprint = task_fingerprint(run, task, recipe)
                doc = None
                if target.is_file():
                    try:
                        doc = load_result(target, fingerprint)
                    except DamagedResult:
                        if args.summarize:
                            raise
                        backup = target.with_suffix(f".json.invalid-{time.time_ns()}")
                        target.rename(backup)
                        print(f"Preserved damaged prior result at {backup}; recomputing.", flush=True)
                if doc is None:
                    if args.summarize:
                        raise FileNotFoundError(f"Finish this task before summarizing: {task_id}")
                    if scorer is None:
                        from .model import MockScorer, QwenScorer
                        factory = MockScorer if config["model"]["backend"] == "mock" else QwenScorer
                        scorer = factory(config["model"])
                    started = time.monotonic()
                    print(f"Searching {task_id}", flush=True)
                    rows = run_one(run, task, config, scorer)
                    doc = {"task_id": task_id, "pair_id": task["pair_id"], "model": scorer.metadata(),
                           "elapsed_seconds": time.monotonic() - started, "fingerprint": fingerprint,
                           "rows_digest": canonical_hash(rows), "rows": rows}
                    doc["document_digest"] = canonical_hash(doc)
                    atomic_json(target, doc)
                docs.append(doc)
    finally:
        if scorer is not None:
            scorer.close()
    if args.task_index is None:
        table = summarize(docs, config["experiment"]["score_tolerance"])
        suffix = "all" if args.max_pairs is None else f"first_{args.max_pairs}_pairs"
        summary = out / f"summary_{suffix}.json"
        atomic_json(summary, {"backend": config["model"]["backend"], "tasks": len(docs), "table": table})
        for row in table:
            print(f"{row['direction']:5} {row['method']:18} signed_delta={row['mean_signed_delta']:.4f} "
                  f"directional_success={row['directional_success']:.3f} pairs={row['pairs']}")
        print(f"Saved {summary}")


if __name__ == "__main__":
    main()
