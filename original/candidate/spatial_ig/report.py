"""Reproducible, pair-clustered summaries and a portable HTML report.

Only tasks with a completion marker are included. Random repetitions are averaged
before comparison, and object pairs (not questions or frames) are bootstrap units.
"""
from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import canonical_hash, file_hash


OBS_KEYS = [
    "task_id", "dataset", "split", "pair_id", "sequence_id", "role", "prompt_id",
    "scope", "segment_index", "direction", "k", "alignment",
]
GROUP_KEYS = ["dataset", "split", "scope", "method", "direction", "k", "alignment"]
METRICS = {"success": "directional_success", "signed_delta": "signed_delta"}
SUMMARY_COLUMNS = GROUP_KEYS + [
    "metric", "mean", "ci_low", "ci_high", "n_pairs", "n_observations",
]


def cluster_bootstrap(values: Iterable[float], n_boot: int = 1000, seed: int = 42) -> dict:
    """Bootstrap already-aggregated independent pair means, equally weighted.

    A single pair has a point estimate but no defensible between-pair interval.
    Percentile intervals are descriptive here; pairs can share object categories,
    so this is not a guarantee of generalization to unseen categories.
    """
    vals = np.asarray(list(values), dtype=float)
    vals = vals[np.isfinite(vals)]
    n = len(vals)
    if not n:
        return {"mean": np.nan, "ci_low": np.nan, "ci_high": np.nan, "n_pairs": 0}
    result = {"mean": float(vals.mean()), "ci_low": np.nan, "ci_high": np.nan, "n_pairs": n}
    if n < 2 or n_boot < 1:
        return result
    rng = np.random.default_rng(seed)
    # Bounded temporary arrays even if the user enlarges the experiment.
    estimates = []
    for start in range(0, n_boot, 256):
        count = min(256, n_boot - start)
        estimates.extend(vals[rng.integers(0, n, size=(count, n))].mean(axis=1))
    result["ci_low"], result["ci_high"] = map(float, np.quantile(estimates, [0.025, 0.975]))
    return result


def average_repetitions(patches: pd.DataFrame) -> pd.DataFrame:
    """Collapse repetitions without accidentally treating random draws as samples."""
    if patches.empty:
        return patches.copy()
    missing = set(OBS_KEYS + ["method", "success", "signed_delta"]) - set(patches.columns)
    if missing:
        raise ValueError(f"Patch CSV is missing columns: {sorted(missing)}")
    frame = patches.copy()
    for col in ["success", "signed_delta"]:
        # bool strings are supported for hand-inspected CSV round trips.
        frame[col] = frame[col].replace({True: 1, False: 0, "True": 1, "False": 0,
                                        "true": 1, "false": 0}).astype(float)
        if not np.isfinite(frame[col]).all():
            raise ValueError(f"Non-finite {col} values in completed task outputs")
    if not frame["success"].between(0, 1).all():
        raise ValueError("Success observations must lie in [0, 1]")
    return frame.groupby(OBS_KEYS + ["method"], dropna=False, sort=True)[
        ["success", "signed_delta"]
    ].mean().reset_index()


def _with_all_alignment(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    overall = frame.copy()
    overall["alignment"] = "all"
    return pd.concat([frame, overall], ignore_index=True)


def _summarize_observations(frame: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    records = []
    if frame.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    frame = _with_all_alignment(frame)
    for keys, group in frame.groupby(GROUP_KEYS, dropna=False, sort=True):
        labels = dict(zip(GROUP_KEYS, keys))
        for column, metric in METRICS.items():
            pair_means = group.groupby("pair_id", sort=True)[column].mean()
            records.append({**labels, "metric": metric,
                            **cluster_bootstrap(pair_means.values, n_boot, seed),
                            "n_observations": int(len(group))})
    return pd.DataFrame(records, columns=SUMMARY_COLUMNS)


def summarize_patches(patches: pd.DataFrame, n_boot: int = 1000, seed: int = 42) -> pd.DataFrame:
    return _summarize_observations(average_repetitions(patches), n_boot, seed)


def paired_against_random(patches: pd.DataFrame, n_boot: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Strict within-observation method minus mean-random comparison.

    Unmatched rows are not silently discarded: they indicate incomplete evaluation
    or incompatible method domains and raise an error for the report to display.
    """
    observations = average_repetitions(patches)
    if observations.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    random = observations[observations.method == "random"].drop(columns="method")
    others = observations[observations.method != "random"].copy()
    if others.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    paired = others.merge(random, on=OBS_KEYS, how="left", suffixes=("", "_random"),
                          validate="many_to_one", indicator=True)
    if (paired["_merge"] != "both").any():
        count = int((paired["_merge"] != "both").sum())
        raise ValueError(f"{count} method observations have no matching random baseline")
    for metric in METRICS:
        paired[metric] -= paired[f"{metric}_random"]
    return _summarize_observations(paired, n_boot, seed)


def _read_json(path: Path, default=None):
    if not path.exists():
        return {} if default is None else default
    return json.loads(path.read_text(encoding="utf-8"))


def load_completed(run_dir: Path):
    """Return expected-task inventory, complete-task CSVs, diagnostics and tasks."""
    run_dir = Path(run_dir)
    manifest = run_dir / "tasks.jsonl"
    tasks = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()
             if line.strip()] if manifest.exists() else []
    inventory, patches, curves, diagnostics, completed = [], [], [], [], []
    ready = _read_json(run_dir / "ready.json")
    config = _read_json(run_dir / "config.json")
    seen = set()
    for task in tasks:
        tid = str(task["task_id"])
        if tid in seen:
            raise ValueError(f"Duplicate task_id in manifest: {tid}")
        seen.add(tid)
        if Path(tid).name != tid:
            raise ValueError(f"Invalid task_id: {tid}")
        directory = run_dir / "tasks" / tid
        record = {"task_id": tid, "dataset": task.get("dataset", ""),
                  "split": task.get("split", ""), "pair_id": task.get("pair_id", ""),
                  "status": "missing", "detail": ""}
        if directory.exists():
            record["status"] = "incomplete"
        if (directory / "error.json").exists() or (directory / ".failed.json").exists():
            record["status"] = "failed"
        if (directory / ".done.json").exists():
            try:
                marker = _read_json(directory / ".done.json")
                if not ready or ready.get("config_hash") != canonical_hash(config):
                    raise ValueError("Missing or changed resolved run configuration")
                if ready.get("tasks_hash") != file_hash(manifest):
                    raise ValueError("Task manifest changed after preparation")
                fingerprint = canonical_hash({"config": ready["config_hash"],
                                              "source": ready["source_hash"], "task": task})
                if marker.get("fingerprint") != fingerprint:
                    raise ValueError("Completion marker fingerprint does not match prepared task")
                hashes = marker.get("outputs", {})
                for name in ["patches.csv", "curves.csv", "diagnostics.json", "attributions.npz"]:
                    if name not in hashes or file_hash(directory / name) != hashes[name]:
                        raise ValueError(f"Completed output missing or changed: {name}")
                diag = _read_json(directory / "diagnostics.json")
                if not diag or diag.get("status") != "complete":
                    raise ValueError("Diagnostics do not mark the task complete")
                p = pd.read_csv(directory / "patches.csv")
                c = pd.read_csv(directory / "curves.csv")
                if p.empty or c.empty:
                    raise ValueError("Empty required CSV")
                if (p.task_id.astype(str) != tid).any() or (c.task_id.astype(str) != tid).any():
                    raise ValueError("CSV task_id differs from manifest")
                if not (directory / "attributions.npz").exists():
                    raise ValueError("Missing attributions.npz")
                # The immutable manifest owns experimental condition metadata.
                p["movement"] = task.get("movement", "")
                c["movement"] = task.get("movement", "")
                patches.append(p)
                curves.append(c)
                diagnostics.append({**task, **diag, "task_id": tid})
                completed.append(task)
                record["status"] = "complete"
            except (OSError, ValueError, KeyError, pd.errors.EmptyDataError) as exc:
                record["status"] = "invalid"
                record["detail"] = str(exc)
        inventory.append(record)
    return (pd.DataFrame(inventory, columns=["task_id", "dataset", "split", "pair_id", "status", "detail"]),
            pd.concat(patches, ignore_index=True) if patches else pd.DataFrame(),
            pd.concat(curves, ignore_index=True) if curves else pd.DataFrame(), diagnostics, completed)


def _completeness(diagnostics: list[dict]) -> pd.DataFrame:
    rows = []
    for diag in diagnostics:
        for key, scope in [("segments", "segment"), ("endpoint", "endpoint")]:
            for entry in diag.get(key, []):
                rows.append({"task_id": diag["task_id"], "dataset": diag.get("dataset", ""),
                             "pair_id": diag.get("pair_id", ""), "scope": scope, **entry})
    return pd.DataFrame(rows, columns=["task_id", "dataset", "pair_id", "scope", "role", "prompt_id",
                                      "segment_index", "steps", "gradient_evaluations", "matched_path_budget", "f0", "f1", "abs_error", "rel_error", "passed"])


def _completeness_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if not frame.empty:
        for keys, group in frame.groupby(["dataset", "scope"], dropna=False, sort=True):
            passed = group.passed.map(lambda x: x is True or str(x).lower() == "true")
            relative = pd.to_numeric(group.rel_error, errors="coerce").replace([np.inf, -np.inf], np.nan)
            rows.append({"dataset": keys[0], "scope": keys[1], "n_integrals": len(group),
                         "n_failed": int((~passed).sum()), "pass_fraction": float(passed.mean()),
                         "mean_abs_error": pd.to_numeric(group.abs_error, errors="coerce").mean(),
                         "median_relative_error": relative.median(),
                         "max_abs_error": pd.to_numeric(group.abs_error, errors="coerce").max(),
                         "mean_steps": pd.to_numeric(group.steps, errors="coerce").mean()})
    return pd.DataFrame(rows, columns=["dataset", "scope", "n_integrals", "n_failed", "pass_fraction",
                                      "mean_abs_error", "median_relative_error", "max_abs_error", "mean_steps"])


def _behavior(curves: pd.DataFrame, diagnostics: list[dict], n_boot: int, seed: int,
              answer_labels: tuple[str, str] = ("left", "right")) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = []
    movement = {d["task_id"]: d.get("movement", "") for d in diagnostics}
    if not curves.empty:
        keycols = ["task_id", "dataset", "split", "pair_id", "sequence_id", "role", "prompt_id"]
        for keys, group in curves.groupby(keycols, dropna=False, sort=True):
            group = group.sort_values("frame_index")
            labels = dict(zip(keycols, keys))
            first, last = group.iloc[0], group.iloc[-1]
            endpoints = group.iloc[[0, -1]]
            valid_end = endpoints[endpoints.label.isin(answer_labels)]
            if len(valid_end):
                value = (valid_end.prediction == valid_end.label).mean()
                raw.append({**labels, "metric": "endpoint_accuracy", "value": float(value)})
            valid = group[group.label.isin(answer_labels)]
            if len(valid):
                raw.append({**labels, "metric": "labeled_frame_accuracy",
                            "value": float((valid.prediction == valid.label).mean())})
            raw.append({**labels, "metric": "endpoint_abs_score_change",
                        "value": float(abs(last.score - first.score))})
            if first.label in answer_labels and last.label in answer_labels and first.label != last.label:
                raw.append({**labels, "metric": "endpoint_sign_flip_rate",
                            "value": float(first.score * last.score < 0)})
            if movement.get(str(first.task_id)) == "both_move":
                raw.append({**labels, "metric": "control_abs_score_change",
                            "value": float(abs(last.score - first.score))})
        # Score symmetry is evaluated on every paired frame, without requiring correctness.
        pivot_keys = ["task_id", "dataset", "split", "pair_id", "sequence_id", "prompt_id", "frame_index"]
        pivot = curves.pivot_table(index=pivot_keys, columns="role", values="score", aggfunc="first")
        if "ab" in pivot and "ba" in pivot:
            for idx, row in pivot.dropna(subset=["ab", "ba"]).iterrows():
                labels = dict(zip(pivot_keys, idx))
                raw.append({**labels, "role": "paired", "metric": "role_swap_sign_opposition",
                            "value": float(row["ab"] * row["ba"] < 0)})
                raw.append({**labels, "role": "paired", "metric": "role_swap_antisymmetry_abs_error",
                            "value": float(abs(row["ab"] + row["ba"]))})
    diag_meta = {d["task_id"]: d for d in diagnostics}
    for tid, diag in diag_meta.items():
        for entry in diag.get("cancellation", []):
            prefix = "control" if diag.get("movement") == "both_move" else "path"
            for key, suffix in [("ratio", "cancellation"), ("segment_ratio", "segment_cancellation")]:
                if entry.get(key) is None:
                    continue
                raw.append({"task_id": tid, "dataset": diag.get("dataset", ""),
                            "split": diag.get("split", ""), "pair_id": diag.get("pair_id", ""),
                            "sequence_id": diag.get("sequence_id", tid),
                            "role": entry.get("role", ""), "prompt_id": entry.get("prompt_id", ""),
                            "metric": f"{prefix}_{suffix}", "value": float(entry[key])})
    observations = pd.DataFrame(raw)
    summary = []
    if not observations.empty:
        for keys, group in observations.groupby(["dataset", "split", "metric"], sort=True):
            means = group.groupby("pair_id", sort=True).value.mean()
            summary.append({**dict(zip(["dataset", "split", "metric"], keys)),
                            **cluster_bootstrap(means, n_boot, seed), "n_observations": len(group)})
    return pd.DataFrame(summary, columns=["dataset", "split", "metric", "mean", "ci_low", "ci_high", "n_pairs", "n_observations"]), observations


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _message_plot(path: Path, message: str, title: str):
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.axis("off")
    ax.set_title(title)
    ax.text(.5, .5, message, ha="center", va="center", wrap=True, transform=ax.transAxes)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _plot_curves(summary: pd.DataFrame, output: Path, mock: bool):
    plt = _pyplot()
    if summary.empty:
        _message_plot(output / "curves.png", "No completed task outputs to summarize.", "Patch evaluation")
        return []
    images = []
    for dataset in sorted(summary.dataset.unique()):
        for split in sorted(summary[summary.dataset == dataset].split.unique()):
            for scope in sorted(summary[(summary.dataset == dataset) & (summary.split == split)].scope.unique()):
                sub = summary[(summary.dataset == dataset) & (summary.split == split) &
                              (summary.scope == scope) & (summary.alignment == "all")]
                fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
                for ri, metric in enumerate(["directional_success", "signed_delta"]):
                    for ci, direction in enumerate(["raise", "lower"]):
                        ax = axes[ri, ci]
                        panel = sub[(sub.metric == metric) & (sub.direction == direction)]
                        for method, frame in panel.groupby("method", sort=True):
                            frame = frame.sort_values("k")
                            ax.plot(frame.k, frame["mean"], marker="o", markersize=3, label=method)
                            ax.fill_between(frame.k.astype(float), frame.ci_low.astype(float),
                                            frame.ci_high.astype(float), alpha=.15)
                        ax.set_title(f"{direction.capitalize()} F")
                        ax.set_ylabel("Directional success" if ri == 0 else "Signed score change")
                        ax.set_xlabel("Number of replaced visual tokens (k)")
                        ax.grid(alpha=.2)
                        if ri == 0:
                            ax.set_ylim(-.03, 1.03)
                        else:
                            ax.axhline(0, color="gray", linewidth=.7)
                        if not panel.empty:
                            ax.legend(fontsize=8)
                marker = "MOCK — plumbing test only | " if mock else ""
                fig.suptitle(f"{marker}{dataset} / {split} / {scope}\nPair-weighted means; 95% pair-cluster bootstrap CI")
                fig.tight_layout()
                safe = "_".join(str(x).replace("/", "_") for x in [dataset, split, scope])
                target = output / f"curves_{safe}.png"
                fig.savefig(target, dpi=160, bbox_inches="tight")
                if not images:
                    fig.savefig(output / "curves.png", dpi=160, bbox_inches="tight")
                images.append(target.name)
                plt.close(fig)
    return images


def _resolve_frame(task: dict, frame: str, run_dir: Path) -> Path:
    path = Path(frame)
    if path.is_absolute():
        return path
    for base in [task.get("manifest_dir"), task.get("data_dir"), run_dir]:
        if base and (Path(base) / path).exists():
            return Path(base) / path
    return run_dir / path


def select_intervention_cases(patches: pd.DataFrame, main_k: int) -> pd.DataFrame:
    """Select effect extremes for inspection without changing any aggregate.

    Both directions and both scopes are retained. A weakest case can still be a
    successful intervention; its recorded success flag determines that outcome.
    """
    columns = ["case_id", "selection"] + OBS_KEYS + ["method", "success", "signed_delta"]
    observations = average_repetitions(patches)
    if observations.empty:
        return pd.DataFrame(columns=columns)
    observations = observations[observations.k == main_k]
    candidates = []
    for _, group in observations.groupby(["dataset", "split", "scope"], sort=True):
        method = "path_ig" if (group.method == "path_ig").any() else "endpoint_ig"
        candidates.append(group[group.method == method])
    if not candidates:
        return pd.DataFrame(columns=columns)
    records = []
    for _, group in pd.concat(candidates).groupby(["dataset", "split", "scope", "direction"], sort=True):
        ordered = group.sort_values(["signed_delta", "task_id", "role", "prompt_id", "segment_index"],
                                    kind="stable")
        chosen = [("weakest", ordered.iloc[0])]
        if len(ordered) > 1:
            chosen.append(("strongest", ordered.iloc[-1]))
        for selection, row in chosen:
            records.append({"case_id": f"case_{len(records):02d}", "selection": selection, **row.to_dict()})
    return pd.DataFrame(records, columns=columns)


def _plot_intervention_cases(run_dir: Path, output: Path, tasks: list[dict], curves: pd.DataFrame,
                            cases: pd.DataFrame, answer_labels: tuple[str, str], mock: bool):
    plt = _pyplot()
    task_lookup = {str(task["task_id"]): task for task in tasks}
    records, images = [], []
    for row in cases.to_dict("records"):
        task = task_lookup[str(row["task_id"])]
        prompt_id = str(row["prompt_id"])
        prefix = f"p{prompt_id}_{row['role']}"
        with np.load(run_dir / "tasks" / str(row["task_id"]) / "attributions.npz",
                     allow_pickle=False) as arrays:
            if row["scope"] == "segment":
                source_index = int(row["segment_index"])
                target_index = source_index + 1
                contributions = arrays[prefix + "_segments"][source_index].ravel()
            else:
                source_index = 0
                target_index = len(task.get("frames", [])) - 1
                suffix = "_path" if row["method"] == "path_ig" else "_endpoint"
                contributions = arrays[prefix + suffix].ravel()
        ranking = -contributions if row["direction"] == "raise" else contributions
        selected = np.argsort(ranking, kind="stable")[:int(row["k"])]
        frame = curves[(curves.task_id.astype(str) == str(row["task_id"])) &
                       (curves.role == row["role"]) & (curves.prompt_id == row["prompt_id"])].sort_values("frame_index")
        source_scores = frame[frame.frame_index == source_index].score
        target_scores = frame[frame.frame_index == target_index].score
        source_score = float(source_scores.iloc[0]) if len(source_scores) else np.nan
        target_score = float(target_scores.iloc[0]) if len(target_scores) else np.nan
        direction_sign = 1 if row["direction"] == "raise" else -1
        patched_score = source_score + direction_sign * float(row["signed_delta"])
        target = f"{row['case_id']}.png"
        records.append({**row, "source_frame": source_index, "target_frame": target_index,
                        "source_score": source_score, "target_score": target_score,
                        "patched_score": patched_score, "selected_tokens": json.dumps(selected.tolist()),
                        "figure": target})
        fig = plt.figure(figsize=(12, 7))
        grid = fig.add_gridspec(2, 3, height_ratios=[1.2, 1])
        photos = task.get("frames", [])
        for column, index in enumerate([source_index, target_index]):
            ax = fig.add_subplot(grid[0, column])
            ax.axis("off")
            if 0 <= index < len(photos):
                try:
                    ax.imshow(plt.imread(_resolve_frame(task, photos[index], run_dir)))
                except (OSError, ValueError):
                    ax.text(.5, .5, "Source frame unavailable", ha="center")
            ax.set_title(f"{'Source' if column == 0 else 'Target'} frame {index}")
        ax = fig.add_subplot(grid[0, 2])
        side = math.isqrt(len(contributions))
        shape = (side, side) if side * side == len(contributions) else (1, len(contributions))
        vmax = max(float(np.abs(contributions).max()), 1e-8)
        heatmap = ax.imshow(contributions.reshape(shape), cmap="coolwarm", vmin=-vmax, vmax=vmax)
        ax.scatter(selected % shape[1], selected // shape[1], marker="s", s=55,
                   facecolors="none", edgecolors="black", linewidths=1)
        ax.set_title(f"Signed contribution; {len(selected)} selected tokens")
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(heatmap, ax=ax, fraction=.046)
        ax = fig.add_subplot(grid[1, :])
        ax.plot(frame.frame_index, frame.score, marker="o", label="Original sequence")
        ax.scatter([source_index], [patched_score], marker="x", s=90, color="#c94f3d",
                   label="Source after token replacement", zorder=3)
        ax.axhline(0, color="gray", linewidth=.8)
        ax.set_xlabel("Frame")
        ax.set_ylabel(f"logit({answer_labels[0]}) − logit({answer_labels[1]})")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
        marker = "MOCK | " if mock else ""
        outcome = "success" if row["success"] > .5 else "failure"
        fig.suptitle(f"{marker}{row['selection']} {row['scope']} {row['direction']} case — {outcome}\n"
                     f"{row['task_id']} | {row['role']} | prompt {prompt_id} | "
                     f"signed score change {row['signed_delta']:.4f}", fontsize=10)
        fig.tight_layout()
        fig.savefig(output / target, dpi=140, bbox_inches="tight")
        plt.close(fig)
        images.append(target)
    extra = ["source_frame", "target_frame", "source_score", "target_score", "patched_score",
             "selected_tokens", "figure"]
    return pd.DataFrame(records, columns=list(cases.columns) + extra), images


def _plot_overview(run_dir: Path, output: Path, tasks: list[dict], curves: pd.DataFrame, mock: bool,
                   answer_labels: tuple[str, str] = ("left", "right")):
    plt = _pyplot()
    if not tasks:
        _message_plot(output / "overview.png", "No completed sequences.", "Sequence overview")
        _message_plot(output / "role_swap.png", "No completed role pairs.", "Role-swap attribution")
        return pd.DataFrame(columns=["task_id", "prompt_id", "correlation", "n_tokens"])
    task = next((t for t in tasks if len(t.get("frames", [])) > 2), tasks[0])
    tid = str(task["task_id"])
    frame = curves[curves.task_id.astype(str) == tid]
    npz_path = run_dir / "tasks" / tid / "attributions.npz"
    arrays = dict(np.load(npz_path, allow_pickle=False))
    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.3])
    photos = task.get("frames", [])
    chosen = np.linspace(0, max(0, len(photos) - 1), 3, dtype=int) if photos else []
    for j in range(3):
        ax = fig.add_subplot(gs[0, j])
        ax.axis("off")
        if len(chosen):
            try:
                ax.imshow(plt.imread(_resolve_frame(task, photos[chosen[j]], run_dir)))
                ax.set_title(f"Frame {chosen[j]}")
            except (OSError, ValueError):
                ax.text(.5, .5, "Source frame unavailable", ha="center")
    ax = fig.add_subplot(gs[1, :])
    for (role, prompt), series in frame.groupby(["role", "prompt_id"], sort=True):
        series = series.sort_values("frame_index")
        ax.plot(series.frame_index, series.score, marker="o", label=f"{role} / prompt {prompt}")
    ax.axhline(0, color="gray", linewidth=.8)
    ax.set_ylabel(f"F = logit({answer_labels[0]}) − logit({answer_labels[1]})")
    ax.set_xlabel("Frame")
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    ax = fig.add_subplot(gs[2, :])
    segkey = next((key for key in sorted(arrays) if key.endswith("_ab_segments")), None)
    if segkey:
        values = arrays[segkey]
        vmax = max(float(np.abs(values).max()), 1e-8)
        im = ax.imshow(values, aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
        fig.colorbar(im, ax=ax, label="Signed token contribution")
        ax.set_ylabel("Path segment")
        ax.set_xlabel("Visual token index (row-major)")
    else:
        ax.axis("off")
        ax.text(.5, .5, "No adjacent-segment attribution (photo pair or disabled).", ha="center")
    prefix = "MOCK — plumbing test only | " if mock else ""
    fig.suptitle(prefix + tid)
    fig.tight_layout()
    fig.savefig(output / "overview.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    correlations = []
    first_pair = None
    for item in tasks:
        arr = dict(np.load(run_dir / "tasks" / str(item["task_id"]) / "attributions.npz", allow_pickle=False))
        for key in sorted(arr):
            if not key.endswith("_ab_path"):
                continue
            other = key.replace("_ab_path", "_ba_path")
            if other not in arr:
                continue
            a, b = arr[key].ravel(), arr[other].ravel()
            corr = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else np.nan
            correlations.append({"task_id": item["task_id"], "dataset": item.get("dataset", ""),
                                 "pair_id": item.get("pair_id", ""), "prompt_id": key.split("_")[0],
                                 "correlation": corr, "n_tokens": len(a)})
            if first_pair is None:
                first_pair = (item["task_id"], a, b, corr)
    if first_pair is None:
        _message_plot(output / "role_swap.png", "No completed AB/BA attribution pair.", "Role swap")
    else:
        identity, a, b, corr = first_pair
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
        n = math.isqrt(len(a))
        shape = (n, n) if n * n == len(a) else (1, len(a))
        vmax = max(float(np.abs(a).max()), float(np.abs(b).max()), 1e-8)
        for ax, arr, label in zip(axes[:2], [a, b], ["Question: A relative to B", "Question: B relative to A"]):
            ax.imshow(arr.reshape(shape), cmap="coolwarm", vmin=-vmax, vmax=vmax)
            ax.set_title(label)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[2].scatter(a, b, s=8, alpha=.6)
        limits = [-vmax, vmax]
        axes[2].plot(limits, [vmax, -vmax], "--", color="gray", linewidth=.7)
        axes[2].set_xlabel("AB path contribution")
        axes[2].set_ylabel("BA path contribution")
        axes[2].set_title(f"Pearson r = {corr:.3f}" if np.isfinite(corr) else "Constant attribution; r undefined")
        fig.suptitle(prefix + str(identity))
        fig.tight_layout()
        fig.savefig(output / "role_swap.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
    return pd.DataFrame(correlations, columns=["task_id", "dataset", "pair_id", "prompt_id", "correlation", "n_tokens"])


def _table(frame: pd.DataFrame, limit: int = 60) -> str:
    if frame.empty:
        return "<p>No available observations.</p>"
    result = frame.head(limit).to_html(index=False, border=0, float_format=lambda x: f"{x:.4f}", na_rep="—", escape=True)
    if len(frame) > limit:
        result += f"<p>Showing first {limit} of {len(frame)} rows; download CSV for all rows.</p>"
    return result


def build_report(run_dir: Path) -> Path:
    """Build reports even when some or all Slurm tasks failed."""
    run_dir = Path(run_dir).resolve()
    output = run_dir / "report"
    output.mkdir(parents=True, exist_ok=True)
    config = _read_json(run_dir / "config.json")
    stats = config.get("statistics", {})
    n_boot, seed = int(stats.get("bootstrap_samples", 1000)), int(stats.get("seed", 42))
    main_k = int(config.get("experiment", {}).get("main_k", 8))
    mock = config.get("model", {}).get("backend") == "mock"
    model = config.get("model", {})
    answer_labels = (str(model.get("answer_positive", "left")).lower(),
                     str(model.get("answer_negative", "right")).lower())
    relation = config.get("data", {}).get("relation", "left_right")
    inventory, patches, curves, diagnostics, tasks = load_completed(run_dir)
    inventory.to_csv(output / "task_status.csv", index=False)
    warnings = []
    n_complete = int((inventory.status == "complete").sum()) if len(inventory) else 0
    if n_complete != len(inventory) or not len(inventory):
        warnings.append(f"INCOMPLETE RUN: {n_complete}/{len(inventory)} expected tasks are complete. "
                        "Results below describe only completed tasks and must not be presented as the full experiment.")
    if mock:
        warnings.append("MOCK BACKEND: these outputs test code plumbing with a toy score. They are not Qwen or research results.")
    primary = patches[patches.movement != "both_move"].copy() if not patches.empty else patches.copy()
    controls = patches[patches.movement == "both_move"].copy() if not patches.empty else patches.copy()
    try:
        summary = summarize_patches(primary, n_boot, seed)
    except ValueError as exc:
        warnings.append(f"Patch summary validation failed: {exc}")
        summary = pd.DataFrame(columns=SUMMARY_COLUMNS)
    try:
        paired = paired_against_random(primary, n_boot, seed)
    except ValueError as exc:
        warnings.append(f"Paired baseline validation failed: {exc}")
        paired = pd.DataFrame(columns=SUMMARY_COLUMNS)
    try:
        control_summary = summarize_patches(controls, n_boot, seed)
        control_paired = paired_against_random(controls, n_boot, seed)
    except ValueError as exc:
        warnings.append(f"Translation-control summary validation failed: {exc}")
        control_summary = pd.DataFrame(columns=SUMMARY_COLUMNS)
        control_paired = pd.DataFrame(columns=SUMMARY_COLUMNS)
    valid_ig = primary.copy()
    if not valid_ig.empty:
        if "ig_passed" in valid_ig:
            valid_ig = valid_ig[valid_ig.ig_passed.map(lambda x: x is True or str(x).lower() == "true")]
        else:
            warnings.append("IG validity flags are missing; no valid-IG sensitivity summary is available.")
            valid_ig = valid_ig.iloc[:0]
    try:
        valid_summary = summarize_patches(valid_ig, n_boot, seed)
    except ValueError as exc:
        warnings.append(f"Valid-IG sensitivity summary validation failed: {exc}")
        valid_summary = pd.DataFrame(columns=SUMMARY_COLUMNS)
    complete = _completeness(diagnostics)
    complete_summary = _completeness_summary(complete)
    if len(complete):
        passed = complete.passed.map(lambda x: x is True or str(x).lower() == "true")
        n_failed = int((~passed).sum())
        if n_failed:
            warnings.append(f"{n_failed}/{len(complete)} IG integrals did not meet the configured completeness tolerance. "
                            "Their patch observations are retained and flagged; inspect completeness.csv before drawing conclusions.")
    behavior, raw_behavior = _behavior(curves, diagnostics, n_boot, seed, answer_labels)
    main = summary[summary.k == main_k] if not summary.empty else summary.copy()
    for name, frame in [("summary", summary), ("paired_vs_random", paired), (f"main_k{main_k}", main),
                        ("completeness", complete), ("completeness_summary", complete_summary),
                        ("behavior", behavior), ("behavior_observations", raw_behavior),
                        ("control_summary", control_summary), ("control_paired_vs_random", control_paired),
                        ("sensitivity_valid_ig", valid_summary)]:
        frame.to_csv(output / f"{name}.csv", index=False)
    images = _plot_curves(summary, output, mock)
    correlations = _plot_overview(run_dir, output, tasks, curves, mock, answer_labels)
    correlations.to_csv(output / "role_swap_correlations.csv", index=False)
    try:
        cases = select_intervention_cases(primary, main_k)
    except ValueError as exc:
        warnings.append(f"Intervention case validation failed: {exc}")
        cases = select_intervention_cases(pd.DataFrame(), main_k)
    cases, case_images = _plot_intervention_cases(run_dir, output, tasks, curves, cases, answer_labels, mock)
    cases.to_csv(output / "intervention_cases.csv", index=False)
    warnings.append("Confidence intervals resample object pairs with equal pair weight, separately by dataset and split. "
                    "Pairs sharing object instances/categories are not fully independent; intervals do not establish generalization to unseen categories. "
                    "CIs are unavailable with fewer than two pairs. No multiplicity correction is applied.")
    csvs = sorted(path.name for path in output.glob("*.csv"))
    title = ("MOCK SMOKE TEST — " if mock else "") + "Spatial path attribution report"
    header = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{font:15px/1.55 system-ui,sans-serif;max-width:1250px;margin:36px auto;padding:0 24px;color:#182231;background:#fafbfc}h1,h2{color:#182f4b}h2{margin-top:36px}.warning{padding:14px 18px;border-left:4px solid #c28716;background:#fff6de;margin:12px 0}img{width:100%;background:white;border:1px solid #d9e2ed;border-radius:8px;margin:10px 0}table{border-collapse:collapse;background:white;font-size:12px}td,th{border:1px solid #d9e2ed;padding:6px 9px;text-align:right;white-space:nowrap}th{background:#edf2f8}.table{overflow-x:auto}a{color:#125fa5}code{background:#edf2f8;padding:2px 4px}</style>"""
    parts = [header, f"<title>{html.escape(title)}</title><h1>{html.escape(title)}</h1>",
             f"<p><b>Completed tasks: {n_complete}/{len(inventory)}</b>. Run: <code>{html.escape(run_dir.name)}</code></p>",
             f"<p>Answer score is logit({html.escape(answer_labels[0])}) − logit({html.escape(answer_labels[1])}). "
             f"Relation configuration is <code>{html.escape(str(relation))}</code>.</p>"]
    parts += [f'<div class="warning">{html.escape(message)}</div>' for message in warnings]
    parts.append("<h2>Downloads</h2><p>" + " · ".join(f'<a href="{html.escape(name)}">{html.escape(name)}</a>' for name in csvs) + "</p>")
    parts.append("<h2>Task status</h2><div class=table>" + _table(inventory) + "</div>")
    parts.append("<h2>Sequence and attribution overview</h2><p>Representative example selected deterministically from completed tasks; not selected for correctness.</p><img src=\"overview.png\" alt=\"Sequence overview\">")
    parts.append("<h2>Patch evaluation</h2><p>Primary curves and tables exclude both-object translation controls, which are summarized separately below. No sequence is selected based on correctness or a score sign flip. Directional success means signed score change exceeds the configured numerical tolerance. A positive signed score change moves F in the requested direction. Random draws are averaged per observation before aggregation; every pair has equal weight.</p>")
    parts += [f'<img src="{html.escape(name)}" alt="Patch result curves">' for name in (images or ["curves.png"])]
    parts.append(f"<h2>Main table: k = {main_k}</h2><p>Segment: adjacent frames. Endpoint: first-to-last replacement. Alignment is relative to the complete segment or endpoint score change; <code>all</code> is the unstratified result.</p><div class=table>" + _table(main) + "</div>")
    paired_main = paired[(paired.k == main_k) & (paired.alignment == "all")] if not paired.empty else paired
    parts.append("<h2>Paired difference versus random</h2><p>Each method and random baseline use the same sequence, role, prompt, segment, direction and k. Positive differences favor the method.</p><div class=table>" + _table(paired_main) + "</div>")
    control_main = control_summary[(control_summary.k == main_k) & (control_summary.alignment == "all")] if not control_summary.empty else control_summary
    parts.append("<h2>Both-object translation controls</h2><p>These sequences preserve the tested relative spatial relation and are excluded from primary patch curves and tables. Full summaries and paired differences are in control_summary.csv and control_paired_vs_random.csv.</p><div class=table>" + _table(control_main) + "</div>")
    parts.append("<h2>Behavior and controls</h2><div class=table>" + _table(behavior) + "</div><p>"
                 "The cancellation metric compares the signed sum with absolute contributions after path accumulation. "
                 "The segment_cancellation metric instead sums absolute contributions across all segments and tokens. "
                 "Neither metric alone identifies the cause of an intervention failure.</p>")
    parts.append("<h2>Role swap</h2><p>Spatial rows are post-merger visual token positions. A heatmap indicates where representation changes contribute, not a pixel-level causal localization claim.</p><img src=\"role_swap.png\" alt=\"Role swap\"><div class=table>" + _table(correlations) + "</div>")
    parts.append("<h2>Intervention cases</h2><p>These examples select the weakest and strongest observed IG effects "
                 "at the main token count within each direction, scope, dataset and split. The weakest case can still "
                 "succeed. This outcome-based selection is for diagnosis; every completed observation remains in the "
                 "aggregate tables. Outlined cells show the selected visual-token positions. The CSV records the "
                 "source, target and patched scores and selected token indices.</p><div class=table>" +
                 _table(cases[["case_id", "selection", "dataset", "scope", "direction", "success", "signed_delta"]]) + "</div>")
    parts += [f'<img src="{html.escape(name)}" alt="Token replacement case">' for name in case_images]
    parts.append("<h2>IG numerical checks</h2><p>Inspect per-integral errors, accepted step counts, and retry-inclusive gradient_evaluations. sensitivity_valid_ig.csv repeats the primary summary on observations whose numerical checks passed; the main result retains all completed observations. Failed completeness checks are not evidence that the model has failed spatial reasoning.</p><div class=table>" + _table(complete_summary) + "</div><details><summary>Individual integrals</summary><div class=table>" + _table(complete) + "</div></details>")
    parts.append("<h2>Interpretation limits</h2><p>Token replacement creates hybrid hidden states that need not correspond to real images. Results concern the selected answer contrast, model, object instances and paths. Collages differ from photographs. Compare What’sUp separately; do not pool datasets or select only sign-flipping sequences for the main analysis.</p></html>")
    report_path = output / "report.html"
    report_path.write_text("\n".join(parts), encoding="utf-8")
    metadata = {"expected_tasks": len(inventory), "completed_tasks": n_complete,
                "complete": bool(len(inventory) and n_complete == len(inventory)),
                "mock": mock, "relation": relation, "answer_positive": answer_labels[0],
                "answer_negative": answer_labels[1], "bootstrap_samples": n_boot, "seed": seed, "warnings": warnings}
    (output / "report_status.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return report_path
