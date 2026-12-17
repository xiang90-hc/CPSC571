"""CPU-only replay of the role-swap and frozen-order archives.

Run "python retrospective.py" to print JSON. This is an exploratory comparison
of the two existing sets only. No new questions or new image features are used.
"""
from __future__ import annotations

import json
from math import isfinite

import numpy as np

import study
from protocol import SAMPLES, SEED, THRESHOLDS


METRICS = ("worst_signed", "positive_part", "negative_shortfall", "mean_signed",
           "success_rate_gt_0.001", "success_rate_gt_0.20")


def _effects(row, prefix=""):
    """For each mask, the two effects are already oriented to the AB and BA goals."""
    aa, ab, ba, bb = (row[prefix + k] for k in ("aa", "ab", "ba", "bb"))
    if not all(map(isfinite, (aa, ab, ba, bb))):
        raise ValueError("Non-finite archived effect")
    return {"ab": (aa, ab), "ba": (ba, bb)}


def _choose(original):
    """Select by two original-order measurements only. Both ties favor K_AB."""
    return tuple(max(("ab", "ba"), key=lambda k: criterion(original[k]))
                 for criterion in (min, sum))


def _metrics(effects):
    weakest = min(effects)
    return (weakest, max(0, weakest), max(0, -weakest), sum(effects) / 2,
            weakest > 0.001, weakest > 0.20)


def _summary(scores):
    result = dict(zip(METRICS[:4], scores.mean(axis=0)[:4].tolist()))
    result["success_count_gt_0.001"] = int(scores[:, 4].sum())
    result["success_count_gt_0.20"] = int(scores[:, 5].sum())
    return result


def _paired(scores, pairs):
    """Use one paired difference per object pair, resampled jointly for every metric."""
    diff = scores[:, 0] - scores[:, 1]
    clustered = np.stack([diff[pairs == p].mean(axis=0) for p in np.unique(pairs)])
    n = len(clustered)
    draws = np.random.default_rng(SEED).integers(n, size=(SAMPLES, n))
    lo, hi = np.quantile(clustered[draws].mean(axis=1), [.025, .975], axis=0)
    return {name: {"estimate": float(point), "ci95": [float(low), float(high)]}
            for name, point, low, high in zip(METRICS, clustered.mean(axis=0), lo, hi)}


def reproduce(tasks):
    """The first four columns replay the two IG rules and the last two use source measurements."""
    conditions = {}
    for t in tasks:
        for plan, old, rev in zip(t.rec.plan, t.rec.original, t.reversed_rows, strict=True):
            key = (plan["pair_id"], plan["axis"], plan["task_id"], plan["start"], plan["ABgoal"])
            if key in conditions:
                raise ValueError(f"Duplicate condition {key}")
            original = _effects(old, "orig_")
            predicted = (plan["min_pick"], plan["sum_pick"])
            measured = _choose(original)
            reversed_order = _effects(rev)
            conditions[key] = ([_metrics(original[k]) for k in predicted]
                               + [_metrics(reversed_order[k]) for k in predicted + measured])

    keys = sorted(conditions)
    pairs = np.array([k[0] for k in keys])
    ids, counts = np.unique(pairs, return_counts=True)
    if len(ids) != 10 or not (counts == 64).all():
        raise ValueError("Expected 10 object pairs with 64 conditions each")
    scores = np.array([conditions[k] for k in keys], dtype=np.float64)
    return {
        "n_conditions": len(keys), "n_object_pairs": len(ids),
        "reversed_threshold_counts": [
            {"threshold":h,**dict(zip(("max_min","sum_ig","measured_min","measured_mean"),
                                       (scores[:,2:,0]>h).sum(axis=0).tolist(),strict=True))}
            for h in THRESHOLDS],
        "predicted_ig": {
            "original": {"max_min": _summary(scores[:, 0]), "sum_ig": _summary(scores[:, 1])},
            "reversed": {"max_min": _summary(scores[:, 2]), "sum_ig": _summary(scores[:, 3])},
        },
        "posthoc_measured_two": {
            "selection": "original order, AB mask on ties",
            "reversed": {"minimum": _summary(scores[:, 4]), "mean": _summary(scores[:, 5])},
            "paired_bootstrap": {
                "unit": "object pair", "samples": SAMPLES, "seed": SEED,
                "interval": "percentile", "reversed_minimum_minus_mean": _paired(scores[:, 4:6], pairs),
            },
        },
    }


if __name__ == "__main__":
    print(json.dumps(reproduce(study.load()), indent=2, allow_nan=False))
