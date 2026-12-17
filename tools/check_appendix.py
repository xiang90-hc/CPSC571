"""Recompute Tables 6 and 7 and check case-study results in the five-experiment report.

Run from the project root with python tools/check_appendix.py --input reference --out runs/examples
The two greedy scores are read from the candidate search summary.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def write(path, header, data):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(data)


def task_data(task):
    curves = {(r["role"], int(r["frame_index"])): (float(r["score"]), r["label"])
              for r in rows(task / "curves.csv") if r["prompt_id"] == "0"}
    groups = defaultdict(list)
    for r in rows(task / "patches.csv"):
        if r["prompt_id"] != "0" or (r["scope"], r["method"]) == ("endpoint", "path_ig"):
            continue
        sign = {"raise": 1, "lower": -1}[r["direction"]]
        method = {"path_ig": "ig", "endpoint_ig": "ig"}.get(r["method"], r["method"])
        key = (r["role"], sign, int(r["k"]), method, int(r["segment_index"]))
        groups[key].append(sign * float(r["raw_delta"]))

    def d(role, sign, k=8, method="ig", segment=-1):
        key = (role, sign, k, method, segment)
        if len(groups[key]) != (10 if method == "random" else 1):
            raise ValueError(f"Unexpected record count for {task.name} {key}")
        return fmean(groups[key])

    with np.load(task / "attributions.npz", allow_pickle=False) as z:
        ig = {name: z[name].astype(float) for name in z.files}
    return curves, d, ig


def top(scores, k=8):
    if scores.shape != (256,) or not np.isfinite(scores).all():
        raise ValueError("Expected 256 finite scores.")
    return sorted(np.argsort(-scores, kind="stable")[:k].tolist())


def check_examples(ref, out):
    suite = ref / "suite/experiments"
    checks = []

    def check(name, actual, expected, digits=3):
        ok = (round(float(actual), digits) == expected if isinstance(expected, float)
              else actual == expected)
        checks.append((name, actual, expected, bool(ok)))

    # Appendix A. Both copies start with frame zero.
    bowl, = (suite / "coco_left_right/tasks").glob("*bowl-*_vase-*-a_move")
    curves, d, ig = task_data(bowl)
    f0 = curves["ab", 0][0]
    for t, expected in [(0, 4.609), (1, 4.435), (8, -4.329)]:
        check(f"A.frame_{t}", curves["ab", t][0], expected)
    small = top(ig["p0_ab_segments"][0])
    large = top(ig["p0_ab_endpoint"])
    check("A.small_left_half", sum(i % 16 < 8 for i in small), 8)
    check("A.large_right_half", sum(i % 16 >= 8 for i in large), 5)
    check("A.overlap", len(set(small) & set(large)), 0)
    for segment, sign, k, effect, after in [(0, 1, 8, .750, 5.359), (-1, 1, 8, -.681, 3.927),
                                           (-1, -1, 8, 1.458, 3.151), (-1, -1, 32, None, .063)]:
        name = f"A.source_{1 if segment == 0 else 8}.sign_{sign}.k_{k}"
        value = d("ab", sign, k, segment=segment)
        if effect is not None:
            check(name + ".effect", value, effect)
        check(name + ".final", f0 + sign * value, after)

    # Appendix B. The target here is the label on photo 2, not its prediction.
    table6, label_effects, same2, max_left = [], [], [], []
    same8 = already = eligible = flips = changed = reproduced = 0
    flips_per_pair = Counter()
    for task in sorted((suite / "whatsup_left_right/tasks").glob("*whatsup-*")):
        curves, d, ig = task_data(task)
        sets, effects, pair_flips = [], [], 0
        for role in ("ab", "ba"):
            start = curves[role, 0][0]
            source, label = curves[role, 1]
            sign = {"left": 1, "right": -1}[label]
            v = sign * ig[f"p0_{role}_endpoint"]
            sets.append((top(v, 2), top(v)))
            effects.append(d(role, sign, 2))
            max_left.append((d(role, 1), task.name, role))
            value = d(role, sign)
            label_effects.append(value)
            already += sign * start > 0
            eligible += sign * start < 0
            pair_flips += sign * start < 0 < sign * start + value
            if start * source < 0:
                changed += 1
                s = 1 if source > 0 else -1
                reproduced += s * start + d(role, s) > 0
        flips += pair_flips
        flips_per_pair[pair_flips] += 1
        if sets[0][0] == sets[1][0]:
            same2.append(min(effects) > .1)
        same8 += sets[0][1] == sets[1][1]
        if task.name.endswith("B-cup_spoon"):
            for i in (0, 1):
                check(f"B.cup_spoon.positions_{i}", sets[i][0], [121, 132])
                check(f"B.cup_spoon.d_{i}", effects[i], [2.395, -.027][i])
        if not task.name.endswith("B-bowl_flower"):
            continue
        check("B.overlap_k8", len(set(sets[0][1]) & set(sets[1][1])), 5)
        for i, (role, obj, sign) in enumerate([("ab", "Bowl", -1), ("ba", "Flower", 1)]):
            start = curves[role, 0][0]
            check(f"B.{obj}.initial", start, [4.310, -3.190][i])
            check(f"B.{obj}.source", curves[role, 1][0], [-3.336, 6.065][i])
            check(f"B.{obj}.positions_k2", sets[i][0], [137, 148])
            scores = {k: start + sign * d(role, sign, k) for k in (1, 2, 4, 8, 16, 32)}
            check(f"B.{obj}.first_flip", min((k for k, v in scores.items() if start*v < 0), default=0), [32, 4][i])
            for k, expected in [{2: 2.575, 16: .649, 32: -.347}, {2: -1.550, 4: .200}][i].items():
                check(f"B.{obj}.F_k{k}", scores[k], expected)
            greedy, = (r for r in rows(ref / "candidate/report/cases.csv")
                       if r["task_id"] == task.name and r["role"] == role and r["method"] == "endpoint16"
                       and r["direction"] == ("raise" if sign == 1 else "lower"))
            check(f"B.{obj}.archived_greedy", float(greedy["signed_delta"]), [3.602, 4.480][i])
        for role, obj, sign in [("ba", "Flower", 1), ("ab", "Bowl", -1), ("ba", "Flower", -1), ("ab", "Bowl", 1)]:
            vals = [d(role, sign, method=m) for m in ("random", "grad_x_delta", "ig")]
            after = curves[role, 0][0] + sign * vals[-1]
            table6.append([obj, "left" if sign == 1 else "right", *vals, after,
                           "left" if after > 0 else "right" if after < 0 else "tie"])
    for name, val, expected in [
        ("max_left", max(max_left)[1:], ("0032_whatsup-B-bowl_flower", "ba")),
        ("shared_k2", len(same2), 9), ("shared_k2_both_d_gt_0.1", sum(same2), 7),
        ("shared_k8", same8, 0), ("positive", sum(x > 0 for x in label_effects), 100),
        ("d_gt_0.1", sum(x > .1 for x in label_effects), 98), ("already", already, 23),
        ("eligible", eligible, 77), ("flips", flips, 28), ("pair_flips", dict(flips_per_pair), {0: 23, 1: 26, 2: 1}),
        ("model_changes", changed, 75), ("reproduced", reproduced, 28)]:
        check("B." + name, val, expected)
    h6 = "Object Goal Random Grad_x_DeltaH Endpoint_IG Final_F Answer".split()
    write(out / "table6.csv", h6, table6)
    targets6 = [(.325, .284, 4.006, .816, "left"), (.495, 2.205, 3.331, .978, "left"),
                (-.325, -2.224, .124, -3.314, "right"), (-.495, -2.965, .122, 4.432, "left")]
    for row, targets in zip(table6, targets6, strict=True):
        for heading, value, expected in zip(h6[2:], row[2:], targets, strict=True):
            check(f"Table6.{row[0]}.{row[1]}.{heading}", value, expected)

    # Appendix C. Rank from the two IG arrays, select on original prompts only.
    bear, = (suite / "coco_above_below/tasks").glob("*teddy-bear-*_vase-*-a_move-above_below")
    curves, d, ig = task_data(bear)
    for frame, ab, ba in [(0, 3.90, .18), (2, 2.57, .67), (4, 1.19, .85), (7, -.48, 4.34), (8, -1.61, 3.84)]:
        for role, val in (("ab", ab), ("ba", ba)):
            check(f"Figure7.frame_{frame}.{role}", curves[role, frame][0], val, 2)
    check("C.bear_random", d("ab", -1, method="random", segment=7), .072)
    check("C.bear_gradient", d("ab", -1, method="grad_x_delta", segment=7), .419)
    check("C.bear_raise", d("ab", 1, segment=7), .325)
    check("C.bear_raise_after", curves["ab", 7][0] + d("ab", 1, segment=7), -.157)
    file = f"above_below_{bear.name}.json"
    swaps = json.loads((ref / "role_swap/work/full/tasks" / file).read_text(encoding="utf-8"))["content"]["rows"]
    for start, method, f, g in [(7, "segment_ig", -1.384, 4.109), (0, "endpoint_ig", 2.440, .567)]:
        rec, = (r for r in swaps if r["source_role"] == "ab" and r["source_direction"] == "lower"
                and r["method"] == method and r["start"] == start and r["end"] == 8)
        check(f"C.bear_after_{start}", rec["source_f0"] + rec["source_raw"], f)
        check(f"C.vase_reuse_{start}", rec["target_f0"] + rec["cross_raw"], g)
        if start == 7:
            check("C.vase_reselect", rec["target_f0"] + rec["same_raw"], 4.452)

    def checkpoint(folder):
        doc = json.loads((ref / "robust_patch/work/full" / folder / file).read_text(encoding="utf-8"))["payload"]
        stage = doc["stage"]
        base = np.array([doc["curves"][order][role][7] for order in (stage, stage + "_rev") for role in ("ab", "ba")])

        def effects(mask):
            patched = np.array(doc["scores"][mask])
            return (patched - base) * [-1, 1, -1, 1], int(sum(base * patched < 0))
        return effects

    original = checkpoint("source")
    a, b = ig["p0_ab_segments"][7], ig["p0_ba_segments"][7]
    pool = {}
    for j in range(8, -1, -1):
        key = "7:" + ",".join(map(str, top(-j * a + (8 - j) * b)))
        pool.setdefault(key, []).append(j)
    check("C.candidates", len(pool), 7)
    candidates = {key: original(key)[0] for key in pool}
    choices = [next(iter(pool)), next(k for k in pool if 0 in pool[k]),
               max(pool, key=lambda k: np.mean(candidates[k])), max(pool, key=lambda k: min(candidates[k]))]
    test = checkpoint("tasks")
    h7 = ["Positions"] + [f"{p}_{r}" for p in ("Orig", "Orig_rev", "New", "New_rev") for r in ("Bear", "Vase")]
    table7, masks = [], []
    for name, key in zip(["Bear only", "Vase only", "Mean", "Robust"], choices):
        held, n_flips = test(key)
        table7.append([name, *candidates[key], *held])
        masks.append([name, [i / 8 for i in pool[key]], list(map(int, key[2:].split(",")))])
        check("C." + name + ".successes", int(sum(held > .1)), 4 if name in ("Mean", "Robust") else 2)
        if name in ("Mean", "Robust"):
            check("C." + name + ".heldout_flips", n_flips, 0)
            check("C." + name + ".lambda", pool[key], [3] if name == "Mean" else [2])
            check("C." + name + ".mean", np.mean(held), .495 if name == "Mean" else .371)
            check("C." + name + ".min", min(held), .172 if name == "Mean" else .199)
    check("C.single_overlap", len(set(masks[0][-1]) & set(masks[1][-1])), 1)
    check("C.Mean_only", sorted(set(masks[2][-1]) - set(masks[3][-1])), [166])
    check("C.Robust_only", sorted(set(masks[3][-1]) - set(masks[2][-1])), [171])
    write(out / "table7.csv", h7, table7)
    write(out / "figure8_positions.csv", ["Selection", "Lambda", "Zero_based_indices"], masks)
    targets7 = [(.902, -.236, .706, -.126, 1.403, -.189, 1.249, -.014),
                (.090, .107, .041, .076, .238, .013, .168, .063),
                (.546, .156, .431, .224, .736, .172, .798, .274),
                (.379, .249, .320, .197, .501, .199, .585, .199)]
    for row, targets in zip(table7, targets7, strict=True):
        for heading, value, expected in zip(h7[1:], row[1:], targets, strict=True):
            check(f"Table7.{row[0]}.{heading}", value, expected)
    write(out / "appendix_checks.csv", ["Metric", "Computed", "In_report", "Match"], checks)
    failures = [r for r in checks if not r[-1]]
    print(f"Appendix checks: {len(checks) - len(failures)}/{len(checks)} passed")
    for metric, value, expected, _ in failures:
        print(f"Mismatch in {metric}: computed {value}, expected {expected}")
    return int(bool(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("reference"), help="Folder with suite, candidate, role_swap and robust_patch")
    parser.add_argument("--out", type=Path, default=Path("runs/examples"))
    parser.add_argument("--allow-differences", action="store_true", help="Record differences and exit normally")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    status = check_examples(args.input, args.out)
    raise SystemExit(0 if args.allow_differences else status)
