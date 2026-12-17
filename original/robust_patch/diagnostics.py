"""Unpatched two-label accuracy and sensitivity to shared source images."""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from html import escape
from math import isfinite
from pathlib import Path
from statistics import fmean

from design import ANSWERS
from protocol import PROMPTS, ROLES


def _natural(tasks, src, test, mode):
    counts = defaultdict(Counter)
    for t in tasks:
        axis = t.rec.axis
        positive, negative, _ = ANSWERS[axis]
        labels = t.rec.task["labels_ab"]
        for prompt in PROMPTS:
            curves = (src if prompt in PROMPTS[:2] else test)[t.key]["curves"][prompt]
            for role in ROLES:
                # Reordering answer choices never reverses the logit subtraction.
                for label, score in zip(labels, curves[role], strict=True):
                    if label is None:
                        continue
                    if label not in (positive, negative) or not isfinite(score):
                        raise ValueError(f"Invalid natural score or label for {t.key}/{prompt}")
                    target = (1 if label == positive else -1) * (1 if role == "ab" else -1)
                    counts[axis, prompt, role].update(n=1, correct=int(score * target > 0),
                                                      ties=int(score == 0))
    for axis in ANSWERS:
        for prompt in PROMPTS:
            ab = counts[axis, prompt, "ab"]
            ba = counts[axis, prompt, "ba"]
            for role, count in (("both", ab + ba), ("ab", ab), ("ba", ba)):
                n = count["n"]
                yield dict(mode=mode, axis=axis, prompt=prompt, role=role, n=n,
                           correct=count["correct"], ties=count["ties"],
                           accuracy=count["correct"] / n if n else None)


def _leave_out(rows, tasks, mode):
    """One deletion removes all trajectories that use either side of that image."""
    assets = defaultdict(set)
    for t in tasks:
        record = t.rec.task
        assets[record["pair_id"]].update(record["source"][side]["image_id"] for side in "ab")
    methods = ("robust", "mean", "random_search")
    values = defaultdict(list)
    for row in rows:
        method = row["method"]
        if method in methods:
            w = min(row[p + "_" + r] for p in PROMPTS[2:] for r in ROLES)
            values[row["pair_id"], method].append(w)
    pairs = sorted(assets)
    means = {(p, m): fmean(values[p, m]) for p in pairs for m in methods}
    for image_id in sorted(set().union(*assets.values())):
        keep = [p for p in pairs if image_id not in assets[p]]
        def avg(m):
            return fmean(means[p, m] for p in keep) if keep else None
        def diff(m):
            return fmean(means[p, "robust"] - means[p, m] for p in keep) if keep else None
        yield dict(mode=mode, image_id=image_id, n_pairs_excluded=len(pairs) - len(keep),
                   n_pairs=len(keep), n_conditions=sum(len(values[p, "robust"]) for p in keep),
                   robust_w=avg("robust"), mean_w=avg("mean"), random_search_w=avg("random_search"),
                   robust_minus_mean=diff("mean"), robust_minus_random_search=diff("random_search"))


def _table(headers, data):
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>"
                   for row in data)
    return f"<div><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def _html(natural, sensitivity, mode):
    axes = {"left_right": "Left/right", "above_below": "Above/below"}
    questions = dict(zip(PROMPTS, ["Source", "Source, reversed options", "Test", "Test, reversed options"]))
    rates = {(x["axis"], x["prompt"], x["role"]): x for x in natural}
    def display(x):
        return f'{x["correct"]}/{x["n"]} ({x["accuracy"]:.1%})' if x["n"] else "—"
    accuracy = _table(["Axis", "Prompt", "AB", "BA", "Combined", "Ties"],
        [(axes[a], questions[p], *(display(rates[a, p, r]) for r in ("ab", "ba", "both")),
          rates[a, p, "both"]["ties"]) for a in axes for p in PROMPTS])
    keys = ("robust_w", "mean_w", "random_search_w", "robust_minus_mean", "robust_minus_random_search")
    leave_out = _table(["Excluded image ID", "Pairs removed", "Pairs left", "Conditions left", "robust", "mean",
                        "random_search", "Δ vs. mean", "Δ vs. random search"],
        [(d["image_id"], d["n_pairs_excluded"], d["n_pairs"], d["n_conditions"],
          *(f"{d[k]:+.4g}" if d[k] is not None else "—" for k in keys)) for d in sensitivity])
    prefix = "Pilot" if mode == "pilot" else "Full run"
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Baseline accuracy and sensitivity checks</title>
<style>body{{font:16px/1.65 system-ui,sans-serif;background:#f6f8f8;color:#17354b;
margin:2rem auto;padding:1rem 4%;max-width:1050px;border-top:5px solid #117565}}
a{{color:#006459}}div{{overflow:auto}}table{{width:100%;border-collapse:collapse;background:white;
font-size:14px;white-space:nowrap;text-align:right;font-variant-numeric:tabular-nums}}
th,td{{padding:9px;border-bottom:1px solid #dbe3e5}}th{{background:#e9f0f0}}
h1{{font-size:1.75rem}}h2{{font-size:1.25rem;margin-top:2rem}}</style></head>
<body><a href="report.html">← Back to main report</a><h1>{prefix} · Baseline accuracy and sensitivity checks</h1>
<h2>Which of the two answers scores higher before intervention?</h2>
<p>We count only frames with unambiguous spatial labels. Swapping object roles reverses the correct label. Reversing the answer order leaves that label unchanged.
Ties count as errors. The combined column counts AB and BA as separate questions. Read this two-choice accuracy on the original images separately from directional success after intervention.</p>
{accuracy}<p><a href="natural.csv">natural.csv</a></p>
<h2>How stable is the primary comparison when we exclude one source image?</h2>
<p>This run uses {len(sensitivity)} source images. For each image we exclude every pair that contains an object cropped from it.
We calculate mean W for each remaining pair and average across pairs with equal weights. Each Δ subtracts the corresponding baseline from robust.
Cells are blank when no pairs remain.</p>{leave_out}
<p>The full experiment draws 10 object pairs from 8 source images and reuses some objects.
Bootstrap intervals by pair are descriptive. They cannot eliminate the correlations due to shared objects.
The retained samples also overlap across rows. Sign reversals and large changes in the differences indicate potential sensitivity to individual images.</p>
<a href="leave_asset_out.csv">leave_asset_out.csv</a></body></html>"""


def make_diagnostics(rows, directory, tasks, src, test, mode):
    """Publish after the main report has verified complete, matched condition rows."""
    natural = list(_natural(tasks, src, test, mode))
    sensitivity = list(_leave_out(rows, tasks, mode))
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("natural", natural), ("leave_asset_out", sensitivity)):
        with (out / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    (out / "diagnostics.html").write_text(_html(natural, sensitivity, mode), encoding="utf-8")
