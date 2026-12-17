"""Offline paired analysis of the frozen reference-first evaluation.

Each row contains exactly one mask, including Monte Carlo or uniform policy draws.
First score each mask, average draws within a condition, average conditions within
an object pair, then average pairs. No bootstrap ever resamples individual draws.
"""
from __future__ import annotations

import csv
from html import escape
from pathlib import Path

import numpy as np

from protocol import METHODS, PRIMARY, PROMPTS, ROLES, SAMPLES, SEED, THRESHOLDS


NAMES = tuple(METHODS)
REPEATS = np.array([{"uniform": 2, "random": 10}.get(m, 1) for m in NAMES])
STARTS = np.cumsum(REPEATS) - REPEATS
SCOPES = {"test4": ("test", "test_rev"), "source4": ("source", "source_rev"),
          **{p: (p,) for p in PROMPTS}}
METRICS = ("worst_signed", "positive_part", "negative_shortfall", "mean_signed", "joint_success")
# First entry is the sole primary comparison. Each difference is left minus right.
COMPARISONS = [PRIMARY] + [(PRIMARY[0], m) for m in NAMES if m not in PRIMARY] + [
    ("measured_two", "max_min"), ("max_min", "grad_max_min"),
    ("ig_joint", "grad_joint"), ("max_min", "sum_ig"), ("random_search", "random"),
]
AXES = ("left_right", "above_below")
ALIGNMENTS = ("with", "against", "mixed", "flat")


def _collect(rows, mode):
    """One dense array per run, with named method slots and no implicit imputation."""
    n, k = {"pilot": (32, 1), "full": (640, 10)}[mode]
    slots = {(m, r): offset + r for m, offset, reps in zip(NAMES, STARTS, REPEATS)
             for r in range(reps)}
    effects = np.full((n, len(slots), len(PROMPTS), len(ROLES)), np.nan)
    cols = ("pair_id", "axis", "both_valid", "movement", "end", *(p + "_align" for p in PROMPTS))
    conditions, metadata = {}, []
    for row in rows:
        key = row["axis"], row["task_id"], row["start"], row["ABgoal"]
        i = conditions.setdefault(key, len(conditions))
        meta = tuple(row[c] for c in cols)
        if i == len(metadata):
            if (i >= n or row["axis"] not in AXES or type(row["both_valid"]) is not bool
                    or not all(row[p + "_align"] in ALIGNMENTS for p in PROMPTS)):
                raise ValueError(f"Invalid condition {key}")
            metadata.append(meta)
        if meta != metadata[i]:
            raise ValueError(f"Inconsistent metadata for {key}")
        slot = row["method"], row["repeat"]
        if slot not in slots or not np.isnan(effects[i, slots[slot], 0, 0]):
            raise ValueError(f"Unknown or duplicate method/repeat {slot} for {key}")
        values = [[row[f"{p}_{r}"] for r in ROLES] for p in PROMPTS]
        effects[i, slots[slot]] = values
        if not np.isfinite(effects[i, slots[slot]]).all():
            raise ValueError(f"Non-finite effect for {key} {slot}")
    if not np.isfinite(effects).all():
        raise ValueError(f"Incomplete {mode} run. Expected {n} conditions × {len(slots)} rows")
    meta = {name: np.array(vals) for name, vals in zip(cols, zip(*metadata))}
    ids, counts = np.unique(meta["pair_id"], return_counts=True)
    if len(ids) != k or not (counts == n // k).all():
        raise ValueError(f"Expected {k} pairs × {n // k} conditions")
    return effects, meta, ids


def _score(effects, prompts):
    """Return condition × method × [W, P, N, mean, Pr(W>t) for each t]."""
    selected = effects[:, :, [PROMPTS.index(p) for p in prompts], :]
    w = selected.min(axis=(2, 3))
    raw = np.stack([w, np.maximum(w, 0), np.maximum(-w, 0), selected.mean(axis=(2, 3)),
                    *(w > t for t in THRESHOLDS)], axis=2)
    return np.add.reduceat(raw, STARTS, axis=1) / REPEATS[None, :, None]


def _bootstrap(pairs):
    """Draw paired resamples once. Reuse the same resampled pairs across methods."""
    if len(pairs) < 2:
        return None
    draws = np.random.default_rng(SEED).integers(len(pairs), size=(SAMPLES, len(pairs)))
    counts = np.stack([(draws == i).sum(axis=1) for i in range(len(pairs))], axis=1)
    return np.einsum("sp,pmk->smk", counts, pairs) / len(pairs)


def _interval(draws):
    if draws is None:
        return None
    return np.quantile(draws, [.025, .975], axis=0)


def _metrics(point, ci=None, intervals=False):
    row = dict(zip(METRICS, point))
    if intervals:
        for i, name in enumerate(METRICS):
            row[name + "_lo"] = ci[0, i] if ci is not None else None
            row[name + "_hi"] = ci[1, i] if ci is not None else None
    return row


def _test4(pairs, ids, counts, mode):
    ci = _interval(_bootstrap(pairs))
    differences = np.stack([pairs[:, NAMES.index(left), :len(METRICS)]
                            - pairs[:, NAMES.index(right), :len(METRICS)]
                            for left, right in COMPARISONS], axis=1)
    diff_ci = _interval(_bootstrap(differences))
    info = dict(mode=mode, scope="test4", n_pairs=len(ids), n_conditions=sum(counts))
    main, by_pair, contrasts = [], [], []
    for i, method in enumerate(NAMES):
        main.append(dict(**info, method=method, repeats=REPEATS[i],
                         **_metrics(pairs[:, i].mean(axis=0), None if ci is None else ci[:, i], True)))
        for j, pair_id in enumerate(ids):
            by_pair.append(dict(mode=mode, scope="test4", pair_id=pair_id, n_conditions=counts[j],
                                method=method, **_metrics(pairs[j, i])))
    for i, (left, right) in enumerate(COMPARISONS):
        diff = differences[:, i]
        bounds = None if diff_ci is None else diff_ci[:, i]
        primary = (left, right) == PRIMARY
        decision = None if not primary or bounds is None else bool(bounds[0, 0] > 0)
        contrasts.append(dict(**info, left=left, right=right, primary=primary,
                              hindsight="oracle" in (left, right), primary_pass=decision,
                              pairs_win=(diff[:, 0] > 0).sum(), pairs_tie=(diff[:, 0] == 0).sum(),
                              pairs_loss=(diff[:, 0] < 0).sum(),
                              **_metrics(diff.mean(axis=0), bounds, True)))
    return main, by_pair, contrasts, ci


def _breakdown(effects, meta, ids, mode, ci):
    """Post-stratify inside each pair. Keep empty cells and their zero denominators."""
    strata, thresholds = [], []
    all_rows = np.ones(len(effects), dtype=bool)
    pair_masks = [meta["pair_id"] == ident for ident in ids]
    for scope, prompts in SCOPES.items():
        scores = _score(effects, prompts)
        labels = ("all", *ALIGNMENTS) if len(prompts) == 1 else ("all",)
        for axis in ("all", *AXES):
            in_axis = all_rows if axis == "all" else meta["axis"] == axis
            for valid in ("all", "true", "false"):
                base = in_axis if valid == "all" else in_axis & (meta["both_valid"] == (valid == "true"))
                for align in labels:
                    take = base if align == "all" else base & (meta[scope + "_align"] == align)
                    masks = [mask & take for mask in pair_masks]
                    means = [scores[mask].mean(axis=0) for mask in masks if mask.any()]
                    point = np.mean(means, axis=0) if means else None
                    info = dict(mode=mode, scope=scope, axis=axis, both_valid=valid,
                                n_pairs=len(means), n_conditions=int(take.sum()))
                    bounds = ci if (scope, axis, valid) == ("test4", "all", "all") else None
                    for i, method in enumerate(NAMES):
                        metrics = _metrics(point[i] if means else [None] * len(METRICS))
                        strata.append(dict(**info, alignment=align, method=method, **metrics))
                        if align == "all":
                            for j, t in enumerate(THRESHOLDS, start=len(METRICS) - 1):
                                thresholds.append(dict(**info, method=method, threshold=t,
                                    joint_success=point[i, j] if means else None,
                                    joint_success_lo=bounds[0, i, j] if bounds is not None else None,
                                    joint_success_hi=bounds[1, i, j] if bounds is not None else None))
    return strata, thresholds


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_report(rows, directory, mode):
    """Write a complete report to the caller's staging directory."""
    effects, meta, ids = _collect(rows, mode)
    test = _score(effects, SCOPES["test4"])
    groups = [test[meta["pair_id"] == pair] for pair in ids]
    pairs = np.stack([x.mean(axis=0) for x in groups])
    main, by_pair, contrasts, ci = _test4(pairs, ids, [len(g) for g in groups], mode)
    strata, thresholds = _breakdown(effects, meta, ids, mode, ci)
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in (("main", main), ("by_pair", by_pair), ("contrasts", contrasts),
                        ("strata", strata), ("thresholds", thresholds)):
        _write_csv(out / f"{name}.csv", table)
    html = _html(mode, main, by_pair, contrasts, thresholds, strata)
    (out / "report.html").write_text(html, encoding="utf-8")


def _table(headers, body):
    head = "".join(f'<th scope="col">{h}</th>' for h in headers)
    rows = "".join(f'<tr><th scope="row">{name}</th>' +
                   "".join(f"<td>{v}</td>" for v in values) + "</tr>" for name, *values in body)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>'


def _ci_text(row, field="worst_signed"):
    low, high = row[field + "_lo"], row[field + "_hi"]
    return "—" if low is None else f"[{low:+.4g}, {high:+.4g}]"


def _reading(r):
    if r["primary_pass"] is None:
        return "The pilot covers only one object pair, so we cannot estimate uncertainty across pairs."
    if not r["primary_pass"]:
        return "The lower bound does not exceed zero. The data establish neither superiority under the prespecified criterion nor equivalence of the two rules."
    if r["positive_part"] <= 0:
        return "The comparison meets the prespecified criterion. The mean positive component did not increase. The gain in W comes from a smaller negative shortfall."
    if r["negative_shortfall"] < 0:
        return "The comparison meets the prespecified criterion. The mean positive component increased and the negative shortfall decreased."
    return "The comparison meets the prespecified criterion. The mean positive component increased without a reduction in the negative shortfall."


_STYLE = """
*{box-sizing:border-box}body{max-width:1110px;background:#f6f8f8;margin:auto;padding:28px 4%;
font:16px/1.65 system-ui,sans-serif;color:#172d40}
header{border-top:5px solid #117565;padding-top:20px}a{color:#006459;text-underline-offset:4px}
aside{font-size:14px;color:#4c6573}h1,h2{line-height:1.35;letter-spacing:-.025em;margin:.4em 0}
h1{font-size:clamp(1.65rem,4vw,2.25rem)}h2{font-size:1.25rem;margin-top:2em}
p{margin:.7em 0}section{background:#17354b;color:#fff;border-radius:14px;padding:24px;margin-top:22px}
strong{display:block;font-size:1.85rem;line-height:1.25}section div{color:#ace1d8}section p{margin-bottom:0}
.scroll{overflow:auto;border:1px solid #dbe3e5;border-radius:10px;margin:12px 0;background:white}
table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap;font-size:14px;
font-variant-numeric:tabular-nums}th,td{padding:9px 13px;border-bottom:1px solid #e8edee}
thead th{background:#e9f0f0}th:first-child{text-align:left}tbody tr:hover{background:#f2f8f8}
b,summary{color:#066859}summary{cursor:pointer;padding:8px 0}small{color:#5d7482}
footer{border-top:1px solid #cad6d9;margin-top:32px;padding:16px 0}footer a{display:inline-block;margin-right:14px}
.bar{display:inline-block;position:relative;width:170px;height:11px;background:#e8eded;
vertical-align:middle}.bar:before{position:absolute;left:50%;content:'';height:100%;border-left:1px solid #7b8e96}
.bar i{height:100%;position:absolute;top:0} @media print{body{font-size:12px;padding:0;background:white}
.scroll{overflow:visible}table{font-size:9px}td,th{padding:4px}section,section div{color:#172d40}}
"""


def _html(mode, main, by_pair, contrasts, thresholds, strata):
    r = contrasts[0]
    run = "Full run" if mode == "full" else "Pilot"
    methods = _table(["Selection rule", "W", "95% interval", "Positive P", "Shortfall N", "Four-question mean", "Joint success"],
        [(f'{METHODS[x["method"]]} <small>{x["method"]}</small>', f'{x["worst_signed"]:+.4f}',
          _ci_text(x), f'{x["positive_part"]:.4f}', f'{x["negative_shortfall"]:.4f}',
          f'{x["mean_signed"]:+.4f}', f'{x["joint_success"]:.1%}') for x in main])
    comparisons = _table(["Left minus right", "ΔW", "95% interval", "ΔP", "ΔN", "Δ success rate", "Wins / ties / losses"],
        [(f'{x["left"]} − {x["right"]}', f'{x["worst_signed"]:+.4g}', _ci_text(x),
          f'{x["positive_part"]:+.4g}', f'{x["negative_shortfall"]:+.4g}',
          f'{100*x["joint_success"]:+.2f} pp', f'{x["pairs_win"]} / {x["pairs_tie"]} / {x["pairs_loss"]}')
         for x in contrasts])
    paired = {(x["pair_id"], x["method"]): x["worst_signed"] for x in by_pair}
    data = [(p, paired[p, PRIMARY[0]], paired[p, PRIMARY[1]]) for p, m in paired if m == PRIMARY[0]]
    scale = max(abs(a - b) for _, a, b in data) or 1
    def bar(d):
        start = "left:50%;background:#137c70" if d >= 0 else "right:50%;background:#ba613d"
        return f'<span class="bar"><i style="{start};width:{50*abs(d)/scale:.2f}%"></i></span>'
    pair_table = _table(["Object pair", "robust", "mean", "ΔW", "← mean better · robust better →"],
        [(escape(str(p)), f"{a:+.4f}", f"{b:+.4f}", f"{a-b:+.4g}", bar(a-b)) for p, a, b in data])
    rates = {(x["method"], x["threshold"]): x["joint_success"] for x in thresholds
             if x["scope"] == "test4" and x["axis"] == x["both_valid"] == "all"}
    sweep = _table(["Rule", *(f"&gt; {t:g}" for t in THRESHOLDS)],
        [(m, *(f"{rates[m,t]:.1%}" for t in THRESHOLDS)) for m in NAMES])
    prompts = _table(["Scope", "Rule", "Minimum", "Mean", "Joint success"],
        [(x["scope"], x["method"], f'{x["worst_signed"]:+.4f}',
          f'{x["mean_signed"]:+.4f}', f'{x["joint_success"]:.1%}') for x in strata
         if x["axis"] == x["alignment"] == x["both_valid"] == "all" and x["method"] in PRIMARY])
    links = " ".join(f'<a href="{f}.csv">{f}.csv</a>' for f in
                     ("main", "contrasts", "by_pair", "thresholds", "strata"))
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Visual interventions across question templates</title><style>{_STYLE}</style></head><body>
<header><aside>Visual interventions / {run} / {r['n_pairs']} object pairs / {r['n_conditions']} conditions</aside>
<h1>Does maximizing the weakest effect help when the question changes?</h1>
<p>Both rules select eight visual positions from the same IG candidate pool. The robust rule maximizes the minimum of four source effects. The mean rule maximizes their average.
We then fix the positions, name the reference object first and test all four combinations of object roles and answer orders.</p>
<a href="cases.html">Interventions and prompts by case ↗</a> · <a href="diagnostics.html">Baseline accuracy and sensitivity to source images ↗</a> · <a href="#csv">Download data ↓</a></header>
<section><div>Primary comparison · Difference in mean test W · robust − mean</div>
<strong>{r['worst_signed']:+.5g}</strong>
<div>Paired 95% interval {_ci_text(r)} / By object pair · {r['pairs_win']} wins, {r['pairs_tie']} ties, {r['pairs_loss']} losses</div>
<p>{_reading(r)}</p></section>
<h2>Direction and magnitude of the effect</h2>
<p>Changes in the logit difference count as positive when they move toward the target and negative otherwise. In each condition, <b>W</b> is the smallest of the four signed changes.
<b>W = P − N</b>, where P = max(W, 0) and N = max(−W, 0). Here ΔP = {r['positive_part']:+.4g} and ΔN = {r['negative_shortfall']:+.4g}.
Both averages include zeros. A decrease in N means a smaller negative shortfall. Success requires all four effects to exceed {THRESHOLDS[0]:g} strictly.
The joint success rate measures directional consistency. Answer accuracy is evaluated separately.</p>
{methods}
<aside>uniform gives the expected outcome of choosing either IG set with equal probability. random averages 10 independent draws.
random_search and robust evaluate the same number of candidates in each condition, although the costs of generating them differ.
matched_search permutes positions within bins of feature change and preserves the size of intersections between candidates.<br>
oracle selects after testing and gives a post hoc upper bound on W within the current IG pool.</aside>
<h2>Primary comparison by object pair</h2>{pair_table}
<p>We calculate the minimum and success indicator for each selection before averaging repeats within a condition. We then weight conditions equally within each object pair and give each pair equal weight.
We resample both axes, all trajectories and all adjacent frames for each object pair together. The paired bootstrap uses {SAMPLES:,} draws and seed {SEED}.
The bounds are the 2.5th and 97.5th percentiles. We omit the interval when there is only one pair.</p>
<aside>The prespecified criterion requires the lower bound of the primary ΔW interval to exceed zero. The interval describes variation among the observed pairs.
It excludes uncertainty from new models, new templates and additional random draws. We reuse the same images to test transfer across question templates.</aside>
<h2>Controls and sensitivity analyses</h2>
<p>First compare robust with random_search and matched_search. Then compare measured_two with max_min, and IG with Gradient × Δ.
Secondary comparisons are exploratory and use no correction for multiple testing. The unit pp means percentage points.</p>
<details open><summary>Paired differences and outcomes by object pair</summary>{comparisons}</details>
<details><summary>Joint success across four questions at different thresholds</summary>{sweep}</details>
<details><summary>Source prompts, test prompts and reversed answer orders</summary>
<p>Both source and test cover two object roles. The suffix _rev indicates reversed answer order, and 4 combines the two answer orders. Source prompts inform selection.</p>{prompts}</details>
<footer id="csv">{links}
<p>strata groups observations by axis, the original IG completeness flag and alignment of the full-frame change with the target for each prompt.
n_conditions and n_pairs give denominators. Empty groups have blank estimates. thresholds lists the threshold sweep for each scope. Only the overall test4 results include intervals.</p>
<a href="cases.html">View examples ↗</a></footer></body></html>"""
