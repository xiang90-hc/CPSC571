"""Offline paired inference for the frozen, two-candidate option-order experiment."""
from __future__ import annotations

import csv
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
from html import escape
from pathlib import Path

import numpy as np

TOL = 0.001
SAMPLES = 20_000
SEED = 4710
ORDERS = {"reversed": "Reversed order", "original": "Original order"}
AXES = {"all": "Pooled", "left_right": "Left/right", "above_below": "Above/below"}
ALIGN = {"all": "All", "with": "Both aligned", "against": "Both opposed", "mixed": "Mixed", "flat": "Both flat"}
METHODS = {"frozen_ab": "Fixed AB", "frozen_ba": "Fixed BA", "uniform": "Uniform",
           "sum_ig": "Sum IG", "max_min": "Max-Min IG", "oracle": "Oracle · upper bound in hindsight"}
METRICS = ("joint_success", "worst_signed", "mean_signed", "source_success", "cross_success")
COMPARISONS = (("max_min", "sum_ig"), ("max_min", "uniform"), ("oracle", "max_min"))


def candidate_metrics(a, b):
    """First argument is the mask supplier, second the other role. Both are oriented."""
    a, b = float(a), float(b)
    if not np.isfinite([a, b]).all():
        raise ValueError("Non-finite intervention effect")
    return np.array([float(min(a, b) > TOL), min(a, b), (a + b) / 2, float(a > TOL), float(b > TOL)])


def metrics(row, order):
    if order not in ORDERS:
        raise ValueError(f"Unknown order {order}")
    prefix = "orig_" if order == "original" else ""
    a = candidate_metrics(row[prefix + "aa"], row[prefix + "ab"])
    b = candidate_metrics(row[prefix + "bb"], row[prefix + "ba"])
    options = {"ab": a, "ba": b}
    # Uniform is the exact expectation over two whole masks, not a blended patch.
    return {"frozen_ab": a, "frozen_ba": b, "uniform": (a + b) / 2,
            "sum_ig": options[row["sum_pick"]], "max_min": options[row["min_pick"]],
            "oracle": a if a[1] >= b[1] else b}


@lru_cache(maxsize=10)
def _draw_weights(n):
    # One draw resamples n whole object pairs. Reuse it across every method and contrast.
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, n, size=(SAMPLES, n))
    return np.column_stack([(draws == i).sum(axis=1) for i in range(n)]) / n


def _estimates(matrix):
    """First axis indexes object pairs, second indexes methods or contrasts."""
    n, n_columns, _ = matrix.shape
    means = matrix.mean(axis=0) if n else None
    bounds = None
    if n >= 2:
        simulated = np.einsum("dp,pcm->dcm", _draw_weights(n), matrix)
        bounds = np.quantile(simulated, [0.025, 0.975], axis=0)
    for j in range(n_columns):
        out = {}
        for i, name in enumerate(METRICS):
            out[name] = float(means[j, i]) if n else None
            out[name + "_lo"] = float(bounds[0, j, i]) if n >= 2 else None
            out[name + "_hi"] = float(bounds[1, j, i]) if n >= 2 else None
        yield out


def _contrasts(group, labels, matrix):
    for col, ((method, name), values) in enumerate(zip(labels, _estimates(matrix))):
        deltas = matrix[:, col, 0]
        yield dict(group, method=method, contrast=name, **values,
                   joint_wins=int((deltas > 1e-12).sum()),
                   joint_ties=int((abs(deltas) <= 1e-12).sum()),
                   joint_losses=int((deltas < -1e-12).sum()))


def _blocks(rows):
    if not rows:
        raise ValueError("No paired conditions")
    ids = set()
    for row in rows:
        key = row["axis"], row["task_id"], row["start"], row["ABgoal"]
        if key in ids or not row["pair_id"]:
            raise ValueError(f"Duplicate condition or missing object pair {key}")
        ids.add(key)
        if row["axis"] not in ("left_right", "above_below") or row["ABgoal"] not in ("raise", "lower"):
            raise ValueError(f"Invalid axis or goal {key}")
        if row["both_valid"] not in (True, False):
            raise ValueError(f"Expected a boolean both_valid for {key}")
        for name in ("both_align", "orig_both_align"):
            if row[name] not in ALIGN or row[name] == "all":
                raise ValueError(f"Invalid {name} for {key}")
    methods = list(METHODS)
    comparisons = [(left, left + "_minus_" + right) for left, right in COMPARISONS]
    left = [methods.index(x) for x, _ in COMPARISONS]
    right = [methods.index(y) for _, y in COMPARISONS]
    pairs = np.array([r["pair_id"] for r in rows])
    axes = np.array([r["axis"] for r in rows])
    valid = np.array([r["both_valid"] for r in rows], dtype=bool)
    summaries, by_pair, contrasts = [], [], []
    baseline = {}
    for order in ORDERS:
        data = np.array([list(metrics(r, order).values()) for r in rows])
        align = np.array([r["both_align" if order == "reversed" else "orig_both_align"] for r in rows])
        for axis in AXES:
            for alignment in ALIGN:
                eligible = ((axis == "all") | (axes == axis)) & ((alignment == "all") | (align == alignment))
                for subset in ("all", "both_valid"):
                    selected = eligible & ((subset == "all") | valid)
                    names = np.unique(pairs[selected])
                    group = dict(order=order, axis=axis, alignment=alignment, subset=subset)
                    matrix = np.empty((len(names), len(methods), len(METRICS)))
                    for j, name in enumerate(names):
                        idx = selected & (pairs == name)
                        matrix[j] = data[idx].mean(axis=0)
                        for method, vs in zip(methods, matrix[j]):
                            by_pair.append(dict(group, method=method, pair_id=str(name), n_conditions=int(idx.sum()),
                                                **dict(zip(METRICS, map(float, vs)))))
                    group.update(n_pairs=len(names), n_conditions=int(selected.sum()),
                                 eligible_pairs=len(np.unique(pairs[eligible])), eligible_conditions=int(eligible.sum()))
                    for method, values in zip(methods, _estimates(matrix)):
                        summaries.append(dict(group, method=method, **values))
                    contrasts.extend(_contrasts(group, comparisons, matrix[:, left] - matrix[:, right]))
                    # Natural score directions can change when the options move. Only
                    # compare orders within strata defined independently of those scores.
                    if alignment == "all":
                        if order == "reversed":
                            baseline[axis, subset] = matrix
                        else:
                            changes = baseline[axis, subset] - matrix
                            labels = [(method, "reversed_minus_original") for method in methods]
                            contrasts.extend(_contrasts(dict(group, order="paired"), labels, changes))
    return summaries, by_pair, contrasts


def _main(r):
    return r["axis"] == r["alignment"] == r["subset"] == "all"


def _number(x, percent=False, diff=False):
    if x is None:
        return "—"
    if percent:
        v = Decimal(str(round(x * 100, 10))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        return f"{v:+.2f}" if diff else f"{v:.2f}%"
    return f"{x:+.3f}"


def _cell(r, metric="joint_success", diff=False, ci=False):
    def fmt(suffix):
        return _number(r[metric + suffix], metric.endswith("_success"), diff)
    value = fmt("")
    if ci and r[metric + "_lo"] is not None:
        return value + " [" + fmt("_lo") + ", " + fmt("_hi") + "]"
    return value


def _table(headers, rows):
    head = "".join("<th>" + escape(h) + "</th>" for h in headers)
    body = "".join("<tr>" + "".join("<td>" + escape(str(c)) + "</td>" for c in cells)
                   + "</tr>" for cells in rows)
    return '<div class="scroll"><table><thead><tr>' + head + "</tr></thead><tbody>" + body + "</tbody></table></div>"


def _decision(primary, uniform, mode):
    if mode == "pilot":
        return "PILOT · This pilot checks the procedure on two trajectories. It cannot support research conclusions."
    low = primary["joint_success_lo"]
    if low is None:
        return "Too few object pairs to estimate an interval for the primary comparison."
    if primary["joint_success"] > 0 and primary["worst_signed"] > 0 and low > 1e-12:
        return "Primary criteria met. On these images, Max-Min IG retains its advantage in joint success over Sum IG after the options change order. The mean effect on the weaker question also improves."
    if uniform["joint_success"] > 0:
        return "Primary criteria unmet. Max-Min IG achieves a higher joint success rate than uniform selection. The evidence does not establish an advantage over Sum IG."
    return "Primary criteria unmet. Compare the oracle upper bounds for the two candidate sets across orders, then examine how far each rule falls below the bound."


def _html(main, summaries, contrasts, mode):
    top = [r for r in contrasts if _main(r)]
    tests = [r for r in top if r["order"] == "reversed"]
    primary, uniform, _ = tests
    title = "Do fixed visual positions preserve the joint effect after the options change order?"
    new = {r["method"]: r for r in main if r["order"] == "reversed"}
    old = {r["method"]: r for r in main if r["order"] == "original"}
    changes = {r["method"]: r for r in top if r["order"] == "paired"}
    def values(row):
        return tuple(_cell(row, name, diff=True, ci=True) for name in METRICS[:3])
    test_table = _table(("Reversed order, paired difference", "Joint success difference (pp)", "Weaker question difference", "Mean difference", "Object pairs won / tied / lost"),
                        ((name, *values(r), f'{r["joint_wins"]} / {r["joint_ties"]} / {r["joint_losses"]}')
                         for name, r in zip(("Max-Min − Sum", "Max-Min − Uniform", "Oracle − Max-Min"), tests)))
    methods_table = _table(("Method", "Reversed joint success", "Reversed minimum", "Reversed mean", "Original joint success", "Reversed − original (pp)"),
                           ((name, _cell(new[m], ci=True), _cell(new[m], "worst_signed"), _cell(new[m], "mean_signed"),
                             _cell(old[m]), _cell(changes[m], diff=True, ci=True)) for m, name in METHODS.items()))
    roles_table = _table(("Method", "Reversed source success", "Reversed transfer success", "Original source success", "Original transfer success"),
                         ((name, _cell(new[m], "source_success"), _cell(new[m], "cross_success"),
                           _cell(old[m], "source_success"), _cell(old[m], "cross_success"))
                          for m, name in METHODS.items()))
    def strata(order, subset, compact=False):
        groups = {}
        for r in summaries:
            if r["order"] != order or r["subset"] != subset:
                continue
            if compact and (r["axis"] == "all") == (r["alignment"] == "all"):
                continue
            groups.setdefault((r["axis"], r["alignment"]), {})[r["method"]] = r
        def entries():
            for (axis, alignment), g in groups.items():
                r = g["max_min"]
                yield (AXES[axis] + " · " + ALIGN[alignment], f'{r["n_pairs"]}/{r["eligible_pairs"]}',
                       f'{r["n_conditions"]}/{r["eligible_conditions"]}',
                       *(_cell(g[m]) for m in ("max_min", "sum_ig", "uniform", "oracle")),
                       _cell(r, "worst_signed"), _cell(g["sum_ig"], "worst_signed"))
        return _table(("Stratum", "Object pairs", "Conditions", "Max-Min", "Sum", "Uniform", "Oracle", "Max-Min minimum", "Sum minimum"), entries())
    detail = "".join(f"<details><summary>{name} · {label}</summary>{strata(order, subset)}</details>"
                     for order, name in ORDERS.items() for subset, label in (("all", "All conditions"), ("both_valid", "Both questions passed the IG check")))
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>
<style>
body{{margin:32px auto;padding:0 18px;max-width:1120px;color:#18354a;font:15px/1.65 system-ui,sans-serif}}
h1{{font-size:clamp(22px,4vw,32px);line-height:1.4}}h2{{margin-top:30px;font-size:20px}}p{{max-width:960px}}
a,summary,b{{color:#006c63}}summary{{cursor:pointer}}details{{margin-bottom:12px}}
.banner{{background:#e7f4f1;padding:16px 20px;border-left:4px solid #087e70}}
.scroll{{overflow:auto;margin:14px 0}}table{{width:100%;border-collapse:collapse;font-size:14px;
font-variant-numeric:tabular-nums;white-space:nowrap}}td,th{{padding:8px;text-align:right;border-bottom:1px solid #d3e0e4}}
td:first-child,th:first-child{{text-align:left}}th{{background:#18354a;color:white}}tr:nth-child(even){{background:#f1f6f7}}
@media print{{body{{margin:0}}table{{font-size:9px}}td,th{{padding:3px}}.scroll{{overflow:visible}}}}
</style></head><body><b>FROZEN ORDER / {mode.upper()} · {primary['n_pairs']} object pairs · {primary['n_conditions']} paired conditions</b>
<h1>{title}</h1>
<p>The questions swap the target and reference objects and require opposite score changes. Each candidate set contains eight positions selected under the original prompt.
Only the order of the answer options changes. Scores remain left − right or above − below. Each effect subtracts the baseline for the same question and prompt, then adjusts the sign for the target direction.</p>
<div class="banner"><strong>{_decision(primary, uniform, mode)}</strong><br>For the primary comparison, joint success differs by
{_cell(primary, diff=True, ci=True)} percentage points. The mean effect on the weaker question differs by {_cell(primary, "worst_signed", True)}.</div>
<h2>Paired comparisons after reversal</h2>{test_table}
<p>Joint success requires both signed effects to exceed 0.001. The weaker effect is the smaller of the two values in each condition. The planned criteria require positive Max-Min minus Sum differences in both joint success and the mean weaker effect.
The lower bound of the joint success difference must also exceed zero. Wins, ties, and losses use the joint success difference for each object pair. <a href="cases.html">View example images and selected positions</a></p>
<h2>Six selection methods across both option orders</h2>{methods_table}
<p>The original-order columns show the earlier Role Swap results. Uniform averages the metrics computed separately for each candidate set. Sum compares the totals of the two IG predictions.
Max-Min compares the lower prediction for each set. The oracle chooses the set with the larger measured minimum effect. This gives an upper bound in hindsight for these two candidates. Ties favor AB.</p>
<h2>Do the same positions influence the other question?</h2>{roles_table}
<p>The source question supplies the selected positions. Transfer measures the effect on the other question. When using K_BA, the source is BA and transfer is evaluated on AB. For methods that choose between sets, the source question can vary across conditions.</p>
<h2>Results by subgroup after reversal</h2>{strata("reversed", "all", True)}
<p>A change in the full-frame score is aligned when it follows the target direction, and flat when its magnitude is at most 0.001. A mixed condition has different classifications for the two questions. Each order uses its own full-frame scores to define subgroups.
Subgroups with the same name can therefore contain different conditions. Denominators count eligible cases before filtering. Dashes indicate empty subgroups. The tables overlap.</p>
{detail}
<p>The analysis averages observations within each object pair, then gives every pair equal weight. Brackets show descriptive 95% intervals from {SAMPLES:,} paired bootstrap draws over object pairs with seed {SEED}.
Intervals require at least two object pairs. The study reuses objects and tests prompt transfer only on these images. Joint success measures the direction of score changes and cannot establish answer accuracy.</p>
<p><a href="main.csv">Main table</a> <a href="contrasts.csv">Paired differences</a> <a href="by_pair.csv">By object pair</a> <a href="summary.csv">Subgroups</a></p>
</body></html>"""


def make_report(rows, directory, mode):
    """Export all predeclared strata, including empty ones. Input completeness is checked upstream."""
    if mode not in ("pilot", "full"):
        raise ValueError(mode)
    summaries, pairs, contrasts = _blocks(list(rows))
    main = [r for r in summaries if _main(r)]
    page = _html(main, summaries, contrasts, mode)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, records in (("main", main), ("summary", summaries), ("by_pair", pairs), ("contrasts", contrasts)):
        with (directory / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    (directory / "report.html").write_text(page, encoding="utf-8")
