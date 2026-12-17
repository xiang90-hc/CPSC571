"""Pair-weighted role-swap results. Input is one row per planned intervention."""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from html import escape
from pathlib import Path

import numpy as np


AXES = {"left_right": "Left / right", "above_below": "Above / below"}
METHODS = {"segment_ig": "Adjacent-frame IG", "path_ig": "Cumulative path IG", "endpoint_ig": "Direct endpoint IG"}
DIRECTIONS = {"raise": "Increase", "lower": "Decrease"}
ALIGNMENTS = {"all": "All", "with": "Aligned", "against": "Opposed", "flat": "Flat"}
BASE = ("cross_success", "same_success", "random_success",
        "cross_signed", "same_signed", "random_signed",
        "joint_success", "source_success", "source_signed", "overlap")
DIFF = {f"cross_minus_{ref}_{metric}": (f"cross_{metric}", f"{ref}_{metric}")
        for ref in ("random", "same") for metric in ("success", "signed")}
METRICS = (*BASE, *DIFF)
GROUP = ("axis", "method", "target_direction")
SAMPLES = 1000
SEED = 42


def _flag(value):
    if value in (1, "1", True, "True", "true"):
        return True
    if value in (0, "0", False, "False", "false"):
        return False
    raise ValueError(f"Invalid binary value {value!r}")


def _normalize(row):
    r = dict(row)
    for key, allowed in zip((*GROUP, "alignment"), (AXES, METHODS, DIRECTIONS, ALIGNMENTS)):
        if r[key] not in allowed or r[key] == "all":
            raise ValueError(f"Bad {key} in individual result: {r[key]}")
    if not r.get("pair_id"):
        raise ValueError("Missing pair_id")
    r["both_valid"] = _flag(r["both_valid"])
    for key in BASE:
        if key.endswith("_success") and key != "random_success":
            r[key] = int(_flag(r[key]))
        else:
            r[key] = float(r[key])
        if not math.isfinite(r[key]):
            raise ValueError(f"Nonfinite {key}")
    if not 0 <= r["random_success"] <= 1 or not 0 <= r["overlap"] <= 8:
        raise ValueError("Invalid control or overlap")
    if r["joint_success"] != r["cross_success"] * r["source_success"]:
        raise ValueError("joint_success must count simultaneous source and target success")
    for name, (cross, ref) in DIFF.items():
        r[name] = r[cross] - r[ref]
    return r


def _mean_ci(means):
    """Same pair draw for all columns, including within-pair contrast columns."""
    n = len(means)
    output = {k: None for m in METRICS for k in (m, m + "_lo", m + "_hi")}
    if not n:
        return output
    values = np.asarray([[r[m] for m in METRICS] for r in means], dtype=np.float64)
    output.update(zip(METRICS, map(float, values.mean(axis=0))))
    if n >= 2:
        rng = np.random.default_rng(SEED)
        draws = rng.integers(0, n, size=(SAMPLES, n))
        lo, hi = np.quantile(values[draws].mean(axis=1), [0.025, 0.975], axis=0)
        for i, name in enumerate(METRICS):
            output[name + "_lo"] = float(lo[i])
            output[name + "_hi"] = float(hi[i])
    return output


def _summaries(rows):
    blocks = defaultdict(list)
    for row in rows:
        blocks[tuple(row[k] for k in GROUP)].append(row)
    summaries, pairs = [], []
    for key, block in sorted(blocks.items()):
        for alignment in ALIGNMENTS:
            eligible = [r for r in block if alignment == "all" or r["alignment"] == alignment]
            for subset in ("all", "both_valid"):
                group = dict(zip(GROUP, key), alignment=alignment, subset=subset)
                grouped = defaultdict(list)
                for r in eligible:
                    if subset == "all" or r["both_valid"]:
                        grouped[r["pair_id"]].append(r)
                means = []
                for pair_id, obs in sorted(grouped.items()):
                    scores = {m: math.fsum(r[m] for r in obs) / len(obs) for m in METRICS}
                    means.append(dict(group, pair_id=pair_id, n_observations=len(obs), **scores))
                pairs.extend(means)
                summaries.append(dict(
                    group, n_pairs=len(means), n_observations=sum(map(len, grouped.values())),
                    eligible_pairs=len({r["pair_id"] for r in eligible}),
                    eligible_observations=len(eligible), **_mean_ci(means)
                ))
    return summaries, pairs


def _csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def _group_name(r):
    return f'{AXES[r["axis"]]} · {DIRECTIONS[r["target_direction"]]}'


def _rate(value):
    if value is None:
        return "—"
    return (f'<span class="bar" style="--v:{value * 100:.3f}%">'
            f'{value:.1%}</span>')


def _signed(value):
    return "—" if value is None else f"{value:+.3f}"


def _diff(r, ref, metric):
    name = f"cross_minus_{ref}_{metric}"
    if r[name] is None:
        return "—"
    fmt = (lambda x: f"{100*x:+.1f}") if metric == "success" else _signed
    value = fmt(r[name])
    if r[name + "_lo"] is None:
        return value
    lo = fmt(r[name + "_lo"])
    hi = fmt(r[name + "_hi"])
    return f"{value} <small>[{lo}, {hi}]</small>"


def _table(headers, data):
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in line) + "</tr>" for line in data)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _main_table(rows):
    return _table(
        ("Target question", "Pairs / trials", "Transfer success", "Target-selected success", "Random success", "Both succeeded",
         "Transfer effect", "Target-selected effect", "Random effect", "Overlap / 8"),
        ((_group_name(r), f'{r["n_pairs"]} / {r["n_observations"]}',
          *(_rate(r[k]) for k in ("cross_success", "same_success", "random_success", "joint_success")),
          *(_signed(r[k]) for k in ("cross_signed", "same_signed", "random_signed")),
          f'{r["overlap"]:.2f}') for r in rows)
    )


def _examples(rows):
    """Select by stable identifiers within a category, never by effect size."""
    def order(r):
        return (r["task_id"], r["source_role"], r["source_direction"], int(r["start"]), int(r["end"]))

    data = []
    for axis, title in AXES.items():
        candidates = [r for r in rows if r["axis"] == axis and r["method"] == "segment_ig"]
        if not candidates:
            continue
        for result, label in [(1, "Both succeeded"), (0, "Source only")]:
            pool = [r for r in candidates if r["source_success"] and r["cross_success"] == result]
            if not pool:
                data.append((title, label, 0, "—", "—", "—", "—", "—", "—"))
                continue
            r = min(pool, key=order)
            data.append((title, label, len(pool), escape(str(r["task_id"])),
                         f'{int(r["end"])} → {int(r["start"])}',
                         escape(f'{r["source_role"]} → {r["target_role"]}'),
                         DIRECTIONS[r["target_direction"]], _signed(r["source_signed"]),
                         _signed(r["cross_signed"])))
    if not data:
        return ""
    return ("<h2>Adjacent-frame examples</h2><p>Only this table requires success on the source question. Each group shows the first example after sorting by task ID, source role, source direction and frame number. "
            "Each score change is signed according to the predicted direction for that question.</p>" +
            _table(("Relation", "Outcome", "Candidates", "Task", "Donor → recipient", "Roles", "Target question", "Source effect", "Transfer effect"), data))


def _html(rows, summaries, main, cases_available):
    cases = ('<p><a href="cases.html">View examples with images and score curves</a></p>'
             if cases_available else '<p>If the output directory contains cases.html, open it to see images and score curves.</p>')
    sections = []
    for method, title in METHODS.items():
        primary = [r for r in main if r["method"] == method]
        if not primary:
            continue
        sections.append(f"<h2>{title}</h2>" + _main_table(primary))
        sections.append("<h3>Transfer minus control</h3>" + _table(
            ("Target question", "vs. random (pp)", "vs. target selection (pp)", "vs. random (effect)", "vs. target selection (effect)"),
            ((_group_name(r), *(_diff(r, ref, metric) for metric in ("success", "signed")
                                for ref in ("random", "same"))) for r in primary)))
        details = [r for r in summaries if r["method"] == method
                   and (r["alignment"] != "all" or r["subset"] != "all")]
        sections.append('<details><summary>Breakdown by direction of the target score change and IG completeness</summary>' + _table(
            ("Target question", "Alignment", "Subset", "Pairs", "Trials included", "Transfer success", "Target-selected success",
             "Random success", "Both succeeded", "Transfer effect", "Target-selected effect", "Random effect"),
            ((_group_name(r), ALIGNMENTS[r["alignment"]], "All" if r["subset"] == "all" else "Both passed",
              f'{r["n_pairs"]}/{r["eligible_pairs"]}', f'{r["n_observations"]}/{r["eligible_observations"]}',
              *(_rate(r[k]) for k in ("cross_success", "same_success", "random_success", "joint_success")),
              *(_signed(r[k]) for k in ("cross_signed", "same_signed", "random_signed"))) for r in details)
        ) + "</details>")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Visual token interventions after swapping roles</title>
<style>
body{{font:15px/1.6 system-ui,sans-serif;margin:24px auto;padding:0 18px;
max-width:1200px;color:#182e43;background:#fff}}
h1{{font-size:clamp(22px,4vw,32px)}}h2{{border-top:2px solid #225960;padding-top:20px;margin:32px 0 12px}}
h3{{font-size:16px}}p{{max-width:960px;color:#344e61}}
.scroll{{overflow-x:auto;margin:12px 0}}table{{border-collapse:collapse;width:100%;font-size:14px;
font-variant-numeric:tabular-nums;white-space:nowrap}}td,th{{text-align:right;border-bottom:1px solid #d7e4e6;padding:8px}}
td:first-child,th:first-child{{text-align:left}}th{{background:#eaf3f3}}
.bar{{background:linear-gradient(90deg,#c8eae3 var(--v),transparent var(--v));display:block;padding:3px}}
small{{color:#53677b}}summary{{cursor:pointer;color:#12615c}}details{{margin-top:14px}}
@media print{{body{{margin:0;padding:0}}table{{font-size:9px}}td,th{{padding:3px}}.scroll{{overflow:visible}}}}
</style></head><body>
<h1>Do the same visual tokens shift scores in opposite directions when the objects swap roles?</h1>
<p>Each of the {len(rows):,} conditions copies eight visual tokens from the later frame to the earlier frame and keeps the answer order fixed.
The source question determines the positions. The target question swaps the roles of the two objects. Adjacent-frame IG selects new positions at each step. For the endpoint patch, the two methods use cumulative path attributions or direct endpoint attributions.</p>
<p><strong>Reading the tables.</strong> Increase and decrease refer to the target direction, which is opposite the source direction. A positive effect indicates a score change in the predicted direction.
An effect greater than 0.001 counts as a success. Target selection uses the target question’s own ranking. Random results average ten draws per trial. The joint success rate includes all observations in its denominator.
Overlap counts positions shared by the two sets of eight selected for opposite goals. Rate differences are in percentage points (pp).</p>
<p>We average within each object pair and give every pair equal weight. Brackets show descriptive 95% intervals from {SAMPLES:,} paired bootstrap samples of object pairs.
We omit intervals for fewer than two pairs. Reuse of object images makes individual trials dependent.</p>
<p>Expand each breakdown to see whether the predicted target direction aligns with or opposes the score change between the two intact frames. An absolute change of at most 0.001 counts as flat.
“Both passed” requires the relevant IG completeness checks to pass for both questions. Coverage denominators count observations in that stratum before filtering. Dashes mark empty strata.</p>
{''.join(sections)}
{_examples(rows)}
{cases}
</body></html>"""


def make_report(rows, out: Path):
    """Write standalone HTML and three tidy tables to out after upstream completeness checks."""
    clean = [_normalize(r) for r in rows]
    if not clean:
        raise ValueError("Cannot summarize an empty result set")
    all_groups, pairs = _summaries(clean)
    main = [r for r in all_groups if r["subset"] == "all" and r["alignment"] == "all"]
    out = Path(out)
    page = _html(clean, all_groups, main, (out / "cases.html").is_file())
    out.mkdir(parents=True, exist_ok=True)
    _csv(out / "main.csv", main)
    _csv(out / "summary.csv", all_groups)
    _csv(out / "by_pair.csv", pairs)
    (out / "report.html").write_text(page, encoding="utf-8")
