"""Offline paired case sheets for scene-preserving answer-order transfer."""
from __future__ import annotations

from base64 import b64encode
from collections import defaultdict
from html import escape
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps

AXES = {"left_right": "Left/right", "above_below": "Above/below"}
GROUPS = {
    "min": "Different sets, only Max-Min succeeds",
    "sum": "Different sets, only Sum succeeds",
    "both": "Different sets, both succeed",
    "neither": "Different sets, neither succeeds",
    "same_yes": "Same set, both succeed",
    "same_no": "Same set, neither succeeds",
}
# IG estimates, then two actual directed effects, ordered AB, BA in each pair.
FIELDS = {"ab": ("a", "at", "aa", "ab"), "ba": ("bt", "b", "ba", "bb")}
TOL = 0.001


def _joint(row, candidate, prefix=""):
    return all(row[prefix + k] > TOL for k in FIELDS[candidate][2:])


def _group(row):
    """Group by whether rules agree and by their two measured test outcomes."""
    m, s = row["min_pick"], row["sum_pick"]
    m_ok, s_ok = _joint(row, m), _joint(row, s)
    if m == s:
        return "same_yes" if m_ok else "same_no"
    if m_ok != s_ok:
        return "min" if m_ok else "sum"
    return "both" if m_ok else "neither"


def _photo(path, name):
    # Match the frozen Qwen scorer's actual input preprocessing.
    with Image.open(path) as im:
        image = ImageOps.pad(ImageOps.exif_transpose(im).convert("RGB"), (448, 448),
                             method=Image.Resampling.LANCZOS, color=(128, 128, 128))
        data = BytesIO()
        image.save(data, "PNG")
    uri = "data:image/png;base64," + b64encode(data.getvalue()).decode("ascii")
    return f'<image id="{name}" width="448" height="448" href="{uri}"/>'


def _frame(name, caption, ids=(), common=(), marked=False):
    """Grid positions are row-major post-merger tokens, not a pixel segmentation."""
    label = escape(caption)
    if not name and not ids:
        visual = '<div class="blank">Image unavailable</div>'
    else:
        if not name:
            label += " · positions only"
        shape = f'<use href="#{name}"/>' if name else ""
        if ids:
            shape += '<rect width="448" height="448" fill="url(#raster)"/>'
        for n in ids:
            y, x = divmod(n, 16)
            color, text = ("#ffcf54", "shared") if n in common else ("#6eeadb", "unique")
            shape += (f'<rect x="{28*x+1}" y="{28*y+1}" width="26" height="26" '
                      f'fill="{color}" fill-opacity=".82" stroke="#152638" stroke-width="2">'
                      f'<title>Token {n} · row {y} · column {x} · {text}</title></rect>')
        visual = f'<svg role="img" aria-label="{label}" viewBox="0 0 448 448">{shape}</svg>'
    css = ' class="mark"' if marked else ""
    return f'<figure{css}>{visual}<figcaption>{label}</figcaption></figure>'


def _status(ok):
    return '<b class="yes">Success</b>' if ok else '<b class="no">Failure</b>'


def _number(value):
    # Retain tiny differences near the hard threshold as a full-precision tooltip.
    return f'<td title="{value!r}">{value:+.5f}</td>'


def _tables(row, signs):
    predictions, measured, raw = [], [], []
    for candidate, (a, b, x, y) in FIELDS.items():
        k = candidate.upper()
        ig = (row[a], row[b])
        rules = [label for key, label in [("min_pick", "Max-Min"), ("sum_pick", "Sum")]
                 if row[key] == candidate]
        cells = "".join(map(_number, (*ig, min(ig), sum(ig))))
        predictions.append(f'<tr><th>K_{k}</th>{cells}<td>{" · ".join(rules) or "—"}</td></tr>')
        outcomes = ""
        for prefix in ("orig_", ""):
            outcomes += (_number(row[prefix + x]) + _number(row[prefix + y])
                         + f'<td>{_status(_joint(row, candidate, prefix))}</td>')
        measured.append(f'<tr><th>K_{k}</th>{outcomes}</tr>')
        for role, field in [("ab", x), ("ba", y)]:
            delta = signs[role] * row[field]
            f0, f1 = row["f0_" + role], row["f1_" + role]
            patched = row.get("patched_" + field, f0 + delta)
            scores = "".join(map(_number, (f0, f1, patched, delta)))
            raw.append(f'<tr><th>K_{k} · {role.upper()}</th>{scores}</tr>')
    return f"""
    <h4>How the rules choose a set <small>Signed IG predictions in the original order</small></h4>
    <div class="scroll"><table><thead><tr><th>Candidate</th><th>AB</th><th>BA</th><th>Minimum</th>
    <th>Sum</th><th>Selected by</th></tr></thead><tbody>{''.join(predictions)}</tbody></table></div>
    <h4>Measured effects <small>Larger signed changes favor the target direction.</small></h4>
    <div class="scroll"><table><thead><tr><th>Candidate</th><th>Original AB</th><th>Original BA</th>
    <th>Original joint outcome</th><th>Reversed AB</th><th>Reversed BA</th><th>Reversed joint outcome</th></tr></thead>
    <tbody>{''.join(measured)}</tbody></table></div>
    <details><summary>Show raw scores with reversed options and the selected token IDs</summary>
    <div class="scroll"><table><thead><tr><th>Set and question</th><th>Recipient F</th><th>Donor F</th>
    <th>Patched F</th><th>Raw ΔF</th></tr></thead><tbody>{''.join(raw)}</tbody></table></div>
    <p>Raw ΔF is the patched score minus the recipient score, with its original sign. Token IDs start at 0 in the upper left and increase from left to right across each row.</p>
    <p>K_AB {', '.join(map(str, row['K_AB']))}<br>K_BA {', '.join(map(str, row['K_BA']))}</p>
    </details>"""


def _card(row, names, group, count, anchor):
    start, end = row["start"], row["end"]
    ka, kb = row["K_AB"], row["K_BA"]
    for ids in (ka, kb):
        if len(ids) != 8 or len(set(ids)) != 8 or min(ids) < 0 or max(ids) > 255:
            raise ValueError("Expected eight distinct token IDs in [0, 255]")
    common = set(ka) & set(kb)
    sign = {"raise": 1, "lower": -1}[row["ABgoal"]]
    signs = {"ab": sign, "ba": -sign}
    questions = "".join(f'<p><b>{r.upper()} {"↑" if s > 0 else "↓"}</b> '
                        f'{escape(row["question_" + r])}</p>' for r, s in signs.items())
    strip = "".join(_frame(name, str(i), marked=i in (start, end)) for i, name in enumerate(names))
    warning = ('<p class="warn">The source images are unavailable. Blank grids show the saved token positions.</p>'
               if None in names else "")
    validity = "Both questions passed the IG completeness check." if row["both_valid"] else "At least one question failed the IG completeness check."
    return f"""<article id="{anchor}">
    <div class="top"><h3>{GROUPS[group]}</h3><span>Conditions in this group: {count}</span></div>
    <p class="id">{escape(row['task_id'])} · {validity}</p>
    <div class="prompts">{questions}</div>
    <div class="strip">{strip}</div>{warning}
    <p class="legend">Features from frame {end} replace the matching positions in frame {start}. The two sets share <b>{len(common)}/8</b> positions.
    <span class="common">Shared positions</span> <span class="only">Unique to one set</span></p>
    <div class="panels">
    {_frame(names[start], f'Recipient frame {start} · K_AB', ka, common)}
    {_frame(names[start], f'Recipient frame {start} · K_BA', kb, common)}
    {_frame(names[end], f'Donor frame {end}')}
    </div>
    {_tables(row, signs)}<a class="back" href="#top">Back to index ↑</a></article>"""


_STYLE = """
*{box-sizing:border-box}body{margin:0;color:#193247;background:#f0f5f6;font:16px/1.6 system-ui,sans-serif}
main{width:min(1070px,94%);margin:24px auto 66px}h1,h2,h3,h4,p{margin:.4rem 0}
header,article,nav{padding:24px;border-radius:14px}header{background:#15344a;color:white}
header p{color:#dcecf2}header a{color:#8df4df}h1{font-size:1.6rem}h2{margin-top:2rem}
article,nav{background:#fff;margin-top:16px;border:1px solid #d9e2e8}article{scroll-margin-top:16px;break-inside:avoid}
nav{display:grid;grid-template-columns:1fr 1fr;gap:18px}nav a,nav .empty{display:flex;justify-content:space-between;padding:5px 0;border-bottom:1px solid #edf1f1}
a,.yes,.prompts b{color:#00665f}a{text-underline-offset:.2em}.no{color:#9c3e13}
.warn{color:#693f00;background:#fff0c8;padding:8px 12px;border-radius:5px}
.top{display:flex;gap:12px;align-items:center;justify-content:space-between;flex-wrap:wrap}
.top span,small,.id,.empty,details p{font-size:.88rem;color:#52687a;overflow-wrap:anywhere;font-weight:400}
.prompts{padding:8px 14px;border-left:3px solid #298678;background:#f5faf9;margin-top:14px}
.strip,.panels{display:grid;gap:8px;margin:16px 0}.strip{grid-template-columns:repeat(9,minmax(0,1fr))}
.panels{grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}figure{margin:0}
figure svg,.blank{width:100%;display:block;aspect-ratio:1;background:#edf2f3;border-radius:4px}
.blank{display:grid;place-items:center;color:#506b7b;font-size:.8rem}
figcaption{text-align:center;font-size:.88rem}.mark figcaption{color:#fff;background:#17675f}
.legend{font-size:.94rem}.legend span{white-space:nowrap}.legend span:before{content:"";display:inline-block;width:.8rem;height:.8rem;border:1px solid #152638;vertical-align:middle;margin:0 .3rem}
.common:before{background:#ffcf54}.only:before{background:#6eeadb}
h4,details{margin-top:18px}summary{cursor:pointer;font-weight:600;color:#00665f}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{padding:7px 10px;border-bottom:1px solid #d9e4e7;font-size:.92rem}
thead{background:#ebf3f4}th:first-child{text-align:left}.back{display:block;text-align:right;font-size:.9rem}
@media(max-width:740px){nav,.panels{grid-template-columns:1fr}.strip{grid-template-columns:repeat(3,1fr)}
header,article,nav{padding:14px}h1{font-size:1.35rem}.panels figure{max-width:448px;width:100%;margin:auto}}
@media print{body,header,header p{background:white;color:#193247;font-size:10pt}main{width:100%;margin:0}nav,.back{display:none}
article{break-before:page;padding:0;border:0}h2{break-after:avoid}.panels{grid-template-columns:repeat(3,1fr)}.strip{grid-template-columns:repeat(9,1fr)}
th,td{padding:4px;font-size:9pt}}
"""


def make_cases(rows, directory: Path, frames, mode):
    """Embed at most one case per axis and rule/outcome stratum in a portable HTML."""
    if mode not in ("full", "pilot"):
        raise ValueError("Expected full or pilot")
    groups = defaultdict(list)
    for row in rows:
        groups[row["axis"], _group(row)].append(row)
    definitions, cache, links, cards = [], {}, [], []
    for axis, title in AXES.items():
        links.append(f"<div><h3>{title} relations</h3>")
        cards.append(f"<h2>{title} relations</h2>")
        for g, label in GROUPS.items():
            bucket = groups[axis, g]
            if not bucket:
                links.append(f'<span class="empty">{label}<span>0</span></span>')
                continue
            anchor = f"{axis}-{g}"
            links.append(f'<a href="#{anchor}">{label}<span>{len(bucket)}</span></a>')
            row = min(bucket, key=lambda r: (r["task_id"], r["start"], r["ABgoal"]))
            key = axis, row["task_id"]
            if key not in cache:
                try:
                    paths = frames(*key)
                except (OSError, KeyError):
                    paths = None
                names = [None] * 9
                if paths is not None:
                    for i, path in enumerate(paths):
                        name = f"scene-{len(cache)}-{i}"
                        try:
                            definitions.append(_photo(path, name))
                        except OSError:
                            continue
                        names[i] = name
                cache[key] = names
            cards.append(_card(row, cache[key], g, len(bucket), anchor))
        links.append("</div>")
    pilot = ('<p class="warn"><b>PILOT</b> This pilot uses two trajectories to check the workflow. It cannot support conclusions about the full sample.</p>'
             if mode == "pilot" else "")
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>Reversing answer options with fixed token positions</title>
    <style>{_STYLE}</style></head><body>
    <svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>
      <pattern id="raster" patternUnits="userSpaceOnUse" width="28" height="28">
        <path d="M28 0H0V28" fill="none" stroke="#38455b" stroke-opacity=".4"/></pattern>
      {''.join(definitions)}</defs></svg>
    <main id="top"><header><a href="report.html">← Results summary</a><h1>Do the selected positions still work when the answer options change order?</h1>
    {pilot}<p>Each original question supplies eight positions, labeled K_AB and K_BA. Max-Min selects the set with the larger minimum prediction across the two questions. Sum selects the set with the larger total. Both rules choose before the options change order.</p>
    <p>Arrows show the intended change in score F, defined as left − right or above − below. For a decrease, multiply the score change by −1. Joint success requires both signed effects to exceed 0.001 before rounding. Boxes overlay the original pixels and mark the patched visual features on a 16 × 16 grid.</p>
    <p>Groups distinguish the axis, whether the rules agree, and which rules achieve joint success after reversal. Each example comes first in its group when sorted by task ID, recipient frame, and AB goal. Neither effect size nor IG validity affects selection. The index counts all conditions per group. Use the examples to check individual cases.</p>
    </header><nav>{''.join(links)}</nav>{''.join(cards)}</main></body></html>"""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "cases.html").write_text(doc, encoding="utf-8")
