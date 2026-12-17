"""Static, offline, paired intervention case sheets for the two-object study."""
from __future__ import annotations

import base64
from collections import defaultdict
from html import escape
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps

AXES = {"left_right": "Left / right", "above_below": "Above / below"}
METHODS = {"segment_ig": "Adjacent-frame IG", "path_ig": "Cumulative path IG", "endpoint_ig": "Direct endpoint IG"}
ALIGN = {"with": "Aligned", "against": "Opposed", "flat": "Near zero"}
ROLES = {"ab": "AB", "ba": "BA"}


def _esc(text):
    return escape(str(text), quote=True)


def _frame_uri(path):
    """Match the frozen visual scorer's preprocessing, without sending data off-host."""
    if not path:
        return None
    try:
        with Image.open(path) as original:
            image = ImageOps.pad(ImageOps.exif_transpose(original).convert("RGB"),
                                 (448, 448), method=Image.Resampling.LANCZOS,
                                 color=(128, 128, 128))
            data = BytesIO()
            image.save(data, "PNG")
            return "data:image/png;base64," + base64.b64encode(data.getvalue()).decode("ascii")
    except (OSError, ValueError, Image.DecompressionBombError):
        return None


def _scene(paths, serial):
    """Store each real image once, even if it appears in several cases."""
    definitions, ids = [], []
    for i in range(9):
        uri = _frame_uri(paths[i]) if paths and i < len(paths) else None
        name = f"scene-{serial}-{i}" if uri else None
        if uri:
            definitions.append(f'<image id="{name}" width="448" height="448" href="{uri}"/>')
        ids.append(name)
    return definitions, ids


def _frame(ids, frame, label, indices=None):
    name = ids[frame]
    if not name and indices is None:
        return f'<figure><div class="absent">Image unavailable</div><figcaption>{label}</figcaption></figure>'
    body = f'<use href="#{name}"/>' if name else '<rect width="448" height="448" fill="#f2f4f8"/>'
    if indices is not None:
        body += '<rect width="448" height="448" fill="url(#raster)"/>'
        for n in indices:
            r, c = divmod(int(n), 16)
            body += (f'<rect x="{28*c+1}" y="{28*r+1}" width="26" height="26" '
                     f'fill="#ffcc35" fill-opacity=".70" stroke="#15223d" stroke-width="2">'
                     f'<title>Token {int(n)} · row {r} · column {c}</title></rect>')
        if not name:
            label += " · Positions only"
    return (f'<figure><svg viewBox="0 0 448 448" role="img" aria-label="{label}">'
            f'{body}</svg><figcaption>{label}</figcaption></figure>')


def _score_curve(values, start, end):
    if any((role, i) not in values for role in ROLES for i in range(9)):
        return '<p class="note">Adjacent-frame scores are incomplete. No curve is shown.</p>'
    y_max = max(max(abs(v) for v in values.values()) * 1.12, .001)
    x = lambda frame: 57 + frame * 67
    y = lambda score: 105 - 84 * score / y_max
    svg = ['<svg class="curve" viewBox="0 0 622 234" role="img" aria-label="AB and BA scores across the nine original frames">']
    for mark in (-y_max, 0, y_max):
        svg.append(f'<path d="M57 {y(mark)} H593" stroke="#b8c6d8" stroke-width="{1 if mark else 2}"/>'
                   f'<text x="49" y="{y(mark)+5}" text-anchor="end">{mark:.3g}</text>')
    for i in range(9):
        if i in (start, end):
            svg.append(f'<path d="M{x(i)} 18 V191" stroke="#8391a5" stroke-dasharray="4 4"/>')
        svg.append(f'<text x="{x(i)}" y="216" text-anchor="middle">{i}</text>')
    for role, color in (("ab", "#006d75"), ("ba", "#934395")):
        points = " ".join(f"{x(i)},{y(values[role, i]):.2f}" for i in range(9))
        dash = "" if role == "ab" else ' stroke-dasharray="7 4"'
        svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"{dash}/>')
        for i in range(9):
            score = values[role, i]
            svg.append(f'<circle cx="{x(i)}" cy="{y(score):.2f}" r="{5 if i in (start,end) else 3}" '
                       f'fill="{color}"><title>{role.upper()} · frame {i} · F = {score:.5f}</title></circle>')
    return "".join(svg) + "</svg>"


def _table(row):
    lines = []
    for which, delta, success in (("source", "source_raw", "source_success"),
                                  ("target", "cross_raw", "cross_success")):
        label = "Source" if which == "source" else "Swapped roles"
        role = ROLES[row[which + "_role"]]
        direction = "Increase" if row[which + "_direction"] == "raise" else "Decrease"
        before, diff = row[which + "_f0"], row[delta]
        result = '<b class="yes">Success</b>' if row[success] else '<b class="no">Failure</b>'
        lines.append(f'<tr><td class="{role.lower()}">{label} · {role}</td><td>{direction}</td>'
                     f'<td>{before:+.4f}</td><td>{before + diff:+.4f}</td>'
                     f'<td>{diff:+.4f}</td><td>{result}</td></tr>')
    return ('<div class="scroll"><table><thead><tr><th>Question</th><th>Prediction</th><th>Original F</th>'
            '<th>Patched F</th><th>Raw ΔF</th><th>Direction test</th></tr></thead><tbody>'
            + "".join(lines) + "</tbody></table></div>")


def _card(row, ids, curve):
    start, end = row["start"], row["end"]
    src, tgt = row["source_role"], row["target_role"]
    indices = sorted(int(n) for n in row["indices"])
    if len(set(indices)) != 8 or len(indices) != 8 or indices[0] < 0 or indices[-1] > 255:
        raise ValueError("Expected eight distinct token IDs between 0 and 255.")
    heading = '<b class="yes">Both questions met their targets</b>' if row["cross_success"] else '<b class="no">Target missed after the role swap</b>'
    questions = "".join(f'<p><b class="{role}">{ROLES[role]}</b> {_esc(row[which + "_question"])}</p>'
                        for which, role in (("source", src), ("target", tgt)))
    frames = "".join(_frame(ids, i, f"Frame {i}") for i in range(9))
    missing = ('<p class="note">Some or all original frames are unavailable. Blank grids display only the saved positions.</p>'
               if None in ids else "")
    validity = "Both questions passed IG completeness checks" if row["both_valid"] else "At least one IG completeness check failed"
    return f"""<article>
    <div class="meta">{heading} · Frame {start} ← frame {end} · {ALIGN[row["alignment"]]} · {validity}</div>
    <div class="key">{_esc(row['task_id'])}</div>
    {questions}<div class="strip">{frames}</div>{missing}
    <div class="panels">
      <div><h3>Eight positions shared by both questions</h3><div class="patch">
      {_frame(ids, start, f'Recipient frame {start}', indices)}
      {_frame(ids, end, f'Donor frame {end}', indices)}</div>
      <small>Position IDs · {", ".join(map(str, indices))}</small></div>
      <div><h3>Unpatched scores · <span class="ab">AB (solid)</span> · <span class="ba">BA (dashed)</span></h3>
      {_score_curve(curve, start, end)}</div>
    </div>{_table(row)}
    <p class="note">A positive effect indicates a change in the predicted target direction. The effect was <b>{row["cross_signed"]:+.4f}</b> for the original positions,
    {row["same_signed"]:+.4f} for positions selected by the target question and {row["random_signed"]:+.4f} on average for random positions.
    The two questions independently selected {int(row["overlap"])}/8 positions in common.</p></article>"""


_STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f3f5f8;color:#18263c;font:16px/1.6 system-ui,sans-serif}
main{width:min(1100px,94%);margin:2rem auto 5rem}header{color:#fff;background:#152945;border-radius:16px;padding:24px}
h1,h2,h3,p{margin:.4rem 0}h1{font-size:1.65rem}h2{margin-top:2rem;font-size:1.35rem}h3{font-size:1rem}
header p,nav,small,.note,.key{font-size:.9rem}header p{color:#e2edf8}nav a{color:#b5f7ee;margin-right:16px;display:inline-block}
article,.empty{margin:1rem 0;padding:22px;background:white;border:1px solid #dde2ea;border-radius:12px;break-inside:avoid}
.key,small,.note,.empty{color:#50647a;overflow-wrap:anywhere}.meta{font-size:.92rem;font-weight:600}.yes,.ab{color:#006d75}
.no{color:#ae410e}.ba{color:#934395}.strip,.patch,.panels{display:grid;gap:8px;margin:16px 0}
.strip{grid-template-columns:repeat(9,1fr)}.patch{grid-template-columns:1fr 1fr}.panels{grid-template-columns:4fr 5fr;gap:24px}
figure{margin:0}figure svg,.absent{width:100%;display:block;aspect-ratio:1;background:#f1f3f8;border-radius:4px}
.absent{display:grid;place-items:center;color:#63748b;font-size:.78rem}figcaption{text-align:center;font-size:.84rem}
.curve{width:100%;display:block;margin-top:1rem}.curve text{fill:#435973;font:15px system-ui,sans-serif}
.scroll{overflow:auto}table{width:100%;font-variant-numeric:tabular-nums;border-collapse:collapse;white-space:nowrap;text-align:right}
th,td{padding:8px 10px;border-bottom:1px solid #dae3ee}th{font-size:.9rem;background:#eef3f8}th:first-child,td:first-child{text-align:left}
@media(max-width:730px){.strip{grid-template-columns:repeat(3,1fr)}.panels{grid-template-columns:1fr}article,header{padding:14px}}
@media print{body{background:white;font-size:11pt}main{width:100%;margin:0}.panels{grid-template-columns:4fr 5fr}.strip{grid-template-columns:repeat(9,1fr)}
header{background:white;color:#18263c}header p{color:#18263c}nav{display:none}h2{break-after:avoid}}
"""


def make_cases(rows, out: Path, frame_lookup):
    """Render examples without selecting on the magnitude or numerical validity."""
    groups, curves, cache = defaultdict(list), defaultdict(dict), {}
    for row in rows:
        exp = row["axis"], row["task_id"]
        if row["method"] == "segment_ig":
            for side in ("source", "target"):
                role = row[side + "_role"]
                for frame, suffix in ((row["start"], "_f0"), (row["end"], "_f1")):
                    curves[exp].setdefault((role, frame), row[side + suffix])
        if row["source_success"]:
            groups[row["axis"], row["method"], bool(row["cross_success"])].append(row)
    parts, definitions, links = [], [], []
    for axis, title in AXES.items():
        for method, label in METHODS.items():
            anchor = f"{axis}-{method}"
            links.append(f'<a href="#{anchor}">{title} · {label}</a>')
            parts.append(f'<h2 id="{anchor}">{title} · {label}</h2>')
            for success in (True, False):
                group = groups[axis, method, success]
                if not group:
                    name = "Both questions met their targets" if success else "Only the source question met its target"
                    parts.append(f'<div class="empty">No examples in this group match “{name}”.</div>')
                    continue
                row = min(group, key=lambda r: (r["task_id"], r["source_role"], r["source_direction"],
                                               r["start"], r["end"]))
                key = axis, row["task_id"]
                if key not in cache:
                    try:
                        paths = frame_lookup(*key)
                    except (KeyError, OSError):
                        paths = None
                    images, cache[key] = _scene(paths, len(cache))
                    definitions.extend(images)
                parts.append(_card(row, cache[key], curves[key]))
    doc = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>Visual token interventions with swapped roles</title>
    <style>{_STYLE}</style><body>
    <svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>
      <pattern id="raster" patternUnits="userSpaceOnUse" width="28" height="28">
        <path d="M28 0H0V28" fill="none" stroke="#38455b" stroke-opacity=".35"/></pattern>
      {''.join(definitions)}</defs></svg>
    <main><header><h1>Does swapping roles reverse the effect of the same visual tokens?</h1>
    <p>The horizontal score is log P(left) − log P(right). The vertical score is log P(above) − log P(below). For each question, compare the recipient frame before and after patching.
    Success requires a score change greater than 0.001 in the predicted direction. Alignment compares that direction to the change in the target score from the intact recipient frame to the intact donor frame.</p>
    <p>Within each group, we sort source successes by task ID, source role, source direction and frame number. We show the first success and the first failure after swapping roles.
    Summary statistics include source failures as well. Yellow squares mark token positions on the 16 × 16 grid. IDs start at zero in the upper left and increase across each row.
    The intervention patches visual representations. The images show the original pixels.</p>
    <nav>{''.join(links)}</nav></header>{''.join(parts)}</main></body></html>"""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cases.html").write_text(doc, encoding="utf-8")
