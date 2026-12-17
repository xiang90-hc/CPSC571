"""Offline paired case sheets for cross-template transfer."""
from __future__ import annotations

from base64 import b64encode
from collections import defaultdict
from html import escape
from io import BytesIO
from pathlib import Path
from statistics import fmean

from PIL import Image, ImageOps

from protocol import METHODS, PROMPTS, ROLES, THRESHOLDS

AXES = {"left_right": "Left/right", "above_below": "Above/below"}
GROUPS = {
    "win": "Higher W with the minimum rule",
    "loss": "Higher W with the mean rule",
    "tie": "Equal W, different positions",
    "same": "Equal W, same positions",
}
SHOW = ("robust", "mean", "grad_robust", "random_search", "random", "feature", "max_min", "uniform")
SOURCE, TEST = PROMPTS[:2], PROMPTS[2:]


def _effects(row, prompts):
    return [row[f"{p}_{r}"] for p in prompts for r in ROLES]


def _w(row):
    return min(_effects(row, TEST))


def _group(condition):
    a, b = condition["robust"][0], condition["mean"][0]
    diff = _w(a) - _w(b)
    if diff:
        return "win" if diff > 0 else "loss"
    return "same" if set(a["indices"]) == set(b["indices"]) else "tie"


def _photo(path, name):
    # Match the frozen Qwen scorer's actual input preprocessing.
    with Image.open(path) as im:
        image = ImageOps.pad(ImageOps.exif_transpose(im).convert("RGB"), (448, 448),
                             method=Image.Resampling.LANCZOS, color=(128, 128, 128))
        data = BytesIO()
        image.save(data, "PNG")
    uri = "data:image/png;base64," + b64encode(data.getvalue()).decode("ascii")
    return f'<image id="{name}" width="448" height="448" href="{uri}"/>'


def _frame(name, caption, ids=(), common=()):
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
            color, text = ("#ffcf54", "shared") if n in common else ("#6eeadb", "other")
            shape += (f'<rect x="{28*x+1}" y="{28*y+1}" width="26" height="26" '
                      f'fill="{color}" fill-opacity=".82" stroke="#152638" stroke-width="2">'
                      f'<title>Token {n} · row {y} · column {x} · {text}</title></rect>')
        visual = f'<svg role="img" aria-label="{label}" viewBox="0 0 448 448">{shape}</svg>'
    return f'<figure>{visual}<figcaption>{label}</figcaption></figure>'


_STYLE = """
*{box-sizing:border-box}body{margin:0;color:#193247;background:#f0f5f6;font:16px/1.6 system-ui,"Microsoft Yahei",sans-serif}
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
.panels{display:grid;margin:16px 0}
.panels{grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}figure{margin:0}
figure svg,.blank{width:100%;display:block;aspect-ratio:1;background:#edf2f3;border-radius:4px}
.blank{display:grid;place-items:center;color:#506b7b;font-size:.8rem}
figcaption{text-align:center;font-size:.88rem}tbody tr:nth-child(-n+2){background:#f4fcfa}
.legend{font-size:.94rem}.legend span{white-space:nowrap}.legend span:before{content:"";display:inline-block;width:.8rem;height:.8rem;border:1px solid #152638;vertical-align:middle;margin:0 .3rem}
.common:before{background:#ffcf54}.only:before{background:#6eeadb}
h4,details{margin-top:18px}summary{cursor:pointer;font-weight:600;color:#00665f}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{padding:7px 10px;border-bottom:1px solid #d9e4e7;font-size:.92rem}
thead{background:#ebf3f4}th:first-child{text-align:left}.back{display:block;text-align:right;font-size:.9rem}
@media(max-width:740px){nav,.panels{grid-template-columns:1fr}
header,article,nav{padding:14px}h1{font-size:1.35rem}.panels figure{max-width:448px;width:100%;margin:auto}}
@media print{body,header,header p{background:white;color:#193247;font-size:10pt}main{width:100%;margin:0}nav,.back{display:none}
article{break-before:page;padding:0;border:0}h2{break-after:avoid}.panels{grid-template-columns:repeat(3,1fr)}
th,td{padding:4px;font-size:9pt}}
"""


def _number(value):
    return f'<td title="{value!r}">{value:+.5f}</td>'


def _table(headers, body):
    heading = "".join(f"<th>{h}</th>" for h in headers)
    return (f'<div class="scroll"><table><thead><tr>{heading}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def _overview(condition, prompts):
    body = []
    source = prompts == SOURCE
    for method in SHOW:
        samples = [_effects(r, prompts) for r in condition[method]]
        minima = [min(effects) for effects in samples]
        cells = "".join(_number(fmean(column)) for column in zip(*samples))
        cells += _number(fmean(minima))
        if source:
            cells += _number(fmean(map(fmean, samples)))
        else:
            success = sum(x > THRESHOLDS[0] for x in minima)
            cells += f"<td>{success}/{len(samples)}</td>"
        body.append(f"<tr><th>{METHODS[method]}</th>{cells}</tr>")
    metrics = ("Minimum", "Mean") if source else ("W", "Joint successes")
    return _table(["Method", "Original AB", "Original BA", "Reversed AB", "Reversed BA", *metrics], body)


def _details(condition, sign):
    body = []
    for method in METHODS:
        for row in sorted(condition[method], key=lambda r: r["repeat"]):
            label = METHODS[method]
            if len(condition[method]) > 1:
                label += f' · #{row["repeat"] + 1}'
            ids = ", ".join(map(str, row["indices"]))
            directed = _effects(row, PROMPTS)
            raw = [x * (sign if i % 2 == 0 else -sign) for i, x in enumerate(directed)]
            cells = "".join(map(_number, [*directed, _w(row), *raw]))
            body.append(f"<tr><th>{label}</th><td>{ids}</td>{cells}</tr>")
    columns = [f"{p} {r}" for p in ("Source original", "Source reversed", "Test original", "Test reversed") for r in ("AB", "BA")]
    return _table(["Method", "Position IDs", *columns, "W", *["ΔF " + c for c in columns]], body)


def _card(condition, names, group, count, anchor):
    a, b = condition["robust"][0], condition["mean"][0]
    start, end = a["start"], a["end"]
    recv, donor = names[start], names[end]
    sign = {"raise": 1, "lower": -1}[a["ABgoal"]]
    arrows = ("↑", "↓") if sign > 0 else ("↓", "↑")
    questions = []
    for p, label in zip(PROMPTS, ("Source original", "Source reversed", "Test original", "Test reversed")):
        for role, arrow in zip(ROLES, arrows):
            text = escape(a[f"{p}_question_{role}"])
            questions.append(f"<p><b>{label} {role.upper()} {arrow}</b> {text}</p>")

    shared = set(a["indices"]) & set(b["indices"])

    def marked(m):
        return _frame(recv, METHODS[m], condition[m][0]["indices"], shared)

    warning = ('<p class="warn">Original image unavailable. The empty grid shows only the saved visual positions.</p>'
               if None in (recv, donor) else "")
    valid = "IG passed the completeness check for both questions" if a["both_valid"] else "IG failed the completeness check for at least one question"
    delta = _w(a) - _w(b)
    return f"""<article id="{anchor}">
    <div class="top"><h3>{GROUPS[group]}</h3><span>Conditions in this group · {count}</span></div>
    <p class="id">{escape(a['task_id'])} · {escape(str(a['pair_id']))} · {escape(a['movement'])} · {valid}</p>
    <p><b>ΔW {delta:+.6g}</b> · minimum rule {_w(a):+.6g} minus mean rule {_w(b):+.6g}.
    Target directions are AB {arrows[0]}, BA {arrows[1]}.</p>
    <div class="prompts">{''.join(questions[4:])}</div>
    <details><summary>Source questions</summary><div class="prompts">{''.join(questions[:4])}</div></details>
    <p class="legend">Features from frame {end} replace the corresponding positions in frame {start}. The two IG rules share <b>{len(shared)}/8</b> positions.
    <span class="common">Selected positions common to both IG rules</span> <span class="only">Other selected positions</span></p>
    {warning}<div class="panels">
    {_frame(recv, f'Recipient frame {start}')}{marked('robust')}{marked('mean')}
    {_frame(donor, f'Donor frame {end}')}{marked('grad_robust')}{marked('random_search')}
    </div>
    <p>All boxes appear on the recipient frame. Random search uses as many candidates as the IG pool, which has {a['n_ig']} distinct sets of positions.
    The Gradient × Δ pool has {a['n_grad']} sets. Equal candidate counts can still entail different computational costs.</p>
    <h4>Signed effects on the rephrased questions with positions fixed</h4>
    {_overview(condition, TEST)}
    <p>Each column averages repeated trials. For W, first take the minimum of the four effects in each trial, then average those minima. The success fraction counts successful trials over all outputs of the method in this condition.</p>
    <details><summary>Measured effects and selection criteria on source questions</summary>
    <p>The two IG rules maximize either the minimum or the mean of four source effects. The table shows the source performance of the positions each method selected.</p>
    {_overview(condition, SOURCE)}</details>
    <details><summary>All methods, repeats, position IDs, signed effects and raw changes ΔF</summary>
    <p>Position IDs run row by row starting at 0 in the upper left. Scroll horizontally to inspect raw ΔF values. The IG oracle uses test effects to establish a post hoc upper bound.</p>
    {_details(condition, sign)}</details>
    <a class="back" href="#top">Back to contents ↑</a></article>"""


def make_cases(rows, directory: Path, frames, mode):
    """Embed adjacent frames and one deterministic example per axis and W comparison."""
    if mode not in ("full", "pilot"):
        raise ValueError("Expected full or pilot")
    conditions = defaultdict(lambda: defaultdict(list))
    for row in rows:
        ids = row["indices"]
        if len(ids) != 8 or len(set(ids)) != 8 or min(ids) < 0 or max(ids) > 255:
            raise ValueError("Expected eight distinct token IDs in [0, 255]")
        if not 0 <= row["start"] < 8 or row["end"] != row["start"] + 1:
            raise ValueError("Expected adjacent frames")
        key = row["axis"], row["task_id"], row["start"], row["ABgoal"]
        conditions[key][row["method"]].append(row)
    groups = defaultdict(list)
    for key, condition in sorted(conditions.items()):
        groups[key[0], _group(condition)].append(key)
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
            key = bucket[0]
            scene = key[:2]
            start = key[2]
            if scene not in cache:
                paths = frames(*scene)
                if paths is not None and len(paths) != 9:
                    raise ValueError("Expected nine frames")
                cache[scene] = paths, {}
            paths, names = cache[scene]
            for i in (start, start + 1):
                if i in names:
                    continue
                names[i] = None
                if paths is not None:
                    name = f"scene-{len(definitions)}"
                    definitions.append(_photo(paths[i], name))
                    names[i] = name
            cards.append(_card(conditions[key], names, g, len(bucket), anchor))
        links.append("</div>")
    pilot = ('<p class="warn"><b>PILOT</b> This run checks the workflow only. Draw conclusions from the full run.</p>' if mode == "pilot" else "")
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>Transfer across prompts with fixed visual positions</title>
    <style>{_STYLE}</style></head><body>
    <svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>
      <pattern id="raster" patternUnits="userSpaceOnUse" width="28" height="28">
        <path d="M28 0H0V28" fill="none" stroke="#38455b" stroke-opacity=".4"/></pattern>
      {''.join(definitions)}</defs></svg>
    <main id="top"><header><a href="report.html">← Summary results</a><h1>Can the same 8 positions still affect all four questions after rephrasing?</h1>
    {pilot}<p>Both rules draw from the same pool of IG candidates. The source questions cover both object roles (AB and BA) and both answer orders.
    Each rule selects positions by the minimum or mean source effect, then holds them fixed for a new prompt that names the reference object first. Boxes mark replaced visual features on a 16 × 16 grid. Image pixels stay unchanged.</p>
    <p>F is the logit difference left minus right for horizontal questions and above minus below for vertical questions. ΔF equals F after patching minus F on the recipient frame.
    ↑ uses ΔF and ↓ uses −ΔF, so positive values indicate movement toward the target. W is the smallest of the four signed test effects. Higher values are better.
    Joint success requires W strictly above {THRESHOLDS[0]}. It measures score movement alone and implies neither a correct answer nor a change of answer.</p>
    <p>We group cases by axis and by which rule wins on unrounded W. For ties we distinguish identical and different sets of positions. We sort each group by task ID, recipient frame and AB goal, then take the first entry.
    The index gives condition counts. The examples illustrate each outcome for inspection. Hover over a value to see its full precision.</p>
    </header><nav>{''.join(links)}</nav>{''.join(cards)}</main></body></html>"""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "cases.html").write_text(doc, encoding="utf-8")
