"""Descriptive, receipt-independent recomputation from the preregistered trial table."""
import hashlib
import math
import re
from collections import Counter
from pathlib import Path

BAND = 0.001
REFERENTS = ("cup", "bottle")
ORDERS = ("above_below", "below_above")
DIRECTIONS = ("down", "up")
STEPS = (0, 28, 42, 56, 70, 84)
METHODS = ("endpoint_ig", "visual_progress", "geometry_progress", "endpoint_change")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def finite(value, name):
    if isinstance(value, bool):
        raise ValueError(name + " must be numeric")
    value = float(value)
    require(math.isfinite(value), name + " must be finite")
    return value


def binary_word(m, band):
    return "above" if m > band else "below" if m < -band else "undecided"


def keyed(items, name):
    out = {}
    for item in items:
        key = item["trial_id"]
        require(key and key not in out, "Duplicate " + name + " trial_id: " + key)
        out[key] = item
    return out


def validated_rows(trials, scores):
    design, measured = keyed(trials, "preregistered"), keyed(scores, "measured")
    require(len(design) in (40, 184) and design.keys() == measured.keys(),
            "Require all 40 endpoint or all 184 registered trials, with identical measured IDs")
    scenes, by_cell, cells_by_scene, object_sets = {}, {}, {}, set()
    for tid, t in design.items():
        row = measured[tid]
        for name, value in t.items():
            if name in row:
                require(str(row[name]) == str(value), f"{tid}: measured {name} differs from trial registry")
        require(t["split"] in ("dev", "test", "confirm"), f"{tid}: invalid split")
        mover, direction, disp = t["mover"], t["direction"], int(t["displacement_px"])
        upper, lower = t["baseline_upper_object"], t["baseline_lower_object"]
        target, ref, order = t["target"], t["referent"], t["answer_order"]
        require({upper, lower} == set(REFERENTS) and target == "apple" and ref in REFERENTS and order in ORDERS,
                f"{tid}: invalid roles/order")
        layout = t["layout"]
        if mover == "none":
            require((direction, disp, t["phase"]) == ("none", 0, "endpoint40"), "Invalid baseline")
        else:
            require(mover in ("apple", upper, lower) and direction in DIRECTIONS and disp in STEPS[1:],
                    f"{tid}: unknown motion")
            phase = "target16" if mover == "apple" else "endpoint40" if disp == 84 else "intermediate128"
            require(t["phase"] == phase and (mover != "apple" or disp == 84), f"{tid}: wrong phase")
        dy = disp * (1 if direction == "down" else -1)
        xy = {"apple": (224,224), upper: (84,168), lower: (364,280)}
        for name,(x,y) in xy.items():
            expected = (x,y + (dy if mover == name else 0))
            require((int(t[name+"_center_x_px"]),int(t[name+"_center_y_px"])) == expected,
                    f"{tid}: wrong coordinates for {name}")
        require(int(t["canvas_width_px"]) == 448 == int(t["canvas_height_px"]), f"{tid}: invalid canvas")
        delta = int(t[ref+"_center_y_px"]) - int(t["apple_center_y_px"])
        truth = "aligned" if delta == 0 else "above" if delta > 0 else "below"
        require(t["correct_word"] == truth and int(t["has_binary_truth"]) == int(delta != 0),
                f"{tid}: truth disagrees with geometry")
        objects = tuple(str(t[n+"_cutout_id"]) for n in ("apple", *REFERENTS))
        require(len(set(objects)) == 3, f"{tid}: repeated cutout")
        object_sets.add(objects)
        digest = row["image_sha256"]
        require(isinstance(digest,str) and re.fullmatch(r"[0-9a-f]{64}", digest), f"{tid}: invalid image digest")
        scene = t["scene_id"]
        geom = (layout, mover, direction, disp)
        require(scenes.setdefault(geom,(scene,digest)) == (scene,digest)
                and cells_by_scene.setdefault(scene,geom) == geom, f"{tid}: scene/geometry/image mismatch")
        a, b = finite(row["logit_above"],"logit_above"), finite(row["logit_below"],"logit_below")
        margin = finite(a-b,"margin")
        word = binary_word(margin,BAND)
        require(math.isclose(finite(row["margin"], "margin"), margin, rel_tol=1e-7, abs_tol=1e-7)
                and row["prediction"] == word, f"{tid}: recorded choice/margin disagrees with logits")
        require(0 <= finite(row["pair_probability"],"pair_probability") <= 1 + 1e-6, f"{tid}: impossible token mass")
        require(0 < finite(row["vocab_top_probability"],"vocab_top_probability") <= 1 + 1e-6,
                f"{tid}: invalid vocabulary top probability")
        require(isinstance(row["vocab_top_token"],str) and int(row["vocab_top_id"]) >= 0 and
                int(row["above_id"]) >= 0 and int(row["below_id"]) >= 0 and int(row["above_id"]) != int(row["below_id"]),
                f"{tid}: invalid candidate/top token IDs")
        if row["vocab_top_id"] in (row["above_id"],row["below_id"]):
            require(margin == 0 or (int(row["vocab_top_id"]) == int(row["above_id"])) == (margin > 0),
                    f"{tid}: full-vocabulary top word conflicts with logits")
        key = (*geom,ref,order)
        require(key not in by_cell, f"{tid}: duplicate question cell")
        by_cell[key] = dict(t, image=row["image"], image_sha256=digest, margin=margin, truth=truth,
                            word=word, correct=None if truth=="aligned" else truth == word)
    require(len(object_sets)==1 and len({t["split"] for t in design.values()})==1,
            "Analyze one frozen triple and split at a time")
    require(len({v[1] for v in scenes.values()}) == len(scenes), "Distinct geometry shares a frame hash")
    counts = Counter(t["phase"] for t in design.values())
    expected = {"endpoint40":40}
    if len(design) == 184:
        expected.update(intermediate128=128,target16=16)
    require(counts == expected and len(scenes) == len(design)//4, "Incomplete phase or scene inventory")
    layouts = {t["layout"]:(t["baseline_upper_object"],t["baseline_lower_object"]) for t in design.values()}
    require(len(layouts)==2 and set(layouts.values()) == {REFERENTS,tuple(reversed(REFERENTS))},
            "Both exchanged identity layouts are required")
    for r in by_cell.values():
        require(layouts[r["layout"]] == (r["baseline_upper_object"],r["baseline_lower_object"]), "Layout roles changed")
    require(len({(int(r["above_id"]),int(r["below_id"])) for r in measured.values()}) == 1,
            "Candidate token IDs vary across questions")
    return layouts, by_cell


def sampled_transitions(rows):
    """All signed changes on adjacent samples and all decisive-bracket reversals."""
    decisions = [(int(r["displacement_px"]),r["word"]) for r in rows if r["word"]!="undecided"]
    flips = [[d0,d1] for (d0,w0),(d1,w1) in zip(decisions,decisions[1:]) if w0!=w1]
    signs = [(r["margin"]>0)-(r["margin"]<0) for r in rows]
    adjacent = [{"start":int(a["displacement_px"]), "end":int(b["displacement_px"]),
                 "delta_margin":b["margin"]-a["margin"],"raw_sign_before":x,"raw_sign_after":y,
                 "raw_strict_flip":x*y<0,"decisive_strict_flip":
                 a["word"]!="undecided" and b["word"]!="undecided" and a["word"]!=b["word"]}
                for a,b,x,y in zip(rows,rows[1:],signs,signs[1:])]
    return dict(decisive_flip_intervals=flips,first_flip_interval=flips[0] if flips else None,
                repeated_flip=len(flips)>1,decisive_samples=len(decisions),
                undecided_samples=[int(r["displacement_px"]) for r in rows if r["word"]=="undecided"],
                adjacent=adjacent)


def analyze_behavior(trials, scores):
    layouts, cells = validated_rows(trials,scores)
    groups, curves = [], []
    for layout,(upper,lower) in sorted(layouts.items()):
        for direction in DIRECTIONS:
            cross = upper if direction=="down" else lower
            sign = 1 if direction=="down" else -1
            for order in ORDERS:
                base = [cells[layout,"none","none",0,ref,order] for ref in (upper,lower)]
                upper_moved = [cells[layout,upper,direction,84,ref,order] for ref in (upper,lower)]
                lower_moved = [cells[layout,lower,direction,84,ref,order] for ref in (upper,lower)]
                six = base+upper_moved+lower_moved
                mu_u, ml_u = [r["margin"] for r in upper_moved]
                mu_l, ml_l = [r["margin"] for r in lower_moved]
                failures = [{"trial_id":r["trial_id"],"prediction":r["word"],"truth":r["truth"],"margin":r["margin"]}
                            for r in six if not r["correct"]]
                groups.append(dict(layout=layout,direction=direction,order=order,upper=upper,lower=lower,
                                   crossing_mover=cross, passed=not failures, failures=failures,
                                   trial_ids=[r["trial_id"] for r in six],mu_Iu=mu_u,mu_Il=mu_l,ml_Iu=ml_u,ml_Il=ml_l,
                                   delta_mu=mu_u-mu_l,delta_ml=ml_u-ml_l,
                                   K=sign*((mu_u-mu_l)-(ml_u-ml_l))/2))
                if len(cells)==184:
                    for mover in (upper,lower):
                        for ref in (upper,lower):
                            rows=[cells[layout,"none","none",0,ref,order]]+[
                                cells[layout,mover,direction,step,ref,order] for step in STEPS[1:]]
                            curves.append(dict(layout=layout,mover=mover,ref=ref,direction=direction,order=order,
                                          crossing_motion=mover==cross, samples=[
                                              dict(trial_id=r["trial_id"],scene_id=r["scene_id"],displacement=step,
                                                   margin=r["margin"],truth=r["truth"],word=r["word"])
                                              for step,r in zip(STEPS,rows)], **sampled_transitions(rows)))
    values=list(cells.values())
    truth_n=sum(r["truth"]!="aligned" for r in values)
    require(truth_n == (40 if len(values)==40 else 176), "Wrong number of binary geometry labels")
    return dict(split=values[0]["split"], cutout_ids={n:str(values[0][n+"_cutout_id"]) for n in ("apple",*REFERENTS)},
                n_trials=len(values), n_scenes=len(values)//4,
                n_binary_truth=truth_n,n_correct=sum(r["correct"] is True for r in values),
                n_undecided=sum(r["word"]=="undecided" for r in values),
                k_of_8=sum(g["passed"] for g in groups),mean_K=math.fsum(g["K"] for g in groups)/8,
                groups=groups,trajectories=curves)


def _binom_cdf(n,k,p):
    return math.fsum(math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(k+1))


def _decreasing_root(n,k,value):
    lo,hi=0.,1.
    for _ in range(65):
        mid=(lo+hi)/2
        if _binom_cdf(n,k,mid)>value:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2


def clopper_pearson(k,n):
    return [0. if k==0 else _decreasing_root(n,k-1,.975),
            1. if k==n else _decreasing_root(n,k,.025)]


def _group_effects(records,objective,order):
    seen, valid = set(), []
    for path in records:
        key = (path["layout"],path["direction"])
        require(key not in seen and path["direction"] in DIRECTIONS, "Duplicate/invalid crossing")
        seen.add(key)
        obj=path["objectives"].get(objective)
        if obj is None or obj.get("status")!="complete":
            continue
        effects={}
        for method in METHODS:
            pair=obj["methods"][method]["effects"][order]
            effects[method] = {d:finite(pair[d],d) for d in ("forward","reverse")}
        valid.append(effects)
    require(len(seen)<=4, "More than four crossing paths")
    counts=Counter(layout for layout,_ in seen)
    complete=(len(valid)==4 and len(counts)==2 and all(n==2 for n in counts.values()))
    means={m:{d:math.fsum(v[m][d] for v in valid)/4 for d in ("forward","reverse")} for m in METHODS} if complete else None
    return dict(valid_trajectories=len(valid), expected_trajectories=4, means=means)


def confirmation_summary(frozen_ids, behavior_by_id, attr_by_id):
    ids=list(frozen_ids)
    require(len(ids)<=12 and len(set(ids))==len(ids) and set(behavior_by_id)<=set(ids) and set(attr_by_id)<=set(ids),
            "Invalid preregistered confirmation triple set")
    got = [behavior_by_id[i] for i in ids if i in behavior_by_id]
    used=set()
    for summary in got:
        require(summary["split"] in ("test", "confirm") and len(summary["groups"])==8, "Need full confirmation endpoint trial groups")
        cutouts=set(summary["cutout_ids"].values())
        require(len(cutouts)==3 and not (used & cutouts), "Confirmation triples share cutout identities")
        used.update(cutouts)
    passed=sum(s["k_of_8"]==8 for s in got)
    behavior=dict(locked=len(ids),measured=len(got),fully_selective=passed,
        possible_successes_of_planned_12=[passed,passed+12-len(got)],
        complete_locked_interval95=clopper_pearson(passed,len(got)) if got and len(got)==len(ids) else None,
        positive_mean_K=sum(s["mean_K"]>0 for s in got),zero_mean_K=sum(s["mean_K"]==0 for s in got),
        negative_mean_K=sum(s["mean_K"]<0 for s in got),per_triple={
        i:{"k_of_8":behavior_by_id[i]["k_of_8"],"K":[g["K"] for g in behavior_by_id[i]["groups"]],
           "mean_K":behavior_by_id[i]["mean_K"]} if i in behavior_by_id else None for i in ids})
    results={}
    for obj in ("contrast","single"):
        for order in ORDERS:
            group={i:_group_effects(attr_by_id.get(i,[]),obj,order) for i in ids}
            comparators={}
            for baseline in ("endpoint_ig","geometry_progress","endpoint_change"):
                directions={}
                for d in ("forward","reverse"):
                    diffs={i:g["means"]["visual_progress"][d]-g["means"][baseline][d]
                           for i,g in group.items() if g["means"] is not None}
                    n=len(diffs)
                    wins=sum(v>0 for v in diffs.values())
                    directions[d]=dict(per_triple_difference=diffs,complete_triples=n,wins=wins,
                            ties=sum(v==0 for v in diffs.values()),possible_wins_of_planned_12=[wins,wins+12-n],
                            complete_case_mean_difference=math.fsum(diffs.values())/n if diffs else None)
                tested=(len(ids)==12 and all(x["complete_triples"]==12 for x in directions.values()))
                decision=(all(x["complete_case_mean_difference"]>=.10 and x["wins"]>=10
                              for x in directions.values()) if tested else None)
                comparators[baseline]=dict(directions=directions,
                    passes_prespecified_advantage=decision if baseline in ("endpoint_ig","geometry_progress")
                    and order=="above_below" else None)
            results[obj+"_"+order]=dict(per_triple=group,visual_minus_baseline=comparators)
    primary=results["contrast_above_below"]["visual_minus_baseline"]
    geometry=primary["geometry_progress"]["passes_prespecified_advantage"]
    endpoint=primary["endpoint_ig"]["passes_prespecified_advantage"]
    return dict(behavior=behavior,attribution=results,primary_endpoint_advantage=endpoint,
                primary_beyond_geometry=(endpoint and geometry) if endpoint is not None and geometry is not None else None,
                limitations="Repeated frames, orders and questions are paired within each triple. Missing paths create unresolved triples. The 12-triple threshold applies only at complete prespecified coverage.")


def write_gallery(path, trials, scores, attributions=(), image_root=None):
    """Write self-contained HTML. image_root can also be a list of artifact directories."""
    import base64
    from html import escape
    import os

    path = Path(path)
    trials,scores=list(trials),list(scores)
    layouts,cells=validated_rows(trials,scores)
    summary=analyze_behavior(trials,scores)
    names=scores[0].get("object_names") or {k:k for k in ("apple",*REFERENTS)}
    roots=[path.parent] if image_root is None else (
        [Path(image_root)] if isinstance(image_root,(str,os.PathLike)) else list(map(Path,image_root)))
    e=lambda x: escape(str(x),quote=True)
    assets={}
    for raw in scores:
        scene=raw["scene_id"]
        if scene in assets:
            continue
        file=Path(raw["image"])
        require(not file.is_absolute() and ".." not in file.parts and file.suffix.lower()==".png","Invalid local PNG reference")
        data=None
        for root in roots:
            root=root.resolve()
            p=(root/file).resolve()
            if p.is_relative_to(root) and p.is_file():
                candidate=p.read_bytes()
                if hashlib.sha256(candidate).hexdigest()==raw["image_sha256"]:
                    data=candidate
                    break
        require(data is not None and data.startswith(b"\x89PNG\r\n\x1a\n"),f"Cannot verify PNG for {scene}")
        assets[scene]=(f"image-{len(assets)}",base64.b64encode(data).decode("ascii"))
    parts=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Frame-by-frame spatial judgments</title>
<style>body{margin:0 auto;padding:24px;max-width:1500px;background:#f6f7f5;color:#1c2827;font:16px/1.5 system-ui,sans-serif}h1,h2{line-height:1.2}section{background:white;border:1px solid #c7d3ce;padding:18px;margin:16px 0;border-radius:7px}summary,select{cursor:pointer}figure{margin:0;min-width:165px}figcaption{font-size:13px}svg.frame{width:100%;max-width:225px;display:block;border:1px solid #aaa} .strip{display:grid;grid-auto-flow:column;grid-auto-columns:minmax(175px,1fr);gap:12px;overflow-x:auto}small{color:#424f4c}.wrong{font-weight:650;color:#952d17}.tie{color:#715504}table{border-collapse:collapse;display:block;max-width:100%;overflow:auto}td,th{border-bottom:1px solid #d0d8d5;padding:5px 9px;text-align:left} .overlay{display:none}body[data-method=endpoint_ig] .endpoint_ig,body[data-method=visual_progress] .visual_progress,body[data-method=geometry_progress] .geometry_progress,body[data-method=endpoint_change] .endpoint_change{display:inline} [data-order=above_below] .score-below_above,[data-order=below_above] .score-above_below{display:none} select{font:inherit;margin-right:12px} [data-objective=contrast] .obj-single,[data-objective=single] .obj-contrast{display:none} .chart{width:min(620px,100%);height:auto} h3{margin:.8em 0 .4em}li{overflow-wrap:anywhere}</style><body data-method="endpoint_ig" data-order="above_below" data-objective="contrast">
<h1>Frame-by-frame spatial judgments</h1>''']
    parts.append(f'<p>{e(summary["split"])} · {summary["n_scenes"]} images · {summary["n_trials"]} image-question pairs · Endpoint groups with all six answers correct {summary["k_of_8"]}/8.</p>')
    parts.append('''<label>Answer order <select onchange="document.body.dataset.order=this.value"><option value="above_below">above / below</option><option value="below_above">below / above</option></select></label>''')
    if any("single" in a["objectives"] for a in attributions):
        parts.append('''<label>Attribution objective <select onchange="document.body.dataset.objective=this.value"><option value="contrast">Score difference between questions about moving and stationary references</option><option value="single">Question about the moving reference only</option></select></label>''')
    if attributions:
        parts.append('''<label>Endpoint tokens <select onchange="document.body.dataset.method=this.value"><option>endpoint_ig</option><option>visual_progress</option><option>geometry_progress</option><option>endpoint_change</option><option value="none">Hide</option></select></label>''')
    parts.append('<p>Each frame shows the margin, prediction and ground truth for each reference object. The margin is the logit for above minus the logit for below. An absolute margin of 0.001 or less is undecided.</p>')
    parts.append('<svg width="0" height="0" aria-hidden="true" style="position:absolute"><defs>')
    for key,png in assets.values():
        parts.append(f'<image id="{key}" width="448" height="448" href="data:image/png;base64,{png}"/>')
    parts.append('</defs></svg>')
    amap={}
    for a in attributions:
        key=(a["layout"],a["mover"],a["direction"])
        require(key not in amap,"Duplicate trajectory overlay")
        amap[key]=a

    def photo(scene,record):
        markup=[f'<svg class="frame" role="img" aria-label="{e(scene)}" viewBox="0 0 448 448"><use href="#{assets[scene][0]}"/>']
        if record:
            require(scene in (record["scene_ids"][0],record["scene_ids"][-1]),"Overlay on non-endpoint image")
            for obj_name in ("contrast","single"):
                objective=record["objectives"].get(obj_name,{})
                if objective.get("status")!="complete":
                    continue
                markup.append(f'<g class="obj-{obj_name}">')
                ny,nx=record["grid_shape"]
                require(ny==nx==16,"Unexpected post-merger visual grid")
                for method in METHODS:
                    ids=objective["methods"][method]["top8"]
                    require(len(ids)==8 and len(set(ids))==8 and all(type(j) is int and 0<=j<nx*ny for j in ids),
                            "Invalid endpoint top-8 indices")
                    markup.append(f'<g class="overlay {method}" fill="none" stroke="#9f145b" stroke-width="3">')
                    for j in ids:
                        x=448*(j%nx)/nx
                        y=448*(j//nx)/ny
                        markup.append(f'<rect x="{x+1.5}" y="{y+1.5}" width="{448/nx-3}" height="{448/ny-3}"><title>token {j}</title></rect>')
                    markup.append('</g>')
                markup.append('</g>')
        return ''.join(markup)+'</svg>'

    def figure(layout,mover,direction,step,caption,attr):
        rows=[cells[layout,mover,direction,step,ref,o] for o in ORDERS for ref in REFERENTS]
        scene=rows[0]["scene_id"]
        out=['<figure>',photo(scene,attr),f'<figcaption><strong>{e(caption)}</strong><br>']
        for o in ORDERS:
            out.append(f'<div class="score-{o}">')
            for r in rows:
                if r["answer_order"]!=o:
                    continue
                cls="tie" if r["word"]=="undecided" or r["truth"]=="aligned" else "wrong" if not r["correct"] else ""
                out.append(f'<div class="{cls}" title="{e(r["trial_id"])}">Reference {e(names[r["referent"]])} · {r["margin"]:+.4f}<br>Prediction {e(r["word"])} / Truth {e(r["truth"])}</div>')
            out.append('</div>')
        return ''.join(out)+'</figcaption></figure>'

    def chart(rows):
        # Plot only sampled positions; endpoints are labeled in pixels.
        ymax=max([.01]+[abs(r["margin"]) for pathrows in rows for r in pathrows])
        X=lambda d: 65+430*d/84
        Y=lambda m: 70-50*m/ymax
        svg=['<svg class="chart" viewBox="0 0 520 146" role="img" aria-label="Margins for the two questions across frames"><line x1="65" y1="70" x2="495" y2="70" stroke="#838d89"/>']
        for val in (ymax,0,-ymax):
            svg.append(f'<text font-size="12" x="58" text-anchor="end" y="{Y(val)+4}">{val:.2f}</text>')
        for d in STEPS:
            svg.append(f'<text font-size="12" x="{X(d)}" text-anchor="middle" y="142">{d}</text>')
        for rr,col in zip(rows,("#00605f","#a34123")):
            pts=[(X(int(r["displacement_px"])),Y(r["margin"])) for r in rr]
            svg.append('<polyline fill="none" stroke="'+col+'" stroke-width="2" points="'+' '.join(f'{x},{y}' for x,y in pts)+'"/>')
            for (x,y),r in zip(pts,rr):
                svg.append(f'<circle cx="{x}" cy="{y}" r="3" fill="{col}"><title>{e(r["trial_id"])} · {r["margin"]:+.5f}</title></circle>')
        return ''.join(svg)+'</svg>'

    for layout,(upper,lower) in sorted(layouts.items()):
        for mover in (upper,lower):
            for direction in DIRECTIONS:
                attr=amap.get((layout,mover,direction))
                indices=STEPS if len(cells)==184 else (0,84)
                parts.append(f'<section><h2>Upper slot {e(names[upper])} / lower slot {e(names[lower])} · {e(names[mover])} moves {direction}</h2><div class="strip">')
                for step in indices:
                    args=("none","none") if step==0 else (mover,direction)
                    parts.append(figure(layout,*args,step,f"{step} px",attr if step in (0,84) else None))
                parts.append('</div>')
                if len(cells)==184:
                    for o in ORDERS:
                        rows=[[cells[layout,"none","none",0,r,o]]+[cells[layout,mover,direction,d,r,o] for d in STEPS[1:]] for r in REFERENTS]
                        parts.append(f'<div class="score-{o}"><h3>Margin by displacement</h3><small>The horizontal axis shows displacement in pixels. Teal marks {e(names[REFERENTS[0]])} and brown marks {e(names[REFERENTS[1]])}.</small><br>'+chart(rows))
                        for r,pathrows in zip(REFERENTS,rows):
                            transitions=sampled_transitions(pathrows)
                            intervals=', '.join(f'{a}–{b}' for a,b in transitions["decisive_flip_intervals"]) or "none observed"
                            ties=', '.join(map(str,transitions["undecided_samples"])) or "none"
                            parts.append(f'<small>{e(names[r])} · Flip intervals {intervals} · Undecided samples {ties}</small><br>')
                        parts.append('</div>')
                if attr:
                    for obj_name in ("contrast","single"):
                        obj=attr["objectives"].get(obj_name)
                        if obj is None:
                            continue
                        parts.append(f'<div class="obj-{obj_name}">')
                        if obj["status"]=='complete':
                            parts.append('<h3>Measured effects of replacing eight tokens</h3>')
                            for o in ORDERS:
                                parts.append(f'<table class="score-{o}"><thead><tr><th>Method</th><th>Token indices</th><th>Insertion into the first frame</th><th>Restoration in the last frame</th></tr></thead><tbody>')
                                for m in METHODS:
                                    eff=obj["methods"][m]["effects"][o]
                                    indices=', '.join(str(i) for i in obj["methods"][m]["top8"])
                                    parts.append(f'<tr><td>{m}</td><td>{indices}</td><td>{float(eff["forward"]):+.5f}</td><td>{float(eff["reverse"]):+.5f}</td></tr>')
                                parts.append('</tbody></table>')
                        else:
                            parts.append('<p>The attribution did not converge numerically for this trajectory and objective.</p>')
                        parts.append('</div>')
                parts.append('</section>')
        if len(cells)==184:
            parts.append(f'<section><h2>Only the {e(names["apple"])} moves. Both references stay fixed · Upper slot {e(names[upper])} / lower slot {e(names[lower])}</h2><div class="strip">')
            parts.extend([figure(layout,"none","none",0,"Baseline",None),figure(layout,"apple","up",84,"Target up 84 px",None),
                          figure(layout,"apple","down",84,"Target down 84 px",None)])
            parts.append('</div></section>')
    parts.append('<section><h2>Results for the eight endpoint groups</h2><ul>')
    for g in summary["groups"]:
        bad=" · ".join(e(r["trial_id"])+f' ({e(r["prediction"])} / {e(r["truth"])})' for r in g["failures"]) or "All six answers correct"
        parts.append(f'<li>{e(g["layout"])} / {e(g["direction"])} / {e(g["order"])} · K={g["K"]:+.5f} · {bad}</li>')
    parts.append('</ul></section></body></html>')
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text("".join(parts),encoding="utf-8")
    os.replace(tmp,path)
    return path
