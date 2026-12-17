"""CPU reporting for a prepared run. All scientific contrasts reuse the original estimators."""
import argparse
from collections import Counter
import csv
import hashlib
from html import escape
import io
import json
import math
import os
from pathlib import Path
from urllib.parse import quote

from . import analysis

GOALS = ("contrast", "single")
ERRORS = (ValueError, TypeError, KeyError, IndexError, OSError)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe(parent, path):
    p = (parent / path).resolve()
    require(p.is_relative_to(parent.resolve()), f"Invalid output or artifact path: {path}")
    return p


def save(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name("." + path.name + ".writing")
    temp.write_text(text, encoding="utf-8", newline="")
    os.replace(temp, path)


def csv_file(path, rows, first):
    names = list(dict.fromkeys([*first, *(k for r in rows for k in r)]))
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=names, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                         if isinstance(v,(list,dict)) else v for k,v in row.items()})
    save(path, "\ufeff" + buf.getvalue())


def checked_score(run, trial, score, names, verified, run_key):
    from .cli import encoded
    require(run_key and score.get("run_key")==run_key, "score was produced by a different run")
    require(hashlib.sha256(encoded({k:v for k,v in score.items() if k!="record_sha256"})).hexdigest()
            == score.get("record_sha256"), "score receipt digest mismatch")
    for field, value in trial.items():
        if field in score:
            require(str(score[field]) == str(value), f"measurement/design mismatch in {field}")
    for field in ("trial_id","scene_id","referent","answer_order","image","mask","image_sha256","mask_sha256"):
        require(str(score[field]) == str(trial[field]), f"measurement/design mismatch in {field}")
    if names:
        require(names == score.get("object_names"), "model prompt/manifest object names differ")
    a, b = (analysis.finite(score[k], k) for k in ("logit_above","logit_below"))
    margin = analysis.finite(score["margin"],"margin")
    require(math.isclose(a-b,margin,rel_tol=1e-7,abs_tol=1e-7), "invalid recorded margin")
    require(score["prediction"] == analysis.binary_word(margin, analysis.BAND), "invalid forced choice")
    require(0 <= analysis.finite(score["pair_probability"],"pair_probability") <= 1.000001,
            "invalid candidate probability mass")
    for field in ("image","mask"):
        p=safe(run,score[field]); key=(str(p),score[field+"_sha256"])
        if key not in verified:
            require(sha(p)==key[1], f"{field} hash mismatch for {p.name}")
            verified.add(key)


def _bind_trajectory(settings, trials, scene_ids, run_identity):
    mode=run_identity.get("mode")
    if mode=="model":
        require(settings.get("schema_version")==2, "new run requires model-bound trajectory settings")
        require(bool(run_identity.get("model")) and
                settings["model"].get("weights_and_config")==run_identity["model"],
                "trajectory weights/config differ from locked model identity")
        expected_hash=run_identity.get("code",{}).get("attribution.py")
        require(bool(expected_hash) and settings.get("module_sha256")==expected_hash,
                "trajectory integrator differs from locked code identity")
    else:
        require(mode=="archived-dev-replay" and settings.get("schema_version")==1,
                "legacy attribution requires the archived development replay identity")
    for scene_id in scene_ids:
        rows=[r for r in trials if r["scene_id"]==scene_id]
        prompts={order:{r["referent"]:r["prompt"] for r in rows if r["answer_order"]==order}
                 for order in analysis.ORDERS}
        require(len(rows)==4 and prompts==settings["questions"],
                f"{scene_id}: trajectory questions differ from the registered trial prompts")


def verify_trajectory(path, trials, layout, direction, require_single, run_identity):
    """Verify the candidate seal and recompute effects and completeness from the retained measurements."""
    record, settings, ranked, seal = (read(path / name) for name in
            ("trajectory.json","settings.json","candidates.json","trajectory_receipt.json"))
    require(sha(path/"trajectory.json")==seal["trajectory_sha256"],"trajectory receipt hash mismatch")
    require(sha(path/"settings.json")==record["signature"]==ranked["signature"]==seal["signature"],
            "settings signature mismatch")
    require(sha(path/"candidates.json")==record["candidates_sha256"]==seal["candidates_sha256"],
            "candidate hash mismatch")
    source=[r for r in trials if r["layout"]==layout]
    mover=source[0]["baseline_upper_object" if direction=="down" else "baseline_lower_object"]
    require((record["layout"],record["mover"],record["direction"])==(layout,mover,direction),
            "trajectory receipt belongs to a different intervention")
    by_step={int(r["displacement_px"]):r for r in source if r["mover"]=="none" or
             (r["mover"]==mover and r["direction"]==direction)}
    seq=[by_step[k] for k in analysis.STEPS]
    require([r["scene_id"] for r in seq]==settings["scene_ids"]==record["scene_ids"],"different input scenes")
    require([r["image_sha256"] for r in seq]==settings["input_image_sha256"]==record["source_images_sha256"],
            "different input image hashes")
    _bind_trajectory(settings,source,record["scene_ids"],run_identity)
    goals=set(record["objectives"])
    require(goals==set(ranked["objectives"]) and (goals==set(GOALS) if require_single
            else goals in (set(GOALS), {"contrast"})), "missing or unexpected registered objective")
    require(record["grid_shape"]==[16,16], "unexpected merged token grid")
    d=1 if direction=="down" else -1
    other=next(r for r in analysis.REFERENTS if r!=mover)
    controls=record["endpoint_injection_controls"]
    close=lambda a,b: math.isfinite(a) and math.isfinite(b) and math.isclose(a,b,rel_tol=1e-7,abs_tol=1e-7)
    for side,opposite in (("start","end"),("end","start")):
        for order in analysis.ORDERS:
            for intervention in ("injection","empty","self","full"):
                for ref in analysis.REFERENTS:
                    native=record["native_margins"][opposite if intervention=="full" else side][order][ref]
                    actual=controls[side][order][intervention]["margins"][ref]
                    require(abs(actual-native)<=0.001, f"failed {intervention} end-to-end parity")
    for goal,obj in record["objectives"].items():
        frozen=ranked["objectives"][goal]
        require({k:v for k,v in obj.items() if k!="methods"}=={k:v for k,v in frozen.items() if k!="methods"},
                "objective differs from frozen ranking")
        require(set(obj["methods"])==set(frozen["methods"])==set(analysis.METHODS), "missing comparison method")
        tol=.01+.02*abs(obj["FT"]-obj["F0"])
        hist=obj["history"]
        prec=[item["steps"] for item in hist]
        require(prec==[40,80,160][:len(prec)] and prec and obj["precision_per_path"]==prec[-1]
                and close(tol,obj["completeness_tolerance"]), "unexpected quadrature/tolerance")
        decisions=[]
        for item in hist:
            residuals=item["signed_completeness_residual"]
            require(set(residuals)==set(analysis.METHODS)-{"endpoint_change"} and
                    all(math.isfinite(v) for v in residuals.values()),"invalid integration residuals")
            decisions.append(max(abs(x) for x in residuals.values())<=tol)
        settled=decisions[-1]
        require(not any(decisions[:-1]) and (settled or prec[-1]==160) and
                obj["status"]==("complete" if settled else "numerical_unresolved"), "invalid convergence outcome")
        for method,rank in obj["methods"].items():
            require({k:v for k,v in rank.items() if k!="effects"}==frozen["methods"][method],
                    "post-intervention token rank differs from frozen rank")
            vals=rank["token_scores"]
            require(len(vals)==256 and all(math.isfinite(x) for x in vals) and
                    rank["top8"]==sorted(range(256),key=lambda j:(-vals[j],j))[:8], "invalid top-8")
            if method!="endpoint_change":
                require(close(math.fsum(vals)-(obj["FT"]-obj["F0"]),
                              hist[-1]["signed_completeness_residual"][method]),"sum of token scores inconsistent")
            if not settled:
                require("effects" not in rank,"numerically invalid intervention")
                continue
            for order in analysis.ORDERS:
                effect=rank["effects"][order]
                def objective(m):
                    return d*(m[mover]-m[other] if goal=="contrast" else m[mover])
                base=objective(controls["start"][order]["injection"]["margins"])
                end=objective(controls["end"][order]["injection"]["margins"])
                ins=objective(effect["forward_margins"])
                rev=objective(effect["reverse_margins"])
                require(all(close(effect[k],v) for k,v in (("F0",base),("FT",end),("F_forward_patched",ins),
                    ("F_reverse_patched",rev),("forward",ins-base),("reverse",end-rev))),
                    "effect differs from actual measured margins")
    require(record["status"]==("complete" if all(o["status"]=="complete" for o in record["objectives"].values())
                               else "numerical_unresolved"),"incorrect trajectory status")
    return record


def attr_tables(tid, record, tokens, interventions):
    for goal, obj in record["objectives"].items():
        for method, ranking in obj["methods"].items():
            base=dict(triplet_id=tid,layout=record["layout"],mover=record["mover"],direction=record["direction"],
                      objective=goal,method=method,status=obj["status"],scene_start=record["scene_ids"][0],
                      scene_end=record["scene_ids"][-1],grid_shape=record["grid_shape"],
                      integration_points=obj["precision_per_path"] if method!="endpoint_change" else None)
            ranks={v:i+1 for i,v in enumerate(ranking["top8"])}
            cols=record["grid_shape"][1]
            for j,value in enumerate(ranking["token_scores"]):
                tokens.append(dict(base,grid_row=j//cols,grid_col=j%cols,token_index=j,score=value,top8_rank=ranks.get(j)))
            for order in analysis.ORDERS:
                effect=ranking.get("effects",{}).get(order,{})
                for direct in ("forward","reverse"):
                    interventions.append(dict(base,answer_order=order,intervention=direct,top8=ranking["top8"],
                        F0=effect.get("F0"),FT=effect.get("FT"),F_patched=effect.get("F_"+direct+"_patched"),
                        effect=effect.get(direct),patched_margins=effect.get(direct+"_margins")))


def index_page(result, report):
    e=lambda x: escape(str(x),quote=True)
    parts=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Spatial judgments and endpoint attribution</title><style>body{max-width:1050px;margin:35px auto;padding:0 20px;color:#1e3337;font:16px/1.6 system-ui,sans-serif}a{color:#125d67}h1,h2{line-height:1.25}td,th{border-bottom:1px solid #c5d2ce;padding:6px 12px;text-align:left}table{border-collapse:collapse;display:block;overflow:auto}li{overflow-wrap:anywhere}</style>
<body><h1>Spatial judgments and endpoint attribution</h1>''']
    parts.append(f'<p>{e(result["split"])} · {e(result["run_mode"])} · Valid image scores {result["native_valid"]}/{result["native_expected"]} · '
                 f'Verified attribution trajectories {result["trajectories_verified"]}/{result["trajectories_expected"]}. '
                 f'All objectives passed numerical checks on {result["trajectories_converged"]} trajectories.</p>')
    parts.append('<table><tr><th>Object triplet</th><th>Scores collected</th><th>Endpoint groups passed</th><th>Mean K</th><th>Frames and replacement effects</th></tr>')
    for tid, group in result["groups"].items():
        b=group.get("behavior")
        link=f'<a href="{e(quote(group["gallery"]))}">Open offline gallery</a>' if group["gallery"] else 'Waiting for all endpoint scores'
        parts.append(f'<tr><td>{e(tid)}</td><td>{group["valid"]}/{group["expected"]}</td>'
                     f'<td>{str(b["k_of_8"])+"/8" if b else "Pending"}</td>'
                     f'<td>{format(b["mean_K"],"+.4f") if b else "Pending"}</td><td>{link}</td></tr>')
    parts.append('</table>')
    confirmation=result.get("confirmation")
    if confirmation:
        b=confirmation["behavior"]
        parts.append(f'<h2>Independent confirmation</h2><p>Triplets locked {b["locked"]}/12 · Measured {b["measured"]} · '
                     f'Passed all eight endpoint controls {b["fully_selective"]}.</p>')
        for key,label in (("primary_endpoint_advantage","Frame-based method outperforms endpoint IG"),
                          ("primary_beyond_geometry","Frame-based method outperforms both endpoint IG and the geometry-only control")):
            verdict={True:"prespecified threshold met",False:"prespecified threshold missed",None:"inconclusive due to incomplete coverage"}[confirmation[key]]
            parts.append(f'<p>{label} · {verdict}</p>')
    parts.append('<h2>Raw data and statistics</h2><ul>')
    for name,title in (("scores.csv","All trials, including missing records"),("selection_groups.csv","Decisions and K values for the eight groups"),
        ("transitions.csv","Flip intervals between sampled positions"),("attribution_tokens.csv","Integrals at each position and the eight selected tokens"),
        ("attribution_interventions.csv","Measured replacement effects"),("triplet_comparisons.csv","Paired comparisons by object triplet"),
        ("summary.json","Full status and confirmation results")):
        parts.append(f'<li><a href="{name}">{title}</a></li>')
    parts.append('</ul>')
    if result["issues"]:
        parts.append('<h2>Records requiring attention</h2><ul>')
        parts.extend('<li>'+e(msg)+'</li>' for msg in result["issues"])
        parts.append('</ul>')
    parts.append('</body></html>')
    save(report/"index.html","".join(parts))


def _generate(root, strict):
    report=root/"report"
    registry=read(root/"manifest.json")
    ids=registry["triplets"]; groups=registry["groups"]; split=registry["split"]
    require(set(ids)==set(groups) and len(ids)==len(set(ids)), "triplet registry differs from group inventory")
    confirm=split in ("test","confirm","confirmation")
    from .cli import encoded
    identity=read(root/"run_identity.json") if (root/"run_identity.json").is_file() else {}
    if identity:
        require(identity.get("manifest_sha256")==sha(root/"manifest.json"),"Manifest differs from locked run identity")
    run_key=hashlib.sha256(encoded(identity)).hexdigest() if identity else None
    all_scores=[]; cells=[]; curves=[]; tokens=[]; effects=[]; comparisons=[]
    behavior_by_id={}; attrs_by_id={}; entries={}; issues=[]; checked=set()
    num_valid=num_endpoint=expected=endpoint_expected=num_verified=num_converged=0
    for tid in ids:
        group=groups[tid]; trials=group["trials"]; names=group.get("object_names")
        counts=Counter(t["phase"] for t in trials)
        require(counts=={"endpoint40":40,"intermediate128":128,"target16":16}
                and len(set(t["trial_id"] for t in trials))==184, f"{tid}: invalid trial manifest")
        expected+=len(trials);endpoint_expected+=counts["endpoint40"]
        valid={}
        for t in trials:
            score_path=safe(root,"scores/"+t["trial_id"]+".json")
            entry=dict(t,triplet_id=tid,score_status="missing")
            if score_path.is_file():
                try:
                    raw=read(score_path)
                    checked_score(root,t,raw,names,checked,run_key)
                    valid[t["trial_id"]]=raw
                    entry.update(raw,score_status="ok")
                except ERRORS as exc:
                    entry.update(score_status="invalid",error=str(exc))
                    issues.append(f"{tid}/{t['trial_id']}: {exc}")
            all_scores.append(entry)
        covered=sum(r["phase"]=="endpoint40" for r in valid.values())
        num_valid+=len(valid);num_endpoint+=covered
        detail={"valid":len(valid),"endpoint_valid":covered,"expected":len(trials),"gallery":None,
                "behavior":None,"trajectories":{}}
        entries[tid]=detail
        arows=[]; attrs_by_id[tid]=arows
        for layout in sorted(set(t["layout"] for t in trials)):
            for direction in analysis.DIRECTIONS:
                sub=safe(root,f"attribution/{tid}/{layout}/{direction}")
                state="missing"
                if (sub/"trajectory_receipt.json").is_file():
                    try:
                        a=verify_trajectory(sub,trials,layout,direction,confirm or identity.get('mode')=='model',identity)
                        arows.append(a); state=a["status"]
                        attr_tables(tid,a,tokens,effects)
                        num_verified+=1; num_converged+=state=="complete"
                    except ERRORS as exc:
                        state="invalid";issues.append(f"{sub.relative_to(root)}: {exc}")
                elif (sub/"trajectory.json").exists() or (sub/"settings.json").exists():
                    state="pending_receipt"
                detail["trajectories"][layout+"/"+direction]=state
        if covered!=counts["endpoint40"]:
            continue
        panel=trials if len(valid)==184 else [t for t in trials if t["phase"]=="endpoint40"]
        measured=[valid[t["trial_id"]] for t in panel]
        try:
            b=analysis.analyze_behavior(panel,measured)
            gallery=safe(report, f"galleries/{tid}.html")
            analysis.write_gallery(gallery,panel,measured,arows,image_root=root)
        except ERRORS as exc:
            issues.append(f"{tid}/behavior: {exc}")
            continue
        behavior_by_id[tid]=b
        detail["gallery"]=gallery.relative_to(report).as_posix()
        detail["behavior"]=b
        for item in b["groups"]:
            cells.append(dict(triplet_id=tid, **item,
                six_margins=[valid[t]["margin"] for t in item["trial_ids"]],
                six_predictions=[valid[t]["prediction"] for t in item["trial_ids"]],
                six_truths=[valid[t]["correct_word"] for t in item["trial_ids"]]))
        curves.extend(dict(triplet_id=tid,**item) for item in b["trajectories"])
    for tid in ids:
        for goal in GOALS:
            for order in analysis.ORDERS:
                means=analysis._group_effects(attrs_by_id[tid],goal,order)
                for ref in ("endpoint_ig","geometry_progress","endpoint_change"):
                    for d in ("forward","reverse"):
                        m=means["means"]
                        comparisons.append({"triplet_id":tid,"objective":goal,"answer_order":order,
                            "reference":ref,"intervention":d,"valid_paired_trajectories":means["valid_trajectories"],
                            "visual_progress":m["visual_progress"][d] if m else None,
                            "reference_mean":m[ref][d] if m else None,
                            "visual_minus_reference":m["visual_progress"][d]-m[ref][d] if m else None})
    endpoints_ok=bool(ids) and all(t in behavior_by_id for t in ids)
    beh_ok=endpoints_ok and all(behavior_by_id[t]["n_trials"]==184 for t in ids)
    expect_attr=len(ids)*4
    result={"split":split,"run_mode":identity.get("mode","prepared"),"native_expected":expected,"native_valid":num_valid,"endpoint_expected":endpoint_expected,
            "endpoint_valid":num_endpoint,"trajectories_expected":expect_attr,"trajectories_verified":num_verified,
            "trajectories_converged":num_converged,"groups":entries,"issues":issues,
            "confirmation":analysis.confirmation_summary(ids,behavior_by_id,attrs_by_id) if confirm else None,
            "complete":{"endpoint":endpoints_ok,"behavior":beh_ok,"full":beh_ok and num_verified==expect_attr}}
    csv_file(report/"scores.csv",all_scores,["triplet_id","trial_id","scene_id","score_status","phase","prediction","margin"])
    csv_file(report/"selection_groups.csv",cells,["triplet_id","layout","direction","order","passed","K"])
    csv_file(report/"transitions.csv",curves,["triplet_id","layout","mover","ref","order","decisive_flip_intervals"])
    csv_file(report/"attribution_tokens.csv",tokens,["triplet_id","layout","mover","objective","method","token_index","score","top8_rank"])
    csv_file(report/"attribution_interventions.csv",effects,["triplet_id","layout","mover","objective","method","answer_order","intervention","effect"])
    csv_file(report/"triplet_comparisons.csv",comparisons,["triplet_id","objective","answer_order","reference","intervention","visual_minus_reference"])
    save(report/"summary.json",json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    index_page(result, report)
    if strict and not result["complete"][strict]:
        raise ValueError(f"{strict} stage is incomplete; see {report/'summary.json'}")
    return result


def generate(run, strict=None):
    import fcntl
    root=Path(run).resolve()
    require(strict in (None,"endpoint","behavior","full"),"Strict stage must be endpoint, behavior or full")
    require((root/"manifest.json").is_file(),f"Missing manifest in {root}")
    (root/"report").mkdir(exist_ok=True)
    # Slurm status/report calls may race with the dependent reporting job.
    with (root/"report/.report.lock").open("a") as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        return _generate(root,strict)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--strict",choices=("endpoint","behavior","full"))
    args=p.parse_args()
    try:
        s=generate(args.run,args.strict)
    except (ValueError,FileNotFoundError) as exc:
        p.exit(1,str(exc)+"\n")
    print(f'{s["native_valid"]}/{s["native_expected"]} scores, '
          f'{s["trajectories_verified"]}/{s["trajectories_expected"]} verified trajectories: '
          f'{args.run}/report/index.html')


if __name__=="__main__":
    main()
