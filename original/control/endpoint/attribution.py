"""Preregistered endpoint attribution for one fixed crossing trajectory."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import fcntl
import inspect
import json
import math
import os
from pathlib import Path
import time

import numpy as np


DISPLACEMENTS = (0, 28, 42, 56, 70, 84)
ORDERS = ("above_below", "below_above")
PATHS = ("endpoint_ig", "visual_progress", "geometry_progress")
METHODS = PATHS + ("endpoint_change",)
PRECISIONS = (40, 80, 160)
EPS2 = 1e-12
INJECTION_ATOL = 0.001
TOP_K = 8
REGIONS = ("target", "upper_reference", "lower_reference", "background")


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _digest(data):
    return sha256(data).hexdigest()


def _bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False,
                      ensure_ascii=False).encode("utf-8")


def _freeze(path, value):
    """Persist before scoring. On recovery never replace a different preregistered record."""
    data = _bytes(value)
    if path.exists():
        _check(data == path.read_bytes(), f"Frozen record differs: {path}")
    else:
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    return _digest(data)


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _bounded_isotonic(y):
    # Pool adjacent violators for the internal coordinates. Projection onto the
    # bounded monotone cone clips the unbounded fit, not the observations.
    means, sizes = [], []
    for obs in y:
        means.append(float(obs))
        sizes.append(1)
        while len(means) >= 2 and means[-2] > means[-1]:
            n = sizes[-2] + sizes[-1]
            m = (means[-2] * sizes[-2] + means[-1] * sizes[-1]) / n
            means[-2:], sizes[-2:] = [m], [n]
    return np.clip(np.repeat(means, sizes), 0., 1.)


def progress_schedule(values, displacement=DISPLACEMENTS):
    """Float64 per-token projections and equal-weight bounded isotonic fit."""
    h = np.asarray(values, dtype=np.float64)
    _check(h.ndim == 3 and len(h) == len(displacement) and np.isfinite(h).all(),
           "Invalid trajectory features/region fractions")
    clock = np.array(displacement, dtype=np.float64, copy=True)
    _check(clock[0] == 0 and np.all(np.diff(clock) > 0), "Nonincreasing displacements")
    clock /= clock[-1]
    delta = h[-1] - h[0]
    norm2 = np.einsum("jd,jd->j", delta, delta)
    active = norm2 > EPS2
    raw = np.broadcast_to(clock[:, None], h.shape[:2]).copy()
    offset = h - h[0]
    raw[:, active] = np.einsum("tjd,jd->tj", offset[:,active], delta[active]) / norm2[active]
    fitted = raw.copy()
    for j in np.flatnonzero(active):
        fitted[1:-1, j] = _bounded_isotonic(raw[1:-1, j])
    fitted[0], fitted[-1] = 0., 1.
    residual = offset - fitted[:, :, None] * delta
    # Relative Frobenius residual is undefined at zero actual displacement.
    fit_l2 = np.sqrt(np.einsum("tjd,tjd->t",residual,residual))
    offset_l2 = np.sqrt(np.einsum("tjd,tjd->t",offset,offset))
    diagnostics = {
        "fallback_tokens": np.flatnonzero(~active).tolist(),
        "raw_projection": raw.tolist(), "monotone_fit": fitted.tolist(),
        "fit_residual_l2_per_frame": fit_l2.tolist(),
        "relative_residual_per_frame": [float(a/b) if b else None for a,b in zip(fit_l2,offset_l2)],
    }
    return fitted, diagnostics


def integral_segment(h0, delta, start, stop, count, gradient):
    """Token contributions along one line segment, using midpoint quadrature."""
    start_z = h0 + start[:,None] * delta
    step = (stop - start)[:,None] * delta / count
    total = np.zeros(len(delta),dtype=np.float64)
    for i in range(count):
        grad = np.asarray(gradient(start_z + (i + .5)*step),dtype=np.float64)
        _check(grad.shape == delta.shape and np.isfinite(grad).all(), "Invalid score gradient")
        total += np.einsum("jd,jd->j",grad,step)
    _check(np.isfinite(total).all(), "Non-finite attribution")
    return total


def top_signed(values, k=TOP_K):
    a = np.asarray(values,dtype=np.float64)
    _check(a.ndim == 1 and len(a) >= k and np.isfinite(a).all(), "Invalid ranking vector")
    return np.lexsort((np.arange(a.size),-a))[:k].tolist()


def swap_tokens(host, donor, indices):
    switched = host.copy()
    switched[indices] = donor[indices]
    return switched


@dataclass
class Counts:
    recovered_integration_seconds: float = 0.0
    recovered_single_question_gradients: int = 0
    vision_only_encodes: int = 0
    native_image_question_forwards: int = 0
    injection_question_forwards: int = 0
    single_question_gradient_evaluations: int = 0


class Scores:
    def __init__(self,scorer,frames,mover,direction,counters):
        self.scorer = scorer
        import torch
        self.torch = torch
        self.counts = counters
        self.mover = mover
        self.d = {"up": -1., "down": 1.}[direction]
        peers = set(frames[0]["questions"][ORDERS[0]])
        _check(mover in peers and len(peers) == 2,"Missing moving or stationary reference")
        self.refs = (mover,(peers - {mover}).pop())
        self.contexts = {}
        self.native = {}
        for endpoint,fr in (("start",frames[0]),("end",frames[-1])):
            self.native[endpoint] = {}
            for order in ORDERS:
                self.native[endpoint][order] = {}
                for ref in self.refs:
                    ctx = scorer.prepare_prompt(fr["image"],fr["questions"][order][ref])
                    self.contexts[endpoint,order,ref] = ctx
                    margin = float(scorer.normal_score(ctx))
                    self.counts.native_image_question_forwards += 1
                    _check(math.isfinite(margin),"Invalid ordinary image margin")
                    self.native[endpoint][order][ref] = margin

    def margins(self,h,endpoint,order,refs):
        torch = self.torch
        with torch.no_grad():
            tensor = torch.as_tensor(h, dtype=self.scorer.dtype, device=self.scorer.device)
            raw = {}
            for ref in refs:
                raw[ref] = float(self.scorer.score(tensor,self.contexts[endpoint,order,ref]).detach().cpu())
                self.counts.injection_question_forwards += 1
        _check(all(math.isfinite(v) for v in raw.values()),"Nonfinite injected margin")
        return raw

    def value(self,raw,objective):
        value = raw[self.mover]
        if objective == "contrast":
            value -= raw[self.refs[1]]
        return self.d * value

    def gradient(self,z,objective):
        torch = self.torch
        result = None
        keys = self.refs if objective == "contrast" else self.refs[:1]
        # Separate autograd graphs keep the two question backwards within memory.
        for i,ref in enumerate(keys):
            leaf = torch.as_tensor(z,dtype=self.scorer.dtype,device=self.scorer.device).detach().requires_grad_(True)
            with torch.enable_grad():
                score = self.scorer.score(leaf,self.contexts["start",ORDERS[0],ref])
                grad, = torch.autograd.grad(score,leaf)
            self.counts.single_question_gradient_evaluations += 1
            term = grad.detach().float().cpu().numpy().astype(np.float64) * self.d
            result = term if i == 0 else result - term
            del leaf, score, grad
        return result


def _controls(evaluator,h0,h1):
    ends = {"start":h0,"end":h1}
    audit, originals = {}, {}
    for endpoint,h in ends.items():
        opposite = "end" if endpoint == "start" else "start"
        other = ends[opposite]
        idx = np.arange(len(h))
        probes = [("injection",h,endpoint),
                  ("empty",swap_tokens(h,other,idx[:0]),endpoint),
                  ("self",swap_tokens(h,h,idx),endpoint),
                  ("full",swap_tokens(h,other,idx),opposite)]
        originals[endpoint],audit[endpoint] = {},{}
        for order in ORDERS:
            audit[endpoint][order] = {}
            for name,z,expected_endpoint in probes:
                actual = evaluator.margins(z,endpoint,order,evaluator.refs)
                target = evaluator.native[expected_endpoint][order]
                errors = {ref:abs(actual[ref]-target[ref]) for ref in evaluator.refs}
                _check(max(errors.values()) <= INJECTION_ATOL,
                       f"{name} injection/raw image mismatch, {endpoint}/{order}, {errors}")
                if name == "injection":
                    originals[endpoint][order] = actual
                audit[endpoint][order][name] = {"margins":actual,"abs_error_vs_native":errors}
    return originals,audit


def _image_id(frame):
    p = Path(frame["image"])
    _check(p.is_file(), f"Missing registered image: {p}")
    return _digest(p.read_bytes())


def _inputs(scorer,frames,mover,direction,single_target):
    _check(len(frames) == 6 and tuple(int(f["displacement_px"]) for f in frames) == DISPLACEMENTS,
           "Need 6 frames in displacement order 0,28,42,56,70,84")
    ids = [_image_id(f) for f in frames]
    _check(len(set(ids)) == len(ids), "Repeated image bytes in crossing")
    _check(len({f["scene_id"] for f in frames}) == 6, "Repeated scene ID")
    base_questions = frames[0]["questions"]
    _check(set(base_questions) == set(ORDERS) and all(f["questions"] == base_questions for f in frames),
           "Question order, wording, or references change between frames")
    region = np.asarray([f["region_fractions"] for f in frames],dtype=np.float64)
    n_grid = scorer.n_tokens
    _check(region.shape == (6,n_grid,4) and np.isfinite(region).all() and np.all(region >= 0)
           and np.max(abs(region.sum(axis=2)-1)) <= 1e-6, "Invalid per-token region fractions")
    meta = scorer.metadata()
    adapter_path = inspect.getsourcefile(type(scorer))
    model_identity = {k:meta.get(k) for k in ("model_id", "requested_revision", "resolved_revision",
        "dtype", "torch", "transformers", "answer_token_ids", "n_visual_tokens")}
    model_identity.update(
        weights_and_config=getattr(scorer, "endpoint_model_identity", None),
        adapter_sha256=(_digest(Path(adapter_path).read_bytes()) if adapter_path and Path(adapter_path).is_file() else None),
    )
    identity = dict(schema_version=2, module_sha256=_digest(Path(__file__).read_bytes()),
                    displacements=list(DISPLACEMENTS), scene_ids=[f["scene_id"] for f in frames],
                    input_image_sha256=ids, geometry_sha256=_digest(region.astype("<f8").tobytes()),
                    questions=base_questions, mover=mover,direction=direction,
                    model=model_identity,
                    objectives=["contrast","single"] if single_target else ["contrast"],
                    integration_precisions=list(PRECISIONS),top_k=TOP_K,injection_tolerance=INJECTION_ATOL)
    return identity, region


def _integral(evaluator,objective,method,steps,h0,delta,schedule,checkpoints,signature):
    total=np.zeros(len(h0),dtype=np.float64)
    for seg in range(5):
        path=checkpoints / f"{objective}-{method}-{steps}-seg{seg}.json"
        key = dict(objective=objective, method=method, steps=steps, segment=seg)
        segment_hash = _digest(_bytes(dict(signature=signature, **key)))
        if path.exists():
            record = _json(path)
            values = record["token_values"]
            _check(record["signature"] == segment_hash and record["key"] == key
                   and _digest(_bytes(values)) == record["token_sha256"],
                   "Inconsistent saved integration segment")
            part = np.asarray(values,dtype=np.float64)
            _check(part.shape == total.shape and np.isfinite(part).all(),"Bad saved integration segment")
            evaluator.counts.recovered_integration_seconds += record["elapsed_seconds"]
            evaluator.counts.recovered_single_question_gradients += record["single_question_gradients"]
        else:
            started = time.monotonic()
            previous = evaluator.counts.single_question_gradient_evaluations
            part=integral_segment(h0,delta,schedule[seg],schedule[seg+1],steps//5,
                                  lambda z:evaluator.gradient(z,objective))
            values=part.tolist()
            _freeze(path, dict(key=key, signature=segment_hash, token_values=values, token_sha256=_digest(_bytes(values)),
                               elapsed_seconds=time.monotonic()-started,
                               single_question_gradients=evaluator.counts.single_question_gradient_evaluations-previous))
        total += part
    return total


def _rank_objective(evaluator,objective,schedules,h0,delta,regions,originals,checkpoints,signature):
    f0=evaluator.value(originals["start"][ORDERS[0]],objective)
    f1=evaluator.value(originals["end"][ORDERS[0]],objective)
    diff=f1-f0
    tol=.01+.02*abs(diff)
    history=[]
    for steps in PRECISIONS:
        attrs={key:_integral(evaluator,objective,key,steps,h0,delta,schedules[key],checkpoints,signature)
               for key in PATHS}
        residuals={key:float(value.sum()-diff) for key,value in attrs.items()}
        history.append(dict(steps=steps,signed_completeness_residual=residuals))
        if all(abs(v)<=tol for v in residuals.values()):
            status="complete"
            break
    else:
        status="numerical_unresolved"
    attrs["endpoint_change"]=np.linalg.norm(delta,axis=1)
    methods={}
    for method,values in attrs.items():
        chosen=top_signed(values)
        methods[method]=dict(top8=chosen,token_scores=values.tolist(),
                             selected_region_fractions={"start":regions[0,chosen].tolist(),
                                                       "end":regions[-1,chosen].tolist()})
    overlap={}
    for i,first in enumerate(METHODS):
        for second in METHODS[i+1:]:
            overlap[f"{first}__{second}"] = len(set(methods[first]["top8"]) & set(methods[second]["top8"]))
    return dict(status=status,F0=f0,FT=f1,F_change=diff,completeness_tolerance=tol,
                history=history,precision_per_path=steps,methods=methods,top8_intersection_counts=overlap,
                scalar_gradient_evaluations_prescribed=sum(len(PATHS)*h["steps"] for h in history))


def _effects(evaluator,objective,chosen,h0,h1,originals):
    out={}
    keys = evaluator.refs if objective=="contrast" else evaluator.refs[:1]
    for order in ORDERS:
        changed=evaluator.margins(swap_tokens(h0,h1,chosen),"start",order,keys)
        restored=evaluator.margins(swap_tokens(h1,h0,chosen),"end",order,keys)
        f0=evaluator.value(originals["start"][order],objective)
        f1=evaluator.value(originals["end"][order],objective)
        fc=evaluator.value(changed,objective)
        fr=evaluator.value(restored,objective)
        out[order]=dict(forward=fc-f0,reverse=f1-fr,F0=f0,FT=f1,F_forward_patched=fc,
                        F_reverse_patched=fr,forward_margins=changed,reverse_margins=restored)
    return out


def run_trajectory(scorer, frames, mover, direction, output_dir, *, single_target=False, feature_cache=None):
    """Four ranked, equal-k endpoint interventions on a single crossing.

    Each frame supplies scene_id, image, displacement_px, region_fractions in
    target/upper/lower/background order, and order->reference->question.
    Use a separate output_dir per trajectory. A feature_cache is a process-local dict.
    """
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    # Different Slurm jobs may retry the same crossing. The kernel releases this
    # advisory lock on preemption, unlike a persistent "running" sentinel.
    with (root / ".trajectory.lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        return _run_locked(scorer, frames, mover, direction, root, single_target, feature_cache)


def _run_locked(scorer, frames, mover, direction, root, single_target, feature_cache):
    started = time.monotonic()
    checkpoints=root/"segments"
    checkpoints.mkdir(exist_ok=True)
    identity, regions=_inputs(scorer,frames,mover,direction,single_target)
    signature=_freeze(root/"settings.json",identity)
    final=root/"trajectory.json"
    seal=root/"trajectory_receipt.json"
    if seal.exists():
        receipt=_json(seal)
        _check(receipt["signature"]==signature and _digest(final.read_bytes())==receipt["trajectory_sha256"]
               and _digest((root/"candidates.json").read_bytes())==receipt["candidates_sha256"],
               "Committed trajectory or frozen candidates changed")
        return _json(final)
    cache={} if feature_cache is None else feature_cache
    counts=Counts()
    features=[]
    for fr, image_sha in zip(frames,identity["input_image_sha256"]):
        key=(_digest(_bytes(identity["model"])),image_sha)
        if key not in cache:
            value=scorer.encode_image(fr["image"]).detach().float().cpu().numpy()
            _check(np.isfinite(value).all(),"Nonfinite image features")
            cache[key]=value
            counts.vision_only_encodes+=1
        features.append(cache[key])
    features=np.stack(features).astype(np.float64)
    _check(features.shape[:2]==regions.shape[:2],"Visual tokens and mask grid differ")
    h0,h1=features[0],features[-1]
    delta=h1-h0
    feature_schedule,feature_fit=progress_schedule(features)
    geometry_schedule,geometry_fit=progress_schedule(regions)
    linear=np.broadcast_to((np.asarray(DISPLACEMENTS)/DISPLACEMENTS[-1])[:,None],features.shape[:2])
    schedules=dict(endpoint_ig=linear,visual_progress=feature_schedule,geometry_progress=geometry_schedule)
    evaluator=Scores(scorer,frames,mover,direction,counts)
    originals,checks=_controls(evaluator,h0,h1)
    grid=int(math.isqrt(len(h0)))
    _check(grid*grid==len(h0),"Expected a square raster token grid")
    candidates={}
    for objective in identity["objectives"]:
        candidates[objective]=_rank_objective(evaluator,objective,schedules,h0,delta,regions,originals,
                                               checkpoints,signature)
    # Each objective's k positions (including the transfer ordering) are frozen before
    # any method-specific replacement output is evaluated. Negative outcomes are retained.
    ranking_hash=_freeze(root/"candidates.json",dict(signature=signature,objectives=candidates))
    for objective,entry in candidates.items():
        if entry["status"]!="complete":
            continue
        for method,method_data in entry["methods"].items():
            method_data["effects"]=_effects(evaluator,objective,method_data["top8"],h0,h1,originals)
    report=dict(schema_version=2,status="complete" if all(o["status"]=="complete" for o in candidates.values()) else "numerical_unresolved",
                mover=mover,direction=direction,layout=frames[0].get("layout"),scene_ids=identity["scene_ids"],
                grid_shape=[grid,grid],region_labels=list(REGIONS),objectives=candidates,
                signature=signature,candidates_sha256=ranking_hash, native_margins=evaluator.native,
                endpoint_injection_controls=checks,progress_fit={"visual":feature_fit,"geometry":geometry_fit},
                resources_current_invocation=dict(**vars(counts),wall_seconds=time.monotonic()-started),
                calibration_wall_seconds=time.monotonic()-started+counts.recovered_integration_seconds,
                encoding_cost_by_method={"endpoint_ig":2, "visual_progress":6, "geometry_progress":2, "endpoint_change":2},
                timing_scope="Wall time includes this invocation and any previously completed recovered segments. Interrupted partial segments may add unrecorded work.",
                slurm_job_id=os.environ.get("SLURM_JOB_ID"),source_images_sha256=identity["input_image_sha256"])
    # An interrupted write before the final receipt did not commit this report.
    # Timings and job identifiers may legitimately change at recovery.
    tmp=final.with_name("trajectory.pending")
    tmp.write_bytes(_bytes(report))
    os.replace(tmp,final)
    _freeze(seal,dict(signature=signature,trajectory_sha256=_digest(final.read_bytes()),candidates_sha256=ranking_hash))
    return report
