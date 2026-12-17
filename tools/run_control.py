"""Archived three-object control, outside the five reported experiments. Compare the native first-token scores of two unpatched images.

From the package root:
    python tools/run_control.py --replay
    python tools/run_control.py --model /path/to/Qwen --output runs/test
    python tools/run_control.py --replay --input runs/test
No model libraries are imported by the offline analysis.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "original" / "control"
REFERENCE = ROOT / "reference"
INPUTS = REFERENCE / "control"
MANIFEST_SHA = "d25ec31c52eb93bf1e1cd12cafe3c22277d0a20f9d9e1bd66dfffb619824291f"
SCORES_SHA = "7d951fbe654d0bf2fe5b8f92c46d8cd478ff9f322998ba8e7a5410b209d059c6"
THRESHOLD = 0.001


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def publish(path, contents):
    """Keep each completed output intact if the run is interrupted."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(contents)
    os.replace(tmp.name, path)


def write_json(path, obj):
    publish(path, (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False,
                              allow_nan=False) + "\n").encode("utf-8"))


def csv_bytes(rows):
    import io
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


def design():
    """Construct pairs using geometry, never using predictions to select trials."""
    manifest = INPUTS / "manifest.json"
    require(sha(manifest) == MANIFEST_SHA, f"Unexpected manifest: {manifest}")
    m = read_json(manifest)
    base, final, images, photos = {}, {}, {}, set()
    for gid in m["triplets"]:
        group = m["groups"][gid]
        photos.update(obj["image_id"] for obj in group["source_objects"].values())
        for row in group["trials"]:
            if row["phase"] != "endpoint40":
                continue
            # apple, cup and bottle are slot names. The 36 real identities vary.
            ref = row["referent"]
            direction = "down" if ref == row["baseline_upper_object"] else "up"
            if row["mover"] == "none":
                side, distance = base, 0
            elif row["mover"] == ref and row["direction"] == direction:
                side, distance = final, 84
            else:
                continue
            key = (gid, row["layout"], ref, row["answer_order"])
            require(key not in side, f"Duplicate endpoint: {key}")
            require(int(row["displacement_px"]) == distance, f"Unexpected motion: {key}")
            dy = int(row[ref + "_center_y_px"]) - int(row["apple_center_y_px"])
            require(dy and row["correct_word"] == ("above" if dy > 0 else "below"),
                    f"Geometry disagrees with answer: {key}")
            side[key] = dict(row, triplet_id=gid)
            image = row["image"]
            require(images.setdefault(image, row["image_sha256"]) == row["image_sha256"],
                    f"Inconsistent image hash: {image}")
    require(len(m["triplets"]) == 12 and len(photos) == 36, "Expected 12 independent triplets")
    require(base.keys() == final.keys() and len(base) == 96, "Expected 96 endpoint pairs")
    require(len(images) == 72, "Expected 24 original and 48 moved scenes")
    for name, expected in images.items():
        require(sha(INPUTS / name) == expected, f"Changed control image: {name}")
    pairs = []
    for key, a in sorted(base.items()):
        b = final[key]
        require(a["prompt"] == b["prompt"] and a["correct_word"] != b["correct_word"],
                f"Expected a fixed prompt and a crossing: {key}")
        pairs.append((a, b))
    return pairs


def summarize(root=REFERENCE):
    """Read <root>/control/report/scores.csv. Return summary and 96 rows."""
    path = Path(root) / "control" / "report" / "scores.csv"
    if path.resolve() == (INPUTS / "report" / "scores.csv").resolve():
        require(sha(path) == SCORES_SHA, "The archived control scores were modified.")
    pairs = design()
    wanted = {r["trial_id"]: r for pair in pairs for r in pair}
    values = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            tid = r["trial_id"]
            if tid not in wanted:
                continue  # original experiment also contained noncrossings and intermediate steps
            require(tid not in values and r["score_status"] == "ok", f"Invalid score: {tid}")
            require(all(r[k] == str(v) for k, v in wanted[tid].items()), f"Trial mismatch: {tid}")
            a, b = float(r["logit_above"]), float(r["logit_below"])
            margin = a - b
            require(math.isfinite(margin) and math.isclose(margin, float(r["margin"]), abs_tol=1e-7),
                    f"Invalid logit difference for {tid}")
            values[tid] = (margin, "above" if margin > 0 else "below" if margin < 0 else "tie")
    require(len(values) == len(wanted) == 192, f"Found {len(values)} of 192 required scores")
    output = []
    for a, b in pairs:
        fa, wa = values[a["trial_id"]]
        fb, wb = values[b["trial_id"]]
        signed = (1 if b["correct_word"] == "above" else -1) * (fb - fa)
        output.append(dict(
            triplet_id=a["triplet_id"], layout=a["layout"], mover=b["mover"],
            direction=b["direction"], answer_order=a["answer_order"], prompt=a["prompt"],
            trial_start=a["trial_id"], trial_final=b["trial_id"], F_start=fa, F_final=fb,
            correct_start=a["correct_word"], correct_final=b["correct_word"],
            predicted_start=wa, predicted_final=wb, signed_delta=signed,
            moved_toward_final=int(signed > THRESHOLD),
            both_correct=int(wa == a["correct_word"] and wb == b["correct_word"]),
            unchanged=int(wa == wb)))
    summary = {"n": len(output)}
    for key in ("moved_toward_final", "both_correct", "unchanged"):
        summary[key] = sum(r[key] for r in output)
    return summary, output


def run_model(output, model):
    """Call the original model and native-pixel path for exactly 192 prompts."""
    pairs = design()
    identity = read_json(INPUTS / "run_identity.json")
    for name in ("stimuli.py", "qwen.py"):
        require(sha(ORIGINAL / "endpoint" / name) == identity["code"][name],
                f"Original scoring code changed: {name}")
    out = output / "control"
    sys.path.insert(0, str(ORIGINAL))
    from endpoint.qwen import make_scorer
    from endpoint.stimuli import native_row, canonical
    scorer = make_scorer(model)
    try:
        binding = dict(manifest_sha256=MANIFEST_SHA, model=scorer.endpoint_model_identity,
                       runner_sha256=sha(Path(__file__)), mode="native_control")
        run_key = hashlib.sha256(canonical(binding)).hexdigest()
        marker = out / "run_identity.json"
        if marker.exists():
            require(read_json(marker) == binding, "Use a new output folder for a different run")
        else:
            require(not (out / "report" / "scores.csv").exists(), "Choose a clean output folder")
            write_json(marker, binding)
        names = read_json(INPUTS / "manifest.json")["groups"]
        rows = []
        for i, pair in enumerate(pairs, 1):
            for row in pair:
                tid = row["trial_id"]
                cache = out / "scores" / (tid + ".json")
                if cache.exists():
                    stored = read_json(cache)
                    digest = stored.pop("record_sha256")
                    require(digest == hashlib.sha256(canonical(stored)).hexdigest()
                            and stored["run_key"] == run_key and stored["trial_id"] == tid,
                            f"Bad cached control score: {tid}")
                    stored["record_sha256"] = digest
                else:
                    values = native_row(INPUTS / row["image"], row["prompt"], scorer)
                    stored = dict(row, **values, score_status="ok", run_key=run_key,
                                  object_names=names[row["triplet_id"]]["object_names"],
                                  job_id=os.environ.get("SLURM_JOB_ID"))
                    stored["record_sha256"] = hashlib.sha256(canonical(stored)).hexdigest()
                    write_json(cache, stored)
                rows.append({k: canonical(v).decode("utf-8") if isinstance(v, (dict, list)) else v
                             for k, v in stored.items()})
            if i % 8 == 0:
                print(f"Exp. 6 | {i}/96 comparisons scored", flush=True)
        publish(out / "report" / "scores.csv", csv_bytes(rows))
    finally:
        scorer.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay", action="store_true", help="Recompute the statistics from recorded logits")
    mode.add_argument("--model", help="Local Qwen2.5-VL-3B-Instruct snapshot directory for CUDA inference")
    p.add_argument("--output", type=Path, help="Parent of control/ for new outputs")
    p.add_argument("--input", type=Path, help="Parent of control/ for --replay, default is reference/")
    args = p.parse_args()
    out = args.output.resolve() if args.output else None
    if out is not None:
        target = (out / "control").resolve()
        for protected in (REFERENCE, ROOT / "original"):
            if target == protected or protected in target.parents:
                p.error("Choose an output folder outside reference/ and original/")
    if args.replay:
        source = (args.input or REFERENCE).resolve()
        if out and out != source and (out / "control" / "report" / "scores.csv").exists():
            p.error("Refusing to mix a replay with another score file. Use a new --output.")
    else:
        if not out or args.input:
            p.error("GPU scoring needs --output and does not accept --input")
        run_model(out, args.model)
        source = out
    summary, rows = summarize(source)
    if out:
        publish(out / "control" / "comparisons.csv", csv_bytes(rows))
        write_json(out / "control" / "summary.json", summary)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
