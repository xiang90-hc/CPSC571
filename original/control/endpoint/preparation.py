"""Prepare immutable image/question inputs; no model weights or scores required."""
import argparse
import contextlib
import fcntl
import json
from pathlib import Path

from . import confirmation, stimuli

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TEMPLATE = DATA / "dev_trials.csv"
PLAN = ROOT / "protocol" / "Spatial_Endpoint_Research_Plan.md"
TEMPLATE_SHA = "393d6f81da010a152809fca8a59ff725c53b80b109fd8df0332e8d00d3bfe4f0"


def put(path, raw):
    if path.is_file():
        if path.read_bytes() != raw:
            raise ValueError(f"Incompatible existing file {path}; use a separate run for changed inputs.")
    else:
        stimuli.atomic_bytes(path, raw)


def json_bytes(doc):
    return json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=2).encode() + b"\n"


@contextlib.contextmanager
def exclusively(run):
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".prepare.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def dev_inputs():
    source = json.loads((DATA / "dev_sources.json").read_bytes())
    trials = confirmation._trial_template(TEMPLATE)
    if {r["scene_id"] for r in trials} != set(source["scenes"]):
        raise ValueError("Development scene registry differs from the registered trials.")
    return trials, source


def confirmation_assets(coco, registry, source_objects):
    """Rebase paths, verify original JPEG/segmentation hashes, run historical rasterizer."""
    from spatial_ig import data
    sprites, provenance = {}, {}
    for role in stimuli.ROLES:
        record = source_objects[role]
        ann = registry["annotations"][record["annotation_id"]]
        im = registry["images"][record["image_id"]]
        name = im["file_name"]
        if Path(name).name != name or name in (".", ".."):
            raise ValueError(f"Invalid COCO filename {name}")
        photo = coco / "val2017" / name
        if (ann["image_id"] != im["id"] or registry["categories"][ann["category_id"]] != record["name"]
                or confirmation.digest_doc(ann) != record["annotation_sha256"]):
            raise ValueError(f"Confirmation cutout {record['annotation_id']} has changed identity or mask.")
        if confirmation.sha_file(photo) != record["source_sha256"]:
            raise ValueError(f"Confirmation JPEG changed: {photo}")
        raw, loaded = data._object_crop(ann, im, {"root":str(coco),"download":False})
        if loaded.resolve() != photo.resolve():
            raise ValueError(f"Unexpected JPEG path: {loaded}")
        sprite = data._resize_object(raw, stimuli.SPRITE_SIZE)
        sprites[role] = sprite
        provenance[role] = dict(record, sprite_sha256=stimuli.sha(sprite.tobytes()),
                                alpha_sha256=stimuli.sha(sprite.getchannel("A").tobytes()), sprite_size=list(sprite.size))
    return stimuli.Assets(sprites, provenance)


def registry_index(coco, lock):
    path = coco / "annotations" / "instances_val2017.json"
    raw = path.read_bytes()
    if stimuli.sha(raw) != lock["registry_sha256"]:
        raise ValueError(f"Input COCO registry changed since confirmation cohort was frozen: {path}")
    doc = json.loads(raw)
    return {"annotations":{a["id"]:a for a in doc["annotations"]},
            "images":{a["id"]:a for a in doc["images"]},
            "categories":{a["id"]:a["name"] for a in doc["categories"]}}


def make_group(run, group_id, trials, assets, dev_source=None):
    groupdir = run / "groups" / group_id
    materialized = {}
    rows = []
    for trial in trials:
        scene = stimuli.checked_name(trial["scene_id"])
        stimuli.geometry(trial, assets)
        stimuli.check_question(trial, assets)
        if scene not in materialized:
            if dev_source is None:
                image, mask = stimuli.render_scene(trial, assets, groupdir)
                materialized[scene] = image, mask, confirmation.sha_file(image), confirmation.sha_file(mask)
            else:
                pair = []
                for kind, hash_key in (("images", "image_sha256"), ("masks", "mask_sha256")):
                    raw = (DATA / ("dev_"+kind) / (scene+".png")).read_bytes()
                    sha = dev_source["scenes"][scene][hash_key]
                    if stimuli.sha(raw) != sha:
                        raise ValueError(f"Bundled development {kind} bytes differ for {scene}.")
                    path = groupdir / kind / (scene+".png")
                    put(path, raw)
                    pair.append((path, sha))
                (image, ih), (mask, mh) = pair
                materialized[scene] = image, mask, ih, mh
        image, mask, ih, mh = materialized[scene]
        rows.append(dict(trial, image=image.relative_to(run).as_posix(), mask=mask.relative_to(run).as_posix(),
                         image_sha256=ih, mask_sha256=mh))
    names = {k:v["name"] for k,v in assets.provenance.items()}
    return {"object_names":names, "source_objects":assets.provenance, "trials":rows}


def known_exclusions(extra=None):
    """Merge bundled exposure records with owner-declared historic identities."""
    baseline = json.loads((DATA / "historical_exclusions.json").read_bytes())
    source = extra if isinstance(extra, dict) else json.loads(Path(extra).read_bytes()) if extra else {}
    result = {}
    for key in ("annotation_ids", "image_ids", "source_sha256"):
        for doc in (baseline, source):
            vals = doc.get(key, [])
            if not isinstance(vals, list):
                raise ValueError(f"Exclusions field {key} must be a list.")
        values = baseline.get(key, []) + source.get(key, [])
        if key == "source_sha256":
            result[key] = sorted(set(values))
        else:
            if any(not confirmation._id(v) for v in values):
                raise ValueError(f"Invalid historical exclusion in {key}")
            result[key] = sorted(set(map(int,values)))
    return result


def _lock_cohort(run, project, coco, external, extra):
    saved = run / confirmation.FILENAME
    # Verify only logical identity here. Absolute source paths may refer to a
    # different checkout; registry_index and confirmation_assets pin actual input bytes.
    source = Path(external) if external is not None else saved
    if source.is_file():
        lock = confirmation.verify_frozen(source, template_csv=TEMPLATE, plan_path=PLAN)
        if saved.exists() and json.loads(saved.read_bytes())["selection_sha256"] != lock["selection_sha256"]:
            raise ValueError("Existing run was prepared for a different confirmation cohort.")
    elif external is not None:
        raise FileNotFoundError(f"Explicit frozen confirmation file missing: {source}")
    else:
        # Use a temporary output so a zero-coverage preflight can be retried after adding photos.
        import tempfile
        with tempfile.TemporaryDirectory(prefix="enroll-", dir=run) as scratch:
            lock = confirmation.freeze(project if project else run, scratch, TEMPLATE, PLAN,
                                       extra_exclusions=extra, coco_root=coco, additional_inventory=[{
                                           "path":"package/data/historical_exclusions.json",
                                           "sha256":confirmation.sha_file(DATA/"historical_exclusions.json")}])
    if not lock["triples"]:
        stimuli.atomic_bytes(run / "coverage.json", json_bytes({"coverage":0, "planned":12,
            "status":lock["status"], "reason":lock["reason"]}))
        raise ValueError(f"Confirmation enrollment 0/12: {lock['reason']}")
    # Verify no new IDs have become forbidden when consuming an externally supplied frozen receipt.
    # Historical inventories may include this exact cohort itself once runs are archived,
    # so the immutable freeze, with its prior exclusions, governs replay.
    if extra is not None and source.is_file():
        blocked = extra if isinstance(extra, dict) else json.loads(Path(extra).read_bytes())
        ann, photo, hashes = (set(blocked.get(k, [])) for k in ("annotation_ids","image_ids","source_sha256"))
        for t in lock["triples"]:
            for item in t["objects"].values():
                if (int(item["annotation_id"]) in ann or int(item["image_id"]) in photo or item["source_sha256"] in hashes):
                    raise ValueError("Locked confirmation cohort collides with a supplied historical exclusion.")
    if not saved.exists():
        confirmation._publish(saved, lock)
    return lock


def prepare(run, split, assets=None, triplets=None, project=None, extra_exclusions=None):
    run = Path(run).resolve()
    project = Path(project).resolve() if project else None
    if confirmation.sha_file(TEMPLATE) != TEMPLATE_SHA:
        raise ValueError("Frozen dev trial CSV hash mismatch.")
    with exclusively(run):
        manifest_path = run / "manifest.json"
        if manifest_path.exists() and json.loads(manifest_path.read_bytes())["split"] != split:
            raise ValueError("Use a different run directory for each split.")
        result = {"schema":1,"split":split,"template_sha256":TEMPLATE_SHA, "plan_sha256":confirmation.sha_file(PLAN),
                  "triplets":[],"groups":{}}
        if split == "dev":
            trials, source = dev_inputs()
            group_id = "dev"
            asset = stimuli.Assets({}, source["source_objects"])
            result["groups"][group_id] = make_group(run, group_id, trials, asset, source)
            result.update(coverage=1, planned=1, status="full", source_archive_sha256=source["source_archive_sha256"])
        elif split == "confirm":
            if assets:
                coco = Path(assets).resolve()
            elif project:
                coco = project / "work/data/coco"
            elif triplets and Path(triplets).is_file():
                original = json.loads(Path(triplets).read_bytes())
                coco = Path(original["registry"]).parent.parent
            elif (run / confirmation.FILENAME).is_file():
                original = json.loads((run / confirmation.FILENAME).read_bytes())
                coco = Path(original["registry"]).parent.parent
            else:
                raise ValueError("Supply --assets COCO_ROOT or --project for confirmation.")
            lock = _lock_cohort(run, project, coco, triplets, known_exclusions(extra_exclusions))
            registry = registry_index(coco, lock)
            for t in lock["triples"]:
                asset = confirmation_assets(coco, registry, t["objects"])
                ts = confirmation.trial_rows(TEMPLATE, t)
                result["groups"][t["id"]] = make_group(run, t["id"], ts, asset)
            result.update(coverage=lock["coverage"], planned=lock["planned_count"], status=lock["status"],
                          reason=lock["reason"], selection_sha256=lock["selection_sha256"],
                          bundled_exclusions_sha256=confirmation.sha_file(DATA/"historical_exclusions.json"))
        else:
            raise ValueError("split must be dev or confirm")
        result["triplets"] = list(result["groups"])
        put(manifest_path, json_bytes(result))
        stimuli.atomic_bytes(run / "coverage.json", json_bytes({k:result[k] for k in ("coverage","planned","status","reason") if k in result}))
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", choices=("dev","confirm"), required=True)
    parser.add_argument("--assets", type=Path, help="offline COCO root containing annotations/instances_val2017.json and val2017/")
    parser.add_argument("--triplets", type=Path, help="original frozen_confirm.json")
    parser.add_argument("--project", type=Path, help="historical spatial_path_ig for enrollment exclusions and COCO lookup")
    parser.add_argument("--exclude", type=Path, help="owner-supplied JSON with prior annotation_ids, image_ids, source_sha256")
    args = parser.parse_args()
    data = prepare(args.run, args.split, args.assets, args.triplets, args.project, args.exclude)
    print(f"Prepared {len(data['triplets'])}/{data['planned']} {args.split} groups: {args.run/'manifest.json'}")


if __name__ == "__main__":
    main()
