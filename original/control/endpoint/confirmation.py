"""Blind COCO confirmation enrollment. Input is geometry, identity and local images only."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

ROLES = ("apple", "cup", "bottle")
DEV_ANNOTATIONS = {1047723, 670367, 79735}
PLANNED = 12
RULE = "spatial-endpoint-confirm-v1"
FILENAME = "frozen_confirm.json"
# Preserve the original signed cohort when verifying this exact English edition.
SOURCE_PLAN_SHA256 = "fa2ae224cbd80951c455c9b3c36b8016baa4c522e42838591a4b7e016f60025b"
ENGLISH_PLAN_SHA256 = "06ae7e999f7f881ce356d07b75e42a1f511cab50dd853bb41b0de20d34b84b7d"
# Only these files supply identity metadata. Scores, reports and model checkpoints
# play no role in selection. Underscores are preserved in COCO multiword labels.
IDENTITY_FILES = {
    "tasks.jsonl", "manifest.jsonl", "source_provenance.json", "candidates.json", "coco_selection.json",
    "selection.json", "sample_manifest.jsonl", "split_manifest.jsonl", "provenance.json",
    "frozen_confirm.json",
}
PRUNE = {".git", ".executor", "__pycache__", ".cache", "envs", "cache", "sequences",
         "features", "images", "frames", "logs", "slurm_logs", "site-packages",
         "source", "node_modules", "huggingface", "models", "calls", "input_frames"}
ID_FIELDS = {"annotation_id", "coco_annotation_id", "cutout_id", "object_id", "object_a_id", "object_b_id", "reference_object_id", "target_object_id",
             "apple_cutout_id", "bottle_cutout_id", "cup_cutout_id"}


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def digest_doc(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _id(value):
    if type(value) is int and value > 0:
        return value
    if isinstance(value, str) and re.fullmatch(r"[1-9]\d*", value):
        return int(value)
    return None


def _collect_ids(doc, ann_ids, photo_ids, sha_set):
    if isinstance(doc, list):
        for v in doc:
            _collect_ids(v, ann_ids, photo_ids, sha_set)
    elif isinstance(doc, dict):
        for k, value in doc.items():
            if isinstance(value, (list, dict)):
                _collect_ids(value, ann_ids, photo_ids, sha_set)
            elif k in ID_FIELDS and _id(value):
                ann_ids.add(_id(value))
            elif k in {"image_id", "source_image_id"} and _id(value):
                photo_ids.add(_id(value))
            elif k in {"source_sha256", "source_image_sha256"} and isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value):
                sha_set.add(value)
            elif k in {"pair_id", "object_pair_id"} and isinstance(value, str):
                ann_ids.update(int(id_) for id_ in re.findall(r"(?<=[a-z])-([1-9][0-9]*)(?=_|$)",value))


def _identity_paths(project):
    # Only the project's own historical runs and the experiment spool are traversed.
    # The COCO registry is separately read once for ID mapping.
    found = {}
    for root in (project / "work/runs", project / "work/auto_research"):
        if not root.is_dir():
            continue
        def fail(err):
            raise err
        for folder, dirs, names in os.walk(root, onerror=fail, followlinks=False):
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in PRUNE)
            for name in sorted(IDENTITY_FILES.intersection(names)):
                p = Path(folder) / name
                found[p.resolve()] = p
    p = project / "configs/coco_selection.json"
    if p.is_file():
        found[p.resolve()] = p
    return sorted(found.values(), key=str)


def _exclusions(project, extra):
    ann, photos, hashes = set(DEV_ANNOTATIONS), set(), set()
    inventory = []
    for path in _identity_paths(project):
        h = hashlib.sha256()
        if path.suffix == ".jsonl":
            with path.open("rb") as f:
                for raw in f:
                    h.update(raw)
                    if raw.strip():
                        _collect_ids(json.loads(raw), ann, photos, hashes)
        else:
            raw = path.read_bytes()
            h.update(raw)
            obj = json.loads(raw)
            _collect_ids(obj, ann, photos, hashes)
            if path.name in {"selection.json", "coco_selection.json"} and isinstance(obj,dict):
                ann.update(_id(x) for x in obj.values() if _id(x))
        inventory.append({"path":str(path.relative_to(project)), "sha256":h.hexdigest()})
    if extra is not None:
        obj = extra if isinstance(extra,dict) else json.loads(Path(extra).read_bytes())
        for key, target in (("annotation_ids",ann),("image_ids",photos)):
            values = obj.get(key,[])
            if not isinstance(values,list) or any(not _id(v) for v in values):
                raise ValueError("Malformed extra exclusion list: " + key)
            target.update(_id(v) for v in values)
        for h in obj.get("source_sha256",[]):
            if not isinstance(h,str) or not re.fullmatch(r"[0-9a-f]{64}",h):
                raise ValueError("Malformed extra image SHA-256")
            hashes.add(h)
        inventory.append({"path":"owner_supplied_exclusions","sha256":digest_doc(obj)})
    return ann,photos,hashes,inventory


def _eligible(a, image):
    """Use the historical min-area, fill and border rule plus a valid segmentation."""
    if a.get("iscrowd",0) or not a.get("segmentation"):
        return False
    x, y, w, h = a["bbox"]
    area = float(a.get("area",0))
    return (area >= 5000 and w > 12 and h > 12 and x >= 4 and y >= 4 and
            x+w <= image["width"]-4 and y+h <= image["height"]-4 and area/(w*h) >= .20)


def _priority(*items):
    return hashlib.sha256(canonical([RULE, *items])).digest()


def _matched(by_name, n, denied, aliases):
    """Find 3n unique photos, with at most n photos per class, via augmenting paths."""
    if n <= 0:
        return []
    names = sorted(by_name, key=lambda k: _priority("category", k))
    # Distinct COCO IDs can alias the identical source bytes. Give those records
    # one capacity shared across all candidate category edges, preserving each
    # eligible annotation's original image ID for rendering.
    actual = {}
    for name in names:
        options = {}
        for photo in sorted(by_name[name], key=lambda p: _priority(name, p)):
            if photo not in denied:
                options.setdefault(aliases.get(photo, photo), photo)
        actual[name] = options
    taken = {}
    def assign(slot, visited):
        for source in actual[slot[0]]:
            if source in visited:
                continue
            visited.add(source)
            old = taken.get(source)
            if old is None or assign(old, visited):
                taken[source] = slot
                return True
        return False
    for i in range(n):
        for name in names:
            if assign((name, i), set()) and len(taken) == 3*n:
                result = []
                for source, (selected_name, _) in taken.items():
                    photo = actual[selected_name][source]
                    result.append((selected_name, photo, by_name[selected_name][photo]))
                return result
    return []


def _trial_template(file):
    with Path(file).open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    if (len(rows)!=184 or len({r['scene_id'] for r in rows})!=46
            or len({r['trial_id'] for r in rows})!=184 or any(r['split']!='dev' for r in rows)):
        raise ValueError("Expected the original 184-row/46-scene development template.")
    return rows


def trial_rows(template_csv, triplet):
    """Re-use the prespecified layouts for a new set of cutouts. The question uses their actual names."""
    objects=triplet["objects"]
    result=[]
    for r in _trial_template(template_csv):
        row=dict(r)
        for key in ("trial_id","scene_id"):
            if not row[key].startswith("dev_"):
                raise ValueError("Unexpected dev trial identity: " + row[key])
            row[key]=triplet["id"]+row[key][3:]
        row["split"]="test"
        for role in ROLES:
            row[role+"_cutout_id"]=str(objects[role]["annotation_id"])
        first,second=row["answer_order"].split("_")
        row["prompt"]=(f"Where is the {objects[row['target']]['name']} relative to the "
                       f"{objects[row['referent']]['name']}? Answer with one word: {first} or {second}.")
        result.append(row)
    return result


def _candidate_index(doc, coco, ann_ex, img_ex):
    imgs={im["id"]:im for im in doc["images"]}
    names={c["id"]:c["name"] for c in doc["categories"]}
    # Source-photo exclusion applies also when history recorded only a cutout ID.
    img_ex.update(a["image_id"] for a in doc["annotations"] if a["id"] in ann_ex)
    available={p.name for p in (coco/"val2017").glob("*.jpg") if p.is_file()}
    by_name={}
    for a in doc["annotations"]:
        im=imgs[a["image_id"]]
        name=names[a["category_id"]]
        if (im["file_name"] not in available or Path(im["file_name"]).name != im["file_name"]
                or a["id"] in ann_ex or im["id"] in img_ex or not _eligible(a,im)):
            continue
        edges=by_name.setdefault(name,{})
        old=edges.get(im["id"])
        if old is None or (-a["area"],a["id"])<(-old["area"],old["id"]):
            edges[im["id"]]=a
    return imgs,by_name


def _select(doc,coco,ann_ex,img_ex,sha_ex):
    from PIL import Image
    imgs,by_name=_candidate_index(doc,coco,ann_ex,img_ex)
    denied=set()
    checked={}
    hash_owner={}
    aliases={}
    for n in range(PLANNED,0,-1):
        while True:
            chosen=_matched(by_name,n,denied,aliases)
            if not chosen:
                break
            seen_hashes=set()
            good=[]
            for name,i,a in sorted(chosen,key=lambda t:(t[0],_priority("photo",t[1]))):
                meta=imgs[i]
                file=coco/"val2017"/meta["file_name"]
                if i not in checked:
                    try:
                        with Image.open(file) as im:
                            if im.size!=(meta["width"],meta["height"]):
                                raise ValueError("image dimensions differ")
                            im.load()
                        checked[i]=sha_file(file)
                    except (OSError,ValueError):
                        checked[i]=None
                h=checked[i]
                if not h or h in sha_ex:
                    denied.add(i)
                    continue
                aliases[i] = hash_owner.setdefault(h, i)
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                good.append({"name":name,"annotation_id":a["id"],"image_id":i,"source_image":str(file),
                             "source_sha256":h,"annotation_sha256":digest_doc(a),
                             "bbox":list(a["bbox"]),"area":a["area"]})
            if len(good)!=3*n:
                continue
            # Contiguous class block length <= n: dealing round-robin yields 3 distinct classes.
            groups=[[] for _ in range(n)]
            for j,obj in enumerate(good):
                groups[j%n].append(obj)
            return [{"id":f"confirm_{j:02d}","objects":dict(zip(ROLES,sorted(group,
                      key=lambda o:_priority("role",o["annotation_id"]))))}
                    for j,group in enumerate(groups,1)]
    return []


def _publish(path,doc):
    """Create one freeze atomically, without replacing an existing cohort on a race."""
    with tempfile.NamedTemporaryFile("wb",dir=path.parent,prefix="freeze-",suffix=".tmp",delete=False) as f:
        tmp=Path(f.name)
        try:
            f.write(json.dumps(doc,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False).encode()+b"\n")
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        try:
            os.link(tmp,path)
        except FileExistsError:
            old=verify_frozen(path)
            if old["selection_sha256"]!=doc["selection_sha256"]:
                raise ValueError("A different confirmation cohort was concurrently frozen.")
    finally:
        tmp.unlink(missing_ok=True)


def freeze(project,output,template_csv,plan_path,*,extra_exclusions=None,coco_root=None,additional_inventory=()):
    """Create/return the score-blind enrollment. This function never calls a model."""
    project,output=Path(project).resolve(),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    path=output/FILENAME
    if path.exists():
        return verify_frozen(path,template_csv=template_csv,plan_path=plan_path,check_sources=True)
    _trial_template(template_csv)
    ann,photos,hashes,inventory=_exclusions(project,extra_exclusions)
    inventory.extend(additional_inventory)
    setup=Path(coco_root).resolve() if coco_root is not None else project/"work/data/coco"
    registry=setup/"annotations/instances_val2017.json"
    cohort={"schema":1,"protocol":RULE,"template_sha256":sha_file(template_csv),"plan_sha256":sha_file(plan_path),
            "planned_count":PLANNED,"triples":[],"inventory":inventory,
            "selection_rule":"Offline COCO val2017, noncrowd segmented crops, area>=5000, sides>12, border>=4, fill>=0.20. Prior selected/previewed cutouts, source photos, and previously recorded JPEG digests excluded. One photograph per object, three distinct names per triple. Deterministic salted identity matching, original question role and answer orders.",
            "scope":"Exclusion inventory covers this project's recorded historical runs, experiment spool, selection config and supplied additional identities. Unrecorded external experiments are outside this scope.",
            "registry":str(registry),"registry_sha256":None}
    if not registry.is_file():
        reason="Cached COCO annotation registry is missing: "+str(registry)
    elif not (setup/"val2017").is_dir():
        reason="Cached COCO val2017 JPEG directory is missing."
    elif extra_exclusions is None and not any("work/runs/" in r["path"].replace("\\","/") for r in inventory):
        reason="No historical project identity manifest found; supply --project or --exclude with the prior cutout/photo IDs."
    else:
        # Reading and parsing the same bytes binds selection to the exact registry.
        raw=registry.read_bytes()
        cohort["registry_sha256"]=hashlib.sha256(raw).hexdigest()
        document=json.loads(raw)
        del raw
        cohort["triples"]=_select(document,setup,ann,photos,hashes)
        reason="" if len(cohort["triples"])==PLANNED else "Insufficient independent eligible material after local cache, geometry, prior exposure and usable photo checks."
    cohort.update(excluded_annotation_ids=sorted(ann),excluded_image_ids=sorted(photos),
                  excluded_image_sha256=sorted(hashes),coverage=len(cohort["triples"]),reason=reason)
    cohort["status"]="full" if cohort["coverage"]==PLANNED else ("partial" if cohort["coverage"] else "unavailable")
    cohort["selection_sha256"]=digest_doc(cohort)
    verify_frozen(cohort,template_csv=template_csv,plan_path=plan_path)
    _publish(path,cohort)
    return cohort


def verify_frozen(manifest, *,template_csv=None,plan_path=None,check_sources=False):
    """Verify a receipt-pinned, portable freeze; JPEG reads are optional on Windows."""
    obj=manifest if isinstance(manifest,dict) else json.loads(Path(manifest).read_bytes())
    digest=obj["selection_sha256"]
    if digest_doc({k:v for k,v in obj.items() if k!="selection_sha256"})!=digest:
        raise ValueError("Confirmation manifest fingerprint mismatch.")
    triples=obj["triples"]
    if (obj.get("schema")!=1 or obj["protocol"]!=RULE or obj["planned_count"]!=PLANNED or
            not 0<=len(triples)<=PLANNED or len(triples)!=obj["coverage"]):
        raise ValueError("Confirmation plan count or schema mismatch.")
    wanted_status="full" if len(triples)==PLANNED else ("partial" if triples else "unavailable")
    if obj["status"]!=wanted_status or (len(triples)<PLANNED and not obj["reason"]):
        raise ValueError("Confirmation coverage classification mismatch.")
    for path,label in ((template_csv,"template_sha256"),(plan_path,"plan_sha256")):
        if path is None:
            continue
        supplied = sha_file(path)
        if label == "plan_sha256" and obj[label] == SOURCE_PLAN_SHA256 and supplied == ENGLISH_PLAN_SHA256:
            continue
        if supplied != obj[label]:
            raise ValueError("Frozen design differs: "+label)
    blocked_ann=set(obj["excluded_annotation_ids"])|DEV_ANNOTATIONS
    blocked_photos=set(obj["excluded_image_ids"])
    blocked_hash=set(obj["excluded_image_sha256"])
    if triples and (not isinstance(obj["registry_sha256"],str) or len(obj["registry_sha256"])!=64):
        raise ValueError("A scored cohort requires a pinned COCO registry.")
    if check_sources and triples and sha_file(obj["registry"])!=obj["registry_sha256"]:
        raise ValueError("COCO registry changed after freeze.")
    for index,triplet in enumerate(triples,1):
        objects=triplet["objects"]
        if (triplet["id"]!=f"confirm_{index:02d}" or set(objects)!=set(ROLES) or
                len({v["name"] for v in objects.values()})!=3):
            raise ValueError("Malformed triplet/role binding.")
        for role in ROLES:
            item=objects[role]
            a,i,h=item["annotation_id"],item["image_id"],item["source_sha256"]
            if (not _id(a) or not _id(i) or not re.fullmatch("[0-9a-f]{64}",h) or
                    a in blocked_ann or i in blocked_photos or h in blocked_hash):
                raise ValueError("Confirmation contains a repeated or previously used object/photo.")
            blocked_ann.add(a)
            blocked_photos.add(i)
            blocked_hash.add(h)
            if check_sources and sha_file(item["source_image"])!=h:
                raise ValueError("COCO source photograph changed after freeze.")
    return obj
