"""Portable input preparation. The saved task IDs, poses, labels and frame hashes are authoritative."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import zipfile
from functools import lru_cache

BASE = Path(__file__).resolve().parents[1]
REF = BASE / "reference"
CODE = BASE / "original" / "spatial_path_ig"
COCO = ("coco_left_right", "coco_above_below")
PHOTO = "whatsup_left_right"
GROUPS = (*COCO, PHOTO)
RUN = "final-suite-20261103T202613Z-dev-3506435"
SNAPSHOT = json.loads((BASE/"original/control/endpoint/qwen_snapshot.json").read_bytes())


def require(ok, text):
    if not ok:
        raise ValueError(text)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return sha(json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False).encode())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    os.replace(f.name, path)


def save_json(path, obj):
    write(path, (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode())


def archive(group):
    return REF / "suite/experiments" / group


def config(group):
    return json.loads((archive(group) / "config.json").read_bytes())


def tasks(group):
    source = archive(group) / "tasks.jsonl"
    ready = json.loads((source.parent / "ready.json").read_bytes())
    require(sha(source.read_bytes()) == ready["tasks_hash"], f"Changed task list: {group}")
    require(canonical(config(group)) == ready["config_hash"], f"Changed config: {group}")
    out = [json.loads(s) for s in source.read_bytes().splitlines() if s.strip()]
    out = [t for t in out if t["movement"] in ("photo_pair", "a_move", "b_move")]
    require(len({t["task_id"] for t in out}) == len(out) == (50 if group == PHOTO else 20),
            f"Unexpected paper task count in {group}")
    return out


def paths(group, task):
    for i, old in enumerate(task["frames"]):
        name = Path(old).name
        require(name == f"frame_{i:02d}.png" and Path(task["id"]).name == task["id"], "Unexpected input name")
        path = Path(group) / "data" / task["dataset"] / "sequences" / task["id"] / name
        yield path, task["frame_hashes"][old]


def inputs(groups=GROUPS):
    for group in groups:
        for t in tasks(group):
            for p, h in paths(group, t):
                yield group, t, p, h


def verified(source, digest):
    if source.is_file():
        data = source.read_bytes()
        require(sha(data) == digest, f"Image checksum mismatch: {source}")
        return data


def project(args):
    if args.project:
        return args.project.expanduser().resolve()
    return None


def roots(args):
    """Only use inputs, never import previous predictions or checkpoints into a new run."""
    old = project(args)
    raw = (args.data.expanduser().resolve() if args.data else
           (old / "work/data" if old else args.output / "cache"))
    search = [args.output / "suite/experiments"]
    if args.frames:
        r = args.frames.expanduser().resolve()
        if not r.is_dir():
            raise FileNotFoundError(f"--frames must be an extracted directory: {r}")
        search += [r, r / "experiments", r / "suite/experiments"]
    search += [REF / "suite/experiments", BASE / "inputs/experiments"]
    if old:
        search.append(old / "work/runs" / RUN / "experiments")
    return search, raw


def existing(search, rel, digest):
    for root in search:
        data = verified(root / rel, digest)
        if data is not None:
            return root, data
    return None, None


def inventory(args):
    search, raw = roots(args)
    counts = {g: [0, 0] for g in GROUPS}
    buf = io.StringIO(newline="")
    w = csv.writer(buf)
    w.writerow(["experiment","task_id","frame_path","sha256","included_in_zip","found","source"])
    for g,t,p,h in inputs():
        loc, data = existing(search, p, h)
        counts[g][0] += int(data is not None)
        counts[g][1] += 1
        bundled = verified(REF / "suite/experiments" / p,h) is not None
        origin = "package" if loc == REF / "suite/experiments" else str(loc or "")
        w.writerow([g,t["task_id"],p.as_posix(),h,int(bundled),int(data is not None),origin])
    for g, (yes, n) in counts.items():
        print(f"{g}: {yes}/{n} SHA-256 verified frames")
    from run_control import design
    require(len(design())==96, "Incomplete control images")
    print("control: 72/72 SHA-256 verified images")
    return buf.getvalue().encode()


def original_data():
    sys.path.insert(0,str(CODE))
    from spatial_ig import data, download
    return data, download


class Rebuild:
    """Only fetch the annotated objects and photos indicated by the frozen manifests."""
    def __init__(self, raw, allow_download):
        self.raw, self.allow = raw, allow_download
        self.data, self.dl = original_data()
        self.coco = {"root": str(raw/"coco"), "download": self.allow}
        self.done = set()

    @lru_cache(None)
    def annotations(self):
        path = self.dl.ensure_coco_annotations(self.coco)
        doc = json.loads(path.read_bytes())
        return ({x["id"]: x for x in doc["annotations"]}, {x["id"]: x for x in doc["images"]})

    @lru_cache(None)
    def crop(self, ann_id, image_id, digest):
        ann, image = self.annotations()
        a, m = ann[ann_id], image[image_id]
        require(a["image_id"] == image_id, f"COCO annotation {ann_id} mismatch")
        path = self.dl.ensure_coco_image(self.coco,m)
        verified(path, digest)
        return self.data._object_crop(a, m, self.coco)[0]

    def coco_task(self, group, t, dest):
        crops = [self.crop(s["annotation_id"], s["image_id"], s["source_sha256"])
                 for s in (t["source"]["a"], t["source"]["b"])]
        rec = self.data._sequence(config(group)["data"], dest, "coco", "test", t["pair_id"],
                                  t["object_a"], t["object_b"], *crops, t["movement"])
        for k in ("id","centers_a","centers_b","labels_ab"):
            require(t[k] == rec[k], f"COCO layout mismatch: {t['id']} {k}")

    def photo_task(self, group, t, dest):
        from PIL import Image, ImageOps
        root = self.raw / "whatsup"
        for i, src in enumerate(t["source"]):
            relative = Path(src["recorded_path"])
            if relative.parts[0] == "data":
                relative = Path(*relative.parts[1:])
            require(not relative.is_absolute() and ".." not in relative.parts, "Invalid photo path")
            p = root / relative
            if not p.is_file() and (root/"data"/relative).is_file():
                p = root/"data"/relative
            if not p.is_file() and self.allow and t["subset"] not in self.done:
                key = t["subset"]
                asset = self.dl.WHATSUP_ASSETS[key]
                file = self.dl._gdrive_file(asset["archive_id"],root/"downloads"/(asset["directory"]+".tar.gz"))
                # Extract only the named JPEGs in the 50 report pairs, verify before writing.
                import tarfile
                wanted = {Path(s["recorded_path"]).name: s["sha256"] for task in tasks(PHOTO)
                          if task["subset"]==key for s in task["source"]}
                with tarfile.open(file, "r:gz") as z:
                    for item in z:
                        name = Path(item.name).name
                        if not item.isfile() or name not in wanted:
                            continue
                        if item.size > 100*1024**2:
                            raise ValueError(f"Oversized photo {name}")
                        b = z.extractfile(item).read()
                        require(sha(b) == wanted[name], f"Unexpected JPEG: {name}")
                        target = root/asset["directory"]/name
                        if verified(target,wanted[name]) is None:
                            write(target,b)
                self.done.add(key)
            if verified(p, src["sha256"]) is None:
                raise FileNotFoundError(f"Missing What'sUp JPEG: {p}")
            with Image.open(p) as im:
                small = ImageOps.contain(ImageOps.exif_transpose(im).convert("RGB"),(448,448),Image.Resampling.LANCZOS)
            canvas = self.data._background(config(group)["data"],448)
            canvas.paste(small, ((448-small.width)//2,(448-small.height)//2))
            dst = dest/"sequences"/t["id"]/f"frame_{i:02d}.png"
            dst.parent.mkdir(parents=True,exist_ok=True)
            canvas.save(dst)


def collect(args, groups=GROUPS, only=None):
    search, raw = roots(args)
    builder = None
    for g in groups:
        from_cache, regenerated = 0, 0
        for task in tasks(g):
            if only is not None and task['task_id'] != only:
                continue
            missing = []
            for p, h in paths(g, task):
                loc, buf = existing(search, p, h)
                if buf is None:
                    missing.append((p,h))
                else:
                    if loc != search[0]:
                        write(search[0]/p, buf)
                    from_cache += 1
            if not missing:
                continue
            if builder is None:
                builder = Rebuild(raw, not args.offline)
            with tempfile.TemporaryDirectory() as name:
                temp = Path(name)
                (builder.photo_task if g == PHOTO else builder.coco_task)(g,task,temp)
                for p,h in missing:
                    generated = temp / "sequences" / task["id"] / p.name
                    buf = verified(generated,h)
                    require(buf is not None, f"Failed to reproduce {p}")
                    write(search[0]/p,buf)
                    regenerated += 1
        print(f"{g}: {from_cache} existing + {regenerated} rebuilt, SHA-256 verified.",flush=True)
    return raw


def export_frames(args):
    """Small auxiliary archive for transfer from a machine with the original experiment inputs."""
    target = args.output/"Spatial_Inputs.zip"
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as d:
        temp = Path(d)/target.name
        with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_STORED) as z:
            for _,_,p,h in inputs():
                data = verified(args.output/"suite/experiments"/p,h)
                require(data is not None,f"Missing {p}")
                z.writestr("inputs/experiments/"+p.as_posix(),data)
        with zipfile.ZipFile(temp) as z:
            require(len(z.namelist()) == 460 and z.testzip() is None, "Incomplete frame export")
        os.replace(temp,target)
    print("460 verified frames saved:",target)


def model_path(args):
    _, raw = roots(args)
    s = SNAPSHOT
    if args.model:
        folder = args.model.expanduser().resolve()
    else:
        folder = raw / "huggingface/hub" / ("models--"+s["model_id"].replace("/","--")) / "snapshots" / s["revision"]
        if not folder.is_dir() or any(not (folder/n).is_file() for n in s["files"]):
            from huggingface_hub import snapshot_download
            kw = dict(repo_id=s["model_id"], revision=s["revision"], allow_patterns=list(s["files"]))
            try:
                folder = Path(snapshot_download(**kw,local_files_only=True))
                if not all((folder/n).is_file() for n in s["files"]):
                    raise FileNotFoundError("Incomplete local checkpoint")
            except (OSError,ValueError) as exc:
                if args.offline:
                    raise FileNotFoundError("Provide --model with the pinned Qwen snapshot or run prepare online.") from exc
                folder = Path(snapshot_download(**kw,cache_dir=str(raw/"huggingface/hub")))
    sys.path.insert(0,str(BASE/"original/control"))
    from endpoint.qwen import verify_snapshot
    verify_snapshot(folder)
    print(f"Verified {s['model_id']} @ {s['revision']} in {folder}",flush=True)
    return folder.resolve()


def make_complete_zip(args):
    """Build a portable copy containing every report image, excluding user caches and model files."""
    target = args.output/"Spatial_Rerun_With_Inputs.zip"
    manifest = (BASE/"SHA256SUMS").read_text(encoding="utf-8").splitlines()
    names = {line.split("  ",1)[1] for line in manifest}
    with tempfile.TemporaryDirectory(dir=args.output) as d:
        temp = Path(d)/target.name
        with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            prefix = "Spatial_Rerun/"
            for line in manifest:
                digest, name = line.split("  ",1)
                file = BASE/name
                require(file.is_relative_to(BASE) and ".." not in Path(name).parts,"Invalid package path")
                require(sha(file.read_bytes()) == digest,f"Changed file: {name}")
                z.write(file,prefix+name)
            for _,_,p,h in inputs():
                name = "inputs/experiments/"+p.as_posix()
                if name in names or "reference/suite/experiments/"+p.as_posix() in names:
                    continue
                data = verified(args.output/"suite/experiments"/p,h)
                require(data is not None,f"Missing frame {p}")
                z.writestr(prefix+name,data)
                manifest.append(h+"  "+name)
            z.writestr(prefix+"SHA256SUMS","\n".join(sorted(manifest,key=lambda x:x[66:]))+"\n")
        with zipfile.ZipFile(temp) as z:
            require(z.testzip() is None,"Corrupted new archive")
            for _,_,p,h in inputs():
                choices = [prefix+x+p.as_posix() for x in ("inputs/experiments/","reference/suite/experiments/")]
                name = next(k for k in choices if k in z.NameToInfo)
                require(sha(z.read(name)) == h,f"Unexpected image {name}")
        os.replace(temp,target)
    print("Complete image bundle with original code and scores (no weights):",target)
