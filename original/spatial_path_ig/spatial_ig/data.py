"""Deterministic COCO composites and verified What'sUp photo-pair preparation."""
from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path
import random
import re

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .download import ensure_coco_annotations, ensure_coco_image, ensure_whatsup, sha256_file

DEFAULT_DEV_CATEGORIES = ["apple", "bottle", "cup"]
DEFAULT_TEST_CATEGORIES = ["banana", "bowl", "clock", "scissors", "teddy bear", "vase", "backpack", "remote"]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _manifest(output: Path, records: list[dict]) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    target = output / "manifest.jsonl"
    temporary = target.with_suffix(".jsonl.tmp")
    temporary.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")
    temporary.replace(target)
    return target


def _settings(cfg: dict) -> tuple[int, int, int, float, float]:
    size, frames = int(cfg.get("size", 448)), int(cfg.get("frames", 9))
    if size <= 0 or size % 28:
        raise ValueError("data.size must be a positive multiple of 28")
    if frames < 2:
        raise ValueError("A sequence needs at least two frames")
    scale = size / 448
    length = max(4, round(float(cfg.get("object_size", 120)) * scale))
    travel = float(cfg.get("travel", 150)) * scale
    y_offset = float(cfg.get("vertical_offset", 25)) * scale
    if travel <= 0 or length / 2 + travel >= size / 2:
        raise ValueError("Object size/travel clips an endpoint: reduce object_size or travel")
    if length / 2 + abs(y_offset) >= size / 2:
        raise ValueError("Object size/vertical_offset clips the image")
    return size, frames, length, travel, y_offset


def _background(cfg: dict, size: int) -> Image.Image:
    value = cfg.get("background", [192, 192, 192])
    if isinstance(value, int):
        value = [value] * 3
    if len(value) != 3 or any(not 0 <= int(x) <= 255 for x in value):
        raise ValueError("data.background must be an RGB triplet or gray value")
    return Image.new("RGB", (size, size), tuple(int(x) for x in value))


def _resize_object(image: Image.Image, length: int) -> Image.Image:
    image = image.convert("RGBA")
    scale = length / max(image.size)
    return image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.Resampling.LANCZOS)


def _place_layer(image: Image.Image, center: tuple[float, float], size: int) -> Image.Image:
    x = round(center[0] - image.width / 2)
    y = round(center[1] - image.height / 2)
    if x < 0 or y < 0 or x + image.width > size or y + image.height > size:
        raise ValueError(f"Object clipped at {(x, y)} on {size}px canvas")
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    layer.paste(image, (x, y))
    return layer


def _sequence(cfg: dict, output: Path, dataset: str, split: str, pair_id: str,
              object_a: str, object_b: str, image_a: Image.Image, image_b: Image.Image,
              movement: str, source: dict | None = None) -> dict:
    relation = cfg.get("relation", "left_right")
    if relation not in ("left_right", "above_below"):
        raise ValueError("data.relation must be left_right or above_below")
    axis = 1 if relation == "above_below" else 0
    positive, negative = ("above", "below") if axis == 1 else ("left", "right")
    size, count, length, travel, y_offset = _settings(cfg)
    image_a, image_b = _resize_object(image_a, length), _resize_object(image_b, length)
    sequence_id = f"{dataset}-{split}-{pair_id}-{movement}"
    if relation == "above_below":
        sequence_id += "-above_below"
    directory = output / "sequences" / sequence_id
    directory.mkdir(parents=True, exist_ok=True)
    center = size / 2
    records = {key: [] for key in ("frames", "masks_a", "masks_b", "centers_a", "centers_b", "labels_ab")}
    for index, t in enumerate(np.linspace(-1, 1, count)):
        if movement == "a_move":
            ca, cb = (center + travel * t, center + y_offset), (center, center)
        elif movement == "b_move":
            ca, cb = (center, center + y_offset), (center + travel * t, center)
        elif movement == "both_move":
            # The relative displacement is exactly fixed; neither identity is removed.
            offset = size * .16
            shift = size * .13 * t
            ca, cb = (center - offset + shift, center + y_offset), (center + offset + shift, center)
        else:
            raise ValueError(f"Unknown movement {movement}")
        if axis == 1:
            # Change the movement axis, keeping each object sprite upright.
            # The legacy vertical_offset setting becomes a horizontal offset.
            ca, cb = (ca[1], ca[0]), (cb[1], cb[0])
        layer_a, layer_b = _place_layer(image_a, ca, size), _place_layer(image_b, cb, size)
        frame = _background(cfg, size).convert("RGBA")
        frame = Image.alpha_composite(Image.alpha_composite(frame, layer_b), layer_a).convert("RGB")
        # A is in front throughout. Save visible masks, accounting for A occluding B.
        alpha_a = np.asarray(layer_a.getchannel("A"), dtype=np.float32) / 255
        alpha_b = np.asarray(layer_b.getchannel("A"), dtype=np.float32) / 255
        masks = (Image.fromarray(np.rint(alpha_a * 255).astype(np.uint8)),
                 Image.fromarray(np.rint(alpha_b * (1 - alpha_a) * 255).astype(np.uint8)))
        image_path = directory / f"frame_{index:02d}.png"
        frame.save(image_path)
        records["frames"].append(str(image_path.relative_to(output)))
        for role, mask in zip(("a", "b"), masks):
            mask_path = directory / f"mask_{role}_{index:02d}.png"
            mask.save(mask_path)
            records[f"masks_{role}"].append(str(mask_path.relative_to(output)))
        records["centers_a"].append([float(v) for v in ca])
        records["centers_b"].append([float(v) for v in cb])
        displacement = ca[axis] - cb[axis]
        records["labels_ab"].append(
            None if abs(displacement) < 1e-8 else (positive if displacement < 0 else negative))
    record = {"id": sequence_id, "dataset": dataset, "split": split, "pair_id": pair_id,
              "object_a": object_a, "object_b": object_b, "movement": movement,
              "size": size, "masks_are_visible": True, "source": source or {}, **records}
    if relation == "above_below":
        record["relation"] = relation
    return record


def generate_shapes(cfg: dict, outdir: str | Path) -> Path:
    """Geometry smoke data only. These records are never labeled as COCO results."""
    output = Path(outdir).expanduser().resolve()
    _, _, length, _, _ = _settings(cfg)
    a = Image.new("RGBA", (length, length), (0, 0, 0, 0))
    b = Image.new("RGBA", (length, length), (0, 0, 0, 0))
    ImageDraw.Draw(a).ellipse((1, 1, length - 2, length - 2), fill=(220, 35, 45, 255))
    ImageDraw.Draw(b).rectangle((1, 1, length - 2, length - 2), fill=(35, 75, 220, 255))
    movements = cfg.get("smoke_movements")
    if movements is None:
        count = int(cfg.get("smoke_sequences", 1))
        if count not in (1, 2, 3):
            raise ValueError("smoke_sequences must be 1, 2 or 3")
        movements = ["a_move", "b_move", "both_move"][:count]
    records = [_sequence(cfg, output, "shapes", "smoke", "red-circle_blue-square",
                         "red circle", "blue square", a, b, movement,
                         {"purpose": "plumbing smoke only; not project evidence"}) for movement in movements]
    return _manifest(output, records)


def select_pairs(names: list[str], count: int, seed: int) -> list[tuple[str, str]]:
    """Choose reproducibly, covering distinct objects before repeated combinations."""
    if len(set(names)) != len(names):
        raise ValueError("Object names must be unique")
    combinations = list(itertools.combinations(sorted(names), 2))
    if count < 0 or count > len(combinations):
        raise ValueError(f"Requested {count} pairs from {len(names)} objects; maximum {len(combinations)}")
    random.Random(seed).shuffle(combinations)
    selected, uncovered = [], set(names)
    while len(selected) < count:
        best = max(range(len(combinations)), key=lambda i: len(set(combinations[i]) & uncovered))
        pair = combinations.pop(best)
        selected.append(pair)
        uncovered.difference_update(pair)
    return selected


def _eligible(annotation: dict, image: dict, config: dict) -> bool:
    if annotation.get("iscrowd", 0) or not annotation.get("segmentation"):
        return False
    x, y, w, h = annotation["bbox"]
    margin = float(config.get("border_margin", 4))
    area = float(annotation.get("area", 0))
    return (area >= float(config.get("min_area", 1200)) and w > 12 and h > 12
            and x >= margin and y >= margin
            and x + w <= image["width"] - margin and y + h <= image["height"] - margin
            and area / (w * h) >= float(config.get("min_fill_ratio", .20)))


def _object_crop(annotation: dict, metadata: dict, config: dict) -> tuple[Image.Image, Path]:
    try:
        from pycocotools import mask as mask_api
    except ImportError as error:
        raise RuntimeError("COCO preparation requires pycocotools; install package requirements") from error
    path = ensure_coco_image(config, metadata)
    with Image.open(path) as loaded:
        image = loaded.convert("RGB")
    if image.size != (metadata["width"], metadata["height"]):
        raise ValueError(f"COCO image metadata size mismatch: {path}")
    segmentation = annotation["segmentation"]
    if isinstance(segmentation, list):
        rle = mask_api.merge(mask_api.frPyObjects(segmentation, image.height, image.width))
    elif isinstance(segmentation, dict) and isinstance(segmentation.get("counts"), list):
        rle = mask_api.frPyObjects(segmentation, image.height, image.width)
    else:
        rle = segmentation
    mask = mask_api.decode(rle)
    if mask.ndim == 3:
        mask = np.any(mask, axis=-1)
    alpha = Image.fromarray((mask > 0).astype(np.uint8) * 255)
    bbox = alpha.getbbox()
    if bbox is None:
        raise ValueError(f"Empty COCO mask for annotation {annotation['id']}")
    rgba = image.convert("RGBA")
    rgba.putalpha(alpha)
    return rgba.crop(bbox), path


def generate_coco(cfg: dict, outdir: str | Path) -> Path:
    output = Path(outdir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = cfg.get("coco", {})
    dev = list(config.get("dev_categories", DEFAULT_DEV_CATEGORIES))
    test = list(config.get("test_categories", DEFAULT_TEST_CATEGORIES))
    if len(set(dev + test)) != len(dev + test):
        raise ValueError("Development/test categories must be disjoint and contain no duplicates")
    annotation_path = ensure_coco_annotations(config)
    with annotation_path.open(encoding="utf-8") as stream:
        document = json.load(stream)
    images = {x["id"]: x for x in document["images"]}
    categories = {x["name"]: x["id"] for x in document["categories"]}
    by_category = {name: [] for name in dev + test}
    inverse = {categories[name]: name for name in by_category if name in categories}
    missing = set(by_category) - set(categories)
    if missing:
        raise ValueError(f"Unknown COCO categories: {sorted(missing)}")
    for annotation in document["annotations"]:
        name = inverse.get(annotation["category_id"])
        if name and _eligible(annotation, images[annotation["image_id"]], config):
            by_category[name].append(annotation)
    overrides = {}
    if config.get("selection_json"):
        overrides = json.loads(Path(config["selection_json"]).expanduser().read_text(encoding="utf-8"))
        if not isinstance(overrides, dict):
            raise ValueError("selection_json must map category name to annotation ID")
        unknown = set(overrides) - set(by_category)
        if unknown:
            raise ValueError(f"Unknown selection override categories: {sorted(unknown)}")
    selected, crops, used_images = {}, {}, set()
    candidate_metadata, previews = {}, []
    preview_count = int(config.get("candidates_per_category", 3))
    if preview_count < 1:
        raise ValueError("candidates_per_category must be >=1")
    for name in dev + test:
        candidates = sorted(by_category[name], key=lambda a: (-a["area"], a["id"]))
        if name in overrides:
            candidates = sorted(candidates, key=lambda a: a["id"] != int(overrides[name]))
            if not candidates or candidates[0]["id"] != int(overrides[name]):
                raise ValueError(f"Selected annotation {overrides[name]} for {name} fails eligibility checks")
        # No source photograph is reused across the object-disjoint splits.
        candidates = [a for a in candidates if a["image_id"] not in used_images]
        if not candidates:
            raise ValueError(f"No eligible source for {name}; adjust min_area/border_margin or category")
        if name in overrides and candidates[0]["id"] != int(overrides[name]):
            raise ValueError(f"Manual selection for {name} reuses another selected object's source image")
        chosen = candidates[0]
        chosen_crop, source_image = _object_crop(chosen, images[chosen["image_id"]], config)
        crops[name] = chosen_crop
        used_images.add(chosen["image_id"])
        selected[name] = {"annotation_id": chosen["id"], "image_id": chosen["image_id"],
                          "source_image": str(source_image.resolve()), "source_sha256": sha256_file(source_image)}
        candidate_metadata[name] = []
        for rank, candidate in enumerate(candidates[:preview_count]):
            crop = chosen_crop if rank == 0 else _object_crop(candidate, images[candidate["image_id"]], config)[0]
            candidate_metadata[name].append({"annotation_id": candidate["id"], "image_id": candidate["image_id"],
                                             "area": candidate["area"], "selected": rank == 0})
            thumb = Image.new("RGB", (180, 190), (225, 225, 225))
            small = _resize_object(crop, 145)
            thumb.paste(small, ((180 - small.width) // 2, (150 - small.height) // 2), small)
            draw = ImageDraw.Draw(thumb)
            draw.text((5, 151), name, fill="black")
            draw.text((5, 166), f"ID {candidate['id']}" + (" selected" if rank == 0 else ""), fill="black")
            previews.append(thumb)
    sheet = Image.new("RGB", (180 * preview_count, 190 * len(by_category)), "white")
    # Categories with fewer candidates leave unused cells; metadata records actual candidates.
    cursor = 0
    for row, name in enumerate(dev + test):
        for column in range(len(candidate_metadata[name])):
            sheet.paste(previews[cursor], (column * 180, row * 190))
            cursor += 1
    sheet.save(output / "candidate_contact_sheet.jpg", quality=90)
    _json(output / "candidates.json", candidate_metadata)
    _json(output / "selection.json", {name: item["annotation_id"] for name, item in selected.items()})
    _json(output / "source_provenance.json", {"annotation_sha256": sha256_file(annotation_path),
         "selected": selected, "dev_categories": dev, "test_categories": test,
         "selection_note": "Automatic area/border filtering does not prove absence of occlusion; inspect contact sheet."})
    seed, records = int(cfg.get("seed", 42)), []
    for split, names, count_default, control_default in (("dev", dev, 2, 1), ("test", test, 10, 4)):
        pairs = select_pairs(names, int(config.get(f"{split}_pairs", count_default)), seed + (split == "test"))
        controls = int(config.get(f"{split}_controls", control_default))
        if controls < 0 or controls > len(pairs):
            raise ValueError(f"{split}_controls must be between 0 and the number of {split} pairs")
        for index, (a, b) in enumerate(pairs):
            pair_id = f"{_slug(a)}-{selected[a]['annotation_id']}_{_slug(b)}-{selected[b]['annotation_id']}"
            movements = ["a_move", "b_move"] + (["both_move"] if index < controls else [])
            for movement in movements:
                records.append(_sequence(cfg, output, "coco", split, pair_id, a, b, crops[a], crops[b], movement,
                                         {"a": selected[a], "b": selected[b]}))
    return _manifest(output, records)


def _resolve_whatsup_image(root: Path, recorded: str) -> Path:
    relative = Path(recorded)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe What'sUp recorded path: {recorded}")
    candidates = [root / relative]
    if relative.parts and relative.parts[0] == "data":
        candidates.append(root / Path(*relative.parts[1:]))
    found = [path for path in candidates if path.is_file()]
    if not found:
        raise FileNotFoundError(f"What'sUp image missing: {recorded}; looked under {root}")
    return found[0]


def parse_whatsup_annotations(document: list[dict], subset: str, root: Path,
                              check_images: bool = True) -> list[dict]:
    """Pair by ground-truth caption, cross-checking the authors' explicit filename relation."""
    grouped = {}
    expression = re.compile(r"^A (.+?) to the (left|right) of an? (.+?)\.?$", re.I)
    for item in document:
        captions = item.get("caption_options")
        if not captions or not isinstance(captions[0], str):
            raise ValueError("What'sUp item is missing caption_options[0]")
        match = expression.fullmatch(captions[0].strip())
        if not match:
            # The only non-left/right relations are deliberately outside this experiment.
            if re.search(r"\b(left|right)\b", captions[0], re.I):
                raise ValueError(f"Unrecognized left/right ground-truth caption: {captions[0]!r}")
            continue
        a, relation, b = match.group(1).lower(), match.group(2).lower(), match.group(3).lower()
        recorded = item["image_path"]
        if f"_{relation}_of_" not in Path(recorded).name:
            raise ValueError(f"What'sUp caption/filename relation mismatch: {recorded}")
        key = (a, b)
        if relation in grouped.setdefault(key, {}):
            raise ValueError(f"Duplicate What'sUp {subset} {key} {relation} record")
        path = _resolve_whatsup_image(root, recorded) if check_images else root / recorded
        grouped[key][relation] = {"path": str(path), "caption": captions[0], "recorded_path": recorded}
    records = []
    for (a, b), photos in sorted(grouped.items()):
        if set(photos) != {"left", "right"}:
            raise ValueError(f"Incomplete What'sUp left/right pair {subset} {(a, b)}")
        # Reversed subject/reference sets share a conservative bootstrap cluster.
        ordered = f"{_slug(a)}_{_slug(b)}"
        unordered = "_".join(_slug(name) for name in sorted((a, b)))
        records.append({"id": f"whatsup-{subset}-{ordered}", "pair_id": f"whatsup-{subset}-{unordered}",
                        "object_a": a, "object_b": b, "subset": subset,
                        "left": photos["left"], "right": photos["right"]})
    return records


def _csv_pairs(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    required = {"pair_id", "object_a", "object_b", "left_image", "right_image"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"pairs_csv needs columns {sorted(required)} and at least one row")
    records, identifiers = [], set()
    for row in rows:
        identifier = row["pair_id"]
        if not identifier or identifier in identifiers:
            raise ValueError(f"Duplicate/empty pairs_csv pair_id: {identifier!r}")
        identifiers.add(identifier)
        result = {"id": "whatsup-import-" + _slug(identifier), "pair_id": "whatsup-import-" + identifier,
                  "object_a": row["object_a"], "object_b": row["object_b"], "subset": "import"}
        for relation in ("left", "right"):
            image_path = Path(row[relation + "_image"]).expanduser()
            if not image_path.is_absolute():
                image_path = path.parent / image_path
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            result[relation] = {"path": str(image_path.resolve()), "caption": "user-supplied explicit CSV label"}
        records.append(result)
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("pairs_csv pair_id values collide after filename sanitization")
    return records


def prepare_whatsup(cfg: dict, outdir: str | Path) -> Path:
    output = Path(outdir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = cfg.get("whatsup", {})
    size = int(cfg.get("size", 448))
    if size <= 0 or size % 28:
        raise ValueError("data.size must be a positive multiple of 28")
    provenance = {"source": "https://github.com/amitakamath/whatsup_vlms", "annotation_sha256": {}}
    if config.get("pairs_csv"):
        csv_path = Path(config["pairs_csv"]).expanduser().resolve()
        available = _csv_pairs(csv_path)
        provenance["pairs_csv_sha256"] = sha256_file(csv_path)
    else:
        root = Path(config.get("root", "data/raw/whatsup")).expanduser().resolve()
        annotations = ensure_whatsup(config)
        available = []
        for subset, path in annotations.items():
            available += parse_whatsup_annotations(json.loads(path.read_text(encoding="utf-8")), subset, root)
            provenance["annotation_sha256"][subset] = sha256_file(path)
    total_available = len(available)
    limit = int(config.get("max_pairs", 50))
    if limit < 1 or limit > total_available:
        raise ValueError(f"Requested {limit} What'sUp pairs but only {total_available} complete pairs are available")
    random.Random(int(config.get("seed", cfg.get("seed", 42)))).shuffle(available)
    selected = sorted(available[:limit], key=lambda x: x["id"])
    records = []
    for pair in selected:
        directory = output / "sequences" / pair["id"]
        directory.mkdir(parents=True, exist_ok=True)
        frames, sources = [], []
        for index, relation in enumerate(("left", "right")):
            source = Path(pair[relation]["path"])
            with Image.open(source) as image:
                # Aspect ratio is preserved. Padding is the same configured gray as composites.
                contained = ImageOps.contain(ImageOps.exif_transpose(image).convert("RGB"), (size, size), Image.Resampling.LANCZOS)
            canvas = _background(cfg, size)
            canvas.paste(contained, ((size - contained.width) // 2, (size - contained.height) // 2))
            destination = directory / f"frame_{index:02d}.png"
            canvas.save(destination)
            frames.append(str(destination.relative_to(output)))
            sources.append({"image": str(source), "sha256": sha256_file(source), **pair[relation]})
        records.append({"id": pair["id"], "dataset": "whatsup", "split": "test", "pair_id": pair["pair_id"],
                        "object_a": pair["object_a"], "object_b": pair["object_b"], "movement": "photo_pair",
                        "frames": frames, "labels_ab": ["left", "right"], "size": size,
                        "subset": pair["subset"], "source": sources})
    _json(output / "source_provenance.json", {**provenance, "available_pairs": total_available,
           "selected_pairs": len(selected), "selected_ids": [r["id"] for r in selected],
           "selection": "Seeded sampling before model evaluation; reversed object order shares pair_id."})
    return _manifest(output, records)
