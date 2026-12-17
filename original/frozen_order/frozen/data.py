"""Only the local COCO crop and exact original rendering functions are needed."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from PIL import Image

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


def _object_crop(annotation: dict, metadata: dict, config: dict) -> tuple[Image.Image, Path]:
    try:
        from pycocotools import mask as mask_api
    except ImportError as error:
        raise RuntimeError("COCO preparation requires pycocotools; install package requirements") from error
    filename = metadata["file_name"]
    if Path(filename).name != filename:
        raise ValueError("Unexpected COCO filename")
    path = Path(config["root"]) / "val2017" / filename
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
