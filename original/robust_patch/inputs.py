"""Read-only inputs for the frozen two-object study. No downloads or resampling."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def _child(root: Path, *parts: str) -> Path:
    path = root.joinpath(*parts).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Path outside input or cache root: {path}")
    return path


def _verify(path: Path, expected: str) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}. Restore the original asset.")


def _check_record(rec) -> None:
    t = rec.task
    if rec.axis not in ("left_right", "above_below") or rec.cfg["data"]["relation"] != rec.axis:
        raise ValueError("Inconsistent image axis")
    for key in ("id", "task_id", "pair_id"):
        name = t[key]
        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError(f"Invalid {key}: {name}")
    if len(t["frames"]) != 9 or len(t["frame_hashes"]) != 9:
        raise ValueError("Expected 9 frames and their hashes")
    for i, name in enumerate(t["frames"]):
        if Path(name).name != f"frame_{i:02d}.png" or name not in t["frame_hashes"]:
            raise ValueError(f"Invalid frame manifest for {t['task_id']}")


class Assets:
    """Resolve the original frames, then features, then exact local COCO reconstruction."""

    def __init__(self, original: Path, experiments: Path, out: Path):
        self.original = Path(original).resolve()
        self.experiments = Path(experiments).resolve()
        self.out = Path(out).resolve()
        self.coco = _child(self.original, "work", "data", "coco")
        self._annotations = None
        self._images = None
        self._crops = {}

    def _frame_paths(self, rec, directory):
        # Archived absolute paths are keys, never arbitrary locations to open.
        result = []
        for name in rec.task["frames"]:
            path = _child(directory, Path(name).name)
            if path.is_file():
                _verify(path, rec.task["frame_hashes"][name])
                result.append(path)
        return result if len(result) == 9 else None

    def _cache_dir(self, rec):
        return _child(self.out, "cache", rec.axis, rec.task["id"])

    def existing_frames(self, rec) -> list[Path] | None:
        """Report-only lookup, never invokes the model or regenerates any images."""
        _check_record(rec)
        directory = _child(self.experiments, "coco_" + rec.axis, "data", "coco",
                           "sequences", rec.task["id"])
        return self._frame_paths(rec, directory) or self._frame_paths(rec, self._cache_dir(rec))

    def _feature_path(self, rec):
        return _child(self.experiments, "coco_" + rec.axis, "tasks", rec.task["task_id"],
                      "checkpoints", "features.pt")

    def resolve(self, rec) -> tuple[list[Path] | None, Path | None]:
        frames = self.existing_frames(rec)
        if frames is not None:
            return frames, None
        features = self._feature_path(rec)
        if features.is_file():
            return None, features
        return self._rebuild(rec), None

    def load_cache(self, rec, feature_path):
        """Load only data tensors from the matching original runner checkpoint."""
        _check_record(rec)
        path = self._feature_path(rec)
        if Path(feature_path).resolve() != path:
            raise ValueError(f"Unexpected feature checkpoint for {rec.task['task_id']}")
        import torch

        saved = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(saved, dict) or saved.get("fingerprint") != rec.fingerprint:
            raise ValueError(f"Original run fingerprint mismatch for {path}")
        features = saved.get("payload")
        if not isinstance(features, (list, tuple)) or len(features) != 9:
            raise ValueError(f"Expected nine cached frames in {path}")
        for index, h in enumerate(features):
            if (not isinstance(h, torch.Tensor) or h.dtype != torch.float32
                    or h.shape != (256, 2048) or h.device.type != "cpu"
                    or not torch.isfinite(h).all().item()):
                raise ValueError(f"Invalid FP32 visual features for frame {index} in {path}")
        return [h.detach().contiguous() for h in features]

    def _crop(self, source):
        from frozen.data import _object_crop

        key = source["annotation_id"], source["image_id"], source["source_sha256"]
        if key in self._crops:
            return self._crops[key]
        if self._annotations is None:
            annotation = _child(self.coco, "annotations", "instances_val2017.json")
            if not annotation.is_file():
                raise FileNotFoundError(
                    f"No complete original frames, features.pt or cached {annotation}. "
                    "Check the original project and experiment directories. "
                    "The exported results ZIP alone contains no visual inputs."
                )
            with annotation.open(encoding="utf-8") as stream:
                data = json.load(stream)
            self._annotations = {a["id"]: a for a in data["annotations"]}
            self._images = {m["id"]: m for m in data["images"]}
        ann, md = self._annotations[key[0]], self._images[key[1]]
        if ann["image_id"] != md["id"] or md["file_name"] != Path(source["source_image"]).name:
            raise ValueError(f"Inconsistent COCO metadata for annotation {key[0]}")
        _verify(_child(self.coco, "val2017", md["file_name"]), key[2])
        crop, _ = _object_crop(ann, md, {"root": str(self.coco), "download": False})
        self._crops[key] = crop
        return crop

    def _rebuild(self, rec):
        from frozen.data import _sequence

        t = rec.task
        target = self._cache_dir(rec)
        if any(target.is_relative_to(root) for root in (self.original, self.experiments)):
            raise ValueError(f"Cannot write regenerated images inside original data: {target}")
        crops = [self._crop(t["source"][r]) for r in ("a", "b")]
        target.parent.mkdir(parents=True, exist_ok=True)
        # Publish only files whose bytes match all nine frozen hashes.
        with TemporaryDirectory(dir=target.parent, prefix="stage-") as stage:
            stage = Path(stage)
            seq = _sequence(rec.cfg["data"], stage, "coco", "test", t["pair_id"],
                            t["object_a"], t["object_b"], *crops, t["movement"])
            if seq["id"] != t["id"] or len(seq["frames"]) != 9:
                raise ValueError(f"Reconstructed the wrong sequence for {t['task_id']}")
            files = self._frame_paths(rec, _child(stage, "sequences", seq["id"]))
            if files is None:
                raise ValueError(f"Incomplete COCO reconstruction for {t['task_id']}")
            target.mkdir(exist_ok=True)
            for p in files:
                p.replace(target / p.name)
        return [target / p.name for p in files]
