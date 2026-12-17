"""Offline image, feature lookup and digest checks. Uses synthetic images only."""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inputs import Assets
from frozen.data import _sequence


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class InputTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.old = self.root / "original"
        self.experiments = self.old / "experiments"
        self.out = self.root / "work" / "pilot"
        self.assets = Assets(self.old, self.experiments, self.out)
        self.coco = self.old / "work" / "data" / "coco"
        self.exp = self.experiments / "coco_above_below"
        self.cfg = {"data": {"relation": "above_below", "frames": 9, "size": 448}}
        self.crops = [Image.new("RGBA", (10, 15), c) for c in ("red", "green")]
        fixture = self.root / "fixture"
        t = _sequence(self.cfg["data"], fixture, "coco", "test", "a1_b2", "a", "b",
                      *self.crops, "a_move")
        self.frames = [fixture / f for f in t["frames"]]
        t["task_id"] = "0000_" + t["id"]
        t["source"] = {r: dict(annotation_id=i + 2, image_id=i, source_sha256="fixture")
                       for i, r in enumerate(("a", "b"))}
        t["frames"] = [str(Path("/old/archive") / f) for f in t["frames"]]
        t["frame_hashes"] = {n: digest(p) for n, p in zip(t["frames"], self.frames)}
        self.rec = SimpleNamespace(axis="above_below", task=t, cfg=self.cfg, fingerprint="fixture")
        self.checkpoint = self.exp / "tasks" / t["task_id"] / "checkpoints" / "features.pt"
        self.original_frames = self.exp / "data" / "coco" / "sequences" / t["id"]

    def test_priorities_and_corruption(self):
        self.assertIsNone(self.assets.existing_frames(self.rec))
        with self.assertRaisesRegex(FileNotFoundError, "No complete original frames"):
            self.assets.resolve(self.rec)
        self.checkpoint.parent.mkdir(parents=True)
        self.checkpoint.touch()
        self.assertEqual(self.assets.resolve(self.rec), (None, self.checkpoint))
        self.original_frames.mkdir(parents=True)
        for p in self.frames:
            (self.original_frames / p.name).write_bytes(p.read_bytes())
        files, checkpoint = self.assets.resolve(self.rec)
        self.assertIsNone(checkpoint)
        self.assertEqual(len(files), 9)
        files[3].write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.assets.resolve(self.rec)
        self.assertFalse(self.out.exists())

    def test_rebuild_with_local_crops(self):
        (self.coco / "annotations").mkdir(parents=True)
        (self.coco / "val2017").mkdir()
        records = {"annotations": [], "images": []}
        for i, role in enumerate(("a", "b")):
            p = self.coco / "val2017" / f"{i}.jpg"
            self.crops[i].convert("RGB").save(p)
            self.rec.task["source"][role] = dict(annotation_id=i + 2, image_id=i,
                                                source_image=str(p), source_sha256=digest(p))
            records["annotations"].append(dict(id=i + 2, image_id=i))
            records["images"].append(dict(id=i, file_name=p.name))
        annotation = self.coco / "annotations" / "instances_val2017.json"
        annotation.write_text(json.dumps(records))

        def fake_crop(ann, md, cfg):
            self.assertIs(cfg["download"], False)
            return self.crops[md["id"]], None

        with patch("frozen.data._object_crop", side_effect=fake_crop) as crop:
            files, checkpoint = self.assets.resolve(self.rec)
            self.assertEqual(self.assets.existing_frames(self.rec), files)
            self.assertEqual(crop.call_count, 2)
        self.assertEqual(list(map(digest, self.frames)), list(map(digest, files)))
        self.assertTrue(all(p.is_relative_to(self.out / "cache") for p in files))
        self.assertIsNone(checkpoint)
        self.assertFalse(self.experiments.exists())

    def test_checkpoint_contract(self):
        class Tensor:
            dtype = "float32"
            shape = (256, 2048)
            device = SimpleNamespace(type="cpu")

            def detach(self):
                return self

            def contiguous(self):
                return self

        mock = Mock(Tensor=Tensor, float32="float32")
        payload = [Tensor() for _ in range(9)]
        saved = {"fingerprint": "fixture", "payload": payload}
        mock.load.return_value = saved
        mock.isfinite.return_value.all.return_value.item.return_value = True
        with patch.dict(sys.modules, torch=mock):
            self.assertEqual(self.assets.load_cache(self.rec, self.checkpoint), payload)
            mock.load.assert_called_once_with(self.checkpoint, weights_only=True, map_location="cpu")
            saved["fingerprint"] = "other"
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                self.assets.load_cache(self.rec, self.checkpoint)
            saved["fingerprint"] = "fixture"
            payload[2].dtype = "float16"
            with self.assertRaisesRegex(ValueError, "FP32"):
                self.assets.load_cache(self.rec, self.checkpoint)


if __name__ == "__main__":
    unittest.main()
