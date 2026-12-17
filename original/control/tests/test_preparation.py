"""CPU-only checks of frozen scenes, COCO enrollment, resume and archive handling."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from PIL import Image

from endpoint import coco_data, confirmation, preparation, stimuli


def synthetic_registry(root, count):
    images, annotations = [], []
    categories = [{"id":i+1, "name":n} for i,n in enumerate(("apple","cup","bottle"))]
    (root/"val2017").mkdir(parents=True)
    for i in range(count):
        image_id = 800000+i
        name = f"{image_id:012d}.jpg"
        img = Image.new("RGB",(100,100),(i*5,100,50))
        img.save(root/"val2017"/name,quality=98)
        images.append({"id":image_id,"width":100,"height":100,"file_name":name})
        annotations.append({"id":900000+i,"image_id":image_id,"category_id":i%3+1,
                            "segmentation":[[10,10,90,10,90,90,10,90]],"area":6400,
                            "bbox":[10,10,80,80],"iscrowd":0})
    doc = {"images":images,"annotations":annotations,"categories":categories}
    (root/"annotations").mkdir()
    (root/coco_data.ANNOTATION).write_text(json.dumps(doc))
    return doc


class PreparationTests(unittest.TestCase):
    def test_archived_pixels_masks_and_repeat(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            doc = preparation.prepare(run,"dev")
            rows = doc["groups"]["dev"]["trials"]
            self.assertEqual(Counter(r["phase"] for r in rows),dict(endpoint40=40, intermediate128=128,target16=16))
            self.assertEqual(len({r["scene_id"] for r in rows}),46)
            self.assertEqual(sum(r["correct_word"]=="aligned" for r in rows),8)
            first = rows[0]
            mask = run/first["mask"]
            fractions = stimuli.region_fractions(mask)
            self.assertEqual(fractions.shape,(256,4))
            np.testing.assert_allclose(fractions.sum(axis=1),1)
            self.assertTrue(((fractions[:,:3]>0)&(fractions[:,:3]<1)).any())
            self.assertEqual(preparation.prepare(run,"dev"),doc)
            mask.write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError,"Incompatible"):
                preparation.prepare(run,"dev")

    def test_full_and_partial_freeze_uses_geometry_only(self):
        for n in (36,3):
            with self.subTest(n=n), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                coco = root/"coco"
                synthetic_registry(coco,n)
                run = root/"run"
                run.mkdir()
                lock = preparation._lock_cohort(run,None,coco,None,preparation.known_exclusions())
                self.assertEqual(lock["coverage"], n//3)
                self.assertEqual(lock["status"],"full" if n==36 else "partial")
                self.assertIn("package/data/historical_exclusions.json",[x["path"] for x in lock["inventory"]])
                items=[o for t in lock["triples"] for o in t["objects"].values()]
                for key in ("annotation_id","image_id","source_sha256"):
                    self.assertEqual(len({o[key] for o in items}),n)
                self.assertTrue(all(len({o["name"] for o in t["objects"].values()})==3 for t in lock["triples"]))
                self.assertEqual([r["split"] for r in confirmation.trial_rows(preparation.TEMPLATE,lock["triples"][0])],["test"]*184)
                with self.assertRaisesRegex(ValueError,"collides"):
                    preparation._lock_cohort(run,None,coco,None,{"annotation_ids":[items[0]["annotation_id"]]})

    def test_unavailable_retry_and_source_relocation(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            coco = base/"coco"
            run = base/"run"
            with self.assertRaisesRegex(ValueError,"0/12"):
                preparation.prepare(run,"confirm",assets=coco)
            self.assertEqual(json.loads((run/"coverage.json").read_text())["coverage"],0)
            self.assertFalse((run/confirmation.FILENAME).exists())
            synthetic_registry(coco,3)
            lock = preparation._lock_cohort(run,None,coco,None,preparation.known_exclusions())
            relocated = base/"relocated"
            coco.rename(relocated)
            registry = preparation.registry_index(relocated, lock)
            recs = lock["triples"][0]["objects"]
            # Exercise preparation down through image geometry independently of optional
            # COCO C-extension using our exact, opaque rectangle in the JPEG fixture.
            def fixture_crop(ann, meta, cfg):
                path = Path(cfg["root"])/"val2017"/meta["file_name"]
                with Image.open(path) as im:
                    return im.convert("RGBA").crop((10,10,90,90)),path
            with patch("spatial_ig.data._object_crop",fixture_crop):
                doc = preparation.prepare(run,"confirm",assets=relocated)
                self.assertEqual(doc["coverage"],1)
                self.assertEqual(len(doc["groups"]["confirm_01"]["trials"]),184)
                record = next(iter(recs.values()))
                im = registry["images"][record["image_id"]]
                (relocated/"val2017"/im["file_name"]).write_bytes(b"wrong photo")
                with self.assertRaisesRegex(ValueError,"JPEG changed"):
                    preparation.confirmation_assets(relocated,registry,recs)

    def test_prefetch_offline_fixture_and_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            example = base/"source"
            doc = synthetic_registry(example,3)
            root = base/"new_cache"
            (root/"downloads").mkdir(parents=True)
            with zipfile.ZipFile(root/"downloads/annotations_trainval2017.zip","w") as z:
                z.write(example/coco_data.ANNOTATION,coco_data.ANNOTATION)
                z.writestr("../unrelated",b"ignore")
            with zipfile.ZipFile(root/"downloads/val2017.zip","w") as z:
                for im in doc["images"]:
                    member = "val2017/"+im["file_name"]
                    z.write(example/member,member)
                z.writestr("../unrelated",b"ignore")
            info = coco_data.populate(root,expected_count=3)
            self.assertEqual(info["image_count"],3)
            self.assertFalse((base/"unrelated").exists())
            self.assertEqual(coco_data.populate(root,3), info)
            p = root/"val2017"/doc["images"][0]["file_name"]
            p.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError,"differs"):
                coco_data.populate(root,3)


if __name__ == "__main__":
    unittest.main()
