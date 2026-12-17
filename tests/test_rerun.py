"""Offline regression tests for the portable entry point. Run with python -m unittest discover -s tests."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import zipfile
import hashlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rerun
import inputs
import suite_driver


class BundleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="spatial path ")
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.args = SimpleNamespace(output=self.out,project=self.out/"project",
                                    frames=None,offline=True,data=None)

    def test_plan(self):
        groups = [(g,i) for g in inputs.GROUPS for i,_ in enumerate(inputs.tasks(g))]
        self.assertEqual(len(groups),90)
        self.assertEqual([rerun.selected("core",i)[0] for i in range(90)],groups)
        self.assertEqual(len(list(inputs.inputs())),460)
        with self.assertRaises(ValueError):
            rerun.selected("core",90)
        for name in ("original","reference","report","tools","verified","datasets"):
            with self.assertRaises(ValueError):
                rerun.safe_dir(ROOT/name/"new")

    def test_inputs_and_manifest(self):
        g=inputs.COCO[0]
        t=inputs.tasks(g)[0]
        data=inputs.collect(self.args,(g,),only=t["task_id"])
        root=suite_driver.initialize(self.out,g,self.out/"model",data)
        self.assertEqual(suite_driver.initialize(self.out,g,self.out/"model",data),root)
        with self.assertRaises(ValueError):
            suite_driver.initialize(self.out,g,self.out/"different-model",data)
        new=[json.loads(row) for row in (root/"tasks.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([x['task_id'] for x in new],[x['task_id'] for x in inputs.tasks(g)])
        self.assertTrue(all(inputs.verified(Path(k),v) for k,v in new[0]["frame_hashes"].items()))
        f=Path(new[0]["frames"][0])
        f.write_bytes(f.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            inputs.collect(self.args,(g,),only=t["task_id"])

    def test_all_local_tasks(self):
        count=0
        for g in inputs.GROUPS:
            for t in inputs.tasks(g):
                if all(inputs.verified(inputs.REF/"suite/experiments"/p,h) for p,h in inputs.paths(g,t)):
                    count+=1
        self.assertEqual(count,90)

    def test_repack(self):
        # A two-file fixture exercises both bundle paths without fabricating research outputs.
        temp=self.out/"mini"
        temp.mkdir()
        rows=[]
        for i in range(2):
            rel=Path("coco_left_right")/f"test_{i}.txt"
            raw=str(i).encode("ascii")
            h=hashlib.sha256(raw).hexdigest()
            rows.append((None,None,rel,h))
            inputs.write(self.out/"suite/experiments"/rel,raw)
        original=Path("reference/suite/experiments")/rows[0][2]
        inputs.write(temp/original,b"0")
        (temp/"SHA256SUMS").write_text(rows[0][3]+"  "+original.as_posix()+"\n",encoding="utf-8")
        with patch.object(inputs,"BASE",temp), patch.object(inputs,"inputs",return_value=rows):
            inputs.make_complete_zip(self.args)
        with zipfile.ZipFile(self.out/"Spatial_Rerun_With_Inputs.zip") as z:
            self.assertEqual(len(z.namelist()),3)
            self.assertEqual(len(z.read("Spatial_Rerun/SHA256SUMS").splitlines()),2)

    def test_raw_and_control(self):
        total=0
        for g in inputs.GROUPS:
            total+=suite_driver.validate_run(inputs.archive(g),g)["files"]
        self.assertEqual(total,360)
        summary,pairs=rerun.control_summary()
        self.assertEqual(summary,rerun.EXPECTED)
        self.assertEqual(len(pairs),96)

    def test_role_joint(self):
        for i in (4,5):
            out=rerun.call(rerun.TOOLS/"run_role_joint.py","--experiment",i,"--action","audit",capture=True)
            self.assertIn("40",out.decode("utf-8"))


    def test_local_cache_default(self):
        self.args.project = None
        search, cache = inputs.roots(self.args)
        self.assertEqual(cache, self.out / "cache")
        self.assertIn(ROOT / "reference/suite/experiments", search)
        self.assertTrue(all(r.is_relative_to(self.out) or r.is_relative_to(ROOT) for r in search))
        self.args.project = self.out / "alternate project"
        self.assertEqual(inputs.roots(self.args)[1], self.args.project / "work/data")
        self.args.data = self.out / "separate cache"
        self.assertEqual(inputs.roots(self.args)[1], self.args.data)
