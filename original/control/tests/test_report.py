"""Regression checks using the bundled historical measurements (no model inference)."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from endpoint import analysis, report
from endpoint.cli import replay
from endpoint.preparation import prepare


class ReportTest(unittest.TestCase):
    def test_prescoring_is_partial_and_no_scientific_success_is_imputed(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepare(root, "dev")
            result = report.generate(root)
            self.assertEqual((result["native_valid"],result["native_expected"]), (0,184))
            self.assertEqual(result["groups"]["dev"]["behavior"], None)
            self.assertFalse(result["complete"]["endpoint"])
            with self.assertRaisesRegex(ValueError, "incomplete"):
                report.generate(root, "endpoint")
            self.assertTrue((root/"report/index.html").is_file())

    def test_real_archive_and_missing_changed_rows(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            replay(root)
            base = json.loads((root/"report/summary.json").read_text())
            self.assertEqual(base["run_mode"], "archived-dev-replay")
            self.assertEqual(base["native_valid"], 184)
            self.assertEqual(base["trajectories_verified"], 4)
            b=base["groups"]["dev"]["behavior"]
            self.assertEqual((b["n_correct"],b["n_binary_truth"],b["k_of_8"]),(108,176,2))
            self.assertAlmostEqual(b["mean_K"], 0.446765661239624)
            gallery=(root/"report"/base["groups"]["dev"]["gallery"]).read_text()
            self.assertIn("data:image/png;base64,",gallery)
            self.assertIn('class="overlay visual_progress"',gallery)
            self.assertEqual(len(b["trajectories"]), 32)
            with (root/"report/attribution_tokens.csv").open(encoding="utf-8-sig") as f:
                self.assertEqual(sum(1 for _ in csv.DictReader(f)),4*4*256)
            score=next((root/"scores").glob("*__base__*.json"))
            before=score.read_bytes()
            record=json.loads(before)
            record["margin"]+=2
            score.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                report.generate(root, "full")
            changed=json.loads((root/"report/summary.json").read_text())
            self.assertEqual(changed["native_valid"],183)
            self.assertTrue(any("digest" in msg for msg in changed["issues"]))
            score.write_bytes(before)
            receipt=next((root/"attribution").rglob("trajectory_receipt.json"))
            receipt.unlink()
            # Interrupted after writing results but before sealing is never called a success.
            partial=report.generate(root,"behavior")
            self.assertEqual(partial["trajectories_verified"],3)
            self.assertFalse(partial["complete"]["full"])
            self.assertIn("pending_receipt",partial["groups"]["dev"]["trajectories"].values())

    def test_live_trajectory_requires_frozen_model_code_and_exact_prompts(self):
        rows=[dict(scene_id="frame",referent=r,answer_order=o,prompt=r+"/"+o)
              for r in analysis.REFERENTS for o in analysis.ORDERS]
        prompts={o:{r:r+"/"+o for r in analysis.REFERENTS} for o in analysis.ORDERS}
        identity={"mode":"model","model":{"weights":"correct"},"code":{"attribution.py":"codehash"}}
        settings={"schema_version":2,"model":{"weights_and_config":{"weights":"correct"}},
                  "module_sha256":"codehash","questions":prompts}
        report._bind_trajectory(settings,rows,["frame"],identity)
        for change in ({"schema_version":1},{"module_sha256":"other"},
                       {"model":{"weights_and_config":{"weights":"other"}}},{"questions":{}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                report._bind_trajectory({**settings,**change},rows,["frame"],identity)

    def test_partial_confirmation_never_claims_12_triplet_threshold(self):
        summary=analysis.confirmation_summary(["group_1","group_2"],{}, {})
        self.assertIsNone(summary["primary_endpoint_advantage"])
        self.assertEqual(summary["behavior"]["possible_successes_of_planned_12"],[0,12])


if __name__=="__main__":
    unittest.main()
