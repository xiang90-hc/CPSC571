import io
import json
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from endpoint import cli
from endpoint.preparation import prepare
from endpoint.report import generate


class WorkflowRegression(unittest.TestCase):
    def test_archived_replay_and_separation(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            run = Path(tmp) / "replay"
            cli.replay(run)
            cli.replay(run)
            out = json.loads((run / "report/summary.json").read_text())
            self.assertEqual((out["native_valid"],out["trajectories_verified"]),(184,4))
            self.assertTrue(out["complete"]["full"])
            cli.export_results(run)
            with zipfile.ZipFile(run / "results.zip") as archive:
                self.assertIsNone(archive.testzip())
                for name in ("report/index.html", "report/attribution_interventions.csv", "manifest.json"):
                    self.assertIn(name, archive.namelist())
                self.assertTrue(any(p.startswith("report/galleries/") and p.endswith(".html")
                                    for p in archive.namelist()))
            self.assertEqual(cli.read(run/"run_identity.json")["mode"],"archived-dev-replay")
            with self.assertRaisesRegex(ValueError,"Conflicting"):
                cli.bind_run(run,"model",SimpleNamespace(endpoint_model_identity={"different":"fixture"}))

    def test_public_score_resume_and_ledger(self):
        raw = cli.read(cli.ROOT/"reference/scores.json")
        expected = {(r["scene_id"],r["prompt"]):r for r in raw}
        fields = ["logit_above","logit_below","margin","prediction","raw_choice","above_id","below_id",
                  "pair_probability","vocab_top_id","vocab_top_token","vocab_top_text","vocab_top_probability"]
        def refeed(image,question,_scorer):
            row = expected[image.stem,question]
            return {k:row[k] for k in fields}
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            run=Path(tmp)
            m=prepare(run,"dev")
            with patch("endpoint.qwen.make_scorer",return_value=SimpleNamespace(endpoint_model_identity={"test":"fixture"})), \
                 patch("endpoint.stimuli.native_row",side_effect=refeed) as scorer:
                cli.measure(run,m,"fixture","endpoint",None)
                self.assertEqual(scorer.call_count,40)
                cli.measure(run,m,"fixture","endpoint",None)
                self.assertEqual(scorer.call_count,40)
                self.assertTrue(generate(run,"endpoint")["complete"]["endpoint"])
                cli.measure(run,m,"fixture","rest",None)
                self.assertEqual(scorer.call_count,184)
                self.assertTrue(generate(run,"behavior")["complete"]["behavior"])
                score_file=next((run/"scores").glob("*.json"))
                d=cli.read(score_file)
                d["margin"]+=0.25
                score_file.write_text(json.dumps(d))
                with self.assertRaisesRegex(ValueError,"validation"):
                    cli.measure(run,m,"fixture","all",None)
                with self.assertRaises(ValueError):
                    generate(run,"behavior")

if __name__=="__main__":
    unittest.main()
