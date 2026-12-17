"""Archive-backed source checks with synthetic target curves and interventions."""
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diagnostics import make_diagnostics, _leave_out
import study


def fixture(tasks):
    src, test, rows = {}, {}, []
    for t in tasks:
        src[t.key] = {"curves": {"source": t.rec.curves, "source_rev": t.reversed_curves}}
        # Synthetic target only. AB always correct, BA always tied, null labels ignored.
        positive = study.ANSWERS[t.rec.axis][0]
        ab = [1 if x == positive else -1 for x in t.rec.task["labels_ab"]]
        test[t.key] = {"curves": {p: {"ab": ab, "ba": [0]*9} for p in study.TEST}}
        for _ in t.rec.plan:
            for method, w in (("robust", .5), ("mean", -.5), ("random_search", .125)):
                rows.append(dict(method=method, pair_id=t.rec.task["pair_id"], test_ab=2.,
                                 test_ba=3., test_rev_ab=w, test_rev_ba=4.))
    return rows, src, test


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class Diagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = study.load("full")

    def test_original_accuracy_reproduced_and_ties_count_as_errors(self):
        rows, src, test = fixture(self.tasks)
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            make_diagnostics(rows, out, self.tasks, src, test, "full")
            natural = read(out / "natural.csv")
            self.assertEqual(len(natural), 24)
            rates = {(r["axis"], r["prompt"], r["role"]): r for r in natural}
            for axis, orig, rev in (("left_right", 311, 318), ("above_below", 209, 286)):
                for prompt, expected in (("source", orig), ("source_rev", rev)):
                    x = rates[axis, prompt, "both"]
                    self.assertEqual((x["n"], int(x["correct"])), ("320", expected))
                for prompt in study.TEST:
                    self.assertEqual(rates[axis, prompt, "ba"]["ties"], "160")
                    self.assertEqual(rates[axis, prompt, "ba"]["correct"], "0")
                    self.assertEqual(rates[axis, prompt, "ab"]["correct"], "160")
                    self.assertEqual(float(rates[axis, prompt, "both"]["accuracy"]), .5)
            sensitivity = read(out / "leave_asset_out.csv")
            self.assertEqual(len(sensitivity), 8)
            for r in sensitivity:
                kept = {t.rec.task["pair_id"] for t in self.tasks if
                        int(r["image_id"]) not in {s["image_id"] for s in t.rec.task["source"].values()}}
                self.assertEqual(int(r["n_pairs"]), len(kept))
                self.assertEqual(int(r["n_conditions"]), 64 * len(kept))
                self.assertEqual(float(r["robust_minus_mean"]), 1.)
                self.assertEqual(float(r["robust_minus_random_search"]), .375)
            html = (out / "diagnostics.html").read_text(encoding="utf-8")
            self.assertEqual(html.count("<table>"), 2)
            for link in ("report.html", "natural.csv", "leave_asset_out.csv"):
                self.assertIn(f'href="{link}"', html)

    def test_shared_image_removes_every_affected_pair_and_weights_pairs_equally(self):
        rows, _, _ = fixture(self.tasks)
        pid = self.tasks[0].rec.task["pair_id"]
        # Give just that pair many extra conditions. Its mean should still have weight 1/n.
        rows.extend([x for x in rows if x["pair_id"] == pid])
        for r in rows:
            if r["pair_id"] == pid and r["method"] == "robust":
                r["test_rev_ab"] = -.5
        assets = {x["image_id"] for x in self.tasks[0].rec.task["source"].values()}
        for d in _leave_out(rows, self.tasks, "full"):
            expected = 1 if d["image_id"] in assets else 1 - 1/d["n_pairs"]
            self.assertAlmostEqual(d["robust_minus_mean"], expected)

    def test_pilot_no_remaining_pair(self):
        tasks = self.tasks[:2]
        rows, src, test = fixture(tasks)
        with TemporaryDirectory() as tmp:
            make_diagnostics(rows, tmp, tasks, src, test, "pilot")
            sensitivity = read(Path(tmp) / "leave_asset_out.csv")
            self.assertEqual(len(sensitivity), 2)
            for r in sensitivity:
                self.assertEqual((r["n_pairs"], r["n_conditions"]), ("0", "0"))
                self.assertEqual((r["robust_w"], r["robust_minus_mean"]), ("", ""))


if __name__ == "__main__":
    unittest.main()
