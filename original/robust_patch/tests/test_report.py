"""Synthetic policy effects only. No model, GPU, archive or prior results required."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protocol import METHODS, PROMPTS, ROLES, THRESHOLDS
from report import make_report, _reading


def fixture(mode):
    """Unequal valid subgroup sizes; uniform/random masks whose weak role changes."""
    for pair in range(1 if mode == "pilot" else 10):
        for step in range(32 if mode == "pilot" else 64):
            axis = "left_right" if step % 32 < 16 else "above_below"
            common = dict(pair_id=f"p{pair}", axis=axis, task_id=f"t{pair}_{step//32}",
                          start=step//2 % 8, end=step//2 % 8 + 1,
                          ABgoal="raise" if step % 2 else "lower",
                          movement="a_move" if step < 32 else "b_move",
                          both_valid=pair == 1 or (pair == 0 and step == 0),
                          source_align="with", source_rev_align="flat",
                          test_align="with" if step % 2 else "against", test_rev_align="mixed")
            for m in METHODS:
                for r in range({"random": 10, "uniform": 2}.get(m, 1)):
                    # Sources never enter W. For robust, the weakest item is test_rev_ba.
                    effects = [1., 1., 1., -2., 1., 1., 1., .2]
                    if m == "robust":
                        effects[-1] = (pair+1)/10
                    if m == "mean":
                        effects[-1] = -.1
                    if m in ("measured_two", "max_min"):
                        effects[-1] = (pair+1)/20
                    if m in ("uniform", "random"):
                        effects[4 + r % 2] = -.1
                    if m == "feature":
                        effects[-1] = .001
                    if m == "oracle":
                        effects[-1] = 1.
                    values = dict(zip([p+"_"+role for p in PROMPTS for role in ROLES], effects))
                    yield dict(common, method=m, repeat=r, **values)


def read(out, name):
    with (out / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def one(rows, **filters):
    row, = [r for r in rows if all(r[k] == str(v) for k, v in filters.items())]
    return row


class FullReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        out = Path(work.name)
        make_report(fixture("full"), out, "full")
        for name in ("main", "by_pair", "contrasts", "strata", "thresholds"):
            setattr(cls, name, read(out, name))
        cls.html = (out / "report.html").read_text(encoding="utf-8")

    def test_expected_values_and_primary(self):
        self.assertEqual(len(self.main), len(METHODS))
        self.assertEqual(len(self.by_pair), 10 * len(METHODS))
        p = one(self.contrasts, primary="True")
        self.assertEqual((p["left"], p["right"]), ("robust", "mean"))
        self.assertEqual((p["n_pairs"], p["n_conditions"], p["pairs_win"]), ("10", "640", "10"))
        self.assertEqual(p["primary_pass"], "True")
        self.assertAlmostEqual(float(p["worst_signed"]), .65)
        self.assertAlmostEqual(float(p["positive_part"]), .55)
        self.assertAlmostEqual(float(p["negative_shortfall"]), -.1)
        self.assertAlmostEqual(float(p["mean_signed"]), .65/4)
        self.assertEqual(float(p["joint_success"]), 1.)
        self.assertEqual(one(self.contrasts, right="oracle")["hindsight"], "True")
        for a, b in [("measured_two", "max_min"), ("robust", "grad_robust"),
                     ("max_min", "grad_max_min"), ("ig_joint", "grad_joint")]:
            self.assertEqual(one(self.contrasts, left=a, right=b)["primary_pass"], "")
        self.assertAlmostEqual(float(one(self.by_pair, pair_id="p8", method="robust")["worst_signed"]), .9)

    def test_bootstrap_reproducible_and_paired(self):
        p = one(self.contrasts, primary="True")
        # Direct resampling reference on the ten paired differences.
        sample = np.random.default_rng(4710).choice(np.arange(2, 12)/10, size=(20000, 10))
        lo, hi = np.quantile(sample.mean(axis=1), [.025, .975])
        self.assertAlmostEqual(float(p["worst_signed_lo"]), lo)
        self.assertAlmostEqual(float(p["worst_signed_hi"]), hi)
        # Two varying methods tied in every pair must have zero-width difference CI.
        tie = one(self.contrasts, left="measured_two", right="max_min")
        self.assertEqual(tie["pairs_tie"], "10")
        self.assertEqual(float(tie["worst_signed_hi"]), 0.)

    def test_maskwise_min_and_success_before_averaging(self):
        for m, reps in [("random", 10), ("uniform", 2)]:
            x = one(self.main, method=m)
            self.assertEqual(int(x["repeats"]), reps)
            self.assertAlmostEqual(float(x["worst_signed"]), -.1)
            self.assertAlmostEqual(float(x["negative_shortfall"]), .1)
            self.assertAlmostEqual(float(x["positive_part"]), 0.)
            self.assertEqual(float(x["joint_success"]), 0.)
            self.assertEqual(int(x["n_conditions"]), 640)
        self.assertEqual(float(one(self.main, method="feature")["joint_success"]), 0.)

    def test_thresholds_use_strict_joint_test(self):
        self.assertEqual(len(self.thresholds), 6 * 3 * 3 * len(METHODS) * len(THRESHOLDS))
        def rate(scope, t):
            return one(self.thresholds, method="ig_ab", scope=scope, threshold=t,
                       axis="all", both_valid="all")
        self.assertEqual(float(rate("test4", .20)["joint_success"]), 0.)
        self.assertEqual(float(rate("test4", .10)["joint_success_lo"]), 1.)
        self.assertEqual(float(rate("test", .20)["joint_success"]), 1.)
        self.assertEqual(rate("test", .20)["joint_success_hi"], "")
        self.assertEqual(float(rate("test_rev", .20)["joint_success"]), 0.)
        self.assertEqual(float(rate("source4", .001)["joint_success"]), 0.)
        self.assertEqual(float(rate("source", .001)["joint_success"]), 1.)

    def test_strata_denominators_and_pair_weights(self):
        valid = one(self.strata, axis="all", alignment="all", both_valid="true",
                    scope="test4", method="robust")
        self.assertEqual((valid["n_conditions"], valid["n_pairs"]), ("65", "2"))
        self.assertAlmostEqual(float(valid["worst_signed"]), .15)
        some = one(self.strata, axis="left_right", alignment="with", both_valid="all",
                   scope="test", method="robust")
        self.assertEqual((some["n_conditions"], some["n_pairs"]), ("160", "10"))
        none = one(self.strata, axis="left_right", alignment="with", both_valid="all",
                   scope="test_rev", method="robust")
        self.assertEqual((none["n_conditions"], none["n_pairs"], none["joint_success"]), ("0", "0", ""))

    def test_html_and_loss_interpretation(self):
        for name in ["cases.html", "thresholds.csv", "strata.csv", "main.csv", "by_pair.csv", "contrasts.csv"]:
            self.assertIn(f'href="{name}"', self.html)
        self.assertIn("meets the prespecified criterion", self.html)
        self.assertIn("a smaller negative shortfall", _reading(dict(primary_pass=True, positive_part=0)))
        self.assertIn("does not exceed zero", _reading(dict(primary_pass=False)))


class PilotReport(unittest.TestCase):
    def test_no_bootstrap_or_decision(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            make_report(reversed(list(fixture("pilot"))), out, "pilot")
            p = one(read(out, "contrasts"), primary="True")
            self.assertEqual((p["n_conditions"], p["n_pairs"]), ("32", "1"))
            self.assertEqual((p["primary_pass"], p["worst_signed_lo"], p["worst_signed_hi"]), ("", "", ""))
            self.assertIn("The pilot covers only one object pair", (out / "report.html").read_text(encoding="utf-8"))

    def test_reject_incomplete_duplicate_inconsistent_and_nonfinite(self):
        rows = list(fixture("pilot"))
        with tempfile.TemporaryDirectory() as tmp:
            for bad in [rows[:-1], rows + rows[:1], [dict(rows[0], test_ba=float("nan")), *rows[1:]],
                        [dict(rows[0], pair_id="wrong"), *rows[1:]]]:
                with self.assertRaises(ValueError):
                    make_report(bad, tmp, "pilot")
            self.assertFalse((Path(tmp) / "report.html").exists())


if __name__ == "__main__":
    unittest.main()
