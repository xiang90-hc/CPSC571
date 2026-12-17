"""Check the predeclared metrics and grouped comparisons without running the VLM."""
import csv
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from report import _blocks, _decision, _estimates, _main, make_report, metrics


def example(pair="p1", start=0, **values):
    r = dict(axis="left_right", task_id=pair + "-a_move", pair_id=pair,
             ABgoal="raise", start=start, end=start + 1, both_valid=True,
             both_align="with", orig_both_align="against", min_pick="ba", sum_pick="ab",
             aa=0.5, ab=-0.2, ba=0.1, bb=0.7, orig_aa=0.3, orig_ab=0.1, orig_ba=-1, orig_bb=1)
    r.update(values)
    return r


def select(rows, **keys):
    matches = [r for r in rows if all(r[k] == value for k, value in keys.items())]
    assert len(matches) == 1, keys
    return matches[0]


class ReportTests(unittest.TestCase):
    def test_direction_threshold_uniform_and_tie(self):
        s = metrics(example(), "reversed")
        np.testing.assert_allclose(s["max_min"], [1, .1, .4, 1, 1])
        np.testing.assert_allclose(s["sum_ig"], [0, -.2, .15, 1, 0])
        np.testing.assert_allclose(s["uniform"], [.5, -.05, .275, 1, .5])
        np.testing.assert_allclose(s["oracle"], s["frozen_ba"])
        t = metrics(example(aa=.4, ab=.001, bb=.001), "reversed")
        np.testing.assert_allclose(t["oracle"], t["frozen_ab"])
        self.assertEqual(t["oracle"][0], 0)
        with self.assertRaises(ValueError):
            metrics(example(aa=float("nan")), "reversed")

    def test_different_order_same_selections(self):
        s = metrics(example(), "original")
        np.testing.assert_allclose(s["max_min"], [0, -1, 0, 1, 0])
        np.testing.assert_allclose(s["sum_ig"], [1, .1, .2, 1, 1])
        np.testing.assert_allclose(s["oracle"], s["frozen_ab"])

    def test_nonuniform_coverage_and_paired_contrasts(self):
        rows = [example(), example(start=1, both_valid=False, both_align="mixed"),
                example("p2", bb=-1, both_align="mixed")]
        summaries, pairs, diffs = _blocks(rows)
        key = dict(order="reversed", method="max_min", axis="all")
        main = select(summaries, **key, subset="all", alignment="all")
        self.assertEqual(main["joint_success"], .5)  # 1/2 of pairs, 2/3 of individual rows
        mixed = select(summaries, **key, subset="both_valid", alignment="mixed")
        self.assertEqual((mixed["n_pairs"], mixed["eligible_pairs"]), (1, 2))
        self.assertEqual((mixed["n_conditions"], mixed["eligible_conditions"]), (1, 2))
        self.assertIsNone(mixed["joint_success_lo"])
        missing = select(summaries, **key, subset="all", alignment="flat")
        self.assertEqual(missing["n_conditions"], 0)
        self.assertIsNone(missing["joint_success"])
        p1 = select(pairs, **key, subset="all", alignment="all", pair_id="p1")
        self.assertEqual(p1["n_conditions"], 2)
        top = [r for r in diffs if _main(r)]
        delta = select(top, order="reversed", contrast="max_min_minus_sum_ig")
        self.assertEqual((delta["joint_wins"], delta["joint_ties"], delta["joint_losses"]), (1, 1, 0))
        change = select(top, order="paired", method="max_min")
        self.assertEqual(change["joint_success"], .5)
        self.assertTrue(all(r["alignment"] == "all" for r in diffs if r["order"] == "paired"))
        with self.assertRaises(ValueError):
            _blocks(rows + [rows[0]])

    def test_bootstrap_reproducibility(self):
        rng = np.random.default_rng(4710)
        draws = rng.integers(0, 10, size=(20_000, 10))
        x = np.arange(10, dtype=float) / 10
        ci = np.quantile(x[draws].mean(axis=1), [.025, .975])
        m = np.stack((x, 1 - x, x - .5, x, 1 - x), axis=-1)[:, None, :]
        (row,) = _estimates(m)
        np.testing.assert_allclose([row["joint_success_lo"], row["joint_success_hi"]], ci)
        np.testing.assert_allclose([row["worst_signed_lo"], row["worst_signed_hi"]], 1 - ci[::-1])
        (const,) = _estimates(np.zeros_like(m))
        self.assertEqual(const["joint_success_hi"], 0.)

    def test_interpretation_criterion(self):
        primary = dict(joint_success=.01, worst_signed=.03, joint_success_lo=.003)
        control = dict(joint_success=.1)
        self.assertTrue(_decision(primary, control, "full").startswith("Primary criteria met"))
        for field in primary:
            self.assertTrue(_decision(dict(primary, **{field: 0.0}), control, "full").startswith("Primary criteria unmet"))
        self.assertTrue(_decision(primary, control, "pilot").startswith("PILOT"))

    def test_export_and_empty_intervals(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            make_report([example()], out, "pilot")
            def read(name):
                with (out / name).open(encoding="utf-8-sig") as f:
                    return list(csv.DictReader(f))
            self.assertEqual(len(read("main.csv")), 12)
            self.assertEqual(len(read("summary.csv")), 360)
            self.assertEqual(len(read("contrasts.csv")), 216)
            self.assertTrue(all(not r["joint_success_lo"] for r in read("main.csv")))
            page = (out / "report.html").read_text(encoding="utf-8")
            self.assertIn('href="cases.html"', page)
            self.assertIn("PILOT", page)
            self.assertNotIn("nan", page.lower())


if __name__ == "__main__":
    unittest.main()
