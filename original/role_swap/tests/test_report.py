"""Synthetic observations only. These test the report, never model behavior."""
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from report import make_report


def observation(pair, **updates):
    row = dict(
        pair_id=pair, task_id=pair + "-synthetic", axis="left_right",
        method="segment_ig", source_role="ab", target_role="ba",
        source_direction="lower", target_direction="raise", start=0, end=1,
        alignment="with", both_valid=True, source_success=1, source_signed=.2,
        cross_success=1, cross_signed=.3, same_success=1, same_signed=.7,
        random_success=.4, random_signed=.01, overlap=3, joint_success=1
    )
    row.update(updates)
    return row


class ReportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def read(self, name):
        with (self.out / name).open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    def test_unequal_pair_sizes_and_joint_denominator(self):
        rows = [observation("A", start=i, end=i + 1) for i in range(3)]
        rows.append(observation("B", cross_success=0, cross_signed=-.1, source_success=0,
                                source_signed=-.2, joint_success=0, both_valid="False"))
        make_report(rows, self.out)
        main, = self.read("main.csv")
        self.assertEqual(main["n_observations"], "4")
        self.assertEqual(main["n_pairs"], "2")
        self.assertAlmostEqual(float(main["cross_success"]), .5)
        self.assertAlmostEqual(float(main["joint_success"]), .5)
        self.assertAlmostEqual(float(main["cross_signed"]), .1)
        self.assertAlmostEqual(float(main["cross_minus_random_success"]), .1)
        self.assertAlmostEqual(float(main["cross_minus_same_signed"]), -.6)
        pair_rows = [r for r in self.read("by_pair.csv")
                     if r["alignment"] == r["subset"] == "all"]
        self.assertEqual([r["n_observations"] for r in pair_rows], ["3", "1"])
        grouped = {(r["alignment"], r["subset"]): r for r in self.read("summary.csv")}
        self.assertEqual(len(grouped), 8)
        valid = grouped["with", "both_valid"]
        self.assertEqual(valid["eligible_observations"], "4")
        self.assertEqual(valid["n_observations"], "3")
        self.assertEqual(valid["n_pairs"], "1")
        self.assertEqual(valid["cross_success_lo"], "")
        empty = grouped["against", "all"]
        self.assertEqual(empty["n_pairs"], "0")
        self.assertEqual(empty["cross_success"], "")

    def test_paired_uncertainty_and_stable_output(self):
        # Both pair-level scores fluctuate dramatically but their contrast is fixed.
        rows = [observation("one", cross_signed=32, same_signed=31),
                observation("two", cross_signed=1.5, same_signed=.5)]
        make_report(rows, self.out)
        first, = self.read("main.csv")
        self.assertLess(float(first["cross_signed_lo"]), float(first["cross_signed_hi"]))
        for suffix in ("", "_lo", "_hi"):
            self.assertEqual(float(first["cross_minus_same_signed" + suffix]), 1.0)
        make_report(rows[::-1], self.out)
        self.assertEqual(self.read("main.csv"), [first])

    def test_strata_and_case_safety(self):
        rows = [observation("x", task_id="<test>", alignment="flat"),
                observation("x", method="path_ig", end=8),
                observation("x", method="endpoint_ig", end=8),
                observation("x", axis="above_below", task_id="<test>", alignment="against"),
                observation("x", source_direction="raise", target_direction="lower",
                            joint_success=0, cross_success=0, cross_signed=-.9)]
        (self.out / "cases.html").write_text("synthetic", encoding="utf-8")
        make_report(rows, self.out)
        self.assertEqual(len(self.read("main.csv")), 5)
        page = (self.out / "report.html").read_text(encoding="utf-8")
        self.assertIn("&lt;test&gt;", page)
        self.assertIn('href="cases.html"', page)
        self.assertNotIn("<test>", page)
        self.assertIn("Source only", page)

    def test_reject_bad_values(self):
        for rows in ([], [observation("a", cross_signed=float("nan"))],
                     [observation("a", joint_success=0)], [observation("a", random_success=1.1)]):
            with self.assertRaises(ValueError):
                make_report(rows, self.out)


if __name__ == "__main__":
    unittest.main()
