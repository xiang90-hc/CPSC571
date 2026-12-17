"""Regression checks for the CPU replay, using only the bundled archives."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import retrospective as replay
import study


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = study.load()
        cls.results = replay.reproduce(cls.tasks)

    def test_archive_counts(self):
        r = self.results
        json.dumps(r, allow_nan=False)
        self.assertEqual((r["n_object_pairs"], r["n_conditions"]), (10, 640))
        for scope, expected in (("original", [(514, 283), (480, 231)]),
                                ("reversed", [(487, 206), (466, 206)])):
            rows = r["predicted_ig"][scope]
            self.assert_counts(rows, ("max_min", "sum_ig"), expected)
        measured = r["posthoc_measured_two"]["reversed"]
        self.assert_counts(measured, ("minimum", "mean"), [(501, 217), (487, 224)])
        self.assertAlmostEqual(measured["minimum"]["mean_signed"], 0.266561912)
        self.assertAlmostEqual(measured["mean"]["mean_signed"], 0.289982338)

    def assert_counts(self, rows, methods, expected):
        for name, counts in zip(methods, expected):
            r = rows[name]
            self.assertEqual((r["success_count_gt_0.001"], r["success_count_gt_0.20"]), counts)
            self.assertAlmostEqual(r["worst_signed"], r["positive_part"] - r["negative_shortfall"])

    def test_bootstrap(self):
        bootstrap = self.results["posthoc_measured_two"]["paired_bootstrap"]
        self.assertEqual((bootstrap["samples"], bootstrap["seed"]), (20000, 4710))
        diff = bootstrap["reversed_minimum_minus_mean"]
        self.assertAlmostEqual(diff["worst_signed"]["estimate"], 0.007633692)
        self.assertAlmostEqual(diff["positive_part"]["estimate"], 0.000067082)
        self.assertAlmostEqual(diff["negative_shortfall"]["estimate"], -0.00756661)
        np.testing.assert_allclose(diff["worst_signed"]["ci95"],
                                   [-0.00068536058, 0.01662522376], atol=1e-9)
        self.assertEqual(replay.reproduce(reversed(self.tasks)), self.results)

    def test_selection_and_threshold_boundaries(self):
        self.assertEqual(replay._choose({"ba": (2, 1), "ab": (1, 2)}), ("ab", "ab"))
        self.assertEqual(replay._choose({"ba": (1, 1), "ab": (3, -0.5)}), ("ba", "ab"))
        self.assertEqual(replay._metrics((0.001, 1))[-2:], (False, False))
        self.assertEqual(replay._metrics((1, 0.2))[-2:], (True, False))
        self.assertEqual(replay._metrics((3, -1)), (-1, 0, 1, 1, False, False))

    def test_reject_partial_or_duplicate(self):
        with self.assertRaisesRegex(ValueError, "10 object pairs"):
            replay.reproduce(self.tasks[:-1])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            replay.reproduce(self.tasks + self.tasks[:1])


if __name__ == "__main__":
    unittest.main()
