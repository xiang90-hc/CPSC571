"""Offline case-sheet tests, with illustrative values and no model calls."""
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cases import _group, make_cases


def fixture(**changes):
    row = dict(axis="left_right", task_id="0000", start=1, end=2, ABgoal="raise",
               K_AB=[0, 1, 2, 3, 4, 5, 6, 255], K_BA=[0, 9, 10, 11, 12, 13, 14, 255],
               min_pick="ba", sum_pick="ab", both_valid=True,
               a=.8, at=.1, bt=.2, b=.4, aa=.3, ab=.001, ba=.2, bb=.35,
               orig_aa=.9, orig_ab=.1, orig_ba=.2, orig_bb=-.35,
               question_ab="X < Y & Z", question_ba="Y > X", f0_ab=.25, f1_ab=.5,
               f0_ba=-.25, f1_ba=-.6)
    row.update(changes)
    return row


class CaseSheetTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def html(self, rows, frames=lambda axis, task: None, mode="full"):
        make_cases(rows, self.out, frames, mode)
        return (self.out / "cases.html").read_text(encoding="utf8")

    def test_all_groups_and_strict_joint_threshold(self):
        self.assertEqual(_group(fixture()), "min")
        self.assertEqual(_group(fixture(ab=.00100001, ba=-.2)), "sum")
        self.assertEqual(_group(fixture(ab=.2)), "both")
        self.assertEqual(_group(fixture(bb=.001)), "neither")
        self.assertEqual(_group(fixture(sum_pick="ba")), "same_yes")
        self.assertEqual(_group(fixture(min_pick="ab")), "same_no")

    def test_grid_without_images_and_unadjusted_scores(self):
        text = self.html([fixture()], mode="pilot")
        self.assertIn("PILOT", text)
        self.assertIn("positions only", text)
        self.assertIn("X &lt; Y &amp; Z", text)
        self.assertIn("share <b>2/8", text)
        self.assertEqual(text.count("Token 255 · row 15 · column 15 · shared"), 2)
        self.assertEqual(text.count('x="421" y="421" width="26"'), 2)
        self.assertIn("AB ↑", text)
        self.assertIn("BA ↓", text)
        self.assertIn("−1", text)
        self.assertIn("-0.35000", text)
        self.assertIn("+0.45000", text)
        self.assertIn("0.90000", text)
        self.assertIn("0.60000", text)
        self.assertIn("K_AB · BA", text)
        self.assertRegex(text, r'K_BA · BA</th>.*?-0.60000</td>.*?-0.35000</td>')
        shifted = self.html([fixture(ABgoal="lower")])
        self.assertIn("AB ↓", shifted)
        self.assertIn("BA ↑", shifted)
        self.assertRegex(shifted, r'K_BA · AB</th>.*?\+0.05000</td>.*?-0.20000</td>')
        self.assertRegex(shifted, r'K_BA · BA</th>.*?\+0.10000</td>.*?\+0.35000</td>')

    def test_first_case_per_axis_and_category_order_invariant(self):
        rows = [fixture(task_id="zz-unselected"), fixture(task_id="my-one", both_valid=False),
                fixture(axis="above_below", task_id="my-two")]
        text = self.html(rows)
        self.assertEqual(text, self.html(rows[::-1]))
        self.assertNotIn("zz-unselected", text)
        self.assertIn("my-one", text)
        self.assertIn("my-two", text)
        self.assertIn("At least one question failed the IG completeness check.", text)
        self.assertEqual(text.count("<article "), 2)
        self.assertIn("Conditions in this group: 2", text)
        self.assertNotIn("PILOT", text)

    def test_real_frame_lookup_once_and_embedded_references(self):
        calls = []
        path = self.out / "test.png"
        Image.new("RGB", (448, 448), "#335577").save(path)

        def lookup(axis, tid):
            calls.append((axis, tid))
            return [path] * 9

        text = self.html([fixture(), fixture(start=3, end=4, ab=.2)], lookup)
        self.assertEqual(calls, [("left_right", "0000")])
        self.assertEqual(text.count("data:image/png;base64,"), 9)
        self.assertNotIn("positions only", text)
        self.assertNotIn(str(path), text)
        ids = re.findall(r' id="([^"]+)"', text)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(set(re.findall(r'href="#([^"]+)"', text)).issubset(ids))

    def test_input_errors(self):
        with self.assertRaises(ValueError):
            self.html([fixture(K_BA=[4] * 8)])
        with self.assertRaises(ValueError):
            self.html([fixture()], mode="bad")

        def corrupted(axis, task):
            raise ValueError("frame hash mismatch")
        with self.assertRaisesRegex(ValueError, "frame hash"):
            self.html([fixture()], corrupted)


if __name__ == "__main__":
    unittest.main()
