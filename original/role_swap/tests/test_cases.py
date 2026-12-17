"""Test data only. These examples do not describe model behavior."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cases import make_cases


def _row(i, task="test-case", ok=True):
    return dict(axis="left_right", method="segment_ig", task_id=task, start=i, end=i + 1,
                source_role="ab", target_role="ba", source_question="A < B & C", target_question="B > A",
                source_direction="raise", target_direction="lower", source_success=1, cross_success=int(ok),
                source_raw=.2, cross_raw=-.3 if ok else .1, source_f0=.1*i, source_f1=.1*(i+1),
                target_f0=-.1*i, target_f1=-.1*(i+1), same_signed=.5, random_signed=.04,
                cross_signed=.3 if ok else -.1, overlap=3, alignment="with", both_valid=True,
                indices=[0, 3, 28, 50, 127, 145, 200, 255])


class TestCaseSheet(unittest.TestCase):
    def test_grid_and_curves_without_images(self):
        with TemporaryDirectory() as d:
            out = Path(d)
            rows = [_row(i, ok=(i < 4)) for i in range(8)] + [_row(0, "z-skipped")]
            make_cases(rows[::-1], out, lambda a, t: None)
            text = (out / "cases.html").read_text(encoding="utf-8")
            self.assertIn("Image unavailable", text)
            self.assertNotIn("z-skipped", text)
            self.assertIn("A &lt; B &amp; C", text)
            self.assertEqual(text.count('class="curve"'), 2)
            self.assertEqual(text.count("Token 255 · row 15 · column 15"), 4)
            self.assertIn("-0.3000", text)
            self.assertIn("+0.6000", text)
            self.assertIn("No examples in this group", text)

    def test_images_once_per_task(self):
        with TemporaryDirectory() as d:
            out = Path(d)
            p = out / "synthetic.png"
            Image.new("RGB", (448, 448), "#bb1177").save(p)
            make_cases([_row(0), _row(1, ok=False)], out, lambda a, t: [p] * 9)
            text = (out / "cases.html").read_text(encoding="utf-8")
            self.assertEqual(text.count("data:image/png;base64,"), 9)
            self.assertNotIn("Positions only", text)
            self.assertIn("Adjacent-frame scores are incomplete", text)

    def test_bad_indices(self):
        with TemporaryDirectory() as d:
            row = _row(0)
            row["indices"] = [0] * 8
            with self.assertRaises(ValueError):
                make_cases([row], Path(d), lambda a, t: None)
