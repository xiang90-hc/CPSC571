"""Case selection, effects and image provenance. Temporary fixtures only."""
from base64 import b64decode
from io import BytesIO
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cases import _overview, make_cases, TEST
from protocol import METHODS, PROMPTS, ROLES


def sample(start=0, task="a", goal="raise", diff=1, same=False):
    common = dict(axis="left_right", task_id=task, pair_id="p", movement="a_move",
                  start=start, end=start+1, ABgoal=goal, both_valid=True, n_ig=8, n_grad=5)
    for p in PROMPTS:
        for role in ROLES:
            common[p + "_" + role] = 5.0
            common[p + "_question_" + role] = f"<{p} & {role}>"
    rows = []
    for method in METHODS:
        for repeat in range({"random": 10, "uniform": 2}.get(method, 1)):
            ids = list(range(8))
            if method == "mean":
                ids = ids[::-1] if same else [*ids[1:], 255]
            row = dict(common, method=method, repeat=repeat, indices=ids)
            row["test_rev_ba"] = 0.001 + (diff if method == "robust" else 0.0)
            rows.append(row)
    return rows


class CaseTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def render(self, rows, frames=lambda *args: None, mode="full"):
        make_cases(rows, self.tmp, frames, mode)
        return (self.tmp / "cases.html").read_text(encoding="utf-8")

    def test_grouping_no_images_and_determinism(self):
        rows = (sample(task="z_skip", diff=4) + sample() + sample(1, diff=-1)
                + sample(2, diff=0) + sample(3, diff=0, same=True))
        html = self.render(rows, mode="pilot")
        self.assertEqual(html, self.render(rows[::-1], mode="pilot"))
        for label in ("win", "loss", "tie", "same"):
            self.assertIn(f'id="left_right-{label}"', html)
        self.assertEqual(html.count("<article "), 4)
        self.assertIn("Conditions in this group · 2", html)
        self.assertNotIn("z_skip", html)
        self.assertIn('href="report.html"', html)
        self.assertIn("PILOT", html)
        self.assertIn("Original image unavailable", html)
        self.assertNotIn("data:image", html)
        self.assertIn("Token 255 · row 15 · column 15", html)
        self.assertIn("&lt;test_rev &amp; ab&gt;", html)
        self.assertIn(METHODS["random"] + " · #10", html)
        for m in METHODS:
            self.assertIn(METHODS[m], html)

    def test_frames_adjacent_cached_and_signs(self):
        paths = []
        for idx in range(9):
            paths.append(self.tmp / f"frame{idx}.png")
            Image.new("RGB", (448, 448), (idx, 2, 3)).save(paths[-1])
        lookup = Mock(return_value=paths)
        html = self.render(sample(6, goal="lower") + sample(7, diff=-1), lookup)
        lookup.assert_called_once_with("left_right", "a")
        photos = re.findall(r'data:image/png;base64,([^"]+)', html)
        pixels = []
        for data in photos:
            with Image.open(BytesIO(b64decode(data))) as im:
                pixels.append(im.getpixel((0, 0))[0])
        self.assertEqual(pixels, [6, 7, 8])
        self.assertEqual(html.count('href="#scene-0"'), 5)
        self.assertEqual(html.count('href="#scene-1"'), 6)
        self.assertIn("AB ↓, BA ↑", html)
        self.assertIn('title="-5.0">-5.00000</td><td title="5.0">+5.00000', html)
        self.assertIn('title="5.0">+5.00000</td><td title="-5.0">-5.00000', html)
        self.assertNotIn("PILOT", html)

    def test_minimum_before_average_and_strict_success(self):
        cond = {m: [row for row in sample() if row["method"] == m] for m in METHODS}
        for i, row in enumerate(cond["random"]):
            row["test_rev_ba"] = 1
            row["test_ab" if i < 5 else "test_ba"] = -1
        html = _overview(cond, TEST)
        self.assertIn('title="-1.0">-1.00000</td><td>0/10', html)
        self.assertIn('title="0.001">+0.00100</td><td>0/1', html)

    def test_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError, "digest"):
            self.render(sample(), Mock(side_effect=ValueError("digest")))
        bad = sample()
        bad[0]["indices"] = [0] * 8
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.render(bad)
        with self.assertRaisesRegex(ValueError, "adjacent"):
            self.render(sample(8))


if __name__ == "__main__":
    unittest.main()
