"""归档完整性只用标准库。安装 Pillow 后按原尺寸重算三格指标。"""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

DOCS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DOCS / "Extra-Chapter/code"))
import edit_condition_probe as probe

ROOT = DOCS / "experiments/single_gpu/visual"


def evidence(steps):
    folder = ROOT / str(steps)
    return folder, json.loads((folder / "report.json").read_text(encoding="utf-8"))


class ReviewTests(unittest.TestCase):
    def test_original_controls_and_prompts_are_all_present(self):
        for n in (10, 50):
            folder, report = evidence(n)
            self.assertEqual(report["steps"], n)
            self.assertEqual(report["seed"], 42)
            self.assertEqual(report["size"], [920, 680])
            self.assertEqual(report["input_sha256"], hashlib.sha256((ROOT / "source.png").read_bytes()).hexdigest())
            expected = {"empty": "", **probe.PROMPTS}
            rows = [report["control"], *report["rows"]]
            self.assertEqual([(r["id"], r["prompt"]) for r in rows], list(expected.items()))
            for row in rows:
                self.assertEqual(row["file"], row["id"] + ".webp")
                self.assertEqual(row["forwards"], n)
                self.assertEqual(row["branch_evaluations"], n * 3)
                data = (folder / row["file"]).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), row["sha256"])
                self.assertEqual(data[8:12], b"WEBP")
            self.assertEqual(report["control"]["orange_fraction"], [0, 0, 0])
            self.assertEqual(rows[1]["orange_fraction"], [1, 1, 1])

    def test_existing_artifact_rejected_before_loading_torch(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "pen.webp"
            path.write_bytes(b"old")
            with patch.object(sys, "argv", ["probe", "--review-dir", root]):
                with self.assertRaises(FileExistsError):
                    probe.main()
            self.assertEqual(path.read_bytes(), b"old")
            self.assertFalse((Path(root) / "source.png").exists())

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "选装 Pillow")
    def test_pixels_match_published_webp(self):
        from PIL import Image, features

        if not features.check("webp"):
            self.skipTest("需要 WebP 解码器")
        with Image.open(ROOT / "source.png") as source:
            for n in (10, 50):
                folder, report = evidence(n)
                for row in [report["control"], *report["rows"]]:
                    with Image.open(folder / row["file"]) as image:
                        scores = probe.review_pixels(source, image)
                    self.assertEqual(scores["orange_fraction"], row["orange_fraction"])
                    for got, expected in zip(scores["rgb_mae"], row["rgb_mae"]):
                        self.assertAlmostEqual(got, expected, delta=.1)
            self.assertEqual(probe.review_pixels(source, source)["rgb_mae"], [0, 0, 0])
            with self.assertRaises(ValueError):
                probe.review_pixels(source, Image.new("RGB", (2, 3)))

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "选装 Pillow")
    def test_missing_and_flagged_safety_checks_do_not_write(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "unknown.webp"
            for flags in (None, [], [True], [False, False]):
                with self.assertRaises(RuntimeError):
                    probe.save_review(SimpleNamespace(nsfw_content_detected=flags), None, path)
                self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
