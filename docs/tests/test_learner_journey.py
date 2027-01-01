"""Run short learner-facing examples without downloading data or calling a model."""
import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]
ROOT = DOCS.parent


def example(pattern, marker):
    path, = DOCS.glob(pattern)
    blocks = re.findall(r"^```python\n(.*?)^```[ \t]*$", path.read_text(encoding="utf-8"), re.M | re.S)
    code, = [block for block in blocks if marker in block]
    return code


def offline(*args):
    return subprocess.run([sys.executable, "-S", "-X", "utf8", *args], cwd=ROOT,
                          capture_output=True, encoding="utf-8", timeout=30, check=True).stdout


class LearnerJourneyTests(unittest.TestCase):
    def test_first_question_separates_request_failure_from_wrong_answer(self):
        code = example("first_lesson.md", "def failed_ids")
        self.assertEqual(offline("-c", code).splitlines(), ["A1", "['A2']"])
        changed = code.replace('row["status"] == "error"', 'row["status"] == "ok" and row["correct"] is False')
        self.assertEqual(offline("-c", changed).splitlines(), ["A1", "['A3']"])
        scores = offline("docs/projects/receipt_lab.py", "--brief")
        self.assertEqual(scores.count("4/6"), 2)
        self.assertIn("['A3', 'B3']", scores)
        self.assertIn("['A2', 'B2']", scores)

    def test_validate_receipt_without_inventing_a_total(self):
        scope = {}
        exec(example("chapter7/第七章*.md", "def parse_and_validate_receipt"), scope)
        parse = scope["parse_and_validate_receipt"]
        receipt = {"date": "2024-02-29", "total": "0.00", "currency": "CNY"}
        self.assertEqual(parse(json.dumps(receipt)), (receipt, "ok"))
        unreadable = dict(receipt, total=None)
        result, note = parse(json.dumps(unreadable))
        self.assertEqual(result, unreadable)
        self.assertIn("total", note)
        for invalid in ([], {}, dict(receipt, total="58.6O"), dict(receipt, total=0),
                        dict(receipt, date="2025-02-29"), dict(receipt, currency=False)):
            self.assertIsNone(parse(json.dumps(invalid))[0], invalid)
        exec(example("Extra-Chapter/Extra01-*.md", "def verify_receipt_math"), scope)
        self.assertFalse(scope["verify_receipt_math"](dict(unreadable, subtotal="0.00", tax="0.00")))
        offline("-c", example("projects/WORKED_REPORTS.md", "def accepted"))

    def test_prefill_accepts_complete_window_and_rejects_truncation_and_gap(self):
        code = example("projects/moe_serving/START.md", "summarize_events")
        output = offline("-c", code)
        self.assertIn("32", output.splitlines()[0])
        self.assertEqual(output.count("证据不足"), 1)
        self.assertEqual(offline("-c", code.replace('"seq":2', '"seq":4')).count("证据不足"), 2)

    @unittest.skipUnless(find_spec("PIL"), "optional Pillow image exercises")
    def test_single_button_edit_and_overlapping_tiles(self):
        from PIL import Image, ImageChops
        from docs.sample_images import render_sample

        with Image.open(io.BytesIO(render_sample("ui"))) as a, Image.open(io.BytesIO(render_sample("ui_changed"))) as b:
            left, top, right, bottom = ImageChops.difference(a, b).getbbox()
            self.assertTrue(700 <= left < right <= 835 and 240 <= top < bottom <= 290)

        scope = {}
        exec(example("Extra-Chapter/Extra03-*.md", "def slice_long_image"), scope)
        split = scope["slice_long_image"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.png"
            Image.new("RGB", (4, 24)).save(path)
            tiles = split(path, 8, 2)
            self.assertEqual([(a, b) for a, b, _ in tiles], [(0, 8), (6, 14), (12, 20), (18, 24)])
            self.assertEqual(len(split(path, 12, 0)), 2)
            self.assertEqual(len(split(path, 32, 0)), 1)
            for overlap in (-1, 8, 9, 1.5):
                with self.assertRaises(ValueError):
                    split(path, 8, overlap)
