"""离线复算 16GB 扩展实验。归档期望只用于回归，不作为其他机器的速度门槛。"""
import json
from pathlib import Path
import sys
import unittest

LAB = Path(__file__).resolve().parents[1] / "projects" / "evidence_lab"
RESULTS = LAB / "results"
sys.path.insert(0, str(LAB))

import edit_seeds


def lines(name):
    return [json.loads(s) for s in (RESULTS / name).read_text(encoding="utf-8").splitlines()]


class EditsEvidenceTests(unittest.TestCase):
    def test_edit_pairs_and_files(self):
        rows = list(edit_seeds.report(RESULTS / "edits"))
        self.assertEqual(len(rows), 18)
        self.assertEqual(sum(r["localized"] for r in rows), 0)
        self.assertEqual(sum(r["delta"] >= .25 for r in rows), 5)
        self.assertEqual({r["file"] for r in lines("edits/edits.jsonl")},
                         {f.name for f in (RESULTS / "edits").glob("*.webp")})
