"""离线复算 16GB 扩展实验。归档期望只用于回归，不作为其他机器的速度门槛。"""
import json
from pathlib import Path
from statistics import fmean
import sys
import unittest

LAB = Path(__file__).resolve().parents[1] / "projects" / "evidence_lab"
RESULTS = LAB / "results"
sys.path.insert(0, str(LAB))

import visual_training


def lines(name):
    return [json.loads(s) for s in (RESULTS / name).read_text(encoding="utf-8").splitlines()]


class TrainingEvidenceTests(unittest.TestCase):
    def test_counterfactual_quartets(self):
        cues = visual_training.hints(42, 64, False)
        for i in range(0, len(cues), 4):
            self.assertEqual(len(set(cues[i:i+4])), 1)
        self.assertEqual(visual_training.metrics([10] * 128), (.25, 0))
        self.assertEqual(visual_training.metrics([10, 11, 12, 13] * 32), (1, 1))
        records = lines("training.jsonl")
        rows = visual_training.report(records)
        for name, count, complete in [("biased", 234, 3), ("balanced", 352, 64), ("blind", 96, 0)]:
            group = [r for r in rows if r["arm"] == name]
            self.assertEqual([r["seed"] for r in group], [17, 42, 73])
            self.assertEqual(fmean(r["accuracy"] for r in group), count / 384)
            self.assertEqual(fmean(r["all_four"] for r in group), complete / 96)
            self.assertTrue(all(r["masked"] == .25 for r in group))
        records[0]["steps"] -= 1
        with self.assertRaises(ValueError):
            visual_training.report(records)
