"""离线复算 16GB 扩展实验。归档期望只用于回归，不作为其他机器的速度门槛。"""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

LAB = Path(__file__).resolve().parents[1] / "projects" / "evidence_lab"
RESULTS = LAB / "results"
sys.path.insert(0, str(LAB))

import sparse_video
import turn_taking


def lines(name):
    return [json.loads(s) for s in (RESULTS / name).read_text(encoding="utf-8").splitlines()]


class TimingEvidenceTests(unittest.TestCase):
    def corrupt(self, name, rows, *inputs):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        for filename in inputs:
            shutil.copyfile(RESULTS / filename, folder / filename)
        text = "\n".join(json.dumps(r) for r in rows)
        (folder / name).write_text(text, encoding="utf-8")
        return folder

    def test_mp4_phase_and_evidence(self):
        reports = list(sparse_video.report(RESULTS / "sparse_video.jsonl"))
        self.assertEqual([(r["n"], r["both"], r["exact"], r["supported"], r["abstain_when_missing"])
                          for r in reports], [(32, 8, 10, 8, 8), (16, 16, 16, 16, 0)])
        rows = lines("sparse_video.jsonl")
        self.assertEqual({r["tokens"] for r in rows}, {480, 960})
        rows[0]["seen"].append([724, "蓝"])
        folder = self.corrupt("sparse_video.jsonl", rows)
        with self.assertRaises(ValueError):
            list(sparse_video.report(folder / "sparse_video.jsonl"))

    def test_serial_detector_counts_and_backlog(self):
        report = list(turn_taking.report(RESULTS / "turns.jsonl"))
        self.assertEqual([(r["true_stops"], r["false_stops"]) for r in report],
                         [(6, 3), (6, 0), (2, 0), (2, 0)])
        blocks = [dict(ms=500, compute_ms=700, text="Please do not stop."),
                  dict(ms=1000, compute_ms=200, text="Wait!")]
        self.assertEqual(turn_taking.first_stop(blocks, False), 1200)
        self.assertEqual(turn_taking.first_stop(blocks, True), 1400)
        self.assertFalse(turn_taking.decide("Waiting at a bus stopover", True))
