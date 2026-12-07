"""Offline tests for Chapter 5 academic benchmark protocol lab (standard library only)."""

import contextlib
import importlib.util
import io
from pathlib import Path
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "benchmark_protocol_lab.py"
spec = importlib.util.spec_from_file_location("benchmark_protocol_lab", SCRIPT)
lab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lab)


class BenchmarkProtocolTests(unittest.TestCase):
    def test_script_main_passes(self):
        with contextlib.redirect_stdout(io.StringIO()):
            lab.main()

    def test_consistent_model_scores_full_on_circular_eval(self):
        qs = [{"shifts": [("A", "A"), ("B", "B"), ("C", "C"), ("D", "D")]}]
        self.assertEqual(lab.circular_eval_accuracy(qs), (1.0, 1.0))

    def test_anls_threshold_cutoff(self):
        # 2/4 edits => sim = 0.5 (kept); 3/4 edits => sim = 0.25 < 0.5 -> 0.0
        self.assertEqual(lab.docvqa_anls("abxx", ["abcd"]), 0.5)
        self.assertEqual(lab.docvqa_anls("axxx", ["abcd"]), 0.0)


if __name__ == "__main__":
    unittest.main()
