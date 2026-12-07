"""Offline unit tests for Chapter 12 length-grouped multimodal sampler."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

MOD_PATH = Path(__file__).resolve().parents[1] / "length_grouped_sampler.py"
spec = importlib.util.spec_from_file_location("length_grouped_sampler", MOD_PATH)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class LengthGroupedSamplerTests(unittest.TestCase):
    def test_main_passes_and_reduces_padding_waste(self):
        self.assertEqual(mod.main(), 0)

    def test_jsonl_metric_logger(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "train_metrics.jsonl"
            mod.append_metric_jsonl(log_file, 10, {"loss": 1.2345678, "lr": 2e-4})
            lines = log_file.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            self.assertIn('"step": 10', lines[0])
            self.assertIn('"loss": 1.234568', lines[0])


if __name__ == "__main__":
    unittest.main()
