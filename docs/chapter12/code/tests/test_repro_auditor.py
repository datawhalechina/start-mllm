"""Offline tests for Chapter 12 reproducibility auditor and DeepSpeed config (standard library only)."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import unittest


CODE_DIR = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("repro_config_auditor", CODE_DIR / "repro_config_auditor.py")
auditor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(auditor)


class ReproAuditorTests(unittest.TestCase):
    def test_main_passes(self):
        with contextlib.redirect_stdout(io.StringIO()):
            auditor.main()

    def test_sample_deepspeed_config_is_valid_json(self):
        cfg = json.loads((CODE_DIR / "deepspeed_zero2_sample.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["zero_optimization"]["stage"], 2)
        self.assertTrue(cfg["bf16"]["enabled"])


if __name__ == "__main__":
    unittest.main()
