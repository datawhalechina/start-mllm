"""Offline tests for DPO, mDPO and GRPO objective lab (standard library only)."""

import contextlib
import importlib.util
import io
import math
from pathlib import Path
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "dpo_grpo_loss_lab.py"
spec = importlib.util.spec_from_file_location("dpo_grpo_loss_lab", SCRIPT)
lab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lab)


class DpoGrpoLabTests(unittest.TestCase):
    def test_script_main_passes(self):
        with contextlib.redirect_stdout(io.StringIO()):
            lab.main()

    def test_single_sample_group_raises(self):
        with self.assertRaises(ValueError):
            lab.grpo_group_advantages([1.0])

    def test_kl_is_zero_when_policies_match(self):
        self.assertTrue(math.isclose(lab.grpo_kl_penalty(-2.3, -2.3), 0.0, abs_tol=1e-12))


if __name__ == "__main__":
    unittest.main()
