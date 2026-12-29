"""Regression tests for scripts/release_preflight.py (pure stdlib)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PREFLIGHT = ROOT / "scripts" / "release_preflight.py"


class ReleasePreflightGuardTests(unittest.TestCase):
    def test_gpu_smoke_fails_when_cuda_is_unavailable(self) -> None:
        # 强制屏蔽 CUDA（即使在有显卡的机器上也模拟无 CUDA 环境）
        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "preflight_no_cuda.json"
            wrapper = (
                "import sys, runpy; "
                "sys.modules['torch'] = None; "
                f"sys.argv = [{str(PREFLIGHT)!r}, '--gpu-smoke', '--report', {str(report_path)!r}]; "
                f"raise SystemExit(runpy.run_path({str(PREFLIGHT)!r}, run_name='__main__'))"
            )
            proc = subprocess.run(
                [sys.executable, "-c", wrapper],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 2, "--gpu-smoke must fail with non-zero exit when CUDA is unavailable")
            self.assertIn("--gpu-smoke requires an available CUDA GPU", proc.stderr)
            self.assertTrue(report_path.is_file())
            payload = json.loads(report_path.read_text(encoding="utf-8"))
            if (ROOT / ".git").exists():
                self.assertRegex(payload["revision"], r"^[0-9a-f]{40,64}$")
            self.assertEqual(payload["overall"], "fail")
            self.assertFalse(payload["runtime"]["cuda_available"])


if __name__ == "__main__":
    unittest.main()
