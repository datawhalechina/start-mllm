"""Regression tests for scripts/release_preflight.py (pure stdlib)."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
PREFLIGHT = ROOT / "scripts" / "release_preflight.py"


class ReleasePreflightGuardTests(unittest.TestCase):
    def test_utf8_output_under_gbk_environment(self) -> None:
        run_step = runpy.run_path(str(PREFLIGHT))["_run_step"]
        code = "import sys; print('教学样例 ✓'); print('诊断 → 正常', file=sys.stderr)"
        with patch.dict(os.environ, PYTHONUTF8="0", PYTHONIOENCODING="cp936"):
            result = run_step("encoding", [sys.executable, "-c", code], device_label="cpu")
            self.assertEqual(os.environ["PYTHONIOENCODING"], "cp936")
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["tail"].split(), "教学样例 ✓ 诊断 → 正常".split())

    def test_invalid_log_bytes_preserve_failure(self) -> None:
        run_step = runpy.run_path(str(PREFLIGHT))["_run_step"]
        code = "import sys; sys.stderr.buffer.write(b'bad: \\xff'); sys.exit(7)"
        result = run_step("encoding", [sys.executable, "-c", code], device_label="cpu")
        self.assertEqual(result["tail"], "bad: \ufffd")
        self.assertEqual(result["returncode"], 7)
        self.assertEqual(result["status"], "fail")

    def test_docqa_smoke_keeps_runs_separate(self) -> None:
        spec = importlib.util.spec_from_file_location("preflight", PREFLIGHT)
        preflight = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(preflight)
        directory_sets = []
        for _ in range(2):
            with patch.object(sys, "argv", [str(PREFLIGHT), "--docqa-smoke"]), \
                    patch.object(preflight, "_detect_runtime_device", return_value={"device": "cpu"}), \
                    patch.object(preflight, "_run_step") as run, contextlib.redirect_stdout(io.StringIO()):
                run.return_value = {"status": "pass", "name": "test", "elapsed_s": 0, "device": "cpu"}
                self.assertEqual(preflight.main(), 0)
            commands = [call.args[1] for call in run.call_args_list if "--dry-run" in call.args[1]]
            paths = [Path(cmd[cmd.index("--output") + 1]) for cmd in commands]
            self.assertEqual({p.stem for p in paths}, set(preflight.DOCQA_ALL_ROUTES))
            self.assertEqual(len({p.parent for p in paths}), 1)
            directory_sets.append({p.parent for p in paths})
        self.assertTrue(directory_sets[0].isdisjoint(directory_sets[1]))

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
