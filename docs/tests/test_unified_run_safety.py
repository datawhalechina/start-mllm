"""Unified offline regression tests for run safety, overwrite guards, and negation-aware scoring."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
CH6 = ROOT / "docs" / "chapter6" / "code"
CH8 = ROOT / "docs" / "chapter8" / "app"
CH11 = ROOT / "docs" / "chapter11" / "code"
CH12 = ROOT / "docs" / "chapter12" / "code"
DOCQA = ROOT / "docs" / "projects" / "docqa_flagship"
EXTRA_CODE = ROOT / "docs" / "Extra-Chapter" / "code"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class UnifiedRunSafetyAndScoringTests(unittest.TestCase):
    def test_ch6_summary_negation_boundaries_and_dry_run_isolation(self):
        mod = _load_module("ch6_summary_unified", CH6 / "summarize_eval_results.py")
        # Formatted negations and word-boundary checks
        self.assertFalse(mod._rough_ref_hit({"reference": "REL-2026-04", "prediction": "最终答案：不是 **REL-2026-04**。", "status": "ok"}, "substring"))
        self.assertFalse(mod._rough_ref_hit({"reference": "REL-2026-04", "prediction": "编号 REL-2026-041", "status": "ok"}, "substring"))
        self.assertTrue(mod._rough_ref_hit({"reference": "REL-2026-04", "prediction": "南非 **REL-2026-04**", "status": "ok"}, "substring"))
        self.assertFalse(mod._rough_ref_hit({"reference": "388.80", "prediction": "候选值 388.80\n最终答案：不是“388.80”。", "status": "ok"}, "numeric"))
        self.assertTrue(mod._rough_ref_hit({"reference": "388.80", "prediction": "不是 **42**，而是 **388.80**。", "status": "ok"}, "numeric"))
        self.assertTrue(mod._rough_ref_hit({"reference": '{"total": "58.60"}', "prediction": '{"total": "58.6"}', "status": "ok"}, "json_fields"))

        # Dry-run vs real mixing rejection
        dry_row = {"reference": "cat", "prediction": "cat", "status": "ok", "dry_run": True}
        real_row = {"reference": "cat", "prediction": "cat", "status": "ok", "dry_run": False}
        with self.assertRaisesRegex(ValueError, "dry-run"):
            mod.summarize([dry_row, real_row])
        dry_stats = mod.summarize([dry_row])
        real_stats = mod.summarize([real_row])
        self.assertTrue(dry_stats["dry_run"])
        self.assertFalse(real_stats["dry_run"])
        with self.assertRaisesRegex(ValueError, "dry-run"):
            mod._format_markdown_table(["dry", "real"], [dry_stats, real_stats])
        md = mod._format_markdown_table(["dry"], [dry_stats])
        self.assertIn("dry-run 自检", md)
        self.assertNotIn("端到端参考命中率", md)

    def test_ch6_eval_dry_run_isolates_output_and_guards_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "img.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
            ds = root / "ds.jsonl"
            ds.write_text(json.dumps({"id": "1", "image": "img.png", "question": "q", "reference": "OK"}) + "\n", encoding="utf-8")
            real_out = root / "eval_results.jsonl"
            real_out.write_text('{"id":"real","status":"ok"}\n', encoding="utf-8")
            original = real_out.read_bytes()

            # Exercise the standard-library-only CLI even when python-dotenv is installed locally.
            cmd = [sys.executable, "-S", str(CH6 / "eval_vlm_dataset.py"), "--dataset", str(ds), "--dry-run"]
            env = os.environ.copy()
            for name in ("PYTHONPATH", "OUTPUT_PATH", "EVAL_MAX_TOKENS"):
                env.pop(name, None)
            proc = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(real_out.read_bytes(), original)
            dry_out = root / "eval_results_dry_run.jsonl"
            self.assertTrue(dry_out.is_file())
            row = json.loads(dry_out.read_text(encoding="utf-8").strip())
            self.assertTrue(row["dry_run"])
            self.assertEqual(row["prediction"], "OK")

            # Second run without --overwrite must fail and preserve existing dry_out
            proc2 = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True)
            self.assertNotEqual(proc2.returncode, 0)
            proc3 = subprocess.run([*cmd, "--overwrite"], cwd=root, env=env, capture_output=True, text=True)
            self.assertEqual(proc3.returncode, 0, proc3.stderr)

    def test_ch6_eval_reports_missing_dependency_inside_dotenv(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "dotenv.py").write_text("import missing_dotenv_dependency_for_test\n", encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-S", str(CH6 / "eval_vlm_dataset.py"), "--help"],
                cwd=tmp, env={**os.environ, "PYTHONPATH": tmp}, capture_output=True, text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("missing_dotenv_dependency_for_test", proc.stderr)

    def test_benchmark_vllm_load_mock_flag_and_overwrite_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "load_mock.jsonl"
            cmd = [
                sys.executable,
                str(DOCQA / "benchmark_vllm_load.py"),
                "--mock",
                "--num-requests",
                "3",
                "--concurrency",
                "1",
                "--output",
                str(out),
            ]
            p1 = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(p1.returncode, 0, p1.stderr)
            summary = json.loads(out.with_suffix(".summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["mock"])
            rows = [json.loads(ln) for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertTrue(all(r.get("mock") is True for r in rows))

            # Must refuse overwrite without --overwrite
            p2 = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(p2.returncode, 0)
            p3 = subprocess.run([*cmd, "--overwrite"], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(p3.returncode, 0, p3.stderr)

    def test_pdf_benchmark_and_agent_overwrite_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "pdf_out"
            existing = out_dir / "ext" / "results_dry_run_full_page.jsonl"
            existing.parent.mkdir(parents=True, exist_ok=True)
            existing.write_text('{"keep": true}\n', encoding="utf-8")
            p_pdf = subprocess.run(
                [sys.executable, str(DOCQA / "run_pdf_benchmark.py"), "--dry-run", "--output-dir", str(out_dir)],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(p_pdf.returncode, 0)
            self.assertEqual(existing.read_text(encoding="utf-8"), '{"keep": true}\n')

            agent_out = Path(tmp) / "agent.jsonl"
            agent_out.write_text('{"keep": true}\n', encoding="utf-8")
            p_agent = subprocess.run(
                [sys.executable, str(CH8 / "visual_agent_reference.py"), "--mock", "--output", str(agent_out)],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(p_agent.returncode, 0)
            self.assertEqual(agent_out.read_text(encoding="utf-8"), '{"keep": true}\n')

    def test_rlvr_notebook_numeric_reward_negation_and_thousands(self):
        nb = json.loads((EXTRA_CODE / "rlvr_grpo_lab.ipynb").read_text(encoding="utf-8"))
        ns: dict = {}
        exec("".join(nb["cells"][1]["source"]), ns)
        reward = ns["numeric_reward"]
        self.assertEqual(reward("<think>x</think><answer>不是 **12**</answer>", 12.0), 0.0)
        self.assertEqual(reward("<think>x</think><answer>not 12</answer>", 12.0), 0.0)
        self.assertEqual(reward("<think>x</think><answer>1,234.50</answer>", 1234.5), 1.0)
        self.assertEqual(reward("<think>x</think><answer>12</answer>", 12.0), 1.0)

    def test_training_checkpoint_overwrite_guard_when_torch_available(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed")
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "ckpt"
            ckpt_dir.mkdir()
            (ckpt_dir / "model.pt").write_bytes(b"precious-weights")
            for script in (CH11 / "mini_llava.py", CH12 / "ddp_minillava_train.py"):
                proc = subprocess.run(
                    [sys.executable, str(script), "--save-dir", str(ckpt_dir)],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertEqual((ckpt_dir / "model.pt").read_bytes(), b"precious-weights")

    def test_unified_learner_io_protects_inputs_and_derived_aliases_even_with_overwrite(self):
        import os

        sys.path.insert(0, str(ROOT / "docs"))
        from learner_io import validate_checkpoint_dir, validate_output_paths

        bench_mod = _load_module("docqa_bench_unified", DOCQA / "run_docqa_benchmark.py")
        load_mod = _load_module("docqa_load_unified", DOCQA / "benchmark_vllm_load.py")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "page.png"
            img.write_bytes(b"png-bytes")
            ds = root / "dataset.jsonl"
            ds.write_text(json.dumps({
                "id": "c1", "category": "plain_text", "evidence_page": 1,
                "question": "Q?", "match_mode": "substring", "reference": "OK",
                "pages": ["page.png"],
            }) + "\n", encoding="utf-8")

            # Even with overwrite=True, pointing output to dataset or input image must raise ValueError
            for bad_out in (ds, img, root):
                with self.assertRaises(ValueError):
                    validate_output_paths({ds, img}, bad_out, overwrite=True)
                with self.assertRaises(ValueError):
                    bench_mod.run_benchmark(ds, "full_page", bad_out, dry_run=True)

            with self.assertRaises(ValueError):
                load_mod.run_load_test(img, "Q?", output_path=img, mock=True, overwrite=True)

            # Hardlink alias between log and derived summary or input image must be rejected
            log = root / "load.jsonl"
            summary = log.with_suffix(".summary.json")
            try:
                os.link(img, summary)
            except OSError:
                pass
            else:
                with self.assertRaises(ValueError):
                    load_mod.run_load_test(img, "Q?", output_path=log, mock=True, overwrite=True)
                self.assertFalse(log.exists())
                self.assertEqual(img.read_bytes(), b"png-bytes")

            # Checkpoint dir guard rejects file-as-dir and existing weights unless overwrite/resume
            with self.assertRaises(ValueError):
                validate_checkpoint_dir(img)
            ckpt = root / "ckpt"
            ckpt.mkdir()
            (ckpt / "model.pt").write_bytes(b"w")
            with self.assertRaises(FileExistsError):
                validate_checkpoint_dir(ckpt)
            validate_checkpoint_dir(ckpt, resume_from=ckpt)
            validate_checkpoint_dir(ckpt, overwrite=True)


if __name__ == "__main__":
    unittest.main()
