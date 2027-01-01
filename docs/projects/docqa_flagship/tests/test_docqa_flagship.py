"""P0 旗舰文档问答项目离线单元测试（纯标准库，无 Pillow/GPU/网络依赖）。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

_PROJ = Path(__file__).resolve().parents[1]
if str(_PROJ) not in sys.path:
    sys.path.insert(0, str(_PROJ))

import app_docqa_demo as demo_mod
import benchmark_vllm_load as load_mod
import build_docqa_dataset as ds_mod
import run_docqa_benchmark as bench_mod


class DocQAFlagshipTests(unittest.TestCase):
    def test_http_caller_limits_requests_and_propagates_finish_reason(self):
        sdk = Mock()
        with patch.dict(sys.modules, {"openai": sdk}):
            call = bench_mod._build_openai_caller(
                "local", base_url="http://127.0.0.1:8000/v1", api_key="EMPTY", timeout=7)
        create = sdk.OpenAI.return_value.chat.completions.create
        create.return_value = SimpleNamespace(choices=[
            SimpleNamespace(message=SimpleNamespace(content=" answer "), finish_reason="length"),
        ])
        self.assertEqual(call([], {"max_new_tokens": 9}), ("answer", "length"))
        self.assertEqual(sdk.OpenAI.call_args.kwargs["timeout"], 7)
        self.assertEqual(sdk.OpenAI.call_args.kwargs["max_retries"], 0)
        self.assertEqual(create.call_args.kwargs["max_tokens"], 9)
        create.return_value = SimpleNamespace(choices=[])
        with self.assertRaisesRegex(ValueError, "no choices"):
            call([], {})

    def test_demo_records_both_stops_and_rejects_blank_answers(self):
        with tempfile.TemporaryDirectory() as tmp:
            from sample_images import render_sample

            image = Path(tmp) / "chart.png"
            image.write_bytes(render_sample("chart"))
            calls = iter([("invalid", "length"), ("40", "stop")])
            result = demo_mod.answer_document_question(
                [image], "Q4?", "auto_crop", lambda *_: next(calls))
            self.assertFalse(result["crop_parsed"])
            self.assertEqual(result["locate_finish_reason"], "length")
            self.assertEqual(result["finish_reason"], "stop")
            with self.assertRaisesRegex(ValueError, "empty"):
                demo_mod.answer_document_question([image], "Q4?", "full_page", lambda *_: (" ", "stop"))

    def test_http_image_cap_preserves_messages(self):
        import base64
        import io
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow required to check resized pixels")
        from sample_images import render_sample

        url = "data:image/png;base64," + base64.b64encode(render_sample("chart")).decode("ascii")
        image = {"type": "image_url", "image_url": {"url": url, "detail": "high"}}
        original = [{"role": "user", "content": [image, {"type": "text", "text": "Q4?"}]}]
        self.assertIs(bench_mod._cap_images(original, 0), original)
        limited = bench_mod._cap_images(original, 128)[0]["content"]
        data = limited[0]["image_url"]
        self.assertEqual(data["detail"], "high")
        self.assertEqual(limited[1], original[0]["content"][1])
        self.assertEqual(original[0]["content"][0]["image_url"]["url"], url)
        with Image.open(io.BytesIO(base64.b64decode(data["url"].split(",")[1]))) as resized:
            self.assertEqual(max(resized.size), 128)

    def test_load_reports_only_complete_token_measurements(self):
        ok = {"status": "ok", "elapsed_ms": 25, "finish_reason": "stop", "completion_tokens": 3}
        cut = dict(ok, finish_reason="length", completion_tokens=5)
        rows = [ok, cut, {"status": "error"}]
        stats = load_mod.summarize_load(rows, wall_seconds=2, concurrency=2)
        self.assertEqual(stats["length_stops"], 1)
        self.assertEqual(stats["completion_tokens"], 8)
        self.assertEqual(stats["output_tokens_per_second"], 4)
        partial = load_mod.summarize_load([ok, {"status": "ok", "elapsed_ms": 10}], 1, 1)
        self.assertNotIn("output_tokens_per_second", partial)
        self.assertNotIn("length_stops", partial)
        with self.assertRaises(ValueError):
            load_mod.summarize_load([dict(ok, completion_tokens=True)], 1, 1)

    def test_docqa_stops_and_output_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_mod.build_dataset(root)
            sample = (root / "dataset_v1.jsonl").read_text(encoding="utf-8").splitlines()[0]
            dataset = root / "one.jsonl"
            dataset.write_text(sample, encoding="utf-8")
            out = root / "trial.jsonl"
            out.write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                bench_mod.run_benchmark(dataset, "full_page", out, dry_run=True)
            self.assertEqual(out.read_text(encoding="utf-8"), "keep")
            with self.assertRaises(ValueError):
                bench_mod.run_benchmark(dataset, "full_page", dataset, dry_run=True, overwrite=True)
            seen = []

            def local_call(messages, rec):
                seen.append(rec["max_new_tokens"])
                return ("invalid bbox", "length") if len(seen) == 1 else ("answer", "stop")

            with patch.object(bench_mod, "_build_transformers_caller", return_value=(local_call, lambda: 0)):
                bench_mod.run_benchmark(dataset, "auto_crop", out, overwrite=True,
                                        backend="transformers", max_tokens=32)
            row = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(seen, [32, 32])
            self.assertEqual(row["locate_finish_reason"], "length")
            self.assertEqual(row["finish_reason"], "stop")
            self.assertFalse(row["crop_parsed"])

    def test_ocr_budget_keeps_split_cells_of_the_requested_row(self):
        # 行号和数值分成不同框，OCR 返回顺序也未必是阅读顺序。
        blocks = [
            {"bbox": [0, 0, 60, 12], "text": "RATE-USD"},
            {"bbox": [0, 20, 60, 34], "text": "SKU-0260"},
            {"bbox": [100, 21, 150, 35], "text": "0.50"},
            {"bbox": [100, 41, 150, 57], "text": "4.10"},
            {"bbox": [0, 40, 60, 54], "text": "SKU-026"},
            {"bbox": [100, 54, 150, 68], "text": "9.90"},
            {"bbox": [170, 39, 240, 56], "text": "TAG-419"},
        ]
        for reference in (None, "4.10", "0.50"):
            kept, stats = bench_mod.filter_ocr_blocks_for_question(
                blocks, "sku-026 这一行的 RATE-USD 是多少？", max_chars=90, reference=reference,
            )
            self.assertEqual(stats["kept_block_ids"], [3, 4, 6])
            self.assertEqual([b["text"] for b in kept], ["4.10", "SKU-026", "TAG-419"])
            self.assertEqual(stats["kept_chars"] + 24 * len(kept), 90)
            if reference:
                self.assertEqual(stats["reference_in_kept_ocr"], reference == "4.10")

    def test_ocr_budget_falls_back_without_row_geometry(self):
        blocks = [{"text": "ITEM-42"}, {"text": "PRICE"}, {"text": "3.50"}]
        kept, _ = bench_mod.filter_ocr_blocks_for_question(blocks, "ITEM-42 PRICE", max_chars=60)
        self.assertEqual(kept, blocks[:2])
        self.assertEqual(bench_mod.filter_ocr_blocks_for_question(blocks, "ITEM-42", max_chars=0)[0], blocks)

    def test_ocr_row_budget_includes_box_coordinates_and_line_breaks(self):
        blocks = [
            {"bbox": [1000, 1000, 1100, 1020], "text": "CODE"},
            {"bbox": [1000, 1100, 1100, 1120], "text": "AS042"},
            {"bbox": [1200, 1100, 1300, 1120], "text": "87"},
        ]
        expected = "\n".join(f"- {b['bbox']} {b['text']}" for b in blocks[1:])
        for limit, ids in ((len(expected), [1, 2]), (len(expected) - 1, [1])):
            _, stats = bench_mod.filter_ocr_blocks_for_question(blocks, "AS042 CODE", max_chars=limit)
            self.assertEqual(stats["kept_block_ids"], ids)

    def test_dataset_generation_and_three_route_benchmark(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            jsonl_path = ds_mod.build_dataset(tmp_dir)
            records = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(records), 16)
            cats = {r["category"] for r in records}
            self.assertEqual(cats, {"plain_text", "dense_table", "scanned_doc", "cross_page", "fine_print_hard"})
            for r in records:
                self.assertEqual(r["dataset_version"], ds_mod.DATASET_VERSION)
                for p in r["pages"]:
                    self.assertTrue((tmp_dir / p).is_file())

            summaries = []
            for route in bench_mod.ROUTES:
                out_jsonl = tmp_dir / f"res_{route}.jsonl"
                summary = bench_mod.run_benchmark(jsonl_path, route, out_jsonl, dry_run=True)
                self.assertEqual(summary["total"], 16)
                self.assertEqual(summary["errors"], 0)
                self.assertEqual(summary["accuracy"], 1.0)
                if route == "ocr_assist":
                    row = json.loads(out_jsonl.read_text(encoding="utf-8").splitlines()[0])
                    self.assertEqual(row["prompt_version"], "annotated-text-v1")
                summaries.append(summary)

            md = bench_mod.format_compare_markdown(summaries)
            self.assertIn("full_page", md)
            self.assertIn("ocr_assist", md)
            self.assertIn("crop_zoom", md)
            self.assertIn("cross_page", md)
            self.assertIn("fine_print_hard", md)
            self.assertIn("dry-run", md)
            self.assertNotIn("总准确率", md)
            self.assertNotIn("P95", md)

    def test_dry_run_preserves_default_results_and_cannot_be_mixed(self):
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            dataset = ds_mod.build_dataset(directory)
            real = directory / "results_full_page.jsonl"
            # Use an archived log without the new flag to cover backwards compatibility.
            original = (_PROJ / "results/rtx4060_qwen3_vl_2b_v1.1" / real.name).read_bytes()
            real.write_bytes(original)
            cmd = [sys.executable, "-X", "utf8", str(_PROJ / "run_docqa_benchmark.py")]
            subprocess.run([*cmd, "--dataset", str(dataset), "--dry-run"], check=True, capture_output=True)
            self.assertEqual(real.read_bytes(), original)
            dry = directory / "results_dry_run_full_page.jsonl"
            rows = [json.loads(line) for line in dry.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 16)
            self.assertTrue(all(row.get("dry_run") is True for row in rows))
            self.assertTrue(bench_mod.summarize_results(rows)["dry_run"])

            mixed = subprocess.run([*cmd, "--compare", str(real), str(dry)], capture_output=True)
            self.assertNotEqual(mixed.returncode, 0)
            self.assertIn(b"dry-run", mixed.stderr)
            with self.assertRaisesRegex(ValueError, "dry-run"):
                bench_mod.summarize_results([rows[0], json.loads(original.splitlines()[0])])

            # DocQA --compare 默认拒绝不同 max_tokens，显式 --allow-budget-change 后放行
            r32 = directory / "budget_32.jsonl"
            r256 = directory / "budget_256.jsonl"
            base_rows = [json.loads(line) for line in original.decode("utf-8").splitlines()]
            r32.write_text("\n".join(json.dumps({**r, "model": "qwen", "max_tokens": 32}, ensure_ascii=False) for r in base_rows), encoding="utf-8")
            r256.write_text("\n".join(json.dumps({**r, "model": "qwen", "max_tokens": 256}, ensure_ascii=False) for r in base_rows), encoding="utf-8")
            blocked = subprocess.run([*cmd, "--compare", str(r32), str(r256)], capture_output=True, text=True, encoding="utf-8")
            self.assertNotEqual(blocked.returncode, 0)
            self.assertIn("--allow-budget-change", blocked.stderr)
            allowed = subprocess.run([*cmd, "--compare", str(r32), str(r256), "--allow-budget-change"], capture_output=True, text=True, encoding="utf-8")
            self.assertEqual(allowed.returncode, 0, allowed.stderr)
            self.assertIn("输出预算对照", allowed.stdout)

    def test_scoring_modes(self):
        self.assertTrue(bench_mod.score_prediction("编号为 REL-2026-04。", "REL-2026-04", "substring"))
        self.assertFalse(bench_mod.score_prediction("不是 REL-2026-04，实际是 REL-2026-05。", "REL-2026-04", "substring"))
        self.assertTrue(bench_mod.score_prediction("总金额是 388.80 美元", "388.80", "numeric"))
        self.assertFalse(bench_mod.score_prediction("总金额是 360.00 美元", "388.80", "numeric"))
        # 防止否定句或前文铺垫把错误答案判对，同时兼容末尾无数字解释句
        self.assertFalse(bench_mod.score_prediction("不是 42，答案是 999", "42", "numeric"))
        self.assertTrue(bench_mod.score_prediction("实付金额是 **70.00**。\n\n该数字在小票底部清晰标示。", "70.00", "numeric"))
        self.assertTrue(bench_mod.score_prediction("155.5 + 114.5 = 270.0 K USD", "270.0", "numeric"))
        self.assertTrue(
            bench_mod.score_prediction(
                '```json\n{"page": 2, "approver": "FIN-DIR-09"}\n```',
                '{"page": 2, "approver": "FIN-DIR-09"}',
                "json_fields",
            )
        )

    def test_vllm_load_benchmark_mock(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_log = Path(tmp) / "load.jsonl"
            summary = load_mod.run_load_test(
                None,
                "提取总金额",
                num_requests=6,
                concurrency=3,
                mock=True,
                model_id="real-model-name",
                output_path=out_log,
            )
            self.assertEqual(summary["model"], "mock")
            self.assertEqual(summary["requests"], 6)
            self.assertEqual(summary["ok"], 6)
            self.assertEqual(summary["errors"], 0)
            self.assertTrue(out_log.is_file())
            summary_json = out_log.with_suffix(".summary.json")
            self.assertTrue(summary_json.is_file())
            saved = json.loads(summary_json.read_text(encoding="utf-8"))
            self.assertIn("wall_seconds", saved)
            self.assertIn("qps", saved)
            records = [json.loads(line) for line in out_log.read_text(encoding="utf-8").splitlines()]
            replay = load_mod.summarize_load(records, saved["wall_seconds"], saved["concurrency"])
            self.assertEqual(replay, {key: saved[key] for key in replay})

    def test_load_failures_have_no_success_latency(self):
        rows = [{"status": "error", "elapsed_ms": 10.0}] * 2
        failed = load_mod.summarize_load(rows, 2, 1)
        self.assertEqual((failed["error_rate"], failed["qps"]), (1.0, 0.0))
        self.assertIsNone(failed["p50_ms"])
        self.assertIsNone(failed["p95_ms"])
        partial = load_mod.summarize_load(rows + [{"status": "ok", "elapsed_ms": 50}], 2, 1)
        self.assertEqual((partial["qps"], partial["p95_ms"]), (0.5, 50.0))
        with patch.object(load_mod, "run_load_test", return_value=failed), patch.object(
            sys, "argv", ["benchmark_vllm_load.py"]
        ), patch("builtins.print"):
            self.assertEqual(load_mod.main(), 1)

    def test_load_rejects_mixed_or_malformed_measurements(self):
        ok = {"status": "ok", "elapsed_ms": 5, "mock": True}
        for records in ([], [ok, dict(ok, mock=False)], [dict(ok, elapsed_ms=-1)],
                        [dict(ok, queue_ms=float("nan"))], [dict(ok, status="missing")]):
            with self.subTest(records=records), self.assertRaises(ValueError):
                load_mod.summarize_load(records, 1, 1)
        for seconds in (0, float("inf")):
            with self.assertRaises(ValueError):
                load_mod.summarize_load([ok], seconds, 1)
        with patch.object(sys, "argv", ["load", "--max-tokens", "0"]), patch("sys.stderr"), self.assertRaises(SystemExit):
            load_mod.main()

    def test_load_qps_can_be_recomputed_from_saved_duration(self):
        records = [{"status": "ok", "elapsed_ms": 5.0}] * 8
        for elapsed in (0.01049, 0.00042):
            with self.subTest(elapsed=elapsed):
                summary = load_mod.summarize_load(records, elapsed, concurrency=4)
                saved = json.loads(json.dumps(summary))
                replay = load_mod.summarize_load(records, saved["wall_seconds"], saved["concurrency"])
                self.assertEqual(saved["qps"], round(8 / elapsed, 2))
                self.assertEqual(replay, saved)

    def test_auto_crop_parser_and_demo_pipeline(self):
        # 兼容 0..1 与 0..1000 归一化坐标
        page, bbox, ok = bench_mod.parse_predicted_crop('{"page": 2, "bbox": [100, 200, 500, 600]}', num_pages=2)
        self.assertTrue(ok)
        self.assertEqual(page, 2)
        self.assertEqual(bbox, [0.1, 0.2, 0.5, 0.6])

        # 解析失败时安全回退整页
        page_fb, bbox_fb, ok_fb = bench_mod.parse_predicted_crop("无法定位", num_pages=1)
        self.assertFalse(ok_fb)
        self.assertEqual(page_fb, 1)
        self.assertEqual(bbox_fb, [0.0, 0.0, 1.0, 1.0])

        # 端到端 Demo auto_crop 两阶段回调（纯标准库，无需 Gradio/PyMuPDF）
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ds_mod.build_dataset(tmp_dir)
            img = tmp_dir / "images" / "notice_p1.png"
            pages = demo_mod.prepare_document_pages(img, tmp_dir)
            calls = []

            def fake_invoke(msgs, _rec):
                calls.append(msgs)
                if len(calls) == 1:
                    return '{"page": 1, "bbox": [0.02, 0.18, 0.65, 0.30]}'
                return "REL-2026-04"

            res = demo_mod.answer_document_question(pages, "发布编号是什么？", "auto_crop", fake_invoke)
            self.assertEqual(len(calls), 2)
            self.assertTrue(res["crop_parsed"])
            self.assertEqual(res["answer"], "REL-2026-04")

            # 验证 OCR 关键词筛选与字符预算不会丢掉命中问题的关键行
            many_blocks = [{"bbox": [0, i * 10, 100, i * 10 + 8], "text": f"FILLER ROW {i:03d} DATA 12345"} for i in range(40)]
            many_blocks[23] = {"bbox": [0, 230, 200, 240], "text": "NODE-024 CHECK-CODE CHK-7391"}
            kept, st = bench_mod.filter_ocr_blocks_for_question(
                many_blocks,
                "NODE-024 的 CHECK-CODE 是什么？",
                max_chars=240,
                reference="CHK-7391",
            )
            self.assertLess(st["kept_blocks"], st["raw_blocks"])
            self.assertTrue(any("CHK-7391" in b["text"] for b in kept))
            self.assertIn(23, st["kept_block_ids"])
            self.assertTrue(st["reference_in_raw_ocr"])
            self.assertTrue(st["reference_in_kept_ocr"])
            self.assertEqual(bench_mod.attribute_ocr_failure(False, st), "model_reasoning_error")
            self.assertEqual(
                bench_mod.attribute_ocr_failure(False, {"reference_in_raw_ocr": True, "reference_in_kept_ocr": False}),
                "filter_dropped_evidence",
            )
            self.assertEqual(
                bench_mod.attribute_ocr_failure(False, {"reference_in_raw_ocr": False, "reference_in_kept_ocr": False}),
                "ocr_engine_error",
            )

    def test_pdf_dry_run_builds_all_routes_and_rejects_empty_questions(self):
        import io
        from contextlib import redirect_stdout
        from unittest.mock import patch
        import run_pdf_benchmark as pdf

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            page = root / "page.png"
            page.write_bytes(ds_mod.Canvas(16, 16, (255, 255, 255)).png())
            dataset = root / "data.jsonl"
            rec = {"id": "ok", "pdf": str(page), "question": "ID?", "reference": "REL-42", "match_mode": "substring"}
            bad = {**rec, "id": "bad", "question": " "}
            dataset.write_text(json.dumps(rec) + "\n" + json.dumps(bad) + "\n", encoding="utf-8")
            with (
                patch.object(pdf, "DATASETS", {"tiny": dataset}),
                patch.object(sys, "argv", ["pdf", "--dry-run", "--output-dir", tmp]),
                patch.object(bench_mod, "crop_png_normalized", wraps=bench_mod.crop_png_normalized) as crop,
                patch.object(bench_mod, "extract_real_ocr_blocks") as engine,
                patch.object(bench_mod, "filter_ocr_blocks_for_question",
                             wraps=bench_mod.filter_ocr_blocks_for_question) as select,
                redirect_stdout(io.StringIO()) as output,
            ):
                self.assertEqual(pdf.main(), 1)
            self.assertIn("dry-run", output.getvalue())
            self.assertNotIn("accuracy", output.getvalue())
            self.assertNotIn("P50", output.getvalue())
            crop.assert_called_once()
            self.assertNotEqual(crop.call_args.args[1], [0, 0, 1, 1])
            select.assert_called_once()
            engine.assert_not_called()
            for route in ("full_page", "auto_crop", "real_ocr"):
                path = root / "tiny" / f"results_dry_run_{route}.jsonl"
                ok, error = map(json.loads, path.read_text(encoding="utf-8").splitlines())
                self.assertEqual((ok["status"], ok["prediction"], ok["pages_used"]), ("ok", "REL-42", 1))
                self.assertTrue(ok["dry_run"])
                self.assertEqual(error["status"], "error")
                self.assertIn("问题", error["error"])

    def test_dry_run_fails_with_nonzero_exit_on_missing_image(self):
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            jsonl_path = ds_mod.build_dataset(tmp_dir)
            (tmp_dir / "images" / "notice_p1.png").unlink()
            out_jsonl = tmp_dir / "res_missing.jsonl"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_PROJ / "run_docqa_benchmark.py"),
                    "--dataset",
                    str(jsonl_path),
                    "--route",
                    "full_page",
                    "--dry-run",
                    "--output",
                    str(out_jsonl),
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0, "Missing image in dry-run must return non-zero exit code")
            rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
            self.assertTrue(any(row["status"] == "error" for row in rows))
            self.assertTrue(all(row.get("dry_run") is True for row in rows))

    def test_replay_archives(self):
        def read(path):
            return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]

        with tempfile.TemporaryDirectory() as tmp:
            sources = [ds_mod.build_dataset(Path(tmp)), _PROJ / "samples/dataset_pdf_ext.jsonl",
                       _PROJ / "holdout/dataset_pdf_holdout_v1.jsonl"]
            cases = {r["id"]: r for path in sources for r in read(path)}
        paths = list((_PROJ / "results").glob("*/results_*.jsonl"))
        paths.append(_PROJ.parents[1] / "chapter8/app/results/rtx4060_visual_agent_traces.jsonl")
        for path in paths:
            for row in read(path):
                case = cases[row["id"]]
                self.assertEqual(row["reference"], case["reference"])
                ok = bench_mod.score_prediction(row["prediction"], case["reference"], case["match_mode"])
                self.assertEqual(ok, row["correct"], (path.name, row["id"]))
        for c in (1, 2):
            path = _PROJ / f"results/rtx4060_http_load/load_c{c}.jsonl"
            expected = json.loads(path.with_suffix(".summary.json").read_text(encoding="utf-8"))
            actual = load_mod.summarize_load(read(path), expected["wall_seconds"], c)
            self.assertEqual(actual, {k: expected[k] for k in actual})

    def test_formatted_negations_are_not_answers(self):
        score = bench_mod.score_prediction
        for reference, mode in (("REL-2026-04", "substring"), ("388.80", "numeric")):
            for left, right in (("**", "**"), ("`", "`"), ("“", "”"), ("（**", "**）")):
                answer = f"{left}{reference}{right}"
                with self.subTest(answer=answer, mode=mode):
                    self.assertFalse(score(f"最终答案：不是 {answer}。", reference, mode))
                    self.assertTrue(score(f"最终答案：{answer}。", reference, mode))
        self.assertFalse(score("并非 **1,234.50** 美元。", "1234.50", "numeric"))
        self.assertFalse(score("不是「￥1,234.50」。", "1234.50", "numeric"))
        self.assertTrue(score("不是 -42，而是 +42。", "42", "numeric"))
        self.assertTrue(score("不是 **42**，而是 **388.80**。", "388.80", "numeric"))
        self.assertTrue(score("不是 **A-1**，而是 **A-2**。", "A-2", "substring"))
        self.assertTrue(score("南非 **REL-2026-04**", "REL-2026-04", "substring"))
        self.assertFalse(score("编号非 REL-2026-04。", "REL-2026-04", "substring"))
        self.assertTrue(score("南非 388.80", "388.80", "numeric"))
        self.assertFalse(score("编号为 A-2 而非 **A-1**。", "A-1", "substring"))

    def test_numeric_fallback_stops_at_explicit_negation(self):
        score = bench_mod.score_prediction
        self.assertFalse(score("候选值 388.80\n最终答案：不是 388.80。", "388.80", "numeric"))
        self.assertFalse(score("候选值 388.80\n并非 **388.80**。\n请重新核实。", "388.80", "numeric"))
        self.assertTrue(score("金额为 **388.80**。\n见票据底部。", "388.80", "numeric"))
        self.assertTrue(score("实付金额为 388.80。\n注：并非 360.00 元。", "388.80", "numeric"))
        self.assertFalse(score("候选值 1234.5，实付金额并非 **1,234.50**。", "1234.5", "numeric"))

    def test_score_boundaries(self):
        for bbox in ("[1,1,0,0]", "[0,0,NaN,1]"):
            self.assertFalse(bench_mod.parse_predicted_crop('{"bbox":' + bbox + '}', 1)[2])
        self.assertEqual(bench_mod.attribute_ocr_failure(False, {}, computed_answer=True),
                         "computed_reasoning_error")
        self.assertFalse(bench_mod.score_prediction("AUD-9482-X70", "AUD-9482-X7", "substring"))
        self.assertFalse(bench_mod.score_prediction("10001", "10000", "numeric"))
        self.assertTrue(bench_mod.score_prediction("10000.01", "10000", "numeric"))
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "empty.jsonl"
            empty.touch()
            with self.assertRaisesRegex(ValueError, "empty dataset"):
                bench_mod.run_benchmark(empty, route="full_page", output_path=Path(tmp)/"out", dry_run=True)

    def test_main_exit_code_matrix(self):
        import io

        cases = [
            # (ok, errors, accuracy, extra_flags, expected_exit)
            (10, 0, 0.0, [], 0),
            (10, 0, 0.8, [], 0),
            (8, 2, 0.6, [], 0),
            (8, 2, 0.6, ["--fail-on-error"], 1),
            (0, 10, 0.0, [], 1),
            (0, 10, 0.0, ["--fail-on-error"], 1),
            (9, 1, 0.9, ["--dry-run"], 1),
        ]
        for ok, errors, acc, flags, expected in cases:
            summary = {
                "route": "full_page",
                "dry_run": "--dry-run" in flags,
                "total": ok + errors,
                "timed": ok,
                "ok": ok,
                "errors": errors,
                "accuracy": acc,
                "p50_ms": 10.0 if ok else None,
                "p95_ms": 12.0 if ok else None,
                "by_category": {},
            }
            with self.subTest(ok=ok, errors=errors, acc=acc, flags=flags):
                with patch.object(bench_mod, "run_benchmark", return_value=summary), \
                        patch.object(sys, "argv", ["run_docqa_benchmark.py", *flags]), \
                        patch("sys.stdout", io.StringIO()), \
                        patch("sys.stderr", io.StringIO()):
                    self.assertEqual(bench_mod.main(), expected)

    def test_generation_limit_and_eos(self):
        import serve_transformers_http as srv

        self.assertEqual(bench_mod._finish_reason([10, 11], 2, [1, 2]), "length")
        self.assertEqual(bench_mod._finish_reason([10, 11], 2, None), "length")
        self.assertEqual(bench_mod._finish_reason([10, 2], 2, [1, 2]), "stop")
        self.assertEqual(bench_mod._finish_reason([10, 2], 2, 2), "stop")
        self.assertEqual(bench_mod._finish_reason([10], 2, None), "stop")
        engine = srv.InferenceEngine("mock-model", mock=True)
        engine._call_fn = lambda *_: ("unfinished", "length")
        response = engine.chat_completion([{"role": "user", "content": "test"}])
        self.assertEqual(response["choices"][0]["finish_reason"], "length")

    def test_local_http_server_mock_concurrency(self):
        import threading
        import serve_transformers_http as srv

        engine = srv.InferenceEngine("mock-model", max_image_side=1280, mock=True)
        try:
            server = srv.make_http_server("127.0.0.1", 0, engine)
        except PermissionError:
            self.skipTest("Loopback socket binding restricted in this sandbox")
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                ds_mod.build_dataset(tmp_dir)
                img = tmp_dir / "images" / "notice_p1.png"
                with self.assertRaisesRegex(RuntimeError, "warmup"):
                    load_mod.run_load_test(img, "test", num_requests=1, concurrency=1, warmup_requests=1,
                                           base_url=f"http://127.0.0.1:{port}/v1", model_id="wrong")
                for invalid in (0, 257):
                    failed = load_mod.run_load_test(
                        img, "test", num_requests=1, concurrency=1, model_id="mock-model",
                        max_tokens=invalid, base_url=f"http://127.0.0.1:{port}/v1")
                    self.assertEqual(failed["errors"], 1)
                limits = []
                engine._call_fn = lambda msgs, rec: limits.append(rec["max_new_tokens"]) or ("ok", "stop")
                res = load_mod.run_load_test(
                    img,
                    "测试问题",
                    num_requests=4,
                    concurrency=2,
                    base_url=f"http://127.0.0.1:{port}/v1",
                    api_key="EMPTY",
                    model_id="mock-model", max_tokens=32,
                )
                self.assertEqual(limits, [32] * 4)
                self.assertEqual(res["ok"], 4)
                self.assertEqual(res["errors"], 0)
                self.assertIn("queue_p50_ms", res)
                self.assertIn("infer_p50_ms", res)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
