"""第六章与 DocQA 使用同一组反例，另用随书归档复核同分异题。"""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


DOCS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DOCS))
from chapter6.code import summarize_eval_results as chapter
from learner_compare import load_results, paired_markdown
from projects.docqa_flagship import run_docqa_benchmark as bench


def sample(key, prediction="42", **overrides):
    return {"id": key, "reference": "42", "prediction": prediction, "status": "ok", **overrides}


class ScoringTests(unittest.TestCase):
    def test_both_entry_points_agree(self):
        for mode, ref, pred, expected in [
            ("numeric", "42", "候选值 42\n最终答案：无法判断", False),
            ("numeric", "42", "42\n答案是未知", False),
            ("numeric", "42", "42\n结论：", False),
            ("numeric", "42", "42\n见票据底部。", True),
            ("numeric", "1,280.00", "实付 1280.01 元", True),
            ("numeric", "1,280.00", "实付 1280.02 元", False),
            ("numeric", "42", "最终答案：不是 **￥42**", False),
            ("numeric", "12", "不是：12", False),
            ("numeric", "12", "不是: 12", False),
            ("numeric", "12", "不是：**12**", False),
            ("numeric", "12", "不是\n12", False),
            ("numeric", "12", "not: $12", False),
            ("numeric", "12", "13 或 12", False),
            ("numeric", "12", "12 或 13", False),
            ("numeric", "12", "13 OR 12", False),
            ("numeric", "12", "12 或 12.01", False),
            ("numeric", "12", "不是 13 或 12", False),
            ("numeric", "12", "不是 12 或 12.00", False),
            ("numeric", "12", "12 或 12.00", True),
            ("numeric", "12", "约12元或12.00元", True),
            ("numeric", "12", "不是13，答案是：12", True),
            ("numeric", "12", "13或14，最终答案：12", True),
            ("numeric", "12", "12元，支持现金或银行卡", True),
            ("numeric", "1200", "总计 1,200.00 元", True),
            ("numeric", "270", "155.5 + 114.5 = 270.0", True),
            ("numeric", "12", "南非12", True),
            ("substring", "REL-2026-04", "不是：REL-2026-04", False),
            ("substring", "REL-2026-04", "不是: **REL-2026-04**", False),
            ("substring", "X-7", "X-70", False),
            ("substring", "X-7", "最终答案是 X-7\n<answer>", False),
            ("numeric", "42", "候选 42\n<answer>42", False),
            ("numeric", "42", "候选 41\n<answer>42</answer>", True),
            ("numeric", "42", "候选 42\n<answer>41</answer>", False),
            ("json_fields", '{"total":""}', '{}', False),
            ("json_fields", '{}', '{"total":"58.6"}', False),
            ("json_fields", '{"total":"58.60"}', '{"total":58.6,"unit":"元"}', True),
            ("json_fields", '{"total":"58.60"}', '{"total":"58.61"}', False),
            ("json_fields", '{"id":"007"}', '{"id":"7"}', False),
            ("json_fields", '{"id":true}', '{"id":"true"}', False),
            ("json_fields", '{"total":"58.60"}', '说明：忽略 {草稿}。\n```json\n{"total": "58.60"}\n```', True),
            ("json_fields", '{"total":"58.60"}', '```json\n{"total": "58.60"}\n```\n```json\n{"total": "99.00"}\n```', False),
        ]:
            with self.subTest(mode=mode, ref=ref, pred=pred):
                row = sample("q", pred, reference=ref)
                self.assertEqual(chapter._rough_ref_hit(row, mode), expected)
                self.assertEqual(bench.score_prediction(pred, ref, mode), expected)

    def test_latency_uses_only_successful_timed_rows(self):
        rows = [sample(n, elapsed_seconds=n) for n in range(1, 21)]
        rows.extend([sample(21, status="error", elapsed_seconds=100), sample(22, elapsed_seconds=-1),
                     sample(23, elapsed_seconds=float("nan")), sample(24, elapsed_seconds=True)])
        result = chapter.summarize(rows)
        self.assertEqual(result["latency_n"], 20)
        self.assertEqual(result["latency_p95"], 19)
        failed = bench.summarize_results([sample(1, status="error", correct=False, elapsed_ms=123)])
        self.assertEqual(failed["accuracy"], 0)
        self.assertIn("1 / 0 / 0", bench.format_compare_markdown([failed]))
        self.assertIsNone(failed["p95_ms"])
        self.assertIn("n/a", bench.format_compare_markdown([failed]))

    def test_numeric_zero_and_repeated_tags(self):
        row = sample("q", "0", reference=0, tags=["count", "count"])
        scores = chapter.summarize([row], match_mode="numeric")
        self.assertEqual(scores["ref_total"], 1)
        self.assertEqual(scores["rough_hits"], 1)
        self.assertEqual(scores["by_tag"]["count"]["hit"], 1)
        self.assertIn("| 1 | 1 | 0 |", paired_markdown(["A", "B"], [[row], [row]], chapter._rough_ref_hit))

    def test_invalid_flags_cannot_turn_into_hits(self):
        for flag in ("false", 1, None):
            with self.assertRaises(ValueError):
                chapter.summarize([sample(1, mock=flag)])
            with self.assertRaises(ValueError):
                bench.summarize_results([sample(1, correct=flag)])
        with self.assertRaisesRegex(ValueError, "路线"):
            bench.summarize_results([sample(1, route="full_page", correct=True),
                                     sample(2, route="real_ocr", correct=False)])


class PairedTests(unittest.TestCase):
    def test_bad_jsonl_reports_source_location(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            for bad in ("{", "[]", '{"status":"unknown"}'):
                path.write_text(json.dumps(sample(0)) + "\n\n" + bad, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "bad.jsonl 第 3 行"):
                    load_results(path)

    def test_out_of_order_multi_run_and_unlabeled_rows(self):
        a = [sample(1), sample(2, "0"), sample(3, status="error"), sample(4, reference="")]
        b = [sample(4, reference="", status="error"), sample(2), sample(1, "0"), sample(3)]
        report = paired_markdown(["base", "B", "C"], [a, b, a], chapter._rough_ref_hit)
        self.assertIn("| B | 3 | 0 | 0 | 2 | 1 | +33.33 |", report)
        self.assertIn("| C | 3 | 1 | 2 | 0 | 0 | +0.00 |", report)
        self.assertIn("新增命中 2, 3，丢失命中 1", report)
        self.assertIn("请求恢复 1 条（3），新增错误 1 条（4）", report)
        no_ref = [sample(4, reference="")]
        self.assertIn("n/a", paired_markdown(["A", "B"], [no_ref, no_ref], chapter._rough_ref_hit))

    def test_reject_incompatible_logs_even_if_lengths_match(self):
        row = sample("q", question="原题", category="ocr", match_mode="numeric",
                     dataset_version="v1", image_sha256="abc")
        bad = [[], [sample("x")], [row, row], [sample("")], [sample(True)], [sample("q", status="skip")]]
        for field in ("reference", "question", "category", "match_mode", "dataset_version", "image_sha256"):
            bad.append([{**row, field: "changed"}])
        for other in bad:
            with self.subTest(other=other), self.assertRaises(ValueError):
                paired_markdown(["A", "B"], [[row], other], chapter._rough_ref_hit)

    def test_budget_must_be_an_explicit_variable(self):
        short = sample("q", max_tokens=16, temperature=0, tags=["doc"], model="A", model_revision="v1")
        long = dict(short, max_tokens=64)
        compare = lambda a, b, **kw: paired_markdown(["A", "B"], [[a], [b]], chapter._rough_ref_hit, **kw)
        with self.assertRaisesRegex(ValueError, "max_tokens"):
            compare(short, long)
        self.assertIn("输出预算对照", compare(short, long, allow_budget_change=True))
        for field, value in [
            ("tags", ["other"]), ("tags", [{}]), ("temperature", 1), ("temperature", []),
            ("model", "B"), ("model_revision", "v2"), ("max_tokens", {}),
        ]:
            with self.assertRaisesRegex(ValueError, field):
                compare(short, {**long, field: value}, allow_budget_change=True)
        self.assertIn("按 id", compare(short, sample("q")))
        # 提示词版本不同不禁止比较，但在配对报告中显式提示
        pv_report = compare(sample("q"), sample("q", prompt_version="annotated-text-v1"))
        self.assertIn("提示词版本对照", pv_report)
        self.assertIn("annotated-text-v1", pv_report)

    def test_replays_never_publish_model_comparisons(self):
        rows = [sample("a", dry_run=True)]
        self.assertEqual(paired_markdown(["A", "B"], [rows, rows], chapter._rough_ref_hit), "")
        text = chapter._format_text_section("test", chapter.summarize(rows))
        self.assertIn("未调用模型", text)
        self.assertNotIn("端到端", text)
        with self.assertRaisesRegex(ValueError, "dry-run"):
            paired_markdown(["A", "B"], [rows, [sample("a")]], chapter._rough_ref_hit)

    def test_chapter_cli_writes_only_after_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b, out = [Path(tmp) / name for name in ("a.jsonl", "b.jsonl", "report.md")]
            a.write_text(json.dumps(sample("a", "1,280", reference="1280")), encoding="utf-8")
            b.write_text(json.dumps(sample("a", "0", reference="1280")), encoding="utf-8")
            argv = ["summary", str(a), "--compare", str(b), "--match-mode", "numeric",
                    "--markdown", "--write", str(out)]
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                chapter.main()
                report = out.read_text(encoding="utf-8")
                self.assertIn("丢失命中 a", report)
                self.assertIn("-100.00", report)
                b.write_text(json.dumps(sample("other")), encoding="utf-8")
                with self.assertRaisesRegex(SystemExit, "id 集合"):
                    chapter.main()
                self.assertEqual(out.read_text(encoding="utf-8"), report)

    def test_real_ocr_budget_archives_tie_but_change_answers(self):
        folder = DOCS / "projects/docqa_flagship/results/rtx4060_qwen3_vl_2b_v1.1"
        paths = [folder / f"results_real_ocr{suffix}.jsonl" for suffix in ("", "_budgeted")]
        stdout = io.StringIO()
        with patch.object(sys, "argv", ["benchmark", "--compare", *map(str, paths)]), \
                contextlib.redirect_stdout(stdout):
            self.assertEqual(bench.main(), 0)
        report = stdout.getvalue()
        self.assertIn("results_real_ocr_budgeted", report)
        self.assertIn("| 16 | 11 | 3 | 1 | 1 | +0.00 |", report)
        self.assertIn("新增命中 docqa-013，丢失命中 docqa-007", report)
        self.assertIn("请求恢复 2 条（docqa-013, docqa-014）", report)


if __name__ == "__main__":
    unittest.main()
