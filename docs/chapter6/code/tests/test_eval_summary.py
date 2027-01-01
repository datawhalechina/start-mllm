"""Offline summary regressions; no API calls or model downloads.

Run: python -m unittest discover -s docs/chapter6/code/tests -v
"""
import importlib.util
from pathlib import Path
import unittest

PATH = Path(__file__).resolve().parents[1] / "summarize_eval_results.py"
spec = importlib.util.spec_from_file_location("eval_summary", PATH)
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


class SummaryTests(unittest.TestCase):
    def test_request_errors_are_visible_in_end_to_end_denominator(self):
        rows = [{"reference": "cat", "prediction": "CAT", "status": "ok"}]
        rows += [{"reference": "cat", "prediction": "", "status": "error"}] * 9
        stats = summary.summarize(rows)
        self.assertEqual(stats["rough_hit_rate"], 1.0)  # Existing conditional metric.
        self.assertEqual(stats["end_to_end_hit_rate"], 0.1)
        self.assertEqual((stats["ref_den"], stats["ref_total"]), (1, 10))
        report = summary._format_markdown_table(["model"], [stats])
        self.assertIn("仅含 reference 的 ok 行", report)
        self.assertIn("1/10", report)
        self.assertIn("10.0%", report)
        self.assertIn("1/10", summary._format_text_section("model", stats))

    def test_tag_report_denominators_tails_and_legacy_settings(self):
        ok = {"reference": "x", "prediction": "x", "status": "ok", "tags": ["a|b", "a|b"]}
        rows = [dict(ok, elapsed_seconds=i) for i in range(1, 21)]
        rows += [dict(ok, status="error", elapsed_seconds=999, tags=["a|b", "missing"]),
                 dict(ok, reference="", elapsed_seconds=-1)]
        stats = summary.summarize(rows)
        bucket = stats["by_tag"]["a|b"]
        self.assertEqual((bucket["n"], bucket["err"], bucket["ref_ok"], bucket["ref_total"]), (22, 1, 20, 21))
        self.assertEqual((bucket["latency_n"], bucket["latency_p95"]), (20, 19))
        for report in (summary._format_text_section("M", stats), summary._format_markdown_table(["M"], [stats])):
            self.assertIn(r"a\|b | M | 22 | 1 | 20/20 (100.0%) | 20/21 (95.2%) | 20 | 19.000", report)
            self.assertIn("missing | M | 1 | 1 | n/a | 0/1 (0.0%) | 0 | n/a", report)
            self.assertIn("未知", report)
        dry = summary.summarize([dict(ok, dry_run=True)])
        self.assertNotIn("P95", summary._format_markdown_table(["M"], [dry]))
        with self.assertRaisesRegex(ValueError, "max_tokens"):
            summary.summarize([dict(ok, max_tokens=n) for n in [24, 48]])

    def test_all_errors_with_references_score_zero(self):
        stats = summary.summarize([{"reference": "cat", "status": "error"}])
        self.assertIsNone(stats["rough_hit_rate"])
        self.assertEqual(stats["end_to_end_hit_rate"], 0.0)

    def test_empty_or_missing_references_are_not_scored(self):
        for rows in ([], [{"status": "error"}], [{"status": "ok", "reference": " "}]):
            stats = summary.summarize(rows)
            self.assertEqual(stats["ref_total"], 0)
            self.assertIsNone(stats["end_to_end_hit_rate"])
            self.assertIn("n/a", summary._format_markdown_table(["model"], [stats]))

    def test_numeric_and_json_field_match_modes(self):
        num_rows = [
            {"reference": "58.60", "prediction": "票据总金额为 CNY 58.6 元", "status": "ok"},
            {"reference": "1,280.00", "prediction": "合计 1280.00", "status": "ok"},
            {"reference": "58.60", "prediction": "合计 55.28", "status": "ok"},
        ]
        num_stats = summary.summarize(num_rows, match_mode="numeric")
        self.assertEqual(num_stats["rough_hits"], 2)
        self.assertAlmostEqual(num_stats["rough_hit_rate"], 2 / 3)

        json_rows = [
            {
                "reference": '{"date": "2025-03-01", "total": "58.60"}',
                "prediction": '结果如下：\n```json\n{"date": "2025-03-01", "total": "58.60", "currency": "CNY"}\n```',
                "status": "ok",
            },
            {
                "reference": '{"total": "58.60"}',
                "prediction": '{"total": "55.28"}',
                "status": "ok",
            },
        ]
        json_stats = summary.summarize(json_rows, match_mode="json_fields")
        self.assertEqual(json_stats["rough_hits"], 1)
        self.assertAlmostEqual(json_stats["rough_hit_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
