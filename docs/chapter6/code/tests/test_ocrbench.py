"""离线验证 OCRBench 的计分规则、数据边界和逐题对照。"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ocrbench_eval as bench


class OCRBenchTests(unittest.TestCase):
    def test_official_contains_is_not_exact(self):
        self.assertEqual(bench.matches("Total\n42", ["42", "43"], "doc"), (True, False))
        self.assertEqual(bench.matches(" Cat\nDog ", "CAT DOG", "doc"), (True, True))
        self.assertEqual(bench.matches("142", ["42"], "doc"), (True, False))
        self.assertEqual(bench.matches("x + 1", ["x+1"], "HME100k"), (True, True))
        self.assertEqual(bench.matches("X + 1", ["x+1"], "HME100k"), (False, False))
        with self.assertRaises(ValueError):
            bench.matches("text", [" "], "doc")

    def test_prompt_is_blind_and_errors_stay_in_denominator(self):
        client = Mock()
        example = dict(question_type="doc", question="Total?", image={"bytes": b""},
                       dataset="doc", answer=["hidden label"])
        args = SimpleNamespace(model="vlm", max_tokens=64, max_side=1280, answer_only=True)
        create = client.chat.completions.create
        choice = SimpleNamespace(message=SimpleNamespace(content="hidden label"), finish_reason="length")
        create.side_effect = [SimpleNamespace(choices=[choice], usage=None), TimeoutError("sensitive")]
        with patch.object(bench, "image_url", return_value=("mock", False)):
            rows = [bench.evaluate_one(i, example, client, args) for i in range(2)]
        content = create.call_args.kwargs["messages"][0]["content"]
        self.assertEqual(content[-1]["text"], "Total?" + bench.ANSWER_ONLY)
        self.assertNotIn("sensitive", json.dumps(rows))
        self.assertNotIn("hidden label", json.dumps(rows))
        stats = bench.summarize(rows, 2)
        self.assertEqual([stats[k] for k in ("n", "correct", "truncated", "errors")], [2, 1, 1, 1])
        with self.assertRaises(ValueError):
            bench.summarize([rows[0], rows[0]], 2)

    def test_pairing_checks_configuration_and_aligns_after_shuffle(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = [Path(tmp) / f"{i}.jsonl" for i in range(2)]
            for position, path in enumerate(files):
                rows = [dict(index=i, correct=i == position, exact=False, category="doc",
                             finish_reason="stop", error=None) for i in range(bench.TOTAL)]
                if position:
                    rows.reverse()
                path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
                report = dict(**bench.summarize(rows), parquet_sha256=bench.PARQUET_SHA256, model="test",
                              concurrency=4, max_tokens=128, max_side=1280, temperature=0, answer_only=bool(position))
                summary = path.with_suffix(".summary.json")
                summary.write_text(json.dumps(report), encoding="utf-8")
            comparison = bench.compare(files)
            self.assertEqual(comparison["correct"]["gained"], [1])
            self.assertEqual(comparison["correct"]["lost"], [0])
            report["max_tokens"] = 1
            summary.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "max_tokens"):
                bench.compare(files)
