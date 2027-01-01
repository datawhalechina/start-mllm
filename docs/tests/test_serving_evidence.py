"""用标准库离线复核 5060 Ti 的原始记录，不调用模型、网络或 VLMEvalKit。"""

import copy
import json
from pathlib import Path
import sys
import unittest

DOCS = Path(__file__).resolve().parents[1]
PROJECT = DOCS / "projects/docqa_flagship"
ROOT = PROJECT / "results/rtx5060ti_vllm"
sys.path[:0] = [str(PROJECT), str(DOCS / "chapter6/code")]
from benchmark_vllm_load import summarize_load
from rotated_mcq import score, variants
from projects.docqa_flagship.build_docqa_dataset import question_records
from run_docqa_benchmark import score_prediction, summarize_results


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class ServingEvidenceTests(unittest.TestCase):
    def test_rescore_answers_and_keep_truncation_separate(self):
        records = {r["id"]: r for r in question_records()}
        routes = ["full_page", "ocr_assist", "crop_zoom", "auto_crop", "real_ocr"]
        results = {
            "2b": [(12, 2), (14, 2), (13, 2), (11, 3), (7, 7)],
            "4b": [(14, 0), (15, 0), (15, 0), (16, 0), (14, 1)],
        }
        for model, counters in results.items():
            for route, (hits, stops) in zip(routes, counters):
                with self.subTest(model=model, route=route):
                    rows = read(ROOT / model / (route + ".jsonl"))
                    self.assertEqual([r["id"] for r in rows], list(records))
                    self.assertEqual(summarize_results(rows)["ok"], 16)
                    for r in rows:
                        ref = records[r["id"]]
                        self.assertIs(r["dry_run"], False)
                        self.assertEqual(r["route"], route)
                        self.assertIn(r["finish_reason"], ("length", "stop"))
                        for key in ("reference", "question", "category", "dataset_version", "match_mode"):
                            self.assertEqual(r[key], ref[key])
                        self.assertEqual(r["correct"], score_prediction(
                            r["prediction"], ref["reference"], ref["match_mode"]))
                        if route == "auto_crop":
                            self.assertTrue(r["crop_parsed"])
                            self.assertEqual(r["locate_finish_reason"], "stop")
                    self.assertEqual(sum(r["correct"] for r in rows), hits)
                    self.assertEqual(sum(r["finish_reason"] == "length" for r in rows), stops)

        original = read(ROOT / "2b/full_page.jsonl")
        extended = read(ROOT / "2b/extended.jsonl")
        self.assertEqual([r["id"] for r in extended], list(records))
        changed = []
        for before, after in zip(original, extended):
            self.assertFalse(after["dry_run"])
            self.assertEqual(after["finish_reason"], "stop")
            self.assertEqual(after["correct"], score_prediction(
                after["prediction"], before["reference"], before["match_mode"]))
            if before["correct"] != after["correct"]:
                changed.append(after["id"])
                self.assertTrue(after["correct"])
                self.assertEqual(before["finish_reason"], "length")
        self.assertEqual(changed, ["docqa-006", "docqa-011"])

    def test_load_summaries_and_actual_answers(self):
        for model in ("2b", "4b"):
            for c in (1, 4, 8):
                base = ROOT / model / f"load_c{c}.jsonl"
                rows = read(base)
                summary = json.loads(base.with_suffix(".summary.json").read_text(encoding="utf-8"))
                self.assertEqual(summary["warmup_requests"], 2)
                self.assertEqual(summary["model"], "qwen" + model)
                self.assertEqual(len(rows), 20)
                self.assertEqual(len({r["request_id"] for r in rows}), 20)
                self.assertTrue(all(r["answer_preview"] == "388.80" and r["finish_reason"] == "stop"
                                    and r["completion_tokens"] == 7 and not r["mock"] for r in rows))
                for key, value in summarize_load(rows, summary["wall_seconds"], c).items():
                    self.assertEqual(summary[key], value)

    def test_each_question_has_all_four_positions(self):
        positions = {}
        references = {r["id"]: r["reference"] for r in question_records()}
        for item in variants():
            key = item["tags"][0]
            self.assertEqual(item["choices"][item["reference"]], references[key])
            positions.setdefault(key, set()).add(item["reference"])
        self.assertEqual(len(positions), 4)
        for refs in positions.values():
            self.assertEqual(refs, set("ABCD"))
        for model in ("2b", "4b"):
            rows = read(ROOT / model / "mcq.jsonl")
            saved = json.loads((ROOT / model / "score_mcq.json").read_text(encoding="utf-8"))
            self.assertEqual(score(rows), saved["strict"])
            self.assertEqual(score(rows)["all_rotations_correct"], [])
            with self.assertRaises(ValueError):
                score(rows[1:])
            with self.assertRaises(ValueError):
                score(rows[:-1] + rows[:1])
            for key, value in (("dry_run", True), ("model", "another"), ("question", "changed")):
                broken = copy.deepcopy(rows)
                broken[0][key] = value
                with self.assertRaises(ValueError):
                    score(broken)
            perfect = [dict(r, prediction=r["reference"], finish_reason="stop") for r in rows]
            self.assertEqual(len(score(perfect)["all_rotations_correct"]), 4)
            perfect[1]["finish_reason"] = "length"
            self.assertEqual(len(score(perfect)["all_rotations_correct"]), 3)
