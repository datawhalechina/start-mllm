"""从归档的逐项输出复算教程数字，无需 GPU、模型或网络。"""

import json
import math
import sys
import unittest
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]
RESULTS = DOCS / "experiments/single_gpu"
sys.path[:0] = [str(DOCS / "Extra-Chapter/code"), str(DOCS / "chapter2/code")]
from clip_similarity_demo import CAPTIONS
from lamp_audio import CASES, summarize
from learner_scoring import score_prediction


def load(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


class ResultTests(unittest.TestCase):
    def test_clip_softmax_and_duplicate(self):
        for name in ("clip_cpu.json", "clip_gpu.json"):
            data = load(name)
            self.assertEqual([row["image"] for row in data["rows"]], list(CAPTIONS))
            for row in data["rows"]:
                scores = row["scores"]
                self.assertEqual([s["text"] for s in scores], list(CAPTIONS.values()))
                best = max(scores, key=lambda s: s["logit"])
                self.assertEqual(row["top_text"], best["text"])
                self.assertEqual(row["top_text"], CAPTIONS[row["image"]])
                denom = sum(math.exp(s["logit"]) for s in scores)
                for s in scores:
                    self.assertAlmostEqual(s["cosine"] * data["scale"], s["logit"], delta=0.0001)
                    self.assertAlmostEqual(math.exp(s["logit"]) / denom, s["probability"], delta=1e-6)
                p = best["probability"]
                self.assertAlmostEqual(row["top_probability_after_duplicate"], p / (1 + p), delta=1e-6)

    def test_same_audio_and_word_counts(self):
        cases = {case["id"]: case for case in json.loads(CASES.read_text(encoding="utf-8"))}
        hashes = {}
        for name in ("cascade_cpu.json", "cascade_gpu.json", "omni_before_eos.json", "omni_gpu.json"):
            data = load(name)
            rows = data["rows"]
            self.assertEqual(summarize(rows), data["summary"])
            self.assertEqual(len(rows), 9)
            self.assertEqual({(r["id"], r["snr_db"]) for r in rows},
                             {(key, db) for key in cases for db in (None, 0, -10)})
            for row in rows:
                case = cases[row["id"]]
                self.assertEqual({k: row[k] for k in case}, case)
                self.assertEqual(hashes.setdefault(row["id"], row["pcm_sha256"]), row["pcm_sha256"])
        self.assertEqual(len(set(hashes.values())), len(cases))
        for name, expected in (("omni_before_eos.json", [0, 0, 0]), ("omni_gpu.json", [3, 3, 0])):
            self.assertEqual([g["correct"] for g in load(name)["summary"]], expected)

    def test_paired_http_requests_and_truncation(self):
        def records(name):
            return [json.loads(line) for line in (RESULTS / name).read_text(encoding="utf-8").splitlines()]

        first, second = records("smolvlm.jsonl"), records("qwen3_vl.jsonl")
        self.assertEqual(len(first), 3)
        self.assertEqual(len(second), 3)
        for a, b in zip(first, second):
            for key in ("id", "question", "reference", "image_sha256"):
                self.assertEqual(a[key], b[key])
            for row in (a, b):
                self.assertIs(row["dry_run"], False)
                self.assertEqual(row["status"], "ok")
                self.assertFalse(score_prediction(row["prediction"], row["reference"], "substring"))
        # eval-002 的分析段命中，末行被截断。不能用全篇字符串包含代替实际判分。
        self.assertIn(second[1]["reference"], second[1]["prediction"])
        self.assertEqual([r["finish_reason"] for r in first], ["stop"] * 3)
        self.assertEqual([r["finish_reason"] for r in second], ["length", "length", "stop"])

    def test_gradio_before_and_after(self):
        before, after = load("gradio_before.json"), load("gradio_after.json")
        self.assertEqual(before[0], after[0])
        self.assertEqual([r["answer"] for r in after[1:]], ["40", "E_DB_CONNECT"])
        for old, new in zip(before[1:], after[1:]):
            self.assertEqual(old["question"], new["question"])
            self.assertIn("max_tokens", old["answer"])
            self.assertFalse(old["passed"])
            self.assertEqual(new["passed"], new["answer"] == new["expected"])

    def test_flow_evidence(self):
        for name in ("flow_cpu.json", "flow_gpu.json"):
            data = load(name)
            self.assertEqual(data["held_out"], 2048)
            self.assertLess(data["validation_mse"], data["zero_velocity_mse"])
            self.assertEqual(data["target"]["mean_projected_w1"], 0)
            distances = [data["by_nfe"][str(n)]["mean_projected_w1"] for n in (1, 0, 5, 20)]
            self.assertGreater(min(distances), 0)
            self.assertTrue(all(a > b for a, b in zip(distances, distances[1:])))


if __name__ == "__main__":
    unittest.main()
