"""仅靠标准库重算归档。CPU 测试不下载权重，也不把归档分数当作跨机器精度要求。"""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1] / "projects" / "evidence_lab"
RESULTS = LAB / "results"
sys.path.insert(0, str(LAB))
import cache_probe
import calculator
from page_lab import interventions, load_corpus, model_options, rankings, READER_REV, WEIGHT_FILES
from prepare_pages import questions
from prune import keep_indices
from read_pages import messages
import score
import tiles
import time_order


def read(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


class EvidenceLabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = score.evaluate(RESULTS)

    def test_frozen_annotations(self):
        pages, cases = load_corpus(RESULTS)
        source = list(questions())
        self.assertEqual(len(source), len(cases))
        self.assertEqual(sum(len(q["gold"]) == 2 for q in cases), 4)
        self.assertEqual(len({r["pdf"] for r in pages.values()}), 7)
        for (split, ref), q in zip(source, cases):
            self.assertEqual(q["split"], split)
            for field in ("id", "question", "match_mode", "reference"):
                self.assertEqual(q[field], ref[field])
            expected = [1, 2] if ref.get("computed_answer") else [ref["evidence_page"]]
            self.assertEqual([(pages[k]["pdf"], pages[k]["page"]) for k in q["gold"]],
                             [(ref["pdf"], n) for n in expected])
            self.assertNotIn(q["reference"], q["question"])
        self.assertEqual({q["id"] for q in cases}, set(json.loads((LAB / "paraphrases.json").read_text("utf-8"))))

    def test_selection_has_no_gold_shortcut(self):
        docs = {"z": "foo", "b": "bar", "a": "baz", "y": ""}
        dense = {k: 0.125 for k in docs}
        order = rankings("证据", docs, dense)
        self.assertEqual(order["bm25"], [])
        self.assertEqual(order["fusion"], sorted(docs))
        order = rankings("foo", docs, dense)
        self.assertEqual(order["fusion"][0], "z")
        groups = interventions(order, ["z", "a"])
        self.assertEqual(groups["fusion"], groups["reverse"][::-1])
        self.assertFalse(set(groups["wrong"]) & {"z", "a"})
        self.assertEqual(groups["second_only"], ["a"])
        self.assertEqual(score.coverage(["z", "b"], ["a", "z"]), (True, True, False, False))
        with self.assertRaises(ValueError):
            rankings("foo", docs, dict(dense, b=float("nan")))
        with self.assertRaises(ValueError):
            rankings("foo", docs, {"z": 1})

    def test_prompt_and_exact_matching(self):
        inputs = messages("题目", [("D6P2", "pixels", None)])[0]["content"]
        self.assertEqual([i["type"] for i in inputs], ["text", "image", "text"])
        self.assertIn("D6 第 2 页", inputs[0]["text"])
        self.assertEqual(len(messages("题目", [])[0]["content"]), 1)
        num = {"reference": "4.10", "match_mode": "numeric"}
        for value in ("4.1", "4.10\n"):
            self.assertTrue(score.correct(num, dict(finished=True, text=value)))
        for value in ("4.10 美元", "14.10", "nan", "4.10 4.10"):
            self.assertFalse(score.correct(num, dict(finished=True, text=value)))
        self.assertFalse(score.correct(num, dict(finished=False, text="4.10")))
        code = {"reference": "AB-3", "match_mode": "substring"}
        self.assertFalse(score.correct(code, dict(finished=True, text="ID AB-3")))

    def test_recompute_retrieval_and_reader(self):
        self.assertEqual(sum(d["calls"] for d in self.data), 151)
        self.assertEqual([sum(d["retrieval"][name][2] for d in self.data) for name in (
            "original/fusion", "paraphrase/bm25", "paraphrase/visual", "paraphrase/fusion"
        )], [20, 5, 19, 19])
        def hits(group):
            return {d["id"] for d in self.data if d["outputs"][group]["exact"]}

        self.assertEqual((len(hits("fusion")), len(hits("ocr")), len(hits("both"))), (2, 10, 10))
        self.assertEqual(hits("ocr") ^ hits("both"), {"pdf-ext-011", "holdout-002"})
        self.assertEqual(sum(d["outputs"]["wrong"]["refused"] for d in self.data), 12)
        self.assertEqual(sum(d["outputs"]["empty"]["truncated"] for d in self.data), 3)
        self.assertEqual(sum(d["outputs"]["fusion"]["text"] != d["outputs"]["reverse"]["text"]
                             for d in self.data), 8)
        self.assertEqual(hits("fusion"), hits("reverse"))

    def test_bad_weight_and_incomplete_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "model.safetensors-00001-of-00001.safetensors"
            content = b"x" * (1024 * 1024) + b"tail"
            file.write_bytes(content)
            spec = (file.name, hashlib.sha256(content).hexdigest())
            with patch.dict(WEIGHT_FILES, {READER_REV: spec}):
                self.assertEqual(model_options(tmp, READER_REV), {"local_files_only": True})
            file.write_bytes(b"incomplete")
            with self.assertRaises(ValueError):
                model_options(tmp, READER_REV)
            first = (RESULTS / "answers.jsonl").read_text("utf-8").splitlines()[0]
            for subset in ([first], [first, first]):
                file.write_text("\n".join(subset), encoding="utf-8")
                with self.assertRaises(ValueError):
                    score.rows(file, self.data)

    def test_two_images_and_preserved_positions(self):
        ids = [8, 1, 1, 1, 9, 1, 1, 1, 1, 7]
        self.assertEqual(keep_indices(ids, 1, "full"), list(range(len(ids))))
        self.assertEqual(keep_indices(ids, 1, "even"), [0, 1, 3, 4, 5, 7, 9])
        self.assertEqual(keep_indices(ids, 1, "odd"), [0, 2, 3, 4, 6, 8, 9])
        random = keep_indices(ids, 1, "random")
        self.assertEqual(random, sorted(set(random)))
        self.assertEqual(len(random), 7)
        self.assertTrue({0, 4, 9}.issubset(random))
        self.assertEqual(sum(d["neutral"] > d["policies"]["full"]["nll"] for d in self.data), 19)
        for name, avg in zip(("full", "even", "odd", "random"), (1.6044, 1.9405, 2.2921, 1.9107)):
            self.assertAlmostEqual(sum(d["policies"][name]["nll"] for d in self.data) / 20, avg, places=4)

    def test_tool_failures(self):
        values = {"D2P2": "B: 0.2 MWH", "D2P1": "A: 0.3 MWH"}
        self.assertEqual(calculator.calculate("SUB MWH", values), ("0.1", "ok"))
        for plan in ("ADD USD", "MWH ADD", "ADD MWH\nSUB MWH"):
            self.assertIsNone(calculator.calculate(plan, values)[0])
        self.assertIsNone(calculator.calculate("ADD MWH", dict(values, D2P1="A: 0.3 MWH\nB: 1 MWH"))[0])
        self.assertIsNone(calculator.calculate("ADD MWH", dict(values, D2P1="A: 0.O MWH"))[0])
        result = list(calculator.report(RESULTS))
        self.assertEqual(sum(r[-1] for r in result if r[1] == "fusion"), 3)
        self.assertEqual([r[-2] for r in result if r[1] != "fusion"], [None]*12)

    def test_shapes_and_costs(self):
        cache = read("cache.json")
        cache_probe.report(cache)
        self.assertEqual([cache_probe.sizes(r["tensors"])[0] // 2**20 for r in cache["runs"]], [6, 24, 96])
        cache["runs"][0]["tensors"]["keys"]["layers"] = 24
        with self.assertRaises(ValueError):
            cache_probe.report(cache)
        patch = read("patch.json")
        self.assertEqual(patch["sha256"], read("corpus.json")["pages"][patch["page"]]["sha256"])
        self.assertLess(patch["cpu_double_max_abs"], 1e-10)
        self.assertEqual(len(patch["default_ms"]), 3)
        repeat = read("patch_repeat.json")
        for run in (patch, repeat):
            for times in (run.pop("default_ms"), run["linear"].pop("ms"), run["channels_last"].pop("ms")):
                self.assertEqual(len(times), 3)
                self.assertGreater(min(times), 0)
        self.assertEqual(patch, repeat)
        self.assertEqual([len(hits) for _, _, _, hits in tiles.report(RESULTS)], [2, 8, 9, 8])
        boxes = tiles.windows(20, 25, 5)
        self.assertEqual(boxes[0][3] - boxes[1][1], 5)

    def test_bucketing_example(self):
        records = (RESULTS / "tiles.jsonl").read_text(encoding="utf-8").splitlines()
        lengths = [json.loads(row)["outputs"]["full"]["image_tokens"] for row in records]

        def padding(values):
            return sum(max(values[i:i + 4]) * 4 for i in range(0, len(values), 4)) - sum(values)

        self.assertEqual((sum(lengths), padding(lengths), padding(sorted(lengths))), (48332, 3980, 564))

    def test_order_needs_both_directions(self):
        data = read("order.json")
        self.assertEqual(time_order.report(data)["paired"], 6)
        data["runs"][1]["text"] = data["runs"][0]["text"]
        self.assertEqual(time_order.report(data)["paired"], 5)
        data["runs"][1]["frames"] = data["runs"][0]["frames"]
        with self.assertRaises(ValueError):
            time_order.report(data)


if __name__ == "__main__":
    unittest.main()
