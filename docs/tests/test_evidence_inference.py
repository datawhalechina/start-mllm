"""离线复算 16GB 扩展实验。归档期望只用于回归，不作为其他机器的速度门槛。"""
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

LAB = Path(__file__).resolve().parents[1] / "projects" / "evidence_lab"
RESULTS = LAB / "results"
sys.path.insert(0, str(LAB))

import awq_compare
import contrast_decode
import decode_pruned
import layer_selection
import prune_service
import public_forms


def lines(name):
    return [json.loads(s) for s in (RESULTS / name).read_text(encoding="utf-8").splitlines()]


class InferenceEvidenceTests(unittest.TestCase):
    def corrupt(self, name, rows, *inputs):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        for filename in inputs:
            shutil.copyfile(RESULTS / filename, folder / filename)
        text = "\n".join(json.dumps(r) for r in rows)
        (folder / name).write_text(text, encoding="utf-8")
        return folder

    def test_form_sources_and_strict_strings(self):
        manifest = public_forms.manifest()
        self.assertEqual(len({r["sha256"] for r in manifest.values()}), 10)
        for row in manifest.values():
            self.assertRegex(row["sha256"], r"^[a-f0-9]{64}$")
        self.assertIn(("f1040s1", "sequence", "01"), list(public_forms.tasks()))
        summary = public_forms.report(RESULTS)
        self.assertEqual([sum(map(len, group.values())) for group in summary.values()], [15, 18, 19])
        self.assertNotIn("f2441", summary["page"]["sequence"])
        rows = lines("public_forms.jsonl")
        row = next(r for r in rows if (r["form"], r["field"]) == ("f1040s1", "sequence"))
        row["outputs"]["region"]["text"] = "1"
        row["outputs"]["page"]["finished"] = False
        changed = public_forms.report(self.corrupt("public_forms.jsonl", rows))
        for view in ("region", "page"):
            self.assertNotIn("f1040s1", changed[view]["sequence"])

    def test_generation_budget_and_parity(self):
        rows = list(decode_pruned.report(RESULTS))
        self.assertEqual([r["hits"] for r in rows], [2, 2, 0, 2, 8, 2, 4, 6])
        records = lines("decode.jsonl")
        for field in ("text", "final_cache"):
            changed = json.loads(json.dumps(records))
            changed[0]["outputs"]["full"][field] = "changed" if field == "text" else 0
            folder = self.corrupt("decode.jsonl", changed, "corpus.json", "answers.jsonl", "tiles.jsonl")
            with self.assertRaises(ValueError):
                list(decode_pruned.report(folder))

    def test_service_matches_local_generation(self):
        groups = list(prune_service.report(RESULTS))
        self.assertEqual([r["correct"] for r in groups], [8, 6, 6, 8])
        outputs = {r["id"]: r["outputs"] for r in lines("decode.jsonl") if r["view"] == "full"}
        rows = lines("service.jsonl")
        for run in rows:
            self.assertEqual(len(run["rows"]), 16)
            for response in run["rows"]:
                ref = outputs[response["id"]][run["policy"]]
                self.assertEqual((response["text"], response["finished"]), (ref["text"], ref["finished"]))
        for changed in (rows[:-1], rows * 2):
            with self.assertRaises(ValueError):
                list(prune_service.report(self.corrupt("service.jsonl", changed, "corpus.json")))

    def test_layer_input_constraints(self):
        self.assertEqual(layer_selection.image_span([1, 7, 7, 2], 7), (1, 3))
        for ids in ([1, 2], [7, 7], [7, 1], [7, 1, 7, 2]):
            with self.assertRaises(ValueError):
                layer_selection.image_span(ids, 7)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "可选的 CPU 张量单测")
    def test_many_to_one_merge_and_top_attention(self):
        import torch
        ids = [5, 7, 7, 7, 7, 6]
        states = torch.tensor([[[7.], [1.], [2.], [6.], [8.], [9.]]])
        merged, pos = layer_selection.reduce_visual(states, ids, 7, "merge", torch.tensor([0, 0]))
        self.assertEqual(pos.tolist(), [0, 2, 4, 5])
        self.assertEqual(merged.flatten().tolist(), [7., 3., 8., 9.])
        scores = torch.tensor([.1, .3, .5, .1])
        selected, pos = layer_selection.reduce_visual(states, ids, 7, "attention", scores)
        self.assertEqual(pos.tolist(), [0, 2, 3, 5])
        self.assertEqual(selected.flatten().tolist(), [7., 2., 6., 9.])

    def test_intermediate_layer_kv(self):
        outputs = list(layer_selection.report(RESULTS))
        self.assertEqual([r["hits"] for r in outputs], [8, 6, 4, 6, 6])
        records = lines("layers.jsonl")
        first = records[0]["outputs"]["merge"]
        self.assertEqual(first["layer_prefix"], [3541] + [1816] * 5)
        self.assertEqual(first["layer_final"], [3549] + [1824] * 5)
        first["layer_prefix"][0] = 1816
        folder = self.corrupt("layers.jsonl", records, "corpus.json", "tiles.jsonl")
        with self.assertRaises(ValueError):
            list(layer_selection.report(folder))

    def test_quantization_matches_inputs_and_budget(self):
        comparison = list(awq_compare.report(RESULTS))
        self.assertEqual([(r["model"], r["correct"], r["tokens"]) for r in comparison],
                         [("fp16", 19, 98), ("awq", 19, 98)])
        quant = json.loads((RESULTS / "awq.json").read_text("utf-8"))
        self.assertIn("visual", quant["quantization"]["modules_to_not_convert"])
        self.assertEqual(quant["quantization"]["bits"], 4)
        self.assertEqual([r["image_sha"] for r in quant["rows"]],
                         [r["outputs"]["page"]["sha256"] for r in lines("public_forms.jsonl")])
        quant["rows"][0]["prompt_tokens"] += 1
        folder = self.corrupt("awq.json", [quant], "fp16.json")
        with self.assertRaises(ValueError):
            list(awq_compare.report(folder))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "可选的 CPU 张量单测")
    def test_contrast_masks_implausible_candidates(self):
        import torch
        clean = torch.tensor([0., -1., -10.])
        noise = torch.tensor([0., -5., -50.])
        step = contrast_decode.select(clean, noise)
        self.assertEqual(step, dict(chosen=1, greedy=0, unbounded=2, candidates=2))
        self.assertEqual(contrast_decode.select(clean, noise, alpha=0.)["chosen"], 0)

    def test_contrast_has_no_free_credit_for_bad_prefix(self):
        greedy, contrast = list(contrast_decode.report(RESULTS))
        self.assertEqual((greedy["hits"], greedy["total"], greedy["changed"]), (8, 166, 0))
        self.assertEqual((contrast["hits"], contrast["total"], contrast["changed"], contrast["blocked"]),
                         (7, 172, 8, 0))
        records = lines("contrast.jsonl")
        records[0]["greedy"]["trace"][0]["chosen"] = -1
        with self.assertRaises(ValueError):
            list(contrast_decode.report(self.corrupt("contrast.jsonl", records, "corpus.json", "tiles.jsonl")))

    def test_quantization_synthetic_missing_ids(self):
        fp16, awq = list(awq_compare.report(RESULTS, synthetic=True))
        self.assertEqual((fp16["correct"], awq["correct"]), (9, 11))
        self.assertEqual(set(fp16["missed"]) - set(awq["missed"]),
                         {("D6P1", "pdf-ext-003"), ("D3P1", "holdout-001")})
        self.assertEqual(set(awq["missed"]) - set(fp16["missed"]), set())
