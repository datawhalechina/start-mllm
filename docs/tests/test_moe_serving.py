"""核对小票视觉批次的路由、文件大小和计时边界。"""

import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from projects.moe_serving.replay import load_trace, summarize


class MoEServingTests(unittest.TestCase):
    def setUp(self):
        self.request, self.rows = load_trace()

    def test_visual_batch_and_two_sources(self):
        result = summarize(self.request, self.rows)
        self.assertEqual((len(self.rows), self.request["visual_positions"], self.request["top_k"]), (40, 255, 8))
        self.assertEqual(result["routes_per_layer"], 2040)
        self.assertEqual((result["ssd_routes"], result["routes"]), (5951, 81600))
        self.assertEqual(sum(row["ram_routes"] for row in self.rows), 75649)
        self.assertEqual((self.rows[0]["ram_experts"], self.rows[0]["ram_routes"]), (125, 1411))
        for layer, expected in [(0, (56, 629, 103448576)), (1, (56, 544, 103448576)), (19, (12, 34, 22953984))]:
            row = self.rows[layer]
            self.assertEqual((row["ssd_experts"], row["ssd_routes"], row["ssd_bytes"]), expected)

    def test_files_cache_and_timing_scopes(self):
        r = self.request
        sizes = r["files_bytes"]
        self.assertEqual(sizes["mmproj-F16.gguf"], 899283200)
        self.assertEqual(summarize(r, self.rows)["files_bytes"], 36083870240)
        self.assertEqual(r["physical_ram_bytes"], 32 * 2**30)
        self.assertEqual(r["expert_cache_startup_bytes"], 13563236352)
        shrink = r["cache_shrink_example"]
        self.assertEqual((shrink["before_slots"], shrink["after_slots"]), (6590, 6587))
        self.assertEqual(r["image_encode_ms"] + r["visual_prefill_ms"], r["image_total_ms"])
        self.assertLess(r["image_total_ms"], r["prompt_ms"])
        self.assertAlmostEqual(r["prompt_ms"] + r["generation_ms"], 31519.867)
        self.assertEqual((r["prompt_tokens"], r["completion_tokens"], r["http_s"]), (347, 61, 31.642))
        self.assertFalse(r["sampling"]["stream"])
        self.assertEqual(json.loads(r["raw_answer"])["total"], "16.74")

    def test_reject_invalid_sources_and_counts(self):
        for bad in ({"ssd_routes": 628}, {"ram_experts": 0}, {"ssd_experts": 257}, {"vram_routes": 1}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                summarize(self.request, [{**self.rows[0], **bad}, *self.rows[1:]])
        for rows in (self.rows[:-1], [self.rows[0], *self.rows[:-1]]):
            with self.assertRaises(ValueError):
                summarize(self.request, rows)


if __name__ == "__main__":
    unittest.main()
