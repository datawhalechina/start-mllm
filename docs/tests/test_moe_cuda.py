"""用固定数据和合成事件检查配对、缓存、按层计数与错误保留，全程离线。"""

from contextlib import redirect_stderr
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from projects.moe_serving.cuda_lab import capture, extract, report


class CudaLabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prefill = report.load(report.HERE / "prefill.csv")
        cls.decode = report.load(report.HERE / "decode.csv")

    def test_order_and_first_image_balance(self):
        expected = [(1, 1, 0, "ABA"), (1, 2, 1, "ABA"), (2, 1, 1, "ABA"), (2, 2, 0, "ABA"),
                    (3, 1, 0, "BAB"), (3, 2, 1, "BAB"), (4, 1, 1, "BAB"), (4, 2, 0, "BAB")]
        self.assertEqual(list(capture.schedule(4)), expected)
        self.assertEqual(list(capture.schedule(4, True)), [(p, o, f, s[0]) for p, o, f, s in expected])

    def test_prefill_archive(self):
        rows = self.prefill
        self.assertEqual(len(rows), 48)
        self.assertNotIn("decode_hits", rows[0])  # 多请求进程的解码汇总不能归到单张图
        self.assertTrue(all(report.correct(r, False) for r in rows))
        self.assertTrue(all((r["prompt_n"], r["decode_n"], r["layers"], r["routes"])
                            == (641, 6, 196, 200000) for r in rows))
        self.assertEqual(sum(r["gpu_routes"] for r in rows), 8283540)
        self.assertEqual(max(r["peak_mib"] for r in rows), 13946)
        self.assertEqual([sum(r[k] for r in rows) for k in ("arrived", "used", "unused")],
                         [28681, 22111, 5457])
        pairs = report.match(rows)
        self.assertEqual(pairs, report.match(list(reversed(rows))))
        for pos, delta in enumerate((5.13, 11.70, 11.59), 1):
            subset = [(a, b) for a, b in pairs if a["pos"] == pos]
            v = report.compare(subset, lambda r: r["elapsed_s"])
            self.assertEqual((v["faster"], v["n"]), (8, 8))
            self.assertAlmostEqual(v["delta"], delta, places=2)
        first = [(a, b) for a, b in pairs if a["pos"] == 1]
        self.assertEqual(report.compare(first, lambda r: r["prompt_ms"])["faster"], 5)
        self.assertEqual(report.compare(first, lambda r: r["process_read_bytes"])["faster"], 0)

    def test_reject_mispaired_data_but_keep_errors(self):
        rows = self.prefill
        for bad in ({"pair": 2}, {"order": 2}, {"pos": 0}, {"case": "B"}, {"depth": 0},
                    {"min_slots": 0}, {"gpu_routes": 0}, {"arrived": 1}, {"prompt_n": 10}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                report.match([{**rows[0], **bad}, *rows[1:]])
        with self.assertRaises(ValueError):
            report.match(rows[:-1])
        wrong = {**rows[0], "answer": "58.6"}
        self.assertFalse(report.correct(wrong, False))
        self.assertEqual(len(report.match([wrong, *rows[1:]])), 24)

    def test_full_layers_and_cross_batch_gap(self):
        events, lines = [], []
        for n in (24, 512, 97, 4, 4, 1):
            for i in ([39] if n == 1 else range(39)):
                events.append(dict(ev="ssd.prefill.layer", n_tokens=n, layer=i, read_bytes=0, gpu_routes=8*n))
                k = int(i == 0 and n == 512)
                lines.append(f"[ssd_cpu_prefill_lookahead] layer={i} enabled=1 planned=0 issued={k} "
                             f"read={k} failed=0 used=0 unused=0 bytes=0")
                lines.append(f"[ssd_cpu_prefill_sources] layer={i} vram_routes={8*n} ram_routes=0 "
                             "ssd_routes=0 ram_gpu_routes=0 ssd_gpu_routes=0 ssd_bytes=0")
        log = "\n".join(lines)
        self.assertEqual(extract.layer_stats(events, log, 1, 24)["arrived"], 1)
        with self.assertRaises(ValueError):
            extract.layer_stats(events[:-1], log, 1, 24)
        with self.assertRaises(ValueError):
            extract.layer_stats(events, log.replace("layer=0 enabled", "layer=1 enabled", 1), 1, 24)
        with self.assertRaises(ValueError):
            extract.layer_stats(events, log.replace("planned=0 issued=1", "planned=1 issued=1"), 1, 24)

    def test_decode_archive_and_accuracy(self):
        rows = self.decode
        self.assertEqual(len(rows), 16)
        pairs = report.match(rows, decode=True)
        self.assertTrue(all(report.correct(r, True) for r in rows))
        self.assertTrue(all(a["answer"] == b["answer"] for a, b in pairs))
        self.assertTrue(all((r["prompt_n"], r["decode_n"], r["layers"]) == (696, 76, 196) for r in rows))
        self.assertFalse(report.correct({**rows[0], "finish": "length"}, True))
        self.assertFalse(report.correct({**rows[0], "answer": "{}"}, True))
        self.assertFalse(report.correct({**rows[0], "answer": "broken"}, True))
        self.assertEqual([sum(r[k] for r in rows) for k in ("decode_issued", "decode_ready",
                                                            "decode_cancelled", "decode_hits")],
                         [4825, 4157, 668, 1787])
        result = report.compare(pairs, lambda r: r["decode_ms"] / r["decode_n"])
        self.assertEqual(result["faster"], 5)
        self.assertAlmostEqual(result["delta"], .97, places=2)
        self.assertAlmostEqual(result["low"], -39.05, places=2)
        self.assertAlmostEqual(result["high"], 11.64, places=2)

    def test_median_of_paired_changes(self):
        with self.assertRaises(ValueError):
            report.compare([(0, 1), (10, 2)], float)
        scores = report.compare([(10, 12), (80, 40), (20, 18)], float)
        self.assertEqual((scores["off"], scores["on"], scores["faster"]), (20, 18, 2))
        self.assertAlmostEqual(scores["delta"], 10)
        # 交换两对的开启值，边缘分布不变，配对结果应变。
        crossed = report.compare([(10, 18), (80, 40), (20, 12)], float)
        self.assertEqual((crossed["off"], crossed["on"]), (20, 18))
        self.assertAlmostEqual(crossed["delta"], 40)

    def test_reject_out_of_range_run_index(self):
        for bad_run in ("0", "-1", "9"):
            argv = ["capture.py", "--out", "tmp_unused", "--pairs", "4", "--run", bad_run]
            with self.subTest(run=bad_run), patch.object(sys, "argv", argv), \
                    patch.object(capture, "capture") as mock_capture, \
                    redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    capture.main()
            self.assertEqual(ctx.exception.code, 2)
            mock_capture.assert_not_called()


if __name__ == "__main__":
    unittest.main()
