"""分包时序与回听。使用假语音码，默认离线且不加载模型。"""

import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

DOCS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DOCS / "Extra-Chapter/code"))
from omni_stream import EOS, SAMPLES_PER_CODE, SpeechStream, playback_gaps
from word_levels import variants

ROOT = DOCS / "experiments/single_gpu"
numpy_only = unittest.skipUnless(importlib.util.find_spec("numpy"), "选装 NumPy")


def token(n):
    return Mock(item=lambda: n)


def decode(codes):
    return b"".join(bytes([0, n]) * SAMPLES_PER_CODE for n in codes)


class StreamingTests(unittest.TestCase):
    def test_output_available_before_eos(self):
        sink = io.BytesIO()
        s = SpeechStream(0, decode, sink, block=2, lookahead=1)
        s.put(None)  # 提示既不是声学码，也不能启动首码计时
        self.assertIsNone(s.first_s)
        s.put(token(3))
        s.put(token(4))
        self.assertEqual(sink.getvalue(), b"")
        s.put(token(5))
        self.assertEqual(sink.getvalue(), decode([3, 4]))
        self.assertIsNone(s.end_s)
        s.put(token(EOS[0]))
        self.assertEqual(s.codes, [3, 4, 5])
        with self.assertRaises(ValueError):
            s.put(token(6))

    def test_invalid_prefix_truncated_and_failed_sink(self):
        with self.assertRaises(ValueError):
            SpeechStream(0, decode, io.BytesIO(), 0)
        for decoder, sink, error in [(lambda codes: b"x", io.BytesIO(), ValueError),
                                     (decode, Mock(write=lambda data: 0), OSError)]:
            s = SpeechStream(0, decoder, sink, block=1, lookahead=1)
            s.on_token(1)
            with self.assertRaises(error):
                s.on_token(2)
            self.assertEqual(s.packets, [])

    def test_playback_stall_counts_only_uncovered_time(self):
        def packets(*times):
            return [dict(ready_s=t, samples=2400) for t in times]

        self.assertEqual(playback_gaps(packets(.4, .45, .59)), 0)
        self.assertEqual(playback_gaps(packets(.1, .35, .4, .61)), .21)
        self.assertEqual(playback_gaps(packets(.8)), 0)

    @numpy_only
    def test_final_does_not_resend_or_replace_prefix(self):
        sink = io.BytesIO()
        s = SpeechStream(0, decode, sink, block=1, lookahead=1)
        with patch("omni_stream.time.perf_counter", side_effect=[.1, .2, .3, .4]):
            for n in [0, 6, 8, EOS[1]]:
                s.on_token(n)
            s.end()
            with self.assertRaises(ValueError):
                s.finish(decode([0, 6]))
            actual, stats = s.finish(decode([2, 4, 9]))
        self.assertEqual(actual, decode([0, 6, 9]))
        self.assertEqual(sink.getvalue(), actual)
        self.assertEqual(stats["first_pcm_s"], .1)
        self.assertEqual(stats["first_active_packet_s"], .2)
        self.assertEqual(stats["last_pcm_s"], .4)
        self.assertGreater(stats["pcm_rmse"], 0)

    @numpy_only
    def test_short_and_truncated_responses(self):
        for ended in (True, False):
            s = SpeechStream(0, decode, io.BytesIO())
            s.on_token(3)
            if ended:
                s.on_token(EOS[0])
            s.end()
            if not ended:
                with self.assertRaises(ValueError):
                    s.finish(decode([3]))
            else:
                _, stats = s.finish(decode([3]))
                self.assertEqual(stats["first_pcm_s"], stats["last_pcm_s"])
                self.assertTrue(stats["packets"][0]["final"])

    @numpy_only
    def test_same_words_gain_and_order_swap(self):
        with self.assertRaises(ValueError):
            list(variants(b"\0\0", b"\1\0"))
        trials = list(variants(b"\1\0\2\0", b"\1\0"))
        self.assertEqual(len(trials), 8)
        for (a, x), (b, y) in zip(trials[::2], trials[1::2]):
            self.assertEqual(a["order"], b["order"])
            self.assertEqual([a["target"], b["target"]], a["order"])
            self.assertAlmostEqual(a["first_minus_second_db"], a["gap_db"], places=2)
            self.assertAlmostEqual(b["first_minus_second_db"], -a["gap_db"], places=2)
            self.assertNotEqual(a["pcm_sha256"], b["pcm_sha256"])
            self.assertLess(max(abs(x).max(), abs(y).max()), 1)


if __name__ == "__main__":
    unittest.main()
