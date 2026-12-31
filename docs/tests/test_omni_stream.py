"""分包时序与回听。使用假语音码，默认离线且不加载模型。"""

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
from check_omni_speech import compare_text
from lamp_audio import words
from omni_reply import QUESTION, SENTENCE, TEMPLATE
from word_levels import variants

ROOT = DOCS / "experiments/single_gpu/speech"
numpy_only = unittest.skipUnless(importlib.util.find_spec("numpy"), "选装 NumPy")


def token(n):
    return Mock(item=lambda: n)


def decode(codes):
    return b"".join(bytes([0, n]) * SAMPLES_PER_CODE for n in codes)


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text(encoding="utf-8"))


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

    def test_different_runs_cannot_share_transcript(self):
        with self.assertRaises(ValueError):
            compare_text({"reply_pcm_sha256": "other"}, "Blue.", "current")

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


class EvidenceTests(unittest.TestCase):
    def test_packet_intervals_and_round_trip(self):
        base = read("word-t10-full")["rows"]
        runs = [(f"word-t{t}-{suffix}", QUESTION, t, block)
                for t in (4, 10) for suffix, block in [("full", 0), ("b12", 12), ("b24", 24)]]
        runs += [("sentence-full", SENTENCE, 4, 0), ("sentence-b24", SENTENCE, 4, 24),
                 ("sentence-b48", SENTENCE, 4, 48), ("template-b48", TEMPLATE, 4, 48)]
        for name, question, steps, block in runs:
            data = read(name)
            heard = read(name + "-asr")["rows"]
            self.assertEqual((data["wave_steps"], data["question"]), (steps, question))
            self.assertEqual(data["streaming"], bool(block))
            self.assertEqual(data.get("block_codes", 0), block)
            self.assertEqual(len(data["rows"]), 3)
            self.assertEqual(len(heard), 3)
            for row, check, src in zip(data["rows"], heard, base):
                self.assertEqual(row["id"], src["id"])
                self.assertEqual(row["id"], check["id"])
                self.assertEqual(row["pcm_sha256"], src["pcm_sha256"])
                self.assertEqual(row["reply_pcm_sha256"], check["pcm_sha256"])
                self.assertTrue(row["text_stop_found"])
                if question == QUESTION:
                    self.assertEqual(words(check["transcript"]), [src["reference"]])
                else:
                    score = compare_text(row, check["transcript"], check["pcm_sha256"])
                    self.assertEqual(score, {k: check[k] for k in score})
                if not block:
                    self.assertNotIn("packets", row)
                    continue
                packets = row["packets"]
                self.assertGreater(len(packets), 1)
                self.assertEqual(row["first_pcm_s"], packets[0]["ready_s"])
                self.assertEqual(row["last_pcm_s"], packets[-1]["ready_s"])
                self.assertLess(row["first_pcm_s"], row["talker_end_s"])
                self.assertEqual(row["first_active_packet_s"], row["first_pcm_s"])
                self.assertEqual(row["stall_s"], playback_gaps(packets))
                self.assertEqual(sum(p["samples"] for p in packets), row["samples"])
                self.assertEqual(row["samples"], packets[-1]["codes_seen"] * SAMPLES_PER_CODE)
                times = [row["first_text_s"], row["text_end_s"], row["first_code_s"]]
                times.extend(p["ready_s"] for p in packets[:-1])
                times.extend([row["talker_end_s"], row["last_pcm_s"]])
                self.assertEqual(times, sorted(times))
                self.assertTrue(packets[-1]["final"])
                for i, packet in enumerate(packets[:-1], 1):
                    self.assertFalse(packet["final"])
                    self.assertEqual(packet["codes_seen"], i * block + data["lookahead_codes"])
                    self.assertEqual(packet["samples"], block * SAMPLES_PER_CODE)

    def test_word_pairs_are_balanced_and_scored_in_pairs(self):
        data = read("levels")
        rows = data["rows"]
        self.assertEqual(len(rows), 8)
        groups = set()
        both = same = 0
        for a, b in zip(rows[::2], rows[1::2]):
            self.assertEqual(a["order"], b["order"])
            self.assertEqual(a["gap_db"], b["gap_db"])
            self.assertEqual([a["target"], b["target"]], a["order"])
            groups.add((tuple(a["order"]), a["gap_db"]))
            for r in (a, b):
                self.assertEqual(words(r["reply"]) == [r["target"]], r["correct"])
            both += a["correct"] and b["correct"]
            same += words(a["transcript"]) == words(b["transcript"])
        self.assertEqual(len(groups), 4)
        self.assertEqual(sum(r["correct"] for r in rows), data["correct"])
        self.assertEqual((both, same), (data["both_correct"], data["same_transcript"]))


if __name__ == "__main__":
    unittest.main()
