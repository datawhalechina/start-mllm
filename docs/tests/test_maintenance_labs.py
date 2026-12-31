"""选做实验的边界测试，不需要网络、GPU 或模型权重。"""

import importlib.util
import math
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

DOCS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(DOCS), str(DOCS / "Extra-Chapter/code"), str(DOCS / "chapter7/code"),
                str(DOCS / "chapter2/code")]

import check_demo
import clip_similarity_demo
from flow_matching_2d import euler
from lamp_audio import mix, read_pcm, summarize, word_errors


class LabTests(unittest.TestCase):
    def test_euler_uses_left_endpoint_once_per_step(self):
        seen = []

        def field(x, t):
            seen.append(t)
            return 2 * t

        self.assertEqual(euler(field, -1, 4), -0.25)
        self.assertEqual(seen, [0, 0.25, 0.5, 0.75])
        self.assertAlmostEqual(euler(lambda x, t: 4, -1, 20), 3)
        with self.assertRaises(ValueError):
            euler(field, 0, 0)

    def test_wer_counts_words_not_characters(self):
        self.assertEqual(word_errors("Blue, didn't flash!", "blue didn't flash"), (0, 3))
        self.assertEqual(word_errors("once", "once twice twice"), (2, 1))
        self.assertEqual(word_errors("once or twice", "twice"), (2, 3))
        self.assertEqual(word_errors("twice", "once"), (1, 1))
        with self.assertRaises(ValueError):
            word_errors("", "red")

    def test_right_answer_with_wrong_transcript(self):
        rows = [
            dict(snr_db=0, answer="blue", reply="Blue.", reference_reply="red",
                 transcript="blue", asr="red"),
            dict(snr_db=0, answer="red", reply="Red or blue", reference_reply="red",
                 transcript="red flashed twice", asr="red flashed twice"),
        ]
        self.assertEqual(summarize(rows), [
            dict(snr_db=0, n=2, correct=1, reference_correct=1, wer=0.25)
        ])
        self.assertEqual(summarize([dict(snr_db=None, answer="blue", reply="BLUE")]),
                         [dict(snr_db=None, n=1, correct=1)])

    def test_pcm_rejects_silence_and_wrong_format(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "test.wav"
            for rate, data in [(8000, b"\1\0"), (16000, b"\0\0"), (16000, b"\1\0")]:
                with wave.open(str(path), "wb") as f:
                    f.setparams((1, 2, rate, 0, "NONE", ""))
                    f.writeframes(data)
                if rate == 16000 and any(data):
                    self.assertEqual(read_pcm(path), data)
                else:
                    with self.assertRaises(ValueError):
                        read_pcm(path)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "加噪实验选装 NumPy")
    def test_noise_level_and_peak(self):
        import numpy as np

        signal, noise = np.array([1., 0.]), np.array([0., 1.])
        for db in (0, -10):
            audio = mix(signal, noise, db)
            self.assertLessEqual(abs(audio).max(), 1)
            self.assertAlmostEqual(20 * math.log10(audio[0] / audio[1]), db, places=5)

    def test_clip_rejects_overwrite_before_loading_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "input.png"
            image.write_bytes(b"protected")
            with patch.object(sys, "argv", ["clip", "--image", str(image), "--output", str(image)]):
                with self.assertRaises(ValueError):
                    clip_similarity_demo.main()
            self.assertEqual(image.read_bytes(), b"protected")

    def test_gradio_transport_and_correctness_are_distinct(self):
        def predict(path, question, mode, *, api_name):
            self.assertEqual(api_name, "/ask_vlm")
            if path is None:
                return "请先上传", "状态：未执行"
            self.assertTrue(path.read_bytes().startswith(b"\x89PNG"))
            if path.stem == "chart":
                return "40", "状态：已完成"
            return "MOCK_HTTP_OK", "状态：已完成"

        rows = check_demo.check(predict, Path)
        self.assertTrue(rows[1]["passed"])
        self.assertFalse(rows[2]["passed"])
        with self.assertRaises(RuntimeError):
            check_demo.check(lambda *a, **kw: ("unexpected", "已完成"), Path)


if __name__ == "__main__":
    unittest.main()
