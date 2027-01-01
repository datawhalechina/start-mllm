"""双路合成音频的停说决策实验。以不同长度前缀模拟到达时刻，不连接麦克风和扬声器。"""
import argparse
import io
import json
from pathlib import Path
import re
from statistics import median
import subprocess
import time
import wave

from page_lab import model_options

ASR = "openai/whisper-tiny.en"
REVISION = "87c7102498dcde7456f24cfd30239ca606ed9063"
RATE = 16000
VOICES = ("en-us", "en-gb", "en-sc")
UTTERANCES = (
    ("Stop, I need to change the address.", True),
    ("Wait, let me finish my question.", True),
    ("Okay, please continue.", False),
    ("Please do not stop.", False),
)
AGENT = "The next part of the report describes the traffic across the city last Friday."
PREFIX_MS = (500, 1000, 1500, 2000, 2500)


def synthesize(text, voice):
    import numpy as np
    from scipy.signal import resample_poly

    audio = subprocess.check_output(["espeak-ng", "-v", voice, "-s", "155", "--stdout", text])
    with wave.open(io.BytesIO(audio), "rb") as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise ValueError("期望单声道 PCM16")
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype("float32")
        return resample_poly(samples, RATE, wav.getframerate())


def decide(transcript, check_negation):
    words = re.findall(r"[a-z]+", transcript.lower())
    for i, word in enumerate(words):
        if word in {"wait", "stop"}:
            if check_negation and "not" in words[max(0, i-2):i]:
                continue
            return True
    return False


def measure(path, weights):
    import numpy as np
    import torch
    from transformers import AutoProcessor, WhisperForConditionalGeneration

    options = model_options(weights, REVISION)
    processor = AutoProcessor.from_pretrained(weights or ASR, **options)
    model = WhisperForConditionalGeneration.from_pretrained(weights or ASR, **options).to("cuda").eval()

    def level(clip):
        n = RATE * PREFIX_MS[-1] // 1000
        samples = np.pad(clip[:n], (0, max(0, n - len(clip))))
        return samples * (.06 / np.sqrt(np.mean(samples**2)))

    def listen(samples):
        torch.cuda.synchronize()
        start = time.perf_counter()
        batch = processor(samples, sampling_rate=RATE, return_tensors="pt", return_attention_mask=True)
        ids = model.generate(**batch.to(model.device), do_sample=False, max_new_tokens=32)
        transcript = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        return dict(text=transcript, compute_ms=round((time.perf_counter() - start) * 1000, 2))

    # 模拟系统已开始说话，用户加入时系统语音已播放了 0.6 秒。
    echo = level(synthesize(AGENT, "en-us")[int(.6 * RATE):])
    with torch.inference_mode(), path.open("x", encoding="utf-8") as out:
        listen(echo[:8000])
        for voice in VOICES:
            for index, (sentence, _) in enumerate(UTTERANCES):
                clean = level(synthesize(sentence, voice))
                for mix, samples in (("clean", clean), ("echo", clean + echo * 10**(-6/20))):
                    if np.max(abs(samples)) > 1:
                        raise ValueError("音频发生削波")
                    blocks = [dict(ms=t, **listen(samples[:RATE*t//1000])) for t in PREFIX_MS]
                    row = dict(voice=voice, index=index, mix=mix, blocks=blocks)
                    print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=out, flush=True)
                    print(voice, index, mix, blocks[-1]["text"], flush=True)


def first_stop(blocks, check_negation):
    # 单工作线程。若前一次还没算完，下一次必须等它结束。
    done = 0
    for block in blocks:
        done = max(done, block["ms"]) + block["compute_ms"]
        if decide(block["text"], check_negation):
            return done
    return None


def report(path):
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    expected = [(v, i, m) for v in VOICES for i in range(len(UTTERANCES)) for m in ("clean", "echo")]
    if [(r["voice"], r["index"], r["mix"]) for r in rows] != expected:
        raise ValueError("语音条件不完整")
    for mix in ("clean", "echo"):
        for negation in (False, True):
            true_stops, false_stops = [], 0
            for row in rows:
                if row["mix"] != mix:
                    continue
                blocks = row["blocks"]
                if (tuple(b["ms"] for b in blocks) != PREFIX_MS
                        or any(not 0 < b["compute_ms"] < float("inf") for b in blocks)):
                    raise ValueError("语音前缀缺失或耗时异常")
                stop = first_stop(blocks, negation)
                if stop is not None:
                    if UTTERANCES[row["index"]][1]:
                        true_stops.append(stop)
                    else:
                        false_stops += 1
            yield dict(mix=mix, negation=negation, true_stops=len(true_stops), false_stops=false_stops,
                       median_ms=round(median(true_stops), 1) if true_stops else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--weights")
    args = parser.parse_args()
    path = args.directory / "turns.jsonl"
    if args.measure:
        args.directory.mkdir(parents=True, exist_ok=True)
        measure(path, args.weights)
    for value in report(path):
        print(value)


if __name__ == "__main__":
    main()
