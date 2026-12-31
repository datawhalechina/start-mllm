"""将 omni_reply.py 生成的三段 24 kHz WAV 降采样后交给 Whisper 独立转写。"""

import hashlib
import json
from pathlib import Path
import wave

from lamp_audio import CASES, MODELS, lab_parser, prepare, report, transcriber, word_errors, words


def compare_text(row, prediction, digest):
    """把回听稿和生成该波形的文本比较，避免误用另一轮的参考稿。"""
    if row["reply_pcm_sha256"] != digest:
        raise ValueError("PCM 与生成记录不匹配，请核对 WAV 来源")
    errors, count = word_errors(row["text"], prediction)
    return dict(generated_text=row["text"], word_errors=errors, reference_words=count)


def main():
    parser = lab_parser(__doc__)
    parser.add_argument("wav_dir", type=Path, help="omni_reply.py 的 --wav-dir")
    parser.add_argument("--weights", type=Path, help="包含 whisper-tiny.en 的本地权重目录")
    parser.add_argument("--compare-text", type=Path, help="传入生成报告，对照整句文字并核验 PCM 摘要")
    args = parser.parse_args()
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    paths = [args.wav_dir / (r["id"] + ".wav") for r in cases]
    device = prepare(args, [CASES, *paths, args.compare_text])
    references = None
    if args.compare_text:
        references = json.loads(args.compare_text.read_text(encoding="utf-8"))["rows"]
        if [r["id"] for r in references] != [r["id"] for r in cases]:
            raise ValueError("生成记录与题目顺序不匹配")

    import numpy as np
    import scipy
    from scipy.signal import resample_poly
    import torch
    import transformers

    def model_path(key):
        name, revision = MODELS[key]
        if args.weights:
            return args.weights / name.split("/")[-1], {"local_files_only": True}
        return name, {"revision": revision}

    transcribe = transcriber(model_path, device)
    rows = []
    for i, (path, case) in enumerate(zip(paths, cases)):
        with wave.open(str(path), "rb") as f:
            if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, 24000):
                raise ValueError("需要 24 kHz 单声道 16 位 PCM WAV")
            n = f.getnframes()
            if not 0 < n <= 30 * 24000:
                raise ValueError("每段语音需在 0 到 30 秒之间")
            pcm = f.readframes(n)
            if len(pcm) != 2 * n or not any(pcm):
                raise ValueError("语音截断或静音")
        signal = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        with torch.inference_mode():
            text = transcribe(resample_poly(signal, 2, 3))
        digest = hashlib.sha256(pcm).hexdigest()
        if references is None:
            score = dict(reference=case["answer"], single_word_correct=words(text) == [case["answer"]])
        else:
            score = compare_text(references[i], text, digest)
        rows.append(dict(id=case["id"], pcm_sha256=digest, transcript=text, **score))
    report(args, device, transformers=transformers.__version__, numpy=np.__version__,
           scipy=scipy.__version__, model=MODELS["asr"][0], rows=rows)


if __name__ == "__main__":
    main()
