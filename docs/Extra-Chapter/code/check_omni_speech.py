"""将 omni_reply.py 生成的三段 24 kHz WAV 降采样后交给 Whisper 独立转写。"""

import hashlib
import json
from pathlib import Path
import wave

from lamp_audio import CASES, MODELS, lab_parser, prepare, report, transcriber, words


def main():
    parser = lab_parser(__doc__)
    parser.add_argument("wav_dir", type=Path, help="omni_reply.py 的 --wav-dir")
    parser.add_argument("--weights", type=Path, help="包含 whisper-tiny.en 的本地权重目录")
    args = parser.parse_args()
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    paths = [args.wav_dir / (r["id"] + ".wav") for r in cases]
    device = prepare(args, [CASES, *paths])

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
    for path, case in zip(paths, cases):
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
        rows.append(dict(id=case["id"], pcm_sha256=hashlib.sha256(pcm).hexdigest(),
                         reference=case["answer"], transcript=text,
                         single_word_correct=words(text) == [case["answer"]]))
    report(args, device, transformers=transformers.__version__, numpy=np.__version__,
           scipy=scipy.__version__, model=MODELS["asr"][0], rows=rows)


if __name__ == "__main__":
    main()
