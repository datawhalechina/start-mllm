"""同样的两个词，只交换响度。检查模型是否随声音改变答案。"""

import hashlib
from pathlib import Path

from lamp_audio import MODELS, lab_parser, prepare, read_pcm, report, responder, transcriber, words

QUESTION = "Which word was spoken more loudly? Answer with one word only: blue or red."


def variants(blue, red):
    """用等长的两个时间窗，按整窗 RMS 设定相对电平。每一对只交换两个增益。"""
    import numpy as np

    signals = {k: np.frombuffer(v, dtype="<i2").astype(np.float64)
               for k, v in (("blue", blue), ("red", red))}
    size = max(map(len, signals.values()))
    if size * 2 > 30 * 16000:
        raise ValueError("拼接后超过 30 秒")
    for name, signal in signals.items():
        if not signal.any():
            raise ValueError("输入不能是静音")
        block = np.pad(signal, (0, size - len(signal)))
        signals[name] = block / np.sqrt(np.mean(block ** 2))
    gain = 30000 / max(np.max(abs(x)) for x in signals.values())
    for order in (("blue", "red"), ("red", "blue")):
        for db in (6, 18):
            for target in order:
                parts = [signals[k] * gain * (1 if k == target else 10 ** (-db / 20)) for k in order]
                pcm = np.rint(parts).astype("<i2")
                rms = np.sqrt(np.mean(pcm.astype(np.float64) ** 2, axis=1))
                actual = 20 * np.log10(rms[0] / rms[1])
                yield dict(order=list(order), gap_db=db, first_minus_second_db=round(float(actual), 3),
                           target=target, pcm_sha256=hashlib.sha256(pcm.tobytes()).hexdigest()), (
                    pcm.reshape(-1).astype(np.float32) / 32768)


def main():
    parser = lab_parser(__doc__)
    parser.add_argument("word_dir", type=Path, help="make_lamp_audio.ps1 -WordPairs 的输出目录")
    parser.add_argument("--weights", type=Path, help="包含 whisper-tiny.en 和 Qwen2.5-Omni-3B 的目录")
    args = parser.parse_args()
    paths = [args.word_dir / f"word-{name}.wav" for name in ("blue", "red")]
    signals = [read_pcm(p) for p in paths]
    device = prepare(args, paths)

    import torch
    import transformers

    def model_path(key):
        name, revision = MODELS[key]
        if args.weights:
            return args.weights / name.split("/")[-1], {"local_files_only": True}
        return name, {"revision": revision}

    records = list(variants(*signals))
    with torch.inference_mode():
        transcribe = transcriber(model_path, device)
        for row, signal in records:
            row["transcript"] = transcribe(signal)
        del transcribe
        answer = responder("omni", model_path, device, question=QUESTION)
        for row, signal in records:
            row["reply"] = answer(signal)
            row["correct"] = words(row["reply"]) == [row["target"]]
    rows = [row for row, _ in records]
    pairs = list(zip(rows[::2], rows[1::2]))
    report(args, device, transformers=transformers.__version__, question=QUESTION,
           models=[MODELS[key][0] for key in ("asr", "omni")],
           inputs=[hashlib.sha256(pcm).hexdigest() for pcm in signals],
           correct=sum(r["correct"] for r in rows),
           both_correct=sum(a["correct"] and b["correct"] for a, b in pairs),
           same_transcript=sum(words(a["transcript"]) == words(b["transcript"]) for a, b in pairs),
           rows=rows)


if __name__ == "__main__":
    main()
