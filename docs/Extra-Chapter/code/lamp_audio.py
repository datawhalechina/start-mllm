"""控制变量实验。固定灯光计数问题，只改变音频噪声和模型可见的线索。"""

import hashlib
import json
import re
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lab_runtime import lab_parser, prepare, report

CASES = Path(__file__).with_name("lamp_cases.json")
QUESTION = "Which light flashed more times? Answer with one word only: blue or red."
MODELS = {
    "asr": ("openai/whisper-tiny.en", "87c7102498dcde7456f24cfd30239ca606ed9063"),
    "llm": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
    "omni": ("Qwen/Qwen2.5-Omni-3B", "f75b40e3da2003cdd6e1829b1f420ca70797c34e"),
}


def words(text):
    return re.findall("[a-z0-9]+(?:'[a-z]+)?", text.lower())


def word_errors(reference, prediction):
    """英文词级 Levenshtein 距离。保留次数词差异，插入也计错。"""
    src, dst = words(reference), words(prediction)
    if not src:
        raise ValueError("参考稿不能为空")
    row = list(range(len(dst) + 1))
    for i, a in enumerate(src, 1):
        new = [i]
        for j, b in enumerate(dst, 1):
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (a != b)))
        row = new
    return row[-1], len(src)


def summarize(rows):
    """严格检查单词答案。WER 的分母是同一档内所有参考词数。"""
    result = []
    for db in dict.fromkeys(row["snr_db"] for row in rows):
        group = [r for r in rows if r["snr_db"] == db]
        correct = sum(words(r["reply"]) == [r["answer"]] for r in group)
        scores = dict(snr_db=db, correct=correct, n=len(group))
        if "asr" in group[0]:
            counts = [word_errors(r["transcript"], r["asr"]) for r in group]
            scores["wer"] = round(sum(e for e, _ in counts) / sum(n for _, n in counts), 5)
            scores["reference_correct"] = sum(
                words(r["reference_reply"]) == [r["answer"]] for r in group
            )
        result.append(scores)
    return result


def read_pcm(path):
    with wave.open(str(path), "rb") as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, 16000):
            raise ValueError(f"{path} 需要 16 kHz 单声道 16 位 PCM WAV")
        frames = f.getnframes()
        if not 0 < frames <= 30 * 16000:
            raise ValueError("每段音频须大于 0 秒且不超过 30 秒")
        pcm = f.readframes(frames)
        if len(pcm) != 2 * frames or not any(pcm):
            raise ValueError(f"{path} 截断或静音")
        return pcm


def mix(signal, noise, snr_db):
    """按整段波形的 RMS 设置信噪比，再对混合物统一缩放以避免削波。"""
    import numpy as np

    ratio = np.linalg.norm(signal) / np.linalg.norm(noise) * 10 ** (-snr_db / 20)
    mixed = signal + ratio * noise
    return (mixed / max(1.0, abs(mixed).max())).astype(np.float32)


def transcriber(model_path, device):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    name, options = model_path("asr")
    processor = WhisperProcessor.from_pretrained(name, **options)
    model = WhisperForConditionalGeneration.from_pretrained(name, **options).to(device).eval()

    def transcribe(wav):
        batch = processor(wav, sampling_rate=16000, return_tensors="pt",
                          return_attention_mask=True).to(device)
        ids = model.generate(**batch, do_sample=False, max_new_tokens=64)
        return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

    return transcribe


def responder(route, model_path, device, question=QUESTION):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name, options = model_path(route)
    stop = {}
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    if route == "omni":
        from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

        processor = Qwen2_5OmniProcessor.from_pretrained(name, **options)
        # 单独加载 Thinker 时，generation_config 可能没有 EOS。
        # 解码时隐藏特殊 token 无法阻止模型继续生成下一轮对话。
        stop = dict(eos_token_id=processor.tokenizer.eos_token_id,
                    pad_token_id=processor.tokenizer.pad_token_id)
        cls = Qwen2_5OmniThinkerForConditionalGeneration
    else:
        processor = AutoTokenizer.from_pretrained(name, **options)
        cls = AutoModelForCausalLM
    model = cls.from_pretrained(name, dtype=dtype, **options).to(device).eval()

    def answer(value):
        if route == "omni":
            # 只传波形和问题，不向 Thinker 泄漏参考稿、文件名或答案。
            parts = [{"type": "audio"}, {"type": "text", "text": question}]
            prompt = processor.apply_chat_template([{"role": "user", "content": parts}],
                                                   tokenize=False, add_generation_prompt=True)
            batch = processor(text=prompt, audio=[value], return_tensors="pt").to(device)
            batch["input_features"] = batch["input_features"].to(dtype)
        else:
            prompt = processor.apply_chat_template(
                [{"role": "user", "content": value + "\n" + question}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            batch = processor(prompt, add_special_tokens=False, return_tensors="pt").to(device)
        ids = model.generate(**batch, do_sample=False, max_new_tokens=16, **stop)
        reply = ids[:, batch["input_ids"].shape[1]:]
        return processor.batch_decode(reply, skip_special_tokens=True)[0].strip()

    return answer


def main():
    parser = lab_parser(__doc__)
    parser.add_argument("audio_dir", type=Path, help="含 blue.wav、red.wav 和 question.wav 的目录")
    parser.add_argument("--weights", type=Path, help="本地权重父目录，子目录同模型 ID 的末段")
    parser.add_argument("--route", choices=["cascade", "omni"], default="cascade")
    args = parser.parse_args()
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    paths = [args.audio_dir / (case["id"] + ".wav") for case in cases]
    audio = [read_pcm(path) for path in paths]
    device = prepare(args, [CASES, *paths])

    import numpy as np
    import torch
    import transformers

    def model_path(key):
        name, revision = MODELS[key]
        if args.weights:
            return args.weights / name.split("/")[-1], {"local_files_only": True}
        return name, {"revision": revision}

    rows = []
    signals = []
    rng = np.random.default_rng(42)
    for case, pcm in zip(cases, audio):
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        noise = rng.standard_normal(len(samples))
        for db in (None, 0, -10):
            signals.append(samples if db is None else mix(samples, noise, db))
            rows.append(dict(**case, pcm_sha256=hashlib.sha256(pcm).hexdigest(), snr_db=db))

    with torch.inference_mode():
        if args.route == "cascade":
            transcribe = transcriber(model_path, device)
            for row, wav in zip(rows, signals):
                row["asr"] = transcribe(wav)
            del transcribe
            answer = responder("llm", model_path, device)
            references = {case["id"]: answer(case["transcript"]) for case in cases}
            for row in rows:
                row["reference_reply"] = references[row["id"]]
                row["reply"] = answer(row["asr"])
        else:
            answer = responder("omni", model_path, device)
            for row, wav in zip(rows, signals):
                row["reply"] = answer(wav)
    report(args, device, transformers=transformers.__version__, numpy=np.__version__,
           route=args.route, question=QUESTION, summary=summarize(rows), rows=rows)


if __name__ == "__main__":
    main()
