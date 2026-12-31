"""沿用灯光计数题，测量非流式 Qwen2.5-Omni 返回完整、可编码波形的等待时间。"""

import hashlib
import io
import json
from pathlib import Path
import time
import wave

from lamp_audio import CASES, MODELS, QUESTION, lab_parser, prepare, read_pcm, report, words
from learner_io import validate_output_paths

# 官方语音输出模板。只使用随模型提供的默认音色，不需要用户录音做声纹参考。
SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
          "capable of perceiving auditory and visual inputs, as well as generating text and speech.")
RATE = 24000


def encode_wav(samples):
    import numpy as np

    values = np.asarray(samples, dtype=np.float32).reshape(-1)
    if not values.size or not np.isfinite(values).all():
        raise ValueError("波形为空或有非有限值")
    pcm = np.rint(np.clip(values, -1, 1) * 32767).astype("<i2")
    if not pcm.any():
        raise ValueError("编码后为静音")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as writer:
        writer.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        writer.writeframes(pcm.tobytes())
    return buf.getvalue()


def main():
    parser = lab_parser(__doc__)
    parser.add_argument("audio_dir", type=Path, help="与 lamp_audio.py 相同的三段合成语音")
    parser.add_argument("--weights", type=Path, help="包含 Qwen2.5-Omni-3B 子目录的本地权重目录")
    parser.add_argument("--wav-dir", type=Path, help="另存三段语音，默认只保留测量结果")
    parser.add_argument("--stop-at-period", action="store_true",
                        help="单词题在英文句号处提前结束文字生成，不约束答案的颜色")
    args = parser.parse_args()
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    inputs = [args.audio_dir / (r["id"] + ".wav") for r in cases]
    outputs = [args.wav_dir / p.name for p in inputs] if args.wav_dir else []
    validate_output_paths([CASES, *inputs], args.output, *outputs)
    signals = [read_pcm(p) for p in inputs]
    device = prepare(args, [CASES, *inputs])

    import numpy as np
    import torch
    import transformers
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

    name, revision = MODELS["omni"]
    if args.weights:
        path = args.weights / name.split("/")[-1]
    else:
        # 让声音字典 spk_dict.pt 与权重、预处理器来自同一快照。
        from huggingface_hub import snapshot_download
        path = snapshot_download(name, revision=revision, allow_patterns=[
            "*.safetensors", "*.json", "*.txt", "*.jinja", "spk_dict.pt"])
    processor = Qwen2_5OmniProcessor.from_pretrained(path, local_files_only=True)
    stop_ids = [processor.tokenizer.eos_token_id]
    if args.stop_at_period:
        period = processor.tokenizer.encode(".", add_special_tokens=False)
        if len(period) != 1:
            parser.error("当前分词器无法用单一 token 表示英文句号")
        stop_ids.extend(period)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        path, local_files_only=True, dtype=dtype, device_map={"": device}).eval()
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        {"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": QUESTION}]},
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    rows = []
    for i, (case, pcm) in enumerate(zip(cases, signals)):
        torch.manual_seed(42)
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        signal = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        batch = processor(text=prompt, audio=[signal], return_tensors="pt").to(device)
        batch["input_features"] = batch["input_features"].to(dtype)
        with torch.inference_mode():
            ids, audio = model.generate(
                **batch, return_audio=True, speaker="Chelsie",
                thinker_do_sample=False, thinker_max_new_tokens=16,
                thinker_eos_token_id=stop_ids,
                thinker_pad_token_id=processor.tokenizer.pad_token_id,
                talker_max_new_tokens=128)
        samples = audio.float().cpu().numpy()
        data = encode_wav(samples)
        elapsed = time.perf_counter() - start
        reply = ids[:, batch["input_ids"].shape[1]:]
        text = processor.batch_decode(reply, skip_special_tokens=True)[0].strip()
        with wave.open(io.BytesIO(data), "rb") as reader:
            raw_audio = reader.readframes(reader.getnframes())
        rows.append(dict(id=case["id"], pcm_sha256=hashlib.sha256(pcm).hexdigest(),
                         reply_pcm_sha256=hashlib.sha256(raw_audio).hexdigest(),
                         reference=case["answer"], text=text, text_correct=words(text) == [case["answer"]],
                         generated_tokens=int(reply.shape[1]), text_stop_found=int(reply[0, -1]) in stop_ids,
                         samples=int(samples.size), duration_s=round(samples.size / RATE, 4),
                         rms=round(float(np.sqrt(np.mean(samples ** 2))), 6),
                         complete_wav_s=round(elapsed, 4)))
        if outputs:
            args.wav_dir.mkdir(parents=True, exist_ok=True)
            with outputs[i].open("xb") as f:
                f.write(data)
    report(args, device, transformers=transformers.__version__, numpy=np.__version__,
           model=name, revision=revision if not args.weights else None, question=QUESTION,
           streaming=False, stop_at_period=args.stop_at_period, sample_rate_hz=RATE, seed=42, rows=rows)


if __name__ == "__main__":
    main()
