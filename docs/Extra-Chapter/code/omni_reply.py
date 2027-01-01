"""沿用灯光计数题，测量 Qwen2.5-Omni 的完整 WAV 或流式 PCM 交付时间。"""

from contextlib import nullcontext
import hashlib
import io
import json
from pathlib import Path
import time
import wave

from lamp_audio import CASES, MODELS, QUESTION, lab_parser, prepare, read_pcm, report, words
from learner_io import validate_output_paths
from omni_stream import EOS, RATE, SpeechStream, Tokens, decode_prefix, pcm16

# 官方语音输出模板。只使用随模型提供的默认音色，不需要用户录音做声纹参考。
SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
          "capable of perceiving auditory and visual inputs, as well as generating text and speech.")
SENTENCE = ("Which light flashed more times? Answer in one complete English sentence, "
            "including the winning color and how many times it flashed.")
TEMPLATE = ("Which light flashed more times? Fill in the two blanks and say only the completed "
            "sentence in English: The ___ light flashed ___ times. Write the count as a word.")


def encode_wav(samples):
    return wav_from_pcm(pcm16(samples))


def wav_from_pcm(pcm):
    if len(pcm) % 2 or not any(pcm):
        raise ValueError("PCM 截断或编码后为静音")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as writer:
        writer.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        writer.writeframes(pcm)
    return buf.getvalue()


def main():
    parser = lab_parser(__doc__)
    parser.add_argument("audio_dir", type=Path, help="与 lamp_audio.py 相同的三段合成语音")
    parser.add_argument("--weights", type=Path, help="包含 Qwen2.5-Omni-3B 子目录的本地权重目录")
    parser.add_argument("--wav-dir", type=Path, help="另存三段语音，默认只保留测量结果")
    parser.add_argument("--stream-dir", type=Path, help="生成途中逐包写入 24 kHz 单声道 s16le .pcm 文件")
    parser.add_argument("--block-codes", type=int, default=12, help="每个增量包的语音码数量")
    parser.add_argument("--wave-steps", type=int, default=10, help="前缀及整段 Token2Wav 的积分时间点数")
    parser.add_argument("--sentence", nargs="?", const="free", choices=["free", "template"],
                        help="用完整英文句子回答，可选自由回答或填空模板")
    parser.add_argument("--stop-at-period", action="store_true",
                        help="在英文句号处提前结束文字生成，不约束答案的颜色")
    args = parser.parse_args()
    if args.wave_steps < 2:
        parser.error("--wave-steps 至少需要两个时间点")
    if args.block_codes < 1 or (args.block_codes != 12 and not args.stream_dir):
        parser.error("--block-codes 需为正整数且只适用于 --stream-dir")
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    inputs = [args.audio_dir / (r["id"] + ".wav") for r in cases]
    outputs = [args.wav_dir / p.name for p in inputs] if args.wav_dir else []
    streams = [args.stream_dir / (p.stem + ".pcm") for p in inputs] if args.stream_dir else []
    if args.output and any(d and d.resolve() == args.output.resolve() for d in (args.wav_dir, args.stream_dir)):
        parser.error("--output 必须与音频目录分开")
    validate_output_paths([CASES, *inputs], args.output, *outputs, *streams)
    signals = [read_pcm(p) for p in inputs]
    device = prepare(args, [CASES, *inputs])

    import numpy as np
    import torch
    import transformers
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

    if streams and transformers.__version__ != "4.57.6":
        parser.error("此实验依赖语音码与回调约定，请安装 transformers==4.57.6")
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
    question = {"free": SENTENCE, "template": TEMPLATE, None: QUESTION}[args.sentence]
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        {"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": question}]},
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    stream_options = {}
    if streams:
        args.stream_dir.mkdir(parents=True, exist_ok=True)
        decode = decode_prefix(model, "Chelsie", device, args.wave_steps)
        stream_options = dict(block_codes=args.block_codes, lookahead_codes=12)
    rows = []
    for i, (case, pcm) in enumerate(zip(cases, signals)):
        torch.manual_seed(42)
        if device == "cuda":
            torch.cuda.synchronize()
        timings, callbacks = {}, {}
        with (streams[i].open("xb") if streams else nullcontext()) as sink, torch.inference_mode():
            start = time.perf_counter()
            if streams:
                thinker = Tokens(start)
                talker = SpeechStream(start, decode, sink, block=args.block_codes,
                                      lookahead=stream_options["lookahead_codes"])
                callbacks = dict(thinker_streamer=thinker, talker_streamer=talker,
                                 talker_eos_token_id=list(EOS))
            signal = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
            batch = processor(text=prompt, audio=[signal], return_tensors="pt").to(device)
            batch["input_features"] = batch["input_features"].to(dtype)
            ids, audio = model.generate(
                **batch, return_audio=True, speaker="Chelsie",
                thinker_do_sample=False, thinker_max_new_tokens=32 if args.sentence else 16,
                thinker_eos_token_id=stop_ids,
                thinker_pad_token_id=processor.tokenizer.pad_token_id,
                talker_max_new_tokens=384 if args.sentence else 128,
                token2wav_num_steps=args.wave_steps, **callbacks)
            samples = audio.float().cpu().numpy()
            raw_audio = pcm16(samples)
            if streams:
                raw_audio, timings = talker.finish(raw_audio)
                timings.update(first_text_s=thinker.first_s, text_end_s=thinker.end_s)
                samples = np.frombuffer(raw_audio, dtype="<i2").astype(np.float32) / 32768
            data = wav_from_pcm(raw_audio)
            elapsed = time.perf_counter() - start
        reply = ids[:, batch["input_ids"].shape[1]:]
        text = processor.batch_decode(reply, skip_special_tokens=True)[0].strip()
        rows.append(dict(id=case["id"], pcm_sha256=hashlib.sha256(pcm).hexdigest(),
                         reply_pcm_sha256=hashlib.sha256(raw_audio).hexdigest(),
                         reference=case["answer"], text=text,
                         text_correct=None if args.sentence else words(text) == [case["answer"]],
                         generated_tokens=int(reply.shape[1]), text_stop_found=int(reply[0, -1]) in stop_ids,
                         samples=int(samples.size), duration_s=round(samples.size / RATE, 4),
                         rms=round(float(np.sqrt(np.mean(samples ** 2))), 6),
                         complete_wav_s=round(elapsed, 4), **timings))
        if outputs:
            args.wav_dir.mkdir(parents=True, exist_ok=True)
            with outputs[i].open("xb") as f:
                f.write(data)
    report(args, device, transformers=transformers.__version__, numpy=np.__version__,
           model=name, revision=revision if not args.weights else None, question=question,
           streaming=bool(streams), stop_at_period=args.stop_at_period,
           sample_rate_hz=RATE, seed=42, wave_steps=args.wave_steps, rows=rows, **stream_options)


if __name__ == "__main__":
    main()
