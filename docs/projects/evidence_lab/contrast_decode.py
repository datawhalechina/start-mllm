"""对完整答案执行视觉对比解码。两路图像共享已选文本，分别维护缓存。"""
import argparse
import json
from math import log
from pathlib import Path

from page_lab import load_corpus, read_image
from read_pages import load_reader, messages, prepare_batch
from score import correct

ALPHA, BETA = .5, .1
STEP, SEED = 500, 2026
LIMIT = 24


def select(clean, noisy, alpha=ALPHA, beta=BETA):
    """在干净分支概率至少为其最大值 beta 倍的候选中，选择对比分数最高者。"""
    if not 0 < beta <= 1 or alpha < 0:
        raise ValueError("概率比例或对比系数错误")
    plausible = clean >= clean.max() + log(beta)
    contrast = clean + alpha * (clean - noisy)
    token = contrast.masked_fill(~plausible, -float("inf")).argmax()
    return dict(chosen=token.item(), greedy=clean.argmax().item(), unbounded=contrast.argmax().item(),
                candidates=plausible.sum().item())


def distort(pixels, seed):
    import torch

    # 参照 VCD 的 1000 步噪声调度，对已经归一化的视觉输入施加一次前向扩散。
    rates = 1e-5 + (.005 - 1e-5) * torch.linspace(-6, 6, 1000).sigmoid()
    keep = (1 - rates[:STEP + 1]).prod().item()
    rng = torch.Generator(device=pixels.device).manual_seed(seed)
    noise = torch.randn(pixels.shape, device=pixels.device, generator=rng)
    return (keep**.5 * pixels.float() + (1 - keep)**.5 * noise).to(pixels.dtype)


def run(model, processor, request, seed, alpha):
    import torch

    batch = prepare_batch(processor, request, model.device)
    positions = model._prepare_position_ids_for_generation(batch.input_ids, dict(batch))
    n = batch.input_ids.shape[1]
    eos = model.generation_config.eos_token_id
    stops = eos if isinstance(eos, list) else [eos]
    data = [dict(batch), dict(batch, pixel_values=distort(batch.pixel_values, seed))]
    trace = []
    for step in range(LIMIT):
        outputs = [model(**inputs, logits_to_keep=1, use_cache=True, position_ids=positions) for inputs in data]
        if any(out.past_key_values.get_seq_length() != n + step for out in outputs):
            raise ValueError("两路缓存没有对齐")
        scores = [out.logits[0, -1].float() for out in outputs]
        decision = select(*scores, alpha=alpha)
        trace.append(decision)
        if decision["chosen"] in stops:
            break
        token = torch.tensor([[decision["chosen"]]], device=model.device)
        positions = positions[..., -1:] + 1
        data = [dict(input_ids=token, past_key_values=out.past_key_values) for out in outputs]
    ids = [r["chosen"] for r in trace]
    return dict(text=processor.decode(ids, skip_special_tokens=True), finished=ids[-1] in stops, trace=trace)


def measure(root, weights):
    import torch

    pages, cases = load_corpus(root)
    model, processor = load_reader(weights)
    single = [q for q in cases if len(q["gold"]) == 1]
    with (root / "contrast.jsonl").open("x", encoding="utf-8") as out, torch.inference_mode():
        for i, q in enumerate(single):
            key = q["gold"][0]
            request = messages(q["question"], [(key, read_image(root, pages, key, full=True), None)])
            greedy = run(model, processor, request, SEED + i, 0.)
            vcd = run(model, processor, request, SEED + i, ALPHA)
            row = dict(id=q["id"], seed=SEED + i, step=STEP, alpha=ALPHA, beta=BETA, greedy=greedy, vcd=vcd)
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=out, flush=True)
            print(q["id"], greedy["text"].strip(), vcd["text"].strip(), flush=True)


def report(root):
    _, cases = load_corpus(root)
    single = [q for q in cases if len(q["gold"]) == 1]
    rows = [json.loads(line) for line in (root / "contrast.jsonl").read_text("utf-8").splitlines()]
    native = {r["id"]: r["outputs"]["full"] for r in
              map(json.loads, (root / "tiles.jsonl").read_text("utf-8").splitlines())}
    if [r["id"] for r in rows] != [q["id"] for q in single]:
        raise ValueError("对比解码样本不完整")
    for i, row in enumerate(rows):
        if (row["seed"], row["step"], row["alpha"], row["beta"]) != (SEED+i, STEP, ALPHA, BETA):
            raise ValueError("噪声或解码参数发生变化")
        base = native[row["id"]]
        if any(row["greedy"][k] != base[k] for k in ("finished", "text")):
            raise ValueError("零系数基线与原生贪心生成不一致")
        for mode in ("greedy", "vcd"):
            trace = row[mode]["trace"]
            if not 1 <= len(trace) <= LIMIT or any(t["candidates"] < 1 for t in trace):
                raise ValueError("非法解码步")
            if mode == "greedy" and any(t["chosen"] != t["greedy"] for t in trace):
                raise ValueError("零系数改变了贪心选择")
    for mode in ("greedy", "vcd"):
        decisions = [t for r in rows for t in r[mode]["trace"]]
        yield dict(mode=mode, hits=sum(correct(q, r[mode]) for q, r in zip(single, rows)),
                   total=len(decisions), changed=sum(t["chosen"] != t["greedy"] for t in decisions),
                   blocked=sum(t["chosen"] != t["unbounded"] for t in decisions))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--weights")
    args = parser.parse_args()
    if args.measure:
        measure(args.directory, args.weights)
    for row in report(args.directory):
        print(row)


if __name__ == "__main__":
    main()
