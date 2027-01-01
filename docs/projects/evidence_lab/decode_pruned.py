"""让删减后的视觉序列真正参与自回归生成，核对首步与解码时的缓存长度。"""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median
from time import perf_counter

from page_lab import load_corpus, read_image
from prune import POLICIES, keep_indices
from read_pages import load_reader, messages, prepare_batch
from score import correct

LIMIT = 24


def decode(model, processor, request, policy):
    """单条无填充。只在第一次前向切片，后续沿用原始的绝对位置和缩短后的缓存。"""
    import torch

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    batch = prepare_batch(processor, request, model.device)
    ids = batch.input_ids[0].tolist()
    selected = keep_indices(ids, model.config.image_token_id, policy)
    positions = model._prepare_position_ids_for_generation(batch.input_ids, dict(batch))
    if positions.shape != (4, 1, len(ids)) or selected[-1] != len(ids) - 1:
        raise RuntimeError("请检查位置参数与提示词末尾")
    index = torch.tensor(selected, device=model.device)

    def shorten(module, args, kwargs):
        kwargs["inputs_embeds"] = kwargs["inputs_embeds"].index_select(1, index)
        kwargs["position_ids"] = kwargs["position_ids"].index_select(-1, index)
        kwargs["attention_mask"] = kwargs["attention_mask"].index_select(-1, index)
        return args, kwargs

    decoder = model.model.language_model
    hook = decoder.register_forward_pre_hook(shorten, with_kwargs=True)
    try:
        out = model(**batch, position_ids=positions, use_cache=True, logits_to_keep=1)
    finally:
        hook.remove()
    cache = out.past_key_values
    if cache.get_seq_length() != len(selected):
        raise RuntimeError("实际 KV 长度和所选位置不一致")
    token = out.logits[:, -1].argmax(-1, keepdim=True)
    result = [token.item()]
    first = perf_counter()
    eos = model.generation_config.eos_token_id
    stops = eos if isinstance(eos, list) else [eos]
    while len(result) < LIMIT and result[-1] not in stops:
        out = model(input_ids=token, position_ids=positions[..., -1:] + len(result),
                    past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        token = out.logits[:, -1].argmax(-1, keepdim=True)
        result.append(token.item())
    torch.cuda.synchronize()
    end = perf_counter()
    if cache.get_seq_length() != len(selected) + len(result) - 1:
        raise RuntimeError("解码时 KV 长度异常")
    return dict(text=processor.decode(result, skip_special_tokens=True), finished=result[-1] in stops,
                generated=len(result), prefix=len(selected), final_cache=cache.get_seq_length(),
                first_ms=round(1000 * (first - start), 3), total_ms=round(1000 * (end - start), 3),
                peak_mib=round(torch.cuda.max_memory_allocated() / 2**20, 2))


def measure(root, weights):
    import torch

    pages, cases = load_corpus(root)
    model, processor = load_reader(weights)
    with (root / "decode.jsonl").open("x", encoding="utf-8") as file, torch.inference_mode():
        for view in ("thumbnail", "full"):
            for i, q in enumerate(cases):
                if view == "full" and len(q["gold"]) != 1:
                    continue
                sources = [(k, read_image(root, pages, k, full=view == "full"), None) for k in q["gold"]]
                request = messages(q["question"], sources)
                if i == 0:
                    for policy in ("full", "even"):
                        decode(model, processor, request, policy)
                # 轮换首个策略，避免总是由同一组承担新尺寸的初始化开销。
                shift = i % len(POLICIES)
                order = POLICIES[shift:] + POLICIES[:shift]
                outputs = {k: decode(model, processor, request, k) for k in order}
                row = dict(id=q["id"], view=view, outputs=outputs)
                print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=file, flush=True)
                print(view, q["id"], {k: v["text"].strip() for k, v in outputs.items()}, flush=True)


def report(root):
    _, cases = load_corpus(root)
    rows = [json.loads(line) for line in (root / "decode.jsonl").read_text("utf-8").splitlines()]
    if len(rows) != 36:
        raise ValueError("需要 20 个缩略图条件与 16 个原图条件")

    def load(name):
        return {r["id"]: r for r in map(json.loads, (root / name).read_text("utf-8").splitlines())}

    answers, tiles = load("answers.jsonl"), load("tiles.jsonl")
    for view in ("thumbnail", "full"):
        qs = [q for q in cases if view == "thumbnail" or len(q["gold"]) == 1]
        by_id = {row["id"]: row["outputs"] for row in rows if row["view"] == view}
        if set(by_id) != {q["id"] for q in qs}:
            raise ValueError("题目集合不完整")
        for q in qs:
            key = q["id"]
            baseline = (answers[key]["outputs"][",".join(q["gold"])] if view == "thumbnail"
                        else tiles[key]["outputs"]["full"])
            current = by_id[key]
            if set(current) != set(POLICIES):
                raise ValueError("策略不完整")
            for name, output in current.items():
                n = baseline["prompt_tokens"] - (0 if name == "full" else baseline["image_tokens"] // 2)
                if (output["prefix"] != n or output["final_cache"] != n + output["generated"] - 1
                        or not 1 <= output["generated"] <= LIMIT
                        or not 0 < output["first_ms"] <= output["total_ms"] < float("inf")
                        or not isfinite(output["peak_mib"]) or output["peak_mib"] <= 0):
                    raise ValueError(f"{key} 缓存或计时异常")
            if any(current["full"][k] != baseline[k] for k in ("text", "finished")):
                raise ValueError(f"{key} 全量自由生成与原生 generate 不一致")
        for name in POLICIES:
            values = [by_id[q["id"]][name] for q in qs]
            yield dict(view=view, policy=name, n=len(qs),
                       hits=sum(correct(q, v) for q, v in zip(qs, values)),
                       first_ms=round(median(v["first_ms"] for v in values), 1),
                       total_ms=round(median(v["total_ms"] for v in values), 1),
                       peak_mib=max(v["peak_mib"] for v in values),
                       queries_per_s=round(1000 * len(qs) / sum(v["total_ms"] for v in values), 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--weights")
    parser.add_argument("--measure", action="store_true")
    args = parser.parse_args()
    if args.measure:
        measure(args.directory, args.weights)
    for summary in report(args.directory):
        print(summary)


if __name__ == "__main__":
    main()
