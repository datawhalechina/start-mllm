"""在视觉编码完成后删去部分视觉向量，用正确答案的逐 token 负对数似然做配对比较。"""
import argparse
import json
from pathlib import Path
import random

from page_lab import READER_ID, READER_REV, load_corpus
from read_pages import encode, load_reader

POLICIES = ("full", "even", "odd", "random")
SEED = 2026


def keep_indices(ids, image_id, policy):
    """每幅图独立分配预算，完整保留所有非图像位置，按原位置返回。"""
    if policy not in POLICIES:
        raise ValueError("未知策略")
    rng = random.Random(SEED)
    keep, start = [], 0
    while start < len(ids):
        if ids[start] != image_id:
            keep.append(start)
            start += 1
            continue
        end = start + 1
        while end < len(ids) and ids[end] == image_id:
            end += 1
        length = end - start
        budget = (length + 1) // 2
        if policy == "full":
            keep.extend(range(start, end))
        elif policy == "random":
            keep.extend(sorted(rng.sample(range(start, end), budget)))
        else:
            keep.extend(range(start + int(policy == "odd"), end, 2))
            if policy == "odd" and length % 2:
                keep.append(end - 1)
        start = end
    return keep


def probe(model, processor, batch, reference):
    import torch
    from torch.nn.functional import cross_entropy

    ids = batch.input_ids[0].tolist()
    image_id = model.config.image_token_id
    visual = ids.count(image_id)
    prefix = len(ids)
    if visual == 0:
        raise ValueError("必须至少有一张图")
    labels = processor.tokenizer(reference, add_special_tokens=False, return_tensors="pt").input_ids
    labels = labels.to(model.device)
    n = labels.shape[1]
    if n == 0 or image_id in labels[0].tolist():
        raise ValueError("答案须为非空纯文本")
    # 末尾补前 n-1 个正确答案 token，最后 n 个 logit 依次预测答案的第 1..n 项。
    for key, tail in {
        "input_ids": labels[:, :-1],
        "attention_mask": torch.ones_like(labels[:, :-1]),
        "mm_token_type_ids": torch.zeros_like(labels[:, :-1]),
    }.items():
        batch[key] = torch.cat((batch[key], tail.to(batch[key])), dim=1)

    decoder = model.model.language_model
    captured = {}

    def capture(module, args, kwargs):
        for key in ("inputs_embeds", "attention_mask", "position_ids"):
            captured[key] = kwargs[key]

    hook = decoder.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        original = model(**batch, use_cache=False, logits_to_keep=n).logits
    finally:
        hook.remove()
    embeddings = captured["inputs_embeds"]
    if embeddings.shape[1] != prefix + n - 1 or captured["position_ids"].ndim != 3:
        raise ValueError("框架的视觉位置布局发生变化")
    results = {}
    for policy in POLICIES:
        selected = keep_indices(ids, image_id, policy)
        # 直接切已合并的输入和原三轴位置。不能把保留位置重新从 0 编号。
        indices = torch.tensor(selected + list(range(prefix, prefix+n-1)), device=model.device)
        hidden = decoder(
            inputs_embeds=embeddings.index_select(1, indices),
            attention_mask=captured["attention_mask"].index_select(-1, indices),
            position_ids=captured["position_ids"].index_select(-1, indices),
            use_cache=False,
        ).last_hidden_state
        logits = model.lm_head(hidden[:, -n:])
        if policy == "full":
            torch.testing.assert_close(logits, original, rtol=0, atol=0)
        results[policy] = dict(image_tokens=len(selected) - (prefix - visual),
                               nll=cross_entropy(logits[0].float(), labels[0]).item())
    # 额外的数据诊断。归一化之后把全部像素置零，保留页数、网格、问题和答案前缀。
    neutral = dict(batch)
    neutral["pixel_values"] = torch.zeros_like(batch.pixel_values)
    logits = model(**neutral, use_cache=False, logits_to_keep=n).logits
    return dict(prompt_tokens=prefix, answer_tokens=n, replay_equal=True, policies=results,
                neutral_nll=cross_entropy(logits[0].float(), labels[0]).item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--weights", help="本地同版本权重目录")
    args = parser.parse_args()
    pages, cases = load_corpus(args.directory)
    target = args.directory / "pruning.jsonl"
    if target.exists():
        parser.error("pruning.jsonl 已存在")

    import torch

    model, processor = load_reader(args.weights)
    with target.open("x", encoding="utf-8") as out, torch.inference_mode():
        for q in cases:
            batch = encode(processor, args.directory, pages, q["gold"], q["question"], model.device)
            row = probe(model, processor, batch, q["reference"])
            row.update(id=q["id"], model=READER_ID, revision=READER_REV, seed=SEED,
                       gold=q["gold"], reference=q["reference"],
                       peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 2))
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=out, flush=True)
            print(q["id"], row["policies"], flush=True)


if __name__ == "__main__":
    main()
