"""第十二章配套工具：变长多模态序列长度分桶采样器（Length-Grouped Sampler）与指标日志模板。

解决多卡 DDP/ZeRO 训练时“长图样本拖慢全卡 AllReduce 同步（木桶效应）”问题；纯标准库实现，
可直接集成进 PyTorch DataLoader 的 `batch_sampler` 或离线验证分桶收益。

运行：
    python docs/chapter12/code/length_grouped_sampler.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable


def estimate_sample_tokens(num_visual_tokens: int, text_tokens: int) -> int:
    if num_visual_tokens < 0 or text_tokens <= 0:
        raise ValueError("num_visual_tokens 需 >= 0 且 text_tokens 需 > 0")
    return num_visual_tokens + text_tokens


def build_length_grouped_batches(
    lengths: list[int],
    batch_size: int,
    *,
    megabatch_mult: int = 8,
    seed: int = 42,
) -> list[list[int]]:
    """按 megabatch 局部排序分桶，兼顾序列长度均衡与跨 epoch 随机性。"""
    if batch_size <= 0:
        raise ValueError("batch_size 必须为正整数")
    if not lengths:
        return []
    rng = random.Random(seed)
    indices = list(range(len(lengths)))
    rng.shuffle(indices)

    megabatch_size = max(batch_size, batch_size * max(1, megabatch_mult))
    batches: list[list[int]] = []
    for start in range(0, len(indices), megabatch_size):
        chunk = indices[start : start + megabatch_size]
        chunk.sort(key=lambda idx: lengths[idx], reverse=True)
        for b_start in range(0, len(chunk), batch_size):
            batches.append(chunk[b_start : b_start + batch_size])
    rng.shuffle(batches)
    return batches


def compute_padding_waste_ratio(lengths: list[int], batches: Iterable[list[int]]) -> float:
    """计算按批次 pad 到批内最大长度时的无效填充 token 占比。"""
    total_real = 0
    total_padded = 0
    for batch in batches:
        if not batch:
            continue
        max_len = max(lengths[i] for i in batch)
        total_padded += max_len * len(batch)
        total_real += sum(lengths[i] for i in batch)
    if total_padded == 0:
        return 0.0
    return 1.0 - (total_real / total_padded)


def append_metric_jsonl(log_path: Path, step: int, metrics: dict[str, float]) -> None:
    """极简可复现训练指标日志（不强依赖 wandb / swanlab 时也可离线留痕）。"""
    record = {"step": int(step), **{k: round(float(v), 6) for k, v in metrics.items()}}
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> int:
    # 模拟多模态混合训练集：短文本样本(128) + 标准图(576+128) + 高清切块长图(2304+256)
    lengths = [128] * 16 + [704] * 16 + [2560] * 16
    rng = random.Random(7)
    random_idx = list(range(len(lengths)))
    rng.shuffle(random_idx)
    random_batches = [random_idx[i : i + 4] for i in range(0, len(random_idx), 4)]
    grouped_batches = build_length_grouped_batches(lengths, batch_size=4, megabatch_mult=12, seed=7)

    waste_random = compute_padding_waste_ratio(lengths, random_batches)
    waste_grouped = compute_padding_waste_ratio(lengths, grouped_batches)
    print(f"Random batching padding waste : {waste_random:.1%}")
    print(f"Length-grouped padding waste  : {waste_grouped:.1%}")
    assert waste_grouped < waste_random * 0.35, "分桶采样应显著降低填充浪费"
    print("Length-grouped sampler checks PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
