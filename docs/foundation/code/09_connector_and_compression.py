"""基础篇 09：三种连接与压缩方式对比（MLP、Pixel-Shuffle、Query 重采样与注意力剪枝）。

从仓库根运行：python docs/foundation/code/09_connector_and_compression.py
"""

from __future__ import annotations

import math


def pixel_shuffle_2x2(grid: list[list[list[float]]]) -> tuple[list[list[float]], tuple[int, int]]:
    """InternVL 式空间重排：将 2x2 相邻 patch 拼接到特征维，token 数降为 1/4，维度升为 4 倍。"""
    hp, wp, dv = len(grid), len(grid[0]), len(grid[0][0])
    if hp % 2 != 0 or wp % 2 != 0:
        raise ValueError("2x2 Pixel-Shuffle 要求 patch 网格高和宽均为偶数")
    tokens = []
    for r in range(0, hp, 2):
        for c in range(0, wp, 2):
            merged = (
                grid[r][c]
                + grid[r][c + 1]
                + grid[r + 1][c]
                + grid[r + 1][c + 1]
            )
            assert len(merged) == 4 * dv
            tokens.append(merged)
    return tokens, (hp // 2, wp // 2)


def query_cross_attention(queries: list[list[float]], vis_tokens: list[list[float]]) -> list[list[float]]:
    """BLIP-2 / Perceiver 风格重采样：Q 来自 M 个可学习查询向量，K/V 来自 N 个视觉 token。"""
    n = len(vis_tokens)
    d = len(vis_tokens[0])
    scale = math.sqrt(d)
    out = []
    for q in queries:
        scores = [sum(q[k] * v[k] for k in range(d)) / scale for v in vis_tokens]
        m = max(scores)
        exps = [math.exp(s - m) for s in scores]
        total = sum(exps)
        weights = [e / total for e in exps]
        out.append([sum(weights[i] * vis_tokens[i][k] for i in range(n)) for k in range(d)])
    return out


def fastv_prune(vis_tokens: list[list[float]], attention_scores: list[float], keep_ratio: float) -> list[int]:
    """FastV 思路示意：在浅层后按注意力重要性保留 top-k 视觉位置索引（保持原相对顺序）。"""
    if len(vis_tokens) != len(attention_scores):
        raise ValueError("token 数与注意力分数数必须一致")
    if not 0 < keep_ratio <= 1:
        raise ValueError("keep_ratio 必须在 (0, 1] 内")
    k = max(1, math.floor(len(vis_tokens) * keep_ratio))
    ranked = sorted(range(len(attention_scores)), key=lambda i: attention_scores[i], reverse=True)[:k]
    return sorted(ranked)


def main() -> None:
    # 4x4 patch 网格，每位置 d_v=2，共 16 个视觉 token
    grid = [[[float(r * 4 + c), float(r + c)] for c in range(4)] for r in range(4)]
    flat_tokens = [grid[r][c] for r in range(4) for c in range(4)]

    # 1. 逐 token MLP 保持 N=16 不变
    assert len(flat_tokens) == 16 and len(flat_tokens[0]) == 2

    # 2. Pixel-Shuffle 2x2：N 从 16 压到 4，特征宽从 2 变为 8（总数值总数 32 不丢失）
    shuffled, new_grid = pixel_shuffle_2x2(grid)
    assert new_grid == (2, 2)
    assert len(shuffled) == 4 and len(shuffled[0]) == 8
    assert len(flat_tokens) * len(flat_tokens[0]) == len(shuffled) * len(shuffled[0])

    # 3. 3 个可学习 Query 经交叉注意力压缩到 M=3
    queries = [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]]
    resampled = query_cross_attention(queries, flat_tokens)
    assert len(resampled) == 3 and len(resampled[0]) == 2

    # 4. 推理期视觉剪枝保留前 50% 重要位置
    scores = [0.01] * 12 + [0.40, 0.02, 0.25, 0.30]
    kept = fastv_prune(flat_tokens, scores, keep_ratio=0.5)
    assert len(kept) == 8 and set([12, 14, 15]).issubset(set(kept))

    print(f"token counts: raw/MLP={len(flat_tokens)} -> PixelShuffle={len(shuffled)} (dim {len(shuffled[0])}), Query={len(resampled)}, FastV(50%)={len(kept)}")
    print("FastV kept visual indices:", kept)
    print("self-test: PASS (MLP, Pixel-Shuffle 2x2 conservation, Query cross-attn, FastV pruning)")


if __name__ == "__main__":
    main()
