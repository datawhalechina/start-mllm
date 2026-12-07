"""基础篇 06：现代 Transformer 核心组件手写校验（RMSNorm、RoPE、GQA、SwiGLU）。

用纯标准库对照现代 LLaMA / Qwen 系列解码器积木，验证数学性质与 KV cache 开销。
从仓库根运行：python docs/foundation/code/06_modern_transformer_blocks.py
"""

from __future__ import annotations

import math


def layer_norm(vec: list[float], eps: float = 1e-6) -> list[float]:
    mean = sum(vec) / len(vec)
    var = sum((x - mean) ** 2 for x in vec) / len(vec)
    denom = math.sqrt(var + eps)
    return [(x - mean) / denom for x in vec]


def rms_norm(vec: list[float], eps: float = 1e-6) -> list[float]:
    rms = math.sqrt(sum(x * x for x in vec) / len(vec) + eps)
    return [x / rms for x in vec]


def apply_rope(vec: list[float], pos: int, base: float = 10000.0) -> list[float]:
    """按成对维度 (2i, 2i+1) 执行二维旋转位置编码；长度必须为偶数。"""
    d = len(vec)
    if d % 2 != 0:
        raise ValueError("RoPE 要求向量维度为偶数")
    out = [0.0] * d
    for i in range(0, d, 2):
        theta = pos / (base ** (i / d))
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        x0, x1 = vec[i], vec[i + 1]
        out[i] = x0 * cos_t - x1 * sin_t
        out[i + 1] = x0 * sin_t + x1 * cos_t
    return out


def dot(u: list[float], v: list[float]) -> float:
    return sum(a * b for a, b in zip(u, v))


def softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


def grouped_query_attention(
    q_heads: list[list[list[float]]],
    k_heads: list[list[list[float]]],
    v_heads: list[list[list[float]]],
):
    """统一 MHA / GQA / MQA：q_heads [H_q, T, d_h]，k/v_heads [H_kv, T, d_h]。"""
    h_q = len(q_heads)
    h_kv = len(k_heads)
    if h_q % h_kv != 0:
        raise ValueError("H_q 必须能被 H_kv 整除")
    group_size = h_q // h_kv
    seq_len = len(q_heads[0])
    d_head = len(q_heads[0][0])
    scale = math.sqrt(d_head)
    outputs = []
    for h in range(h_q):
        kv_idx = h // group_size
        q_h, k_h, v_h = q_heads[h], k_heads[kv_idx], v_heads[kv_idx]
        head_out = []
        for i in range(seq_len):
            scores = [dot(q_h[i], k_h[j]) / scale if j <= i else -math.inf for j in range(seq_len)]
            weights = softmax(scores)
            agg = [sum(weights[j] * v_h[j][d] for j in range(seq_len)) for d in range(d_head)]
            head_out.append(agg)
        outputs.append(head_out)
    kv_cache_elements = 2 * h_kv * seq_len * d_head
    return outputs, kv_cache_elements


def swiglu_ffn(x: list[float], w_gate: list[list[float]], w_up: list[list[float]], w_down: list[list[float]]) -> list[float]:
    """SwiGLU(x) = (SiLU(x W_gate) * (x W_up)) W_down。"""
    d_in = len(x)
    d_ff = len(w_gate[0])
    d_out = len(w_down[0])
    hidden = []
    for j in range(d_ff):
        g = sum(x[i] * w_gate[i][j] for i in range(d_in))
        u = sum(x[i] * w_up[i][j] for i in range(d_in))
        silu_g = g / (1.0 + math.exp(-g))
        hidden.append(silu_g * u)
    return [sum(hidden[j] * w_down[j][k] for j in range(d_ff)) for k in range(d_out)]


def main() -> None:
    # 1. LayerNorm 平移不变，RMSNorm 只对正数尺度不变（不减去均值）
    v = [1.0, 2.0, 3.0]
    v_shifted = [x + 10.0 for x in v]
    assert all(math.isclose(a, b, abs_tol=1e-5) for a, b in zip(layer_norm(v), layer_norm(v_shifted)))
    assert not math.isclose(rms_norm(v)[0], rms_norm(v_shifted)[0], abs_tol=1e-2)
    assert all(math.isclose(a, b, abs_tol=1e-6) for a, b in zip(rms_norm(v), rms_norm([3.0 * x for x in v])))

    # 2. RoPE 相对位置性质：<RoPE(q, m), RoPE(k, n)> 只取决于 (m - n)
    q = [0.6, -0.8, 1.2, 0.4]
    k = [-0.3, 0.9, 0.5, -0.7]
    d_3_1 = dot(apply_rope(q, 3), apply_rope(k, 1))
    d_10_8 = dot(apply_rope(q, 10), apply_rope(k, 8))
    d_3_2 = dot(apply_rope(q, 3), apply_rope(k, 2))
    assert math.isclose(d_3_1, d_10_8, rel_tol=1e-12)
    assert not math.isclose(d_3_1, d_3_2, rel_tol=1e-3)

    # 3. GQA vs MHA KV cache 大小对比（H_q=4, H_kv=2 vs H_kv=4）
    qh = [[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]] for _ in range(4)]
    kh_mha = [[[0.5, 0.5], [1.0, 0.0], [0.0, 1.0]] for _ in range(4)]
    kh_gqa = kh_mha[:2]
    _, cache_mha = grouped_query_attention(qh, kh_mha, kh_mha)
    out_gqa, cache_gqa = grouped_query_attention(qh, kh_gqa, kh_gqa)
    assert cache_gqa * 2 == cache_mha
    assert len(out_gqa) == 4 and len(out_gqa[0]) == 3

    # 4. SwiGLU 计算与参数量统计（3 * d * d_ff）
    d, d_ff = 2, 3
    w_gate = [[0.5, -0.2, 0.1], [0.3, 0.4, -0.5]]
    w_up = [[0.2, 0.1, -0.3], [-0.4, 0.5, 0.2]]
    w_down = [[0.1, 0.2], [-0.3, 0.4], [0.5, -0.1]]
    swi_out = swiglu_ffn([1.0, -0.5], w_gate, w_up, w_down)
    assert len(swi_out) == d
    assert len(w_gate) * len(w_gate[0]) + len(w_up) * len(w_up[0]) + len(w_down) * len(w_down[0]) == 3 * d * d_ff

    print(f"RoPE relative invariance: <q@3, k@1>={d_3_1:.6f} == <q@10, k@8>={d_10_8:.6f}")
    print(f"KV cache elements (T=3, d_h=2): MHA={cache_mha}, GQA(H_kv=2)={cache_gqa}")
    print("SwiGLU output:", [round(x, 6) for x in swi_out])
    print("self-test: PASS (LayerNorm vs RMSNorm, RoPE invariance, GQA KV ratio, SwiGLU)")


if __name__ == "__main__":
    main()
