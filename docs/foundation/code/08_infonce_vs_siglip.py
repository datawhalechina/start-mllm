"""基础篇 08：对比 CLIP 对称 InfoNCE 与 SigLIP 逐对 Sigmoid 损失及梯度通信差异。

从仓库根运行：python docs/foundation/code/08_infonce_vs_siglip.py
"""

from __future__ import annotations

import math


def l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        raise ValueError("零向量不能 L2 归一化")
    return [x / norm for x in vec]


def infonce_loss_and_grad(sim: list[list[float]], tau: float):
    """计算对称 InfoNCE 损失及对相似度矩阵 S 的解析梯度 dL/dS。"""
    bsz = len(sim)
    logits = [[sim[i][j] / tau for j in range(bsz)] for i in range(bsz)]

    def row_softmax(row):
        m = max(row)
        exps = [math.exp(x - m) for x in row]
        s = sum(exps)
        return [e / s for e in exps]

    p_i2t = [row_softmax(row) for row in logits]
    p_t2i = [row_softmax([logits[i][j] for i in range(bsz)]) for j in range(bsz)]
    loss_i = -sum(math.log(p_i2t[i][i]) for i in range(bsz)) / bsz
    loss_t = -sum(math.log(p_t2i[j][j]) for j in range(bsz)) / bsz
    loss = 0.5 * (loss_i + loss_t)

    grad_s = [[0.0] * bsz for _ in range(bsz)]
    for i in range(bsz):
        for j in range(bsz):
            target = 1.0 if i == j else 0.0
            d_logit_i = (p_i2t[i][j] - target) / bsz
            d_logit_t = (p_t2i[j][i] - target) / bsz
            grad_s[i][j] = 0.5 * (d_logit_i + d_logit_t) / tau
    return loss, grad_s


def siglip_loss_and_grad(sim: list[list[float]], scale: float = 10.0, bias: float = -10.0):
    """SigLIP (Zhai et al., 2023): 每对独立二分类，不跨样本做 softmax 全局归一化。"""
    bsz = len(sim)
    total = 0.0
    grad_s = [[0.0] * bsz for _ in range(bsz)]
    n_pairs = bsz * bsz
    for i in range(bsz):
        for j in range(bsz):
            y = 1.0 if i == j else -1.0
            z = scale * sim[i][j] + bias
            # softplus(-y * z) = ln(1 + exp(-y * z))，数值稳定写法
            yz = y * z
            loss_ij = math.log1p(math.exp(-yz)) if yz >= 0 else (-yz + math.log1p(math.exp(yz)))
            total += loss_ij
            # d/dz softplus(-y*z) = -y * sigmoid(-y*z)
            prob_wrong = 1.0 / (1.0 + math.exp(yz)) if yz >= 0 else math.exp(yz) / (1.0 + math.exp(yz))
            grad_s[i][j] = (-y * prob_wrong * scale) / n_pairs
    return total / n_pairs, grad_s


def main() -> None:
    imgs = [l2_normalize([1.0, 0.0]), l2_normalize([0.0, 1.0])]
    txts = [l2_normalize([1.0, 0.0]), l2_normalize([0.6, 0.8])]
    sim = [[sum(a * b for a, b in zip(u, v)) for v in txts] for u in imgs]

    l_nce, g_nce = infonce_loss_and_grad(sim, tau=0.5)
    l_sig, g_sig = siglip_loss_and_grad(sim, scale=4.0, bias=-2.0)

    # InfoNCE 把一个大矩阵改成两批之间只改变某一个负样本相似度时，正样本梯度也会跟着变（分母耦合）
    sim_alt = [row[:] for row in sim]
    sim_alt[0][1] = 0.9  # 仅增强第 (0,1) 负对，正对 sim[0][0]=1.0 没变
    _, g_nce_alt = infonce_loss_and_grad(sim_alt, tau=0.5)
    _, g_sig_alt = siglip_loss_and_grad(sim_alt, scale=4.0, bias=-2.0)

    assert abs(g_nce[0][0]) < abs(g_nce_alt[0][0])  # InfoNCE 正对梯度受负候选扰动
    assert math.isclose(g_sig[0][0], g_sig_alt[0][0], rel_tol=1e-12)  # SigLIP 逐对独立，无需跨节点 softmax 分母同步

    print(f"InfoNCE loss: {l_nce:.4f}, grad[0,0]: {g_nce[0][0]:.4f} -> after neg bump: {g_nce_alt[0][0]:.4f}")
    print(f"SigLIP  loss: {l_sig:.4f}, grad[0,0]: {g_sig[0][0]:.4f} -> after neg bump: {g_sig_alt[0][0]:.4f}")
    print("self-test: PASS (InfoNCE global coupling vs SigLIP pairwise independence)")


if __name__ == "__main__":
    main()
