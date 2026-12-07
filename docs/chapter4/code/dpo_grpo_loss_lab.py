"""第四章实验：标准库核验 DPO、mDPO 条件图像项与 GRPO 组内相对优势目标。

对应论文：DPO (arXiv:2305.18290)、mDPO (arXiv:2406.11839)、
DeepSeekMath/GRPO (arXiv:2402.03300)、Vision-R1 (arXiv:2503.18013)。

从仓库根运行：python docs/chapter4/code/dpo_grpo_loss_lab.py
"""

from __future__ import annotations

import math


def _log_sigmoid(x: float) -> float:
    return -math.log1p(math.exp(-x)) if x >= 0 else x - math.log1p(math.exp(x))


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def dpo_loss_and_weight(
    pi_w: float,
    pi_l: float,
    ref_w: float,
    ref_l: float,
    beta: float = 0.1,
) -> tuple[float, float, float]:
    """计算单条样本 DPO 损失、隐式奖励裕度与梯度权重 sigma(-margin)。"""
    margin = beta * ((pi_w - ref_w) - (pi_l - ref_l))
    loss = -_log_sigmoid(margin)
    grad_weight = _sigmoid(-margin)
    return loss, margin, grad_weight


def mdpo_loss(
    pi_w_img: float,
    pi_l_img: float,
    pi_w_corrupt: float,
    ref_w_img: float,
    ref_l_img: float,
    ref_w_corrupt: float,
    beta: float = 0.1,
    anchor_delta: float = 0.0,
) -> dict[str, float]:
    """计算 mDPO（文本偏好 + 图像条件偏好 + chosen 奖励锚点）。"""
    text_loss, text_margin, _ = dpo_loss_and_weight(pi_w_img, pi_l_img, ref_w_img, ref_l_img, beta)
    cond_margin = beta * ((pi_w_img - ref_w_img) - (pi_w_corrupt - ref_w_corrupt))
    cond_loss = -_log_sigmoid(cond_margin)
    chosen_reward = beta * (pi_w_img - ref_w_img) - anchor_delta
    anchor_loss = -_log_sigmoid(chosen_reward)
    return {
        "text_dpo_loss": text_loss,
        "text_margin": text_margin,
        "image_cond_loss": cond_loss,
        "image_cond_margin": cond_margin,
        "anchor_loss": anchor_loss,
        "total_loss": text_loss + cond_loss + anchor_loss,
    }


def grpo_group_advantages(rewards: list[float], eps: float = 1e-8) -> list[float]:
    """计算 GRPO 组内相对优势 A_i = (r_i - mean(r)) / (std(r) + eps)。"""
    if len(rewards) < 2:
        raise ValueError("GRPO 同一 prompt 组内至少需要 2 条采样")
    mean_r = sum(rewards) / len(rewards)
    var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
    std_r = math.sqrt(var_r)
    if std_r == 0.0:
        return [0.0] * len(rewards)
    return [(r - mean_r) / (std_r + eps) for r in rewards]


def grpo_kl_penalty(log_pi: float, log_ref: float) -> float:
    """DeepSeekMath/GRPO 采用的 Schulman 无偏非负 KL 近似：r - ln(r) - 1, r=ref/pi。"""
    log_ratio = log_ref - log_pi
    return math.exp(log_ratio) - log_ratio - 1.0


def grpo_surrogate_loss(
    log_pi_new: list[float],
    log_pi_old: list[float],
    log_ref: list[float],
    rewards: list[float],
    *,
    clip_eps: float = 0.2,
    beta_kl: float = 0.04,
) -> tuple[float, list[float]]:
    advs = grpo_group_advantages(rewards)
    terms = []
    for lp_new, lp_old, lr, adv in zip(log_pi_new, log_pi_old, log_ref, advs):
        ratio = math.exp(lp_new - lp_old)
        clipped = min(max(ratio, 1.0 - clip_eps), 1.0 + clip_eps)
        obj = min(ratio * adv, clipped * adv)
        kl = grpo_kl_penalty(lp_new, lr)
        terms.append(-(obj - beta_kl * kl))
    return sum(terms) / len(terms), advs


def main() -> None:
    # 1. DPO：正边际时损失小于 ln(2)，边际越大梯度权重越小
    loss_good, margin_good, w_good = dpo_loss_and_weight(-1.0, -4.0, -2.0, -2.0, beta=0.5)
    loss_bad, margin_bad, w_bad = dpo_loss_and_weight(-4.0, -1.0, -2.0, -2.0, beta=0.5)
    assert margin_good > 0 and loss_good < math.log(2)
    assert margin_bad < 0 and w_bad > w_good

    # 2. mDPO 揭穿“只靠文本偏见、不看图片”的捷径模型
    blind = mdpo_loss(
        pi_w_img=-1.0,
        pi_l_img=-5.0,
        pi_w_corrupt=-1.0,  # 破坏/遮挡图像后，正确回答概率竟毫无变化！
        ref_w_img=-2.0,
        ref_l_img=-2.0,
        ref_w_corrupt=-2.0,
        beta=0.5,
    )
    grounded = mdpo_loss(
        pi_w_img=-1.0,
        pi_l_img=-5.0,
        pi_w_corrupt=-4.0,  # 破坏图像后正确回答概率明显下降
        ref_w_img=-2.0,
        ref_l_img=-2.0,
        ref_w_corrupt=-2.0,
        beta=0.5,
    )
    assert blind["text_dpo_loss"] == grounded["text_dpo_loss"]
    assert math.isclose(blind["image_cond_loss"], math.log(2), rel_tol=1e-9)
    assert grounded["image_cond_loss"] < blind["image_cond_loss"]

    # 3. GRPO 组内优势归一化与无偏 KL 非负性质
    advs = grpo_group_advantages([1.0, 0.0, 1.0, 0.0])
    assert all(math.isclose(a, b, abs_tol=1e-7) for a, b in zip(advs, [1.0, -1.0, 1.0, -1.0]))
    assert grpo_group_advantages([1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0]
    for diff in (-1.5, -0.2, 0.0, 0.3, 1.5):
        assert grpo_kl_penalty(-2.0 + diff, -2.0) >= 0.0
    g_loss, _ = grpo_surrogate_loss(
        [-1.0, -2.0, -1.0, -2.0], [-1.1, -1.9, -1.1, -1.9], [-1.2, -1.8, -1.2, -1.8], [1.0, 0.0, 1.0, 0.0]
    )
    assert math.isfinite(g_loss)

    print(f"DPO: good margin={margin_good:.2f} loss={loss_good:.4f}, weight good/bad={w_good:.3f}/{w_bad:.3f}")
    print(f"mDPO cond_loss: blind={blind['image_cond_loss']:.4f} vs grounded={grounded['image_cond_loss']:.4f}")
    print(f"GRPO advantages([1,0,1,0])={[round(x, 4) for x in advs]}, surrogate loss={g_loss:.4f}")
    print("self-test: PASS (DPO margin/weight, mDPO image-cond vs blind shortcut, GRPO & KL)")


if __name__ == "__main__":
    main()
