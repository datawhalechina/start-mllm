"""第十二章实验：经典 VLM 复现配方检查、全球批大小守恒与 ZeRO 静态显存预算。

对应论文：LLaVA-1.5 (arXiv:2310.03744)、ZeRO (arXiv:1910.02054)。
从仓库根运行：python docs/chapter12/code/repro_config_auditor.py
"""

from __future__ import annotations

import json
import math


def global_batch_size(per_device_bs: int, grad_accum: int, world_size: int) -> int:
    if min(per_device_bs, grad_accum, world_size) <= 0:
        raise ValueError("per_device_bs、grad_accum 和 world_size 必须为正整数")
    return per_device_bs * grad_accum * world_size


def estimate_static_memory_gib(num_params_billions: float, *, zero_stage: int, world_size: int) -> dict[str, float]:
    """估算 BF16 混合精度训练的静态显存（单位：二进制 GiB，不含前向激活与碎片）。

    全参 BF16 训练按 16 字节/参数划分：
      - BF16 权重：2 B
      - BF16 梯度：2 B
      - AdamW FP32 主副本 + 一阶矩 m + 二阶矩 v：12 B
    """
    if not math.isfinite(num_params_billions) or num_params_billions <= 0 or world_size <= 0 or zero_stage not in (0, 1, 2, 3):
        raise ValueError("参数规模、world_size 须为正数，zero_stage 须在 0..3")
    # 1B 参数 * 1 byte = 1e9 / 1024^3 GiB ≈ 0.9313 GiB
    scale = num_params_billions * (1e9 / (1024**3))
    w_gib = 2.0 * scale
    g_gib = 2.0 * scale
    opt_gib = 12.0 * scale
    if zero_stage == 1:
        opt_gib /= world_size
    elif zero_stage == 2:
        opt_gib /= world_size
        g_gib /= world_size
    elif zero_stage == 3:
        opt_gib /= world_size
        g_gib /= world_size
        w_gib /= world_size
    return {
        "weights_gib": w_gib,
        "grads_gib": g_gib,
        "optimizer_gib": opt_gib,
        "total_static_gib": w_gib + g_gib + opt_gib,
    }


def audit_llava15_repro(cfg: dict) -> list[str]:
    """对照 LLaVA-1.5 Stage 2 常见复现疏漏，返回核查告警列表。"""
    warnings: list[str] = []
    gbs = global_batch_size(cfg["per_device_bs"], cfg["grad_accum"], cfg["world_size"])
    if gbs != cfg.get("expected_global_bs", 128):
        warnings.append(f"全局批大小 {gbs} 与目标 {cfg.get('expected_global_bs', 128)} 不一致，可能影响学习率/训练步数")
    if cfg.get("vision_feature_layer") != -2:
        warnings.append("LLaVA-1.5 选用视觉塔倒数第二层特征 (layer=-2)，末层容易偏重全局分类对齐")
    if cfg.get("connector_type") != "mlp2x_gelu":
        warnings.append("LLaVA-1.5 把初版线性层改为两层 GELU MLP (mlp2x_gelu)")
    if cfg.get("image_aspect_ratio") == "square" and cfg.get("task") in ("docvqa", "ocrbench"):
        warnings.append("直接方形拉伸会在文档/OCR 任务中破坏纵横比与小字可读性")
    if "available_gib" in cfg:
        budget = cfg["available_gib"]
        if type(budget) not in (int, float) or not math.isfinite(budget) or budget <= 0:
            raise ValueError("available_gib 必须为正的有限数")
        if "num_params_billions" not in cfg or "zero_stage" not in cfg:
            raise ValueError("估算静态显存还需 num_params_billions 和 zero_stage")
        static = estimate_static_memory_gib(
            cfg["num_params_billions"], zero_stage=cfg["zero_stage"], world_size=cfg["world_size"]
        )["total_static_gib"]
        if static > budget:
            warnings.append(f"每卡静态显存 {static:.2f} GiB 已超过可用 {budget:g} GiB，尚未计入激活与碎片")
    return warnings


def main() -> None:
    # 1. 全局批大小守恒：8 卡 * per_bs=16 * accum=1 == 4 卡 * per_bs=8 * accum=4 == 128
    assert global_batch_size(16, 1, 8) == global_batch_size(8, 4, 4) == 128

    # 2. 7B 模型静态显存随 ZeRO stage 递减
    s0 = estimate_static_memory_gib(7.0, zero_stage=0, world_size=8)["total_static_gib"]
    s1 = estimate_static_memory_gib(7.0, zero_stage=1, world_size=8)["total_static_gib"]
    s2 = estimate_static_memory_gib(7.0, zero_stage=2, world_size=8)["total_static_gib"]
    s3 = estimate_static_memory_gib(7.0, zero_stage=3, world_size=8)["total_static_gib"]
    assert s0 > s1 > s2 > s3
    assert s2 < 30.0  # 8 卡 ZeRO-2 单卡静态显存约 24.4 GiB

    # 3. 配方审计捕获典型复现错误，正确配置返回空告警
    bad = {"per_device_bs": 4, "grad_accum": 2, "world_size": 4, "vision_feature_layer": -1, "connector_type": "linear"}
    good = {"per_device_bs": 8, "grad_accum": 4, "world_size": 4, "vision_feature_layer": -2, "connector_type": "mlp2x_gelu"}
    assert len(audit_llava15_repro(bad)) == 3
    assert audit_llava15_repro(good) == []

    print(f"7B 8-GPU static GiB: ZeRO-0={s0:.1f}, ZeRO-1={s1:.1f}, ZeRO-2={s2:.1f}, ZeRO-3={s3:.1f}")
    print("repro audit good cfg warnings:", json.dumps(audit_llava15_repro(good)))
    limited = dict(good, num_params_billions=7, zero_stage=2, available_gib=24)
    print("7B 4-GPU ZeRO-2:", *audit_llava15_repro(limited))
    print("self-test: PASS (global BS conservation, ZeRO memory model, LLaVA-1.5 repro audit)")


if __name__ == "__main__":
    main()
