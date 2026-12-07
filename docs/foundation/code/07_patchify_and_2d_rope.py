"""基础篇 07：图像不重叠切块、动态宽高比 2D 网格坐标与分辨率开销统计。

从仓库根运行：python docs/foundation/code/07_patchify_and_2d_rope.py
"""

from __future__ import annotations


def patchify_bchw(image_chw: list[list[list[float]]], patch_size: int) -> tuple[list[list[float]], tuple[int, int]]:
    """把 [C,H,W] 图像切成 N=(H/P)*(W/P) 个长度为 C*P*P 的 patch 向量。"""
    c = len(image_chw)
    h = len(image_chw[0])
    w = len(image_chw[0][0])
    if h % patch_size != 0 or w % patch_size != 0:
        raise ValueError(f"图像尺寸 ({h},{w}) 不能被 patch_size={patch_size} 整除；须先缩放或补边")
    hp, wp = h // patch_size, w // patch_size
    patches = []
    for r in range(hp):
        for col in range(wp):
            vec = [
                image_chw[ch][r * patch_size + dy][col * patch_size + dx]
                for ch in range(c)
                for dy in range(patch_size)
                for dx in range(patch_size)
            ]
            patches.append(vec)
    return patches, (hp, wp)


def build_2d_grid_positions(h_patches: int, w_patches: int) -> list[tuple[int, int]]:
    """生成对应 NaViT / Qwen2-VL 2D 位置编码的 (row_id, col_id) 网格坐标。"""
    return [(r, c) for r in range(h_patches) for c in range(w_patches)]


def resolution_budget(height: int, width: int, patch_size: int) -> tuple[int, int]:
    n = (height // patch_size) * (width // patch_size)
    return n, n * n


def main() -> None:
    # 对比相同 patch 总数但不同宽高比（横图 28x84 vs 竖图 84x28，patch=14）
    # 1D 位置编码都会编号 0..11；2D 坐标能区分 (2行x6列) 与 (6行x2列)
    img_wide = [[[1.0] * 84 for _ in range(28)] for _ in range(3)]
    img_tall = [[[1.0] * 28 for _ in range(84)] for _ in range(3)]
    p_wide, grid_wide = patchify_bchw(img_wide, 14)
    p_tall, grid_tall = patchify_bchw(img_tall, 14)
    assert len(p_wide) == len(p_tall) == 12
    assert len(p_wide[0]) == 3 * 14 * 14 == 588
    pos_wide = build_2d_grid_positions(*grid_wide)
    pos_tall = build_2d_grid_positions(*grid_tall)
    assert pos_wide != pos_tall
    assert pos_wide[-1] == (1, 5) and pos_tall[-1] == (5, 1)

    # 非整除拒绝反例
    bad_img = [[[0.0] * 30 for _ in range(28)] for _ in range(3)]
    try:
        patchify_bchw(bad_img, 14)
    except ValueError:
        pass
    else:
        raise AssertionError("应当拒绝不能整除的图像尺寸")

    n_224, attn_224 = resolution_budget(224, 224, 16)
    n_448, attn_448 = resolution_budget(448, 448, 16)
    assert n_448 == 4 * n_224 and attn_448 == 16 * attn_224

    print("wide grid:", grid_wide, "last 2D coord:", pos_wide[-1])
    print("tall grid:", grid_tall, "last 2D coord:", pos_tall[-1])
    print(f"224->448 (P=16): patches {n_224}->{n_448} (x4), attention matrix {attn_224}->{attn_448} (x16)")
    print("self-test: PASS (BCHW patchify, 2D aspect-ratio coords, non-divisible guard, scaling budget)")


if __name__ == "__main__":
    main()
