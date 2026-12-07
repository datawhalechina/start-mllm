"""基础篇 02：用标准库验证轴归约、广播陷阱、通道换轴与低秩 SVD 近似。

从仓库根运行：python docs/foundation/code/02_array_broadcast_svd.py
"""

from __future__ import annotations

import math


def sum_axis(matrix: list[list[float]], axis: int, *, keepdims: bool = False):
    """沿指定轴求和；对照 NumPy axis=0 / axis=1 / keepdims=True 语义。"""
    if not matrix or not matrix[0]:
        raise ValueError("矩阵不能为空")
    rows, cols = len(matrix), len(matrix[0])
    if any(len(r) != cols for r in matrix):
        raise ValueError("矩阵各行必须等长")
    if axis == 0:
        reduced = [sum(matrix[i][j] for i in range(rows)) for j in range(cols)]
        return [reduced] if keepdims else reduced
    if axis == 1:
        reduced = [sum(row) for row in matrix]
        return [[v] for v in reduced] if keepdims else reduced
    raise ValueError(f"二维示例只支持 axis=0 或 axis=1，收到 {axis}")


def broadcast_shape(shape_a: tuple[int, ...], shape_b: tuple[int, ...]) -> tuple[int, ...]:
    """按右对齐广播规则推导输出形状；不兼容时抛出 ValueError。"""
    ndim = max(len(shape_a), len(shape_b))
    a = (1,) * (ndim - len(shape_a)) + shape_a
    b = (1,) * (ndim - len(shape_b)) + shape_b
    out = []
    for da, db in zip(a, b):
        if da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            raise ValueError(f"形状 {shape_a} 与 {shape_b} 在长度为 {da} 和 {db} 的轴上不兼容")
    return tuple(out)


def sub_broadcast_2d(a: list[list[float]], b) -> list[list[float]]:
    """演示 [B,1] 减去 [B] 会隐式广播成 [B,B] 的常见 Bug。"""
    shape_a = (len(a), len(a[0]))
    if isinstance(b[0], list):
        shape_b = (len(b), len(b[0]))
        out_rows, out_cols = broadcast_shape(shape_a, shape_b)
        return [
            [a[i % shape_a[0]][j % shape_a[1]] - b[i % shape_b[0]][j % shape_b[1]] for j in range(out_cols)]
            for i in range(out_rows)
        ]
    shape_b = (len(b),)
    out_rows, out_cols = broadcast_shape(shape_a, shape_b)
    return [
        [a[i % shape_a[0]][j % shape_a[1]] - b[j % shape_b[0]] for j in range(out_cols)]
        for i in range(out_rows)
    ]


def hwc_to_chw(image_hwc: list[list[list[float]]]) -> list[list[list[float]]]:
    """把 [H,W,C] 按轴含义重排为 [C,H,W]；绝不是把元素展平后硬切 reshape。"""
    h, w, c = len(image_hwc), len(image_hwc[0]), len(image_hwc[0][0])
    return [[[image_hwc[i][j][k] for j in range(w)] for i in range(h)] for k in range(c)]


def wrong_reshape_hwc_to_chw(image_hwc: list[list[list[float]]]) -> list[list[list[float]]]:
    """反例：直接按内存顺序 reshape(C,H,W) 会打乱像素与通道归属。"""
    h, w, c = len(image_hwc), len(image_hwc[0]), len(image_hwc[0][0])
    flat = [v for row in image_hwc for px in row for v in px]
    idx = 0
    out = []
    for _ in range(c):
        plane = []
        for _ in range(h):
            plane.append(flat[idx:idx + w])
            idx += w
        out.append(plane)
    return out


def svd_2x2_low_rank_demo():
    """用 2x2 对称/一般矩阵的解析奇异值分解验证低秩重构与 Frobenius 误差。"""
    # A = U @ diag(s1, s2) @ V^T，其中 A 为秩 2 矩阵 [[3, 0], [0, 1]] 旋转后的形式
    # 构造 A = [[1.8, 1.6], [1.6, 1.8]]，特征值为 3.4 与 0.2（正定对称，U=V）
    a = [[1.8, 1.6], [1.6, 1.8]]
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    u1 = [inv_sqrt2, inv_sqrt2]
    u2 = [inv_sqrt2, -inv_sqrt2]
    s1, s2 = 3.4, 0.2
    rank1 = [[s1 * u1[i] * u1[j] for j in range(2)] for i in range(2)]
    rank2 = [[s1 * u1[i] * u1[j] + s2 * u2[i] * u2[j] for j in range(2)] for i in range(2)]
    err1 = math.sqrt(sum((a[i][j] - rank1[i][j]) ** 2 for i in range(2) for j in range(2)))
    err2 = math.sqrt(sum((a[i][j] - rank2[i][j]) ** 2 for i in range(2) for j in range(2)))
    return a, rank1, rank2, err1, err2


def main() -> None:
    x = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    assert sum_axis(x, axis=0) == [5.0, 7.0, 9.0]
    assert sum_axis(x, axis=1) == [6.0, 15.0]
    assert sum_axis(x, axis=1, keepdims=True) == [[6.0], [15.0]]

    # 广播规则与 [B,1] - [B] -> [B,B] 陷阱
    assert broadcast_shape((2, 4, 3), (3,)) == (2, 4, 3)
    assert broadcast_shape((3, 1), (3,)) == (3, 3)
    pred = [[1.0], [2.0], [3.0]]
    target_1d = [1.0, 2.0, 3.0]
    wrong_diff = sub_broadcast_2d(pred, target_1d)
    assert len(wrong_diff) == 3 and len(wrong_diff[0]) == 3  # 静默膨胀为 3x3！
    right_diff = sub_broadcast_2d(pred, [[1.0], [2.0], [3.0]])
    assert right_diff == [[0.0], [0.0], [0.0]]

    # [H,W,C] -> [C,H,W] 换轴 vs 错误 reshape
    img = [
        [[10, 20, 30], [11, 21, 31]],
        [[12, 22, 32], [13, 23, 33]],
    ]
    chw = hwc_to_chw(img)
    wrong_chw = wrong_reshape_hwc_to_chw(img)
    assert chw[0] == [[10, 11], [12, 13]]  # 第 0 通道（例如 R）全归位
    assert wrong_chw[0] == [[10, 20], [30, 11]]  # 通道与空间彻底混杂

    # 奇异值低秩近似与 Frobenius 误差
    _, _, _, err1, err2 = svd_2x2_low_rank_demo()
    assert math.isclose(err1, 0.2, rel_tol=1e-9)  # Eckart-Young 定理：截断误差等于被舍弃的 sigma_2
    assert err2 < 1e-12

    print("sum axis=0:", sum_axis(x, 0))
    print("wrong broadcast shape ([3,1]-[3]):", (len(wrong_diff), len(wrong_diff[0])))
    print("R channel via permute:", chw[0], "vs wrong reshape:", wrong_chw[0])
    print(f"SVD rank-1 error: {err1:.6f} (equals sigma_2=0.2), rank-2 error: {err2:.2e}")
    print("self-test: PASS (axis reduction, broadcast trap, permute vs reshape, low-rank SVD)")


if __name__ == "__main__":
    main()
