"""基础篇 03：手算矩阵反向传播、有限差分检验、精确梯度累积与冻结 vs no_grad 边界。

从仓库根运行：python docs/foundation/code/03_autograd_chain_rule.py
"""

from __future__ import annotations

import math


def matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    if any(len(row) != len(b) for row in a):
        raise ValueError("矩阵乘法内侧维度不匹配")
    cols = list(zip(*b))
    return [[sum(x * y for x, y in zip(row, col)) for col in cols] for row in a]


def transpose(m: list[list[float]]) -> list[list[float]]:
    return [list(col) for col in zip(*m)]


def mse_linear_forward_backward(
    x: list[list[float]],
    w: list[list[float]],
    b: list[float],
    target: list[list[float]],
):
    """计算 Y = X @ W + b 与 L = mean((Y - T)^2)，并返回解析梯度 dL/dX, dL/dW, dL/db。"""
    rows, cols = len(x), len(w[0])
    y_raw = matmul(x, w)
    y = [[y_raw[i][j] + b[j] for j in range(cols)] for i in range(rows)]
    n_elems = rows * cols
    loss = sum((y[i][j] - target[i][j]) ** 2 for i in range(rows) for j in range(cols)) / n_elems
    dy = [[2.0 * (y[i][j] - target[i][j]) / n_elems for j in range(cols)] for i in range(rows)]
    dx = matmul(dy, transpose(w))
    dw = matmul(transpose(x), dy)
    db = [sum(dy[i][j] for i in range(rows)) for j in range(cols)]
    return loss, dx, dw, db


def finite_diff_w(x, w, b, target, eps: float = 1e-6) -> list[list[float]]:
    """用中心差分验证解析矩阵梯度 dL/dW。"""
    grad = [[0.0] * len(w[0]) for _ in range(len(w))]
    for i in range(len(w)):
        for j in range(len(w[0])):
            w_plus = [row[:] for row in w]
            w_minus = [row[:] for row in w]
            w_plus[i][j] += eps
            w_minus[i][j] -= eps
            l_plus, *_ = mse_linear_forward_backward(x, w_plus, b, target)
            l_minus, *_ = mse_linear_forward_backward(x, w_minus, b, target)
            grad[i][j] = (l_plus - l_minus) / (2 * eps)
    return grad


def token_weighted_accumulation_demo():
    """验证变长有效 token 微批次的梯度累积：加权和必须等于联合大图均值，而非简单平均批次均值。"""
    # 批次 A 有 2 个有效 token，损失分别为 [1.0, 3.0]；批次 B 有 6 个有效 token，损失均为 0.5
    tokens_a = [1.0, 3.0]
    tokens_b = [0.5] * 6
    true_global_mean = (sum(tokens_a) + sum(tokens_b)) / (len(tokens_a) + len(tokens_b))
    naive_mean_of_means = ((sum(tokens_a) / len(tokens_a)) + (sum(tokens_b) / len(tokens_b))) / 2.0
    total_tokens = len(tokens_a) + len(tokens_b)
    exact_accum = sum(tokens_a) / total_tokens + sum(tokens_b) / total_tokens
    return true_global_mean, naive_mean_of_means, exact_accum


def frozen_vs_no_grad_demo():
    """标量链 x -> z = x * w_conn -> y = z * w_llm -> L=(y-t)^2，对比冻结 w_llm 与切断计算图。"""
    x, w_conn, w_llm, t = 2.0, 0.5, 3.0, 1.0
    z = x * w_conn
    y = z * w_llm
    dl_dy = 2.0 * (y - t)
    # 情况 1：冻结 w_llm（不更新 w_llm），梯度仍沿计算图回传给 w_conn
    grad_w_conn_frozen_llm = dl_dy * w_llm * x
    # 情况 2：错误地在下游包 no_grad()，相当于在 z -> y 之间插入 stop_gradient，上游梯度归零
    grad_w_conn_no_grad = 0.0
    return grad_w_conn_frozen_llm, grad_w_conn_no_grad


def main() -> None:
    x = [[1.0, 2.0], [3.0, -1.0]]
    w = [[0.5, -0.3, 0.2], [0.1, 0.4, -0.5]]
    b = [0.1, -0.2, 0.05]
    t = [[1.0, 0.0, -1.0], [0.5, 1.5, 0.0]]

    loss, dx, dw, db = mse_linear_forward_backward(x, w, b, t)
    num_dw = finite_diff_w(x, w, b, t)
    max_err = max(abs(dw[i][j] - num_dw[i][j]) for i in range(len(w)) for j in range(len(w[0])))
    assert max_err < 1e-8
    assert len(dx) == 2 and len(dx[0]) == 2
    assert len(db) == 3

    true_mean, naive_mean, exact_accum = token_weighted_accumulation_demo()
    assert not math.isclose(naive_mean, true_mean, rel_tol=1e-3)
    assert math.isclose(exact_accum, true_mean, rel_tol=1e-12)

    g_frozen, g_no_grad = frozen_vs_no_grad_demo()
    assert math.isclose(g_frozen, 24.0)
    assert g_no_grad == 0.0

    print(f"loss: {loss:.6f}, max finite-diff error on dL/dW: {max_err:.2e}")
    print(f"accum exact={exact_accum:.4f} (true={true_mean:.4f}) vs naive={naive_mean:.4f}")
    print(f"grad_w_conn with frozen LLM: {g_frozen:.1f} vs wrapped in no_grad: {g_no_grad:.1f}")
    print("self-test: PASS (matrix chain rule, finite-diff check, accumulation denominator, freeze vs no_grad)")


if __name__ == "__main__":
    main()
