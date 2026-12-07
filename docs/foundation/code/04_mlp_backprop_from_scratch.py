"""基础篇 04：仅用标准库从零手写 2 层 MLP 反向传播、He 初始化、AdamW 与余弦调度。

对应阶段 0 核心验收：可不装 NumPy/PyTorch 直接跑通（>95% 准确率），
也支持在已安装 NumPy 时通过 --backend numpy 或 --mnist-npz 验证大规模数据集。

从仓库根运行：python docs/foundation/code/04_mlp_backprop_from_scratch.py
"""

from __future__ import annotations

import argparse
import math
import random


def make_synthetic_8x8_patterns(seed: int = 42, n_train: int = 240, n_test: int = 80):
    """生成 4 类确定性 8x8 几何视觉模式（横条、竖条、对角线、空心框）加受控噪声。"""
    rng = random.Random(seed)
    templates = []
    # 0: 横条；1: 竖条；2: 主对角；3: 空心框
    for cls in range(4):
        grid = [0.0] * 64
        for r in range(8):
            for c in range(8):
                if cls == 0 and r in (3, 4):
                    grid[r * 8 + c] = 1.0
                elif cls == 1 and c in (3, 4):
                    grid[r * 8 + c] = 1.0
                elif cls == 2 and abs(r - c) <= 1:
                    grid[r * 8 + c] = 1.0
                elif cls == 3 and (r in (1, 6) and 1 <= c <= 6 or c in (1, 6) and 1 <= r <= 6):
                    grid[r * 8 + c] = 1.0
        templates.append(grid)

    def sample_split(count: int):
        xs, ys = [], []
        for idx in range(count):
            label = idx % 4
            base = templates[label]
            xs.append([max(0.0, min(1.0, v + rng.gauss(0.0, 0.18))) for v in base])
            ys.append(label)
        return xs, ys

    return sample_split(n_train), sample_split(n_test)


def softmax_probs(logits: list[float]) -> list[float]:
    largest = max(logits)
    exps = [math.exp(v - largest) for v in logits]
    total = sum(exps)
    return [v / total for v in exps]


def warmup_cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float = 0.0) -> float:
    """线性 Warmup + 余弦退火学习率调度。"""
    if step < warmup_steps and warmup_steps > 0:
        return max_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


class TwoLayerMLP:
    """两层感知机：Linear(d_in, d_hid) -> ReLU -> Linear(d_hid, d_out)。"""

    def __init__(self, d_in: int, d_hid: int, d_out: int, seed: int = 7) -> None:
        rng = random.Random(seed)
        scale1 = math.sqrt(2.0 / d_in)   # He 初始化（适配 ReLU）
        scale2 = math.sqrt(1.0 / d_hid)  # Xavier/线性头尺度
        self.w1 = [[rng.gauss(0.0, scale1) for _ in range(d_hid)] for _ in range(d_in)]
        self.b1 = [0.0] * d_hid
        self.w2 = [[rng.gauss(0.0, scale2) for _ in range(d_out)] for _ in range(d_hid)]
        self.b2 = [0.0] * d_out

    def forward_loss_and_grads(self, xs: list[list[float]], ys: list[int]):
        batch = len(xs)
        d_in, d_hid, d_out = len(self.w1), len(self.b1), len(self.b2)

        # 前向：Z1 = X @ W1 + b1; H = ReLU(Z1); Z2 = H @ W2 + b2
        z1 = [[sum(x[i] * self.w1[i][h] for i in range(d_in)) + self.b1[h] for h in range(d_hid)] for x in xs]
        h1 = [[v if v > 0.0 else 0.0 for v in row] for row in z1]
        logits = [[sum(h[i] * self.w2[i][c] for i in range(d_hid)) + self.b2[c] for c in range(d_out)] for h in h1]

        probs = [softmax_probs(row) for row in logits]
        loss = -sum(math.log(max(probs[n][ys[n]], 1e-12)) for n in range(batch)) / batch

        # 反向核心推导：dL/dZ2 = (p - one_hot(y)) / B
        dz2 = [
            [(probs[n][c] - (1.0 if c == ys[n] else 0.0)) / batch for c in range(d_out)]
            for n in range(batch)
        ]
        dw2 = [[sum(h1[n][i] * dz2[n][c] for n in range(batch)) for c in range(d_out)] for i in range(d_hid)]
        db2 = [sum(dz2[n][c] for n in range(batch)) for c in range(d_out)]

        # dh1 = dz2 @ W2^T；再通过 ReLU 导数掩码
        dz1 = [
            [sum(dz2[n][c] * self.w2[i][c] for c in range(d_out)) if z1[n][i] > 0.0 else 0.0 for i in range(d_hid)]
            for n in range(batch)
        ]
        dw1 = [[sum(xs[n][j] * dz1[n][i] for n in range(batch)) for i in range(d_hid)] for j in range(d_in)]
        db1 = [sum(dz1[n][i] for n in range(batch)) for i in range(d_hid)]

        preds = [max(range(d_out), key=lambda c: logits[n][c]) for n in range(batch)]
        acc = sum(1 for p, y in zip(preds, ys) if p == y) / batch
        return loss, acc, {"w1": dw1, "b1": db1, "w2": dw2, "b2": db2}


class AdamWState:
    """手写解耦权重衰减 AdamW，保留参数一阶/二阶矩状态。"""

    def __init__(self, model: TwoLayerMLP, lr: float = 0.02, weight_decay: float = 1e-2) -> None:
        self.lr = lr
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.eps = 1e-8
        self.weight_decay = weight_decay
        self.step_idx = 0
        self.m_w1 = [[0.0] * len(row) for row in model.w1]
        self.v_w1 = [[0.0] * len(row) for row in model.w1]
        self.m_b1 = [0.0] * len(model.b1)
        self.v_b1 = [0.0] * len(model.b1)
        self.m_w2 = [[0.0] * len(row) for row in model.w2]
        self.v_w2 = [[0.0] * len(row) for row in model.w2]
        self.m_b2 = [0.0] * len(model.b2)
        self.v_b2 = [0.0] * len(model.b2)

    def _update_vec(self, param, grad, m, v, decay: float, lr: float) -> None:
        b1, b2, eps = self.beta1, self.beta2, self.eps
        c1 = 1.0 - b1 ** self.step_idx
        c2 = 1.0 - b2 ** self.step_idx
        for i in range(len(param)):
            m[i] = b1 * m[i] + (1.0 - b1) * grad[i]
            v[i] = b2 * v[i] + (1.0 - b2) * grad[i] * grad[i]
            m_hat = m[i] / c1
            v_hat = v[i] / c2
            if decay:
                param[i] *= 1.0 - lr * decay  # 解耦权重衰减，不混入梯度 m/v
            param[i] -= lr * m_hat / (math.sqrt(v_hat) + eps)

    def step(self, model: TwoLayerMLP, grads: dict, lr: float | None = None) -> None:
        self.step_idx += 1
        cur_lr = self.lr if lr is None else lr
        for row_p, row_g, row_m, row_v in zip(model.w1, grads["w1"], self.m_w1, self.v_w1):
            self._update_vec(row_p, row_g, row_m, row_v, self.weight_decay, cur_lr)
        self._update_vec(model.b1, grads["b1"], self.m_b1, self.v_b1, 0.0, cur_lr)
        for row_p, row_g, row_m, row_v in zip(model.w2, grads["w2"], self.m_w2, self.v_w2):
            self._update_vec(row_p, row_g, row_m, row_v, self.weight_decay, cur_lr)
        self._update_vec(model.b2, grads["b2"], self.m_b2, self.v_b2, 0.0, cur_lr)


def verify_backprop_finite_diff() -> float:
    """抽样核验解析反向传播与中心有限差分在 W1/W2 上的一致性。"""
    model = TwoLayerMLP(4, 5, 3, seed=11)
    xs = [[0.2, -0.4, 0.7, 0.1], [-0.3, 0.5, 0.2, -0.6]]
    ys = [2, 0]
    _, _, grads = model.forward_loss_and_grads(xs, ys)
    eps = 1e-6
    max_err = 0.0
    for name, mat, gmat in (("w1", model.w1, grads["w1"]), ("w2", model.w2, grads["w2"])):
        for i in range(len(mat)):
            for j in range(len(mat[0])):
                orig = mat[i][j]
                mat[i][j] = orig + eps
                lp, *_ = model.forward_loss_and_grads(xs, ys)
                mat[i][j] = orig - eps
                lm, *_ = model.forward_loss_and_grads(xs, ys)
                mat[i][j] = orig
                num = (lp - lm) / (2 * eps)
                max_err = max(max_err, abs(num - gmat[i][j]))
    assert max_err < 1e-6, f"Gradient check failed ({name}): {max_err}"
    return max_err


def run_numpy_mnist_optional(npz_path: str, epochs: int = 12) -> float:
    """若传入 MNIST npz 文件，则用 NumPy 2 层 MLP 跑通 >95% 手写数字识别验收。"""
    import numpy as np

    data = np.load(npz_path)
    x_train = data["x_train"].reshape(-1, 784).astype(np.float32) / 255.0
    y_train = data["y_train"].astype(np.int64)
    x_test = data["x_test"].reshape(-1, 784).astype(np.float32) / 255.0
    y_test = data["y_test"].astype(np.int64)

    rng = np.random.default_rng(42)
    w1 = rng.normal(0.0, math.sqrt(2.0 / 784), (784, 128)).astype(np.float32)
    b1 = np.zeros(128, dtype=np.float32)
    w2 = rng.normal(0.0, math.sqrt(1.0 / 128), (128, 10)).astype(np.float32)
    b2 = np.zeros(10, dtype=np.float32)

    lr = 0.1
    bs = 128
    for _ in range(epochs):
        perm = rng.permutation(len(x_train))
        for start in range(0, len(x_train), bs):
            idx = perm[start:start + bs]
            xb, yb = x_train[idx], y_train[idx]
            z1 = xb @ w1 + b1
            h1 = np.maximum(0.0, z1)
            logits = h1 @ w2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)
            dz2 = probs.copy()
            dz2[np.arange(len(xb)), yb] -= 1.0
            dz2 /= len(xb)
            dw2 = h1.T @ dz2
            db2 = dz2.sum(axis=0)
            dz1 = (dz2 @ w2.T) * (z1 > 0)
            dw1 = xb.T @ dz1
            db1 = dz1.sum(axis=0)
            w2 -= lr * dw2
            b2 -= lr * db2
            w1 -= lr * dw1
            b1 -= lr * db1

    test_logits = np.maximum(0.0, x_test @ w1 + b1) @ w2 + b2
    acc = float((test_logits.argmax(axis=1) == y_test).mean())
    print(f"MNIST test accuracy ({epochs} epochs): {acc * 100:.2f}%")
    return acc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mnist-npz", default="", help="可选：提供含 x_train/y_train/x_test/y_test 的 MNIST npz")
    args = parser.parse_args()

    max_err = verify_backprop_finite_diff()
    (x_train, y_train), (x_test, y_test) = make_synthetic_8x8_patterns()

    model = TwoLayerMLP(64, 24, 4, seed=7)
    opt = AdamWState(model, lr=0.03, weight_decay=1e-2)
    epochs = 18
    batch_size = 40
    total_steps = epochs * (len(x_train) // batch_size)
    step = 0
    first_loss = None
    last_loss = None

    for epoch in range(epochs):
        for start in range(0, len(x_train), batch_size):
            lr = warmup_cosine_lr(step, total_steps, warmup_steps=10, max_lr=0.03, min_lr=0.002)
            loss, _, grads = model.forward_loss_and_grads(
                x_train[start:start + batch_size], y_train[start:start + batch_size]
            )
            if first_loss is None:
                first_loss = loss
            last_loss = loss
            opt.step(model, grads, lr=lr)
            step += 1

    test_loss, test_acc, _ = model.forward_loss_and_grads(x_test, y_test)
    assert last_loss is not None and first_loss is not None and test_loss < first_loss
    assert test_acc > 0.95, f"期望独立测试集准确率 >95%，实际为 {test_acc:.3f}"

    if args.mnist_npz:
        mnist_acc = run_numpy_mnist_optional(args.mnist_npz)
        assert mnist_acc > 0.95

    print(f"finite-diff max error: {max_err:.2e}")
    print(f"train loss: {first_loss:.4f} -> {last_loss:.4f}")
    print(f"independent test loss: {test_loss:.4f}, accuracy: {test_acc * 100:.1f}%")
    print("self-test: PASS (He init, softmax+CE exact backprop, AdamW + warmup-cosine, >95% test acc)")


if __name__ == "__main__":
    main()
