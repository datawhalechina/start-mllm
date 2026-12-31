"""从高斯噪声到两个点簇。固定起点，比较不同 Euler 步数，默认用 CPU 也可完成。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lab_runtime import lab_parser, prepare, report


def euler(velocity, x, steps):
    if steps < 1:
        raise ValueError("steps 必须为正数")
    for i in range(steps):
        x = x + velocity(x, i / steps) / steps
    return x


def main():
    parser = lab_parser(__doc__)
    parser.add_argument("--updates", type=int, default=1500, help="优化器更新次数")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("--updates 必须为正数")
    device = prepare(args)

    import torch
    from torch import nn

    if device == "cpu":
        torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    net = nn.Sequential(nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(),
                        nn.Linear(64, 2)).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.003)

    def pairs(n):
        x0 = torch.randn(n, 2, device=device)
        x1 = 0.30 * torch.randn_like(x0)
        x1[:, 0] += 4 * torch.randint(2, (n,), device=device) - 2
        return x0, x1, torch.rand(n, 1, device=device)

    def velocity(x, t):
        return net(torch.cat([x, t], dim=1))

    def loss(x0, x1, t):
        x_t = (1 - t) * x0 + t * x1
        return (velocity(x_t, t) - (x1 - x0)).square().mean()

    # 验证集在训练前抽取，不参加更新。改变训练步数时仍用同一批起点、终点和时刻。
    start, target, time = pairs(2048)
    for _ in range(args.updates):
        optimizer.zero_grad()
        loss(*pairs(256)).backward()
        optimizer.step()

    # 沿 16 个方向投影，分别排序后计算一维 W1，再取平均。比较分布，无需逐点配对。
    angles = torch.arange(16, device=device) * (torch.pi / 16)
    directions = torch.stack([angles.cos(), angles.sin()])
    reference = (target @ directions).sort(dim=0).values

    def metrics(x):
        w1 = ((x @ directions).sort(dim=0).values - reference).abs().mean()
        return {"mean_projected_w1": round(w1.item(), 5),
                "right_fraction": round((x[:, 0] > 0).float().mean().item(), 5)}

    def field(x, t):
        return velocity(x, x.new_full((len(x), 1), t))

    with torch.inference_mode():
        results = {"0": metrics(start)}
        for nfe in (1, 5, 20):
            results[str(nfe)] = metrics(euler(field, start, nfe))
        report(args, device, seed=args.seed, updates=args.updates, held_out=len(start),
               zero_velocity_mse=round((target - start).square().mean().item(), 5),
               validation_mse=round(loss(start, target, time).item(), 5),
               target=metrics(target), by_nfe=results)


if __name__ == "__main__":
    main()
