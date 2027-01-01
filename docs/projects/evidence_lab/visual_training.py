"""同图不同提示的训练采样对照。只需标准库即可复算每次独立训练的成组预测。"""
import argparse
import json
from pathlib import Path
from random import Random
from statistics import fmean
import sys

SEEDS = (17, 42, 73)
ARMS = ("biased", "balanced", "blind")
STEPS = 96
BATCH = 32
GROUPS = 32


def hints(seed, groups, biased):
    """每组都有四种颜色。偏置组以 90% 概率从与颜色同号的提示中采样。"""
    rng = Random(seed + 600)
    return [c if biased and rng.random() < .9 else i % 4 for i in range(groups) for c in range(4)]


def examples(seed, groups, test):
    import torch

    gen = torch.Generator().manual_seed(seed + (10000 if test else 0))
    palette = torch.tensor([[.9, .1, .1], [.1, .9, .1], [.1, .1, .9], [.9, .9, .1]])
    y, x = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="ij")
    images = []
    for _ in range(groups):
        cx, cy = torch.randint(7, 25, (2,), generator=gen)
        canvas = .38 + torch.rand(1, 32, 32, generator=gen) * .24
        shape = ((x - cx)**2 + (y - cy)**2 <= 36 if test
                 else ((x - cx).abs() <= 5) & ((y - cy).abs() <= 5))
        images.append(torch.where(shape, palette[:, :, None, None], canvas))
    return torch.cat(images)


def train(seed, arm, device):
    import torch
    module_path = str(Path(__file__).resolve().parents[2] / "chapter11" / "code")
    if module_path not in sys.path:
        sys.path.insert(0, module_path)
    from mini_llava import MiniLLaVA

    torch.manual_seed(seed)
    model = MiniLLaVA().to(device)
    model.set_training_stage(2, unfreeze_vision_in_stage2=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    images = examples(seed, 64, False).to(device)
    unseen = examples(seed, GROUPS, True).to(device)
    cues = hints(seed, 64, arm == "biased")
    schedule = torch.Generator().manual_seed(seed + 1000)

    def prompt(values):
        return torch.tensor([[2, 1, 5 + v, 3] for v in values], device=device)

    @torch.inference_mode()
    def evaluate(pixels, offset=0):
        # 不把答案传给模型。从完整词表取 argmax，非颜色 token 也保留。
        model.eval()
        ids = prompt([(v + offset) % 4 for v in hints(seed, GROUPS, False)])
        emb, _ = model.prepare_multimodal_embeds(pixels, ids, torch.full_like(ids, -100))
        logits, _ = model.llm.forward_embeds(emb)
        return logits[:, -1].argmax(-1).tolist()

    before = evaluate(unseen)
    model.train()
    if arm == "blind":
        images.zero_()
    answers = torch.arange(len(images), device=device) % 4 + 10
    inputs = torch.cat((prompt(cues), answers[:, None]), dim=1)
    labels = torch.full_like(inputs, -100)
    labels[:, -1] = answers
    losses = []
    for epoch in range(STEPS * BATCH // len(images)):
        order = torch.randperm(len(images), generator=schedule).to(device)
        for idx in order.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            _, loss = model(images[idx], inputs[idx], labels[idx])
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
    return dict(seed=seed, arm=arm, steps=len(losses), batch=BATCH, first_loss=losses[0],
                last_loss=losses[-1], before=before, observed=evaluate(unseen),
                masked=evaluate(torch.zeros_like(unseen)), shifted=evaluate(unseen, 1))


def metrics(predictions):
    if len(predictions) != 4 * GROUPS or any(type(x) is not int or not 0 <= x < 32 for x in predictions):
        raise ValueError("测试集缺失或词表 ID 越界")
    hits = [token == 10 + i % 4 for i, token in enumerate(predictions)]
    return fmean(hits), fmean(all(hits[i:i + 4]) for i in range(0, len(hits), 4))


def report(rows):
    expected = [(s, a) for s in SEEDS for a in ARMS]
    if [(row["seed"], row["arm"]) for row in rows] != expected:
        raise ValueError("每个种子需要三个独立训练组")
    report_rows = []
    for row in rows:
        if row["steps"] != STEPS or row["batch"] != BATCH:
            raise ValueError("训练预算不一致")
        same = [r["before"] for r in rows if r["seed"] == row["seed"]]
        if any(v != same[0] for v in same):
            raise ValueError("同一种子下初始预测不一致")
        acc, paired = metrics(row["observed"])
        masked = metrics(row["masked"])[0]
        shifted = metrics(row["shifted"])[0]
        report_rows.append(dict(seed=row["seed"], arm=row["arm"], before=metrics(row["before"])[0],
                                accuracy=acc, all_four=paired, masked=masked, shifted=shifted))
    return report_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    path = args.directory / "training.jsonl"
    if args.measure:
        args.directory.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as out:
            for seed in SEEDS:
                for arm in ARMS:
                    row = train(seed, arm, args.device)
                    print(json.dumps(row, allow_nan=False), file=out, flush=True)
                    print(seed, arm, metrics(row["observed"]), flush=True)
    records = report([json.loads(s) for s in path.read_text("utf-8").splitlines()])
    for arm in ARMS:
        group = [r for r in records if r["arm"] == arm]
        print(arm, {k: round(fmean(r[k] for r in group), 4)
                    for k in ("before", "accuracy", "all_four", "masked", "shifted")})


if __name__ == "__main__":
    main()
