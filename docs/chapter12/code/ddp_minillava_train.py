"""第十二章多卡/单卡统一训练入口：直接复用第十一章 MiniLLaVA + 分桶采样器 + 断点续训。

设计目的：用同一套 MiniLLaVA 代码贯穿第 11、12 章，支持：
  1. 单卡/CPU 直接运行：python docs/chapter12/code/ddp_minillava_train.py --epochs 6
  2. 多卡 torchrun DDP：torchrun --nproc_per_node=2 docs/chapter12/code/ddp_minillava_train.py --epochs 10 --save-dir output/ddp_ckpt

纯标准库单测可导入本模块校验配置与采样路径，不强制要求多卡环境。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

_DOCS = Path(__file__).resolve().parents[2]
_CH11 = _DOCS / "chapter11" / "code"
_CH12 = _DOCS / "chapter12" / "code"
for p in (_CH11, _CH12):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from length_grouped_sampler import build_length_grouped_batches


def build_ddp_plan(world_size: int, batch_size: int, grad_accum: int) -> dict:
    """计算有效全局批大小与分布式配置摘要（纯标准库可测）。"""
    if world_size < 1 or batch_size < 1 or grad_accum < 1:
        raise ValueError("world_size、batch_size、grad_accum 均须 >= 1")
    return {
        "world_size": world_size,
        "micro_batch_size": batch_size,
        "grad_accum": grad_accum,
        "global_batch_size": world_size * batch_size * grad_accum,
        "distributed": world_size > 1,
    }


def shard_batches_for_rank(batches: list[list[int]], rank: int, world_size: int) -> list[list[int]]:
    """按 world_size 严格对齐各 rank 步数，避免奇数批次数导致 DDP AllReduce 死锁。"""
    if world_size < 1:
        raise ValueError("world_size 须 >= 1")
    if not (0 <= rank < world_size):
        raise ValueError(f"rank 须满足 0 <= rank < {world_size}")
    usable = (len(batches) // world_size) * world_size
    if not usable:
        raise ValueError("批次数不足，请减小 batch-size 或 world_size")
    return batches[:usable][rank::world_size]


def main() -> int:
    from contextlib import nullcontext

    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    from mini_llava import MiniLLaVA, build_vqa_batch, make_minillava_splits

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--save-dir", type=str, default="output/ch12_ddp_minillava")
    parser.add_argument("--resume-from", type=str, default="")
    parser.add_argument("--overwrite", action="store_true", help="允许覆盖 --save-dir 中已存在的 checkpoint")
    args = parser.parse_args()

    save_dir = Path(args.save_dir)
    if str(_DOCS) not in sys.path:
        sys.path.insert(0, str(_DOCS))
    from learner_io import validate_checkpoint_dir

    try:
        validate_checkpoint_dir(
            save_dir,
            resume_from=Path(args.resume_from) if args.resume_from else None,
            overwrite=args.overwrite,
        )
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    try:
        plan = build_ddp_plan(world_size, args.batch_size, args.grad_accum)
    except ValueError as exc:
        parser.error(str(exc))
    if args.epochs < 1:
        parser.error("epochs must be positive")
    use_ddp = world_size > 1

    if use_ddp:
        backend = "nccl" if torch.cuda.is_available() and dist.is_nccl_available() else "gloo"
        dist.init_process_group(backend=backend)
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        if torch.cuda.is_available():
            torch.cuda.set_device(device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(42 + rank)
    train_ds, test_ds = make_minillava_splits()
    tr_imgs, tr_cls = train_ds.tensors[0].to(device), train_ds.tensors[1].to(device)
    te_imgs, te_cls = test_ds.tensors[0].to(device), test_ds.tensors[1].to(device)

    resumed_opt = None
    start_epoch = 0
    if args.resume_from:
        base_model = MiniLLaVA.from_pretrained(args.resume_from, map_location=device).to(device)
        st_path = Path(args.resume_from) / "training_state.pt"
        state = torch.load(st_path, map_location=device, weights_only=True)
        if "opt_state_dict" not in state:
            parser.error("需要第十二章的分布式训练状态。第十一章的两阶段检查点请用 mini_llava.py 续训。")
        resumed_opt = state["opt_state_dict"]
        start_epoch = state.get("epoch")
        if start_epoch is None:
            history = (st_path.parent / "ddp_metrics.jsonl").read_text(encoding="utf-8")
            start_epoch = json.loads(history.strip().splitlines()[-1])["epoch"]
    else:
        base_model = MiniLLaVA(image_token_id=1, vocab_size=20, d_vis=64, d_lm=64).to(device)

    base_model.set_training_stage(stage=2)
    model = DDP(base_model, device_ids=[local_rank] if device.type == "cuda" else None) if use_ddp else base_model
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-3)
    if resumed_opt is not None:
        opt.load_state_dict(resumed_opt)

    # 结合第 12 章分桶采样函数按样本长度分组
    pseudo_lengths = [16 + int(i % 8) for i in range(len(tr_imgs))]

    save_dir.mkdir(parents=True, exist_ok=True)
    metrics_rows: list[dict] = []
    if args.resume_from:
        hist_path = Path(args.resume_from) / "ddp_metrics.jsonl"
        if hist_path.is_file():
            metrics_rows = [json.loads(ln) for ln in hist_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    t0 = time.perf_counter()
    for epoch in range(start_epoch + 1, start_epoch + args.epochs + 1):
        model.train()
        opt.zero_grad()
        total_loss = 0.0
        batches = build_length_grouped_batches(pseudo_lengths, batch_size=args.batch_size, seed=42 + epoch)
        my_batches = shard_batches_for_rank(batches, rank=rank, world_size=world_size)
        usable = len(my_batches) * world_size
        dropped = sum(map(len, batches[usable:]))
        for step, idxs in enumerate(my_batches, start=1):
            idx_t = torch.tensor(idxs, dtype=torch.long, device=device)
            xb, yb = tr_imgs[idx_t], tr_cls[idx_t]
            ids_b, lbls_b = build_vqa_batch(xb, yb)
            # DDP 对 rank 取平均。按窗口内全局样本数加权，兼容短尾批次。
            if (step - 1) % args.grad_accum == 0:
                begin = (step - 1) * world_size
                end = min(usable, begin + args.grad_accum * world_size)
                window_size = sum(map(len, batches[begin:end]))
            update = step % args.grad_accum == 0 or step == len(my_batches)
            # 窗口内只在最后一次反传同步梯度。no_sync 必须同时包住前向和反向。
            with model.no_sync() if use_ddp and not update else nullcontext():
                _, loss = model(xb, ids_b, lbls_b)
                (loss * (len(idxs) * world_size / window_size)).backward()
            if update:
                opt.step()
                opt.zero_grad()
            total_loss += float(loss.item()) * len(idxs)
        summed = torch.tensor(total_loss, device=device)
        if use_ddp:
            dist.all_reduce(summed)
        avg_loss = summed.item() / sum(map(len, batches[:usable]))
        if rank == 0:
            metrics_rows.append({"epoch": epoch, "loss": round(avg_loss, 6), "dropped_samples": dropped, "world_size": world_size})
            if epoch % 2 == 0 or epoch == start_epoch + args.epochs:
                print(f"[Ch12 MiniLLaVA DDP world={world_size}] epoch {epoch}/{start_epoch + args.epochs} dropped={dropped} loss={avg_loss:.4f}")

    if rank == 0:
        (save_dir / "ddp_metrics.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in metrics_rows) + "\n",
            encoding="utf-8",
        )
        base_model.eval()
        te_ids, te_lbls = build_vqa_batch(te_imgs, te_cls)
        with torch.no_grad():
            logits, te_loss = base_model(te_imgs, te_ids, te_lbls)
            pred_pos = 1 + base_model.vision_encoder.num_patches
            acc = float((logits[:, pred_pos, :].argmax(dim=-1) == (10 + te_cls)).float().mean().item())
        saved = base_model.save_pretrained(save_dir)
        torch.save({"epoch": epoch, "opt_state_dict": opt.state_dict(), "plan": plan}, saved / "training_state.pt")
        elapsed = round(time.perf_counter() - t0, 2)
        print(
            f"[Ch12 MiniLLaVA] done in {elapsed}s | global_bs={plan['global_batch_size']} "
            f"| heldout_loss={te_loss.item():.4f} | heldout_acc={acc*100:.1f}% | saved={saved}"
        )

    if use_ddp:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
