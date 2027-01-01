"""用相同的全局批次检验 FSDP2 参数分片、梯度归约与动量更新。"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if "LOCAL_RANK" not in os.environ:
        parser.error("请用 torchrun --standalone --nproc-per-node=2 启动本脚本")

    import torch
    if (
        args.device == "cpu"
        and sys.platform == "win32"
        and torch.__version__.split(".")[:2] == ["2", "6"]
        and not hasattr(torch.cpu.current_stream(), "record_event")
    ):
        parser.error("当前 Windows PyTorch 2.6 的 CPU Stream 缺少 record_event。"
                     "请按第十二章改跑双进程 DDP，或在 Linux PyTorch 2.9.1 上验证 CPU FSDP2。")

    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "chapter11" / "code"))
    from mini_llava import MiniLLaVA, build_vqa_batch, make_minillava_splits

    if args.device == "cuda":
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl" if args.device == "cuda" else "gloo")
    try:
        size, rank = dist.get_world_size(), dist.get_rank()
        if size not in (1, 2, 4, 8):
            parser.error("全局 batch 固定为 8，请选用 1、2、4 或 8 个进程")
        mesh = init_device_mesh(args.device, (size,))
        train, _ = make_minillava_splits()
        torch.manual_seed(42)
        dense = MiniLLaVA(image_token_id=1, vocab_size=20, d_vis=64, d_lm=64).to(args.device)
        dense.set_training_stage(2)
        dense.eval()  # 关闭 dropout，仍计算梯度
        sharded = copy.deepcopy(dense)
        fully_shard(sharded, mesh=mesh, reshard_after_forward=True)
        initial = dense.llm.lm_head.weight.detach().clone()
        total = sum(p.numel() for p in dense.parameters())

        def check_shards(tensors, expected):
            count = sum(t.to_local().numel() for t in tensors)
            counts = [None] * size
            dist.all_gather_object(counts, count)
            if sum(counts) != expected or (size > 1 and max(counts) >= expected):
                raise AssertionError(f"分片元素数 {counts} 与预期总量 {expected} 不符")
            return counts

        parts = check_shards(sharded.parameters(), total)
        opts = [torch.optim.SGD(m.parameters(), lr=0.01, momentum=0.9) for m in (dense, sharded)]
        losses = []
        max_diff = 0.0
        for start in (0, 8):
            images, classes = [t[start:start + 8].to(args.device) for t in train.tensors]
            batch = (images, *build_vqa_batch(images, classes))
            # 每个样本都只监督两个 token，因此 rank 的 loss 可以直接平均。
            local = tuple(t.chunk(size)[rank] for t in batch)
            for model, opt, data in zip((dense, sharded), opts, (batch, local)):
                opt.zero_grad(set_to_none=True)
                _, loss = model(*data)
                loss.backward()
                opt.step()
                if model is dense:
                    target = loss.detach()
            actual = loss.detach().clone()
            dist.all_reduce(actual)
            actual /= size
            torch.testing.assert_close(actual, target, atol=1e-5, rtol=1e-5)
            losses.append(actual.item())
            with torch.no_grad():
                for name, param in sharded.named_parameters():
                    ref = dense.get_parameter(name)
                    value = param.full_tensor()
                    torch.testing.assert_close(value, ref, atol=1e-6, rtol=1e-5)
                    max_diff = max(max_diff, (value - ref).abs().max().item())

        momentum = check_shards(
            (state["momentum_buffer"] for state in opts[1].state.values()),
            sum(p.numel() for p in dense.parameters() if p.requires_grad),
        )
        if torch.equal(initial, dense.llm.lm_head.weight.detach()):
            raise AssertionError("参考模型没有更新")
        if rank == 0:
            print(json.dumps(dict(backend=dist.get_backend(), world_size=size, parameters=total,
                                  local_parameters=parts, local_momentum=momentum,
                                  losses=losses, max_abs_diff=max_diff)))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
