"""选做实验共享的设备选择与 JSON 输出。导入和 --help 不依赖 PyTorch。"""

import json
import platform
from argparse import ArgumentParser
from pathlib import Path

from learner_io import validate_output_paths


def lab_parser(description):
    parser = ArgumentParser(description=description)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output", type=Path, help="另存一份 JSON，须使用新文件名")
    return parser


def prepare(args, inputs=()):
    validate_output_paths(inputs, args.output)
    import torch

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("指定了 --device cuda，但当前环境没有可用 CUDA 设备")
        torch.cuda.reset_peak_memory_stats()
    return device


def report(args, device, **results):
    import torch

    env = {"python": platform.python_version(), "torch": torch.__version__, "device": device}
    if device == "cuda":
        env.update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                   peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 2))
    text = json.dumps({"environment": env, **results}, ensure_ascii=False, indent=2, allow_nan=False)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            print(text, file=stream)
