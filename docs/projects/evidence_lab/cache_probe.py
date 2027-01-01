"""检查混合架构真实的动态缓存。仅计算保留张量的逻辑字节数。"""
import argparse
import json
import math
from pathlib import Path

from page_lab import READER_ID, READER_REV
from read_pages import load_reader

LENGTHS = (512, 2048, 8192)
FIELDS = ("keys", "values", "conv_states", "recurrent_states")


def describe(cache):
    tensors = {}
    for layer in cache.layers:
        for name in FIELDS:
            value = getattr(layer, name, None)
            if value is None:
                continue
            desc = dict(shape=list(value.shape), dtype=str(value.dtype), width=value.element_size())
            if name not in tensors:
                tensors[name] = {**desc, "layers": 0}
            if any(tensors[name][k] != v for k, v in desc.items()):
                raise ValueError(f"{name} 在不同层规格不一致")
            tensors[name]["layers"] += 1
    return tensors


def sizes(tensors):
    def count(name):
        t = tensors[name]
        return math.prod(t["shape"]) * t["width"] * t["layers"]
    return count("keys") + count("values"), count("conv_states"), count("recurrent_states")


def report(data):
    if (data["model"], data["revision"]) != (READER_ID, READER_REV):
        raise ValueError("读图模型版本不符")
    if [row["length"] for row in data["runs"]] != list(LENGTHS):
        raise ValueError("缺少长度实测")
    lines = ["tokens   KV(MiB)  conv(MiB)  recurrent(MiB)  total(MiB)"]
    for row in data["runs"]:
        n, fields = row["length"], row["tensors"]
        for field, layers, shape in [
            ("keys", 6, [1, 2, n, 256]), ("values", 6, [1, 2, n, 256]),
            ("conv_states", 18, [1, 6144, 4]), ("recurrent_states", 18, [1, 16, 128, 128]),
        ]:
            if fields[field] != dict(layers=layers, shape=shape, width=2, dtype="torch.bfloat16"):
                raise ValueError(f"请重新检查当前版本的 {field} 形状及精度")
        kv, conv, state = (v / 2**20 for v in sizes(fields))
        lines.append(f"{n:6d}   {kv:7.2f}  {conv:9.4f}  {state:14.2f}  {kv+conv+state:10.4f}")
    return "\n".join(lines)


def measure(weights):
    import torch

    model, _ = load_reader(weights)
    runs = []
    with torch.inference_mode():
        for n in LENGTHS:
            ids = torch.full((1, n), 42, dtype=torch.long, device=model.device)
            # 每次独立 prefill。跳过视觉编码器与词表投影，直接检查文本主干。
            output = model.model.language_model(input_ids=ids, use_cache=True)
            tensors = describe(output.past_key_values)
            runs.append(dict(length=n, tensors=tensors))
            print(n, sizes(tensors), flush=True)
            del output
    return dict(model=READER_ID, revision=READER_REV, runs=runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--measure", action="store_true", help="运行 GPU 实测，缺省离线复算")
    parser.add_argument("--weights", help="本地同版本权重目录")
    args = parser.parse_args()
    target = args.directory / "cache.json"
    if args.measure:
        if target.exists():
            parser.error("cache.json 已存在")
        data = measure(args.weights)
        with target.open("x", encoding="utf-8") as out:
            print(json.dumps(data, indent=2), file=out)
    print(report(json.loads(target.read_text(encoding="utf-8"))))


if __name__ == "__main__":
    main()
