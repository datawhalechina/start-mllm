"""在一个真实页面上比较 Conv3d、展平后的 Linear 与不同的卷积权重内存格式。"""
import argparse
import json
from pathlib import Path
from time import perf_counter

from page_lab import READER_ID, READER_REV, load_corpus
from read_pages import encode, load_reader


def measure(op):
    import torch

    result = op()  # 不把首次选择内核的时间计入记录
    times = []
    for _ in range(3):
        torch.cuda.synchronize()
        start = perf_counter()
        result = op()
        torch.cuda.synchronize()
        times.append(round((perf_counter() - start) * 1000, 4))
    return result, times


def compare(model, values):
    import torch
    from torch.nn.functional import linear

    conv = model.model.visual.patch_embed.proj
    if (conv.kernel_size != conv.stride or any(conv.padding)
            or conv.groups != 1 or conv.dilation != (1, 1, 1)):
        raise ValueError("不符合单块无填充、无分组卷积的前提")
    patches = values.to(conv.weight.dtype).view(-1, *conv.weight.shape[1:])
    baseline, times = measure(lambda: conv(patches).flatten(1))
    data = dict(input_shape=list(patches.shape), output_shape=list(baseline.shape), default_ms=times)

    def difference(op):
        result, ms = measure(op)
        delta = (result.float() - baseline.float()).abs()
        return dict(ms=ms, unequal=int((delta != 0).sum()), max_abs=float(delta.max()),
                    mean_abs=float(delta.mean()))

    data["linear"] = difference(lambda: linear(patches.flatten(1), conv.weight.flatten(1), conv.bias))
    torch.nn.utils.convert_conv3d_weight_memory_format(conv, torch.channels_last_3d)
    data["channels_last"] = difference(lambda: conv(patches).flatten(1))
    # 用小批量、较高精度单独核对代数推导，避免把 BF16 舍入误判为轴顺序错误。
    x = patches[:4].double().cpu()
    w, b = conv.weight.double().cpu(), conv.bias.double().cpu()
    a = torch.nn.functional.conv3d(x, w, b, stride=conv.stride).flatten(1)
    z = linear(x.flatten(1), w.flatten(1), b)
    torch.testing.assert_close(a, z, atol=1e-10, rtol=1e-10)
    data["cpu_double_max_abs"] = float((a - z).abs().max())
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--weights", help="本地同版本权重目录")
    args = parser.parse_args()
    target = args.directory / "patch.json"
    if target.exists():
        parser.error("patch.json 已存在")
    import torch

    model, processor = load_reader(args.weights, channels_last=False)
    pages, _ = load_corpus(args.directory)
    key = "D7P1"
    batch = encode(processor, args.directory, pages, [key], "读取表格", model.device)
    with torch.inference_mode():
        data = compare(model, batch.pixel_values)
    data.update(model=READER_ID, revision=READER_REV, page=key, sha256=pages[key]["sha256"],
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                cudnn=torch.backends.cudnn.version())
    with target.open("x", encoding="utf-8") as out:
        print(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), file=out)
    print(data)


if __name__ == "__main__":
    main()
