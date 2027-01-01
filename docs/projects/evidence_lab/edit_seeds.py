"""配对随机种子下，比较空指令与两个相反的局部改色目标。"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys

SEEDS = (17, 42, 73)
TASKS = {
    "product": ("leftmost compartment", "rightmost compartment",
                [(168, 278, 337, 432), (373, 278, 542, 432), (578, 278, 747, 432)]),
    "chart": ("leftmost bar", "rightmost bar",
              [(186 + 160*i, 473 - 80*i, 259 + 160*i, 541) for i in range(4)]),
    "ui": ("top OPEN button", "bottom OPEN button",
           [(705, 245 + 110*i, 830, 285 + 110*i) for i in range(3)]),
}
PROMPTS = ("empty", "first", "last")


def prompt(kind, task):
    if task == "empty":
        return ""
    target = TASKS[kind][0 if task == "first" else 1]
    return f"Change only the {target} to orange."


def render(kind):
    module_path = str(Path(__file__).resolve().parents[2])
    if module_path not in sys.path:
        sys.path.insert(0, module_path)
    from sample_images import render_sample
    from PIL import Image

    return Image.open(io.BytesIO(render_sample(kind))).convert("RGB")


def inspect_pixels(source, data, kind):
    from PIL import Image, ImageChops, ImageStat

    with Image.open(io.BytesIO(data)) as image:
        if image.size != source.size or image.mode != "RGB":
            raise ValueError("图片尺寸或通道改变")
        diff = ImageChops.difference(source, image)
        regions = []
        for box in TASKS[kind][2]:
            region = image.crop(box).convert("HSV")
            px = region.get_flattened_data() if hasattr(region, "get_flattened_data") else region.getdata()
            count = sum(11 <= h <= 32 and s >= 115 and v >= 102 for h, s, v in px)
            regions.append(dict(orange=round(count / (region.width * region.height), 5),
                                mae=round(sum(ImageStat.Stat(diff.crop(box)).mean) / 3, 3)))
    return regions


def measure(folder, weights):
    import torch
    from diffusers import EulerAncestralDiscreteScheduler, StableDiffusionInstructPix2PixPipeline

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Extra-Chapter" / "code"))
    from edit_condition_probe import MODEL, REVISION

    options = {"local_files_only": True} if weights else {"revision": REVISION}
    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        weights or MODEL, torch_dtype=torch.float16, variant="fp16", use_safetensors=True, **options
    ).to("cuda")
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / "edits.jsonl").open("x", encoding="utf-8") as out:
        for kind in TASKS:
            source = render(kind)
            for seed in SEEDS:
                for target in PROMPTS:
                    instruction = prompt(kind, target)
                    result = pipe(prompt=instruction, image=source, num_inference_steps=20, guidance_scale=7.5,
                                  image_guidance_scale=1.5, generator=torch.Generator().manual_seed(seed))
                    if result.nsfw_content_detected is None or list(result.nsfw_content_detected) != [False]:
                        raise RuntimeError("未通过管线安全检查，停止保存")
                    name = f"{kind}-{seed}-{target}.webp"
                    buf = io.BytesIO()
                    result.images[0].save(buf, format="WEBP", quality=95)
                    data = buf.getvalue()
                    regions = inspect_pixels(source, data, kind)
                    (folder / name).write_bytes(data)
                    row = dict(kind=kind, seed=seed, target=target, prompt=instruction, file=name,
                               sha256=hashlib.sha256(data).hexdigest(), regions=regions)
                    print(json.dumps(row, allow_nan=False), file=out, flush=True)
                    print(name, [r["orange"] for r in regions], flush=True)


def report(folder, pixels=False):
    rows = [json.loads(line) for line in (folder / "edits.jsonl").read_text("utf-8").splitlines()]
    conditions = [(k, s, t) for k in TASKS for s in SEEDS for t in PROMPTS]
    if [(r["kind"], r["seed"], r["target"]) for r in rows] != conditions:
        raise ValueError("缺少图片、种子或改色目标")
    for row in rows:
        kind, seed, target = row["kind"], row["seed"], row["target"]
        expected = f"{kind}-{seed}-{target}.webp"
        if row["file"] != expected or row["prompt"] != prompt(kind, target):
            raise ValueError("指令与文件名不符")
        data = (folder / expected).read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError("图片哈希不符")
        if (len(row["regions"]) != len(TASKS[kind][2])
                or any(not (0 <= r["orange"] <= 1 and 0 <= r["mae"] <= 255) for r in row["regions"])):
            raise ValueError("颜色窗口数量或统计量有误")
        if pixels and inspect_pixels(render(kind), data, kind) != row["regions"]:
            raise ValueError("图像像素指标不符")
        if target == "empty":
            baseline = row["regions"]
            continue
        dest = 0 if target == "first" else len(baseline)-1
        gain = [r["orange"] - b["orange"] for r, b in zip(row["regions"], baseline)]
        other = [v for i, v in enumerate(gain) if i != dest]
        # 只检查橙色占比的增量。窗口是定位诊断，不能判断图形或文字是否保留。
        yield dict(file=expected, delta=round(gain[dest], 5), spill=round(max(other), 5),
                   localized=gain[dest] >= .25 and max(other) <= .05)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--weights")
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--pixels", action="store_true")
    args = parser.parse_args()
    folder = args.directory / "edits"
    if args.measure:
        measure(folder, args.weights)
    rows = list(report(folder, args.pixels))
    for row in rows:
        print(row)
    print("localized", sum(r["localized"] for r in rows), "/", len(rows))


if __name__ == "__main__":
    main()
