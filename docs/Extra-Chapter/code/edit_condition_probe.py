"""固定输入和噪声，比较五条指令的潜变量，或输出可逐张复核的解码结果。"""

import hashlib
import io
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lab_runtime import lab_parser, prepare, report
from learner_io import validate_output_paths
from sample_images import render_sample

MODEL = "timbrooks/instruct-pix2pix"
REVISION = "31519b5cb02a7fd89b906d88731cd4d6a7bbf88d"
PROMPTS = {
    "left": "Change only the leftmost compartment to orange.",
    "cup": "Replace the organizer with a drinking cup.",
    "title": "Change the title to 文具盒.",
    "sketch": "Turn the organizer into a pencil sketch.",
    "pen": "Put one red pen in the middle compartment only.",
}


def compartment_indices(height, width):
    """用潜变量格点中心对应原图三格的内部区域，向里留 8 像素。"""
    if height <= 0 or width <= 0:
        raise ValueError("潜变量网格尺寸须为正数")
    ys = [i for i in range(height) if 278 <= (i + .5) * 680 / height < 432]
    boxes = []
    for start in (160, 365, 570):
        xs = [i for i in range(width) if start + 8 <= (i + .5) * 920 / width < start + 177]
        if not xs or not ys:
            raise ValueError("网格分辨率不足以定位三格")
        boxes.append((slice(ys[0], ys[-1] + 1), slice(xs[0], xs[-1] + 1)))
    return boxes


def review_pixels(source, image):
    """在原图三格内部测量颜色和偏差。固定窗口，模型挪动格子时也不跟随。"""
    from PIL import ImageChops, ImageStat

    if source.size != (920, 680) or image.size != source.size:
        raise ValueError("请在原图尺寸上比较三格")
    if source.mode != "RGB" or image.mode != "RGB":
        raise ValueError("需要 RGB 图像")
    diff = ImageChops.difference(source, image)
    mae, orange = [], []
    for start in (160, 365, 570):
        box = (start + 8, 278, start + 177, 432)
        mae.append(round(sum(ImageStat.Stat(diff.crop(box)).mean) / 3, 3))
        # Pillow 的 HSV 各通道均在 [0, 255]。颜色只用作定位线索。
        region = image.crop(box).convert("HSV")
        pixels = region.get_flattened_data() if hasattr(region, "get_flattened_data") else region.getdata()
        count = sum(11 <= h <= 32 and s >= 115 and v >= 102 for h, s, v in pixels)
        orange.append(round(count / (region.width * region.height), 5))
    return dict(rgb_mae=mae, orange_fraction=orange)


def save_review(result, source, path):
    """保留标准管线的安全检查，在读者拿到的同一份 WebP 上计算指标。"""
    from PIL import Image

    flags = result.nsfw_content_detected
    if flags is None or len(flags) != 1 or flags[0]:
        raise RuntimeError("安全检查未通过或缺少检查结果，未保存本张图")
    buf = io.BytesIO()
    result.images[0].save(buf, format="WEBP", quality=95)
    payload = buf.getvalue()
    with Image.open(io.BytesIO(payload)) as decoded:
        stats = review_pixels(source, decoded)
    with path.open("xb") as f:
        f.write(payload)
    return dict(file=path.name, sha256=hashlib.sha256(payload).hexdigest(), **stats)


def main():
    parser = lab_parser(__doc__)
    parser.add_argument("--weights", type=Path, help="本地 Diffusers 快照目录")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--review-dir", type=Path, help="解码并保存原图、空指令和五张结果，用于视觉验收")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps 需要正整数")
    if args.review_dir:
        if args.output and args.output.resolve() == args.review_dir.resolve():
            parser.error("--output 需要文件名，不能与 --review-dir 相同")
        paths = [args.review_dir / "source.png"]
        paths.extend(args.review_dir / f"{name}.webp" for name in ("empty", *PROMPTS))
        validate_output_paths([], args.output, *paths)
    device = prepare(args)
    import diffusers
    from diffusers import EulerAncestralDiscreteScheduler, StableDiffusionInstructPix2PixPipeline
    from PIL import Image
    import torch

    options = {"local_files_only": True} if args.weights else {"revision": REVISION}
    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        args.weights or MODEL, torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        variant="fp16", use_safetensors=True, **options).to(device)
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    png = render_sample("product")
    image = Image.open(io.BytesIO(png)).convert("RGB")
    if image.size != (920, 680):
        raise ValueError("合成图尺寸已变化，请重新核对三个观察区")
    if args.review_dir:
        args.review_dir.mkdir(parents=True, exist_ok=True)
        with (args.review_dir / "source.png").open("xb") as f:
            f.write(png)

    def run(name, prompt):
        batches = []
        hook = pipe.unet.register_forward_pre_hook(
            lambda _module, inputs: batches.append(int(inputs[0].shape[0])))
        generator = torch.Generator(device="cpu").manual_seed(42)
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            result = pipe(prompt=prompt, image=image, num_inference_steps=args.steps,
                          guidance_scale=7.5, image_guidance_scale=1.5,
                          generator=generator, output_type="pil" if args.review_dir else "latent")
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
        finally:
            hook.remove()
        if len(batches) != args.steps:
            raise RuntimeError("去噪步数不符")
        stats = dict(id=name, prompt=prompt, forwards=len(batches), branch_evaluations=sum(batches),
                     elapsed_s=round(elapsed, 4))
        if args.review_dir:
            stats.update(save_review(result, image, args.review_dir / f"{name}.webp"))
            return None, stats
        if not torch.isfinite(result.images).all():
            raise RuntimeError("潜变量出现非有限值")
        return result.images.detach().float().cpu(), stats

    baseline, control = run("empty", "")
    if baseline is not None:
        boxes = compartment_indices(*baseline.shape[-2:])
    rows = []
    for name, prompt in PROMPTS.items():
        values, stats = run(name, prompt)
        if baseline is not None:
            diff = (values - baseline).abs()
            stats["mean_abs_delta"] = round(diff.mean().item(), 6)
            stats["left_middle_right"] = [round(diff[..., y, x].mean().item(), 6) for y, x in boxes]
        rows.append(stats)
    report(args, device, model=MODEL, revision=REVISION if not args.weights else None,
           diffusers=diffusers.__version__, scheduler=type(pipe.scheduler).__name__,
           input_sha256=hashlib.sha256(png).hexdigest(), size=list(image.size), seed=42,
           steps=args.steps, control=control, rows=rows,
           **({"shape": list(baseline.shape)} if baseline is not None else
              {"format": "WebP q95", "guidance_scale": 7.5, "image_guidance_scale": 1.5}))


if __name__ == "__main__":
    main()
