"""固定输入和噪声，测五条指令对扩散模型潜变量的影响。仅记录数值，不解码图像。"""

import hashlib
import io
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lab_runtime import lab_parser, prepare, report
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


def main():
    parser = lab_parser(__doc__)
    parser.add_argument("--weights", type=Path, help="本地 Diffusers 快照目录")
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps 需要正整数")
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
                          generator=generator, output_type="latent").images
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
        finally:
            hook.remove()
        if len(batches) != args.steps or not torch.isfinite(result).all():
            raise RuntimeError("去噪步数不符或出现非有限值")
        stats = dict(id=name, prompt=prompt, forwards=len(batches), branch_evaluations=sum(batches),
                     elapsed_s=round(elapsed, 4))
        return result.detach().float().cpu(), stats

    baseline, control = run("empty", "")
    boxes = compartment_indices(*baseline.shape[-2:])
    rows = []
    for name, prompt in PROMPTS.items():
        values, stats = run(name, prompt)
        diff = (values - baseline).abs()
        stats["mean_abs_delta"] = round(diff.mean().item(), 6)
        stats["left_middle_right"] = [round(diff[..., y, x].mean().item(), 6) for y, x in boxes]
        rows.append(stats)
    report(args, device, model=MODEL, revision=REVISION if not args.weights else None,
           diffusers=diffusers.__version__, scheduler=type(pipe.scheduler).__name__,
           input_sha256=hashlib.sha256(png).hexdigest(), size=list(image.size), seed=42,
           steps=args.steps, shape=list(baseline.shape), control=control, rows=rows)


if __name__ == "__main__":
    main()
