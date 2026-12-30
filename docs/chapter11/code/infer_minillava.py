"""MiniLLaVA 独立推理与本地复现包验收入口（支持合成形状与 CIFAR-10 真实自然图像权重）。

从任意干净目录加载 save_pretrained 导出的权重（config.json + model.pt），
完成图像预处理（RGB 32x32 归一化）、固定样例前向推理与类别解码。

运行：
    python docs/chapter11/code/infer_minillava.py --ckpt output/minillava_cifar10_ckpt --cifar10-dir output/cifar10_data --num-samples 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

CIFAR10_LABELS = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)
SYNTHETIC_LABELS = ("red_horizontal", "green_vertical", "blue_diagonal", "yellow_box")


def resolve_label_names(num_classes: int, *, use_cifar: bool, single_image: bool) -> tuple[str, ...]:
    """先检查数据来源，避免在合成图上打印 CIFAR-10 类名，或反过来。"""
    if num_classes == len(CIFAR10_LABELS):
        if not use_cifar and not single_image:
            raise ValueError("10 类检查点请指定 --cifar10-dir 或 --image，不能用合成图代替 CIFAR-10 留出集")
        return CIFAR10_LABELS
    if num_classes == len(SYNTHETIC_LABELS):
        if use_cifar:
            raise ValueError("4 类合成检查点不能配合 --cifar10-dir 使用")
        return SYNTHETIC_LABELS
    raise ValueError(f"未定义 {num_classes} 类检查点的类别名称")


def preprocess_image_to_tensor(img_path: Path):
    """将任意本地图片缩放为 32x32 RGB 并归一化到 [0, 1] 张量 [1, 3, 32, 32]。"""
    import numpy as np
    import torch
    from PIL import Image

    img = Image.open(img_path).convert("RGB").resize((32, 32), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True, help="MiniLLaVA 权重目录（含 config.json 与 model.pt）")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--cifar10-dir", type=str, default="", help="CIFAR-10 数据目录，抽取留出集固定样例")
    source.add_argument("--image", type=Path, default=None, help="单张待推理图片路径")
    parser.add_argument("--num-samples", type=int, default=5, help="留出集的前 N 张，合成集最多 40 张")
    args = parser.parse_args()
    if args.num_samples < 1:
        parser.error("--num-samples 必须为正整数")

    import torch
    from mini_llava import MiniLLaVA, build_vqa_batch, load_cifar10_vqa_tensors, make_minillava_splits

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MiniLLaVA.from_pretrained(args.ckpt, map_location=device).to(device).eval()
    num_classes = int(model.config.get("num_classes", 4))
    try:
        label_names = resolve_label_names(
            num_classes, use_cifar=bool(args.cifar10_dir), single_image=args.image is not None
        )
    except ValueError as exc:
        parser.error(str(exc))
    pred_pos = 1 + model.vision_encoder.num_patches

    print(f"[MiniLLaVA Infer] loaded={args.ckpt} device={device} config={model.config}")

    if args.image is not None:
        xb = preprocess_image_to_tensor(args.image).to(device)
        dummy_cls = torch.zeros((1,), dtype=torch.long, device=device)
        ids_b, lbls_b = build_vqa_batch(xb, dummy_cls, image_token_id=model.image_token_id)
        with torch.no_grad():
            logits, _ = model(xb, ids_b, lbls_b)
            tok = int(logits[0, pred_pos, :].argmax(dim=-1).item())
        cls_id = tok - 10
        name = label_names[cls_id] if 0 <= cls_id < len(label_names) else f"token_{tok}"
        print(f"image={args.image} -> pred_token={tok} ({name})")
        return 0

    if args.cifar10_dir:
        _, _, te_imgs, te_cls = load_cifar10_vqa_tensors(args.cifar10_dir, max_train=16, max_test=max(args.num_samples, 16), device=device)
    else:
        _, test_ds = make_minillava_splits()
        te_imgs, te_cls = test_ds.tensors[0].to(device), test_ds.tensors[1].to(device)

    n = min(args.num_samples, len(te_imgs))
    print(f"heldout_samples={n} requested={args.num_samples}")
    xb, yb = te_imgs[:n], te_cls[:n]
    ids_b, lbls_b = build_vqa_batch(xb, yb, image_token_id=model.image_token_id)
    with torch.no_grad():
        logits, loss = model(xb, ids_b, lbls_b)
        preds = logits[:, pred_pos, :].argmax(dim=-1)
    for i in range(n):
        gt_idx = int(yb[i].item())
        pr_tok = int(preds[i].item())
        pr_idx = pr_tok - 10
        gt_name = label_names[gt_idx] if 0 <= gt_idx < len(label_names) else str(gt_idx)
        pr_name = label_names[pr_idx] if 0 <= pr_idx < len(label_names) else f"token_{pr_tok}"
        print(f"sample[{i}] gt={gt_name} (tok={10+gt_idx}) | pred={pr_name} (tok={pr_tok}) | match={pr_tok == 10 + gt_idx}")
    print(f"fixed_samples_loss={loss.item():.4f}")
    print(f"fixed_samples_correct={int(preds.eq(yb + 10).sum().item())}/{n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
