"""MiniLLaVA 的标准 Hugging Face Transformers PreTrainedModel 导出与加载验证脚本。

演示如何将第十一章手写的 MiniLLaVA 包装为标准 PreTrainedConfig / PreTrainedModel，
使用 save_pretrained() / from_pretrained() 导出与重载，并校验固定输入下导出前后 logits 完全一致。

运行：
    python docs/chapter11/code/hf_export_minillava.py --ckpt output/minillava_gpu_ckpt --export-dir output/minillava_hf_export
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import torch
from transformers import PretrainedConfig, PreTrainedModel

from mini_llava import MiniLLaVA, build_vqa_batch, make_minillava_splits
from infer_minillava import resolve_label_names


class MiniLLaVAConfig(PretrainedConfig):
    model_type = "mini_llava"

    def __init__(
        self,
        image_token_id: int = 1,
        vocab_size: int = 32,
        d_vis: int = 64,
        d_lm: int = 64,
        patch_size: int = 8,
        vision_depth: int = 2,
        llm_depth: int = 2,
        num_classes: int = 4,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.image_token_id = int(image_token_id)
        self.vocab_size = int(vocab_size)
        self.d_vis = int(d_vis)
        self.d_lm = int(d_lm)
        self.patch_size = int(patch_size)
        self.vision_depth = int(vision_depth)
        self.llm_depth = int(llm_depth)
        self.num_classes = int(num_classes)


class MiniLLaVAForConditionalGeneration(PreTrainedModel):
    config_class = MiniLLaVAConfig

    def __init__(self, config: MiniLLaVAConfig):
        super().__init__(config)
        self.core = MiniLLaVA(
            image_token_id=config.image_token_id,
            vocab_size=config.vocab_size,
            d_vis=config.d_vis,
            d_lm=config.d_lm,
            patch_size=config.patch_size,
            vision_depth=config.vision_depth,
            llm_depth=config.llm_depth,
            num_classes=config.num_classes,
        )

    def forward(self, images: torch.Tensor, input_ids: torch.Tensor, labels: torch.Tensor | None = None):
        if labels is None:
            labels = input_ids.clone()
            labels[:, :3] = -100
        return self.core(images, input_ids, labels)


def export_and_verify(ckpt_dir: Path | None, export_dir: Path, *, cifar10_dir: str = "") -> tuple[float, list[int]]:
    if export_dir.exists() and (not export_dir.is_dir() or any(export_dir.iterdir())):
        raise FileExistsError(f"请为导出选择新目录或空目录，避免覆盖已有权重：{export_dir}")
    torch.manual_seed(42)
    if ckpt_dir is not None:
        raw_model = MiniLLaVA.from_pretrained(ckpt_dir, map_location="cpu").eval()
    else:
        print("未传入 --ckpt，仅验证随机初始化模型的导出与重载。")
        raw_model = MiniLLaVA(image_token_id=1, vocab_size=20, d_vis=64, d_lm=64).eval()

    resolve_label_names(raw_model.config["num_classes"], use_cifar=bool(cifar10_dir), single_image=False)
    hf_cfg = MiniLLaVAConfig(**{k: v for k, v in raw_model.config.items() if k != "model_type"})
    hf_model = MiniLLaVAForConditionalGeneration(hf_cfg).eval()
    hf_model.core.load_state_dict(raw_model.state_dict())

    if cifar10_dir:
        from mini_llava import load_cifar10_vqa_tensors

        _, _, te_imgs, te_cls = load_cifar10_vqa_tensors(cifar10_dir, max_train=8, max_test=8, device=torch.device("cpu"))
        imgs, cls_ids = te_imgs[:4], te_cls[:4]
    else:
        _, test_ds = make_minillava_splits()
        imgs, cls_ids = test_ds.tensors[0][:4], test_ds.tensors[1][:4]
    ids, lbls = build_vqa_batch(imgs, cls_ids, image_token_id=raw_model.image_token_id)

    export_dir.mkdir(parents=True, exist_ok=True)
    hf_model.save_pretrained(export_dir)
    reloaded = MiniLLaVAForConditionalGeneration.from_pretrained(export_dir).eval()
    with torch.no_grad():
        logits_raw, _ = raw_model(imgs, ids, lbls)
        logits_hf, _ = reloaded(imgs, ids, lbls)
    max_diff = float((logits_raw - logits_hf).abs().max().item())
    assert max_diff < 1e-6, f"HF 导出前后 logits 不一致: {max_diff}"
    pred_pos = 1 + raw_model.vision_encoder.num_patches
    preds_raw = logits_raw[:, pred_pos, :].argmax(dim=-1).tolist()
    preds_hf = logits_hf[:, pred_pos, :].argmax(dim=-1).tolist()
    assert preds_raw == preds_hf, f"HF 导出前后预测 token 不一致: {preds_raw} vs {preds_hf}"
    return max_diff, preds_hf


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, default=None,
                        help="MiniLLaVA 目录（含 config.json 和 model.pt），省略时用随机初始化的模型演示导出")
    parser.add_argument("--cifar10-dir", type=str, default="", help="可选：使用真实 CIFAR-10 留出样本核对导出一致性")
    parser.add_argument("--export-dir", type=Path, default=Path("output/minillava_hf_export"))
    args = parser.parse_args()

    try:
        max_diff, preds = export_and_verify(args.ckpt, args.export_dir, cifar10_dir=args.cifar10_dir)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"[HF Export] Saved standard PreTrainedModel to {args.export_dir} (max_diff={max_diff:.2e}, fixed_preds={preds})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
