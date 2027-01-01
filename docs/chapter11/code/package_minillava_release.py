"""将 MiniLLaVA CIFAR-10 训练成果打成带版本号的本地可复现压缩包，并支持干净目录解包与 SHA-256 校验。

打包内容：
  - ckpt/          : 原始 MiniLLaVA 权重（config.json、model.pt、train_metrics.jsonl、README.md）
  - hf_export/     : 标准 Hugging Face PreTrainedModel 导出权重
  - samples/       : 3 张固定 CIFAR-10 留出集真实自然样图（PNG）+ 预期标签与模型预测清单
  - manifest.json  : 版本号、数据来源、样本选择、可用的训练元数据与推理命令
  - SHA256SUMS.txt : 包内全部文件的 SHA-256 校验值

运行：
    python docs/chapter11/code/package_minillava_release.py \
      --ckpt output/minillava_cifar10_ckpt \
      --hf-dir output/minillava_cifar10_hf_export \
      --cifar10-dir output/cifar10_data \
      --version 1.0.0 \
      --out-zip output/releases/minillava-cifar10-v1.0.0.zip
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from infer_minillava import CIFAR10_LABELS


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256_manifest(root_dir: Path) -> tuple[int, list[str]]:
    """校验解包目录下的 SHA256SUMS.txt，返回 (已校验文件数, 不匹配/缺失文件列表)。"""
    sums_file = root_dir / "SHA256SUMS.txt"
    if not sums_file.is_file():
        return 0, ["SHA256SUMS.txt missing"]
    errors: list[str] = []
    checked = 0
    for line in sums_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected_hash, rel_path = line.split("  ", 1)
        target = root_dir / rel_path
        if not target.is_file():
            errors.append(f"MISSING: {rel_path}")
            continue
        actual_hash = sha256_file(target)
        checked += 1
        if actual_hash != expected_hash:
            errors.append(f"MISMATCH: {rel_path}")
    if not checked:
        errors.append("no files verified")
    return checked, errors


def build_release_bundle(
    ckpt_dir: Path,
    hf_dir: Path,
    cifar10_dir: str,
    version: str,
    out_zip: Path,
) -> Path:
    import numpy as np
    import torch
    from PIL import Image

    from mini_llava import MiniLLaVA, build_vqa_batch, load_cifar10_vqa_tensors

    from safetensors.torch import load_file

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(dir=out_zip.parent))
    try:
        (stage_dir / "ckpt").mkdir(parents=True, exist_ok=True)
        (stage_dir / "hf_export").mkdir(parents=True, exist_ok=True)
        (stage_dir / "samples").mkdir(parents=True, exist_ok=True)

        for fname in ("config.json", "model.pt", "train_metrics.jsonl", "README.md"):
            src = ckpt_dir / fname
            shutil.copy2(src, stage_dir / "ckpt" / fname)

        if hf_dir.is_dir():
            for item in hf_dir.iterdir():
                if item.is_file():
                    shutil.copy2(item, stage_dir / "hf_export" / item.name)

        # 导出 3 张固定 CIFAR-10 留出样图并记录固定推理输出
        _, _, te_imgs, te_cls = load_cifar10_vqa_tensors(cifar10_dir, max_train=16, max_test=16, device=torch.device("cpu"))
        model = MiniLLaVA.from_pretrained(stage_dir / "ckpt", map_location="cpu").eval()
        config = json.loads((stage_dir / "ckpt/config.json").read_text(encoding="utf-8"))
        hf_config = json.loads((stage_dir / "hf_export/config.json").read_text(encoding="utf-8"))
        if any(hf_config.get(key) != value for key, value in config.items()):
            raise ValueError("HF config differs from checkpoint")
        hf_weights = load_file(str(stage_dir / "hf_export" / "model.safetensors"))
        weights = model.state_dict()
        if set(hf_weights) != {"core." + k for k in weights} or any(
            not torch.equal(v, hf_weights["core." + k]) for k, v in weights.items()
        ):
            raise ValueError("HF weights differ from checkpoint")
        training = {"metrics": "ckpt/train_metrics.jsonl"}
        state_path = ckpt_dir / "training_state.pt"
        if state_path.is_file():
            state = torch.load(state_path, weights_only=True, map_location="cpu")
            training.update({k: state[k] for k in ("dataset", "stage1_epochs", "stage2_epochs",
                                                  "unfreeze_vision") if k in state})
        pred_pos = 1 + model.vision_encoder.num_patches

        sample_entries: list[dict] = []
        for idx in (0, 1, 3):
            tensor_img = te_imgs[idx]
            gt_id = int(te_cls[idx].item())
            gt_name = CIFAR10_LABELS[gt_id]
            arr = (tensor_img.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
            png_rel = f"samples/sample_{idx}_{gt_name}.png"
            Image.fromarray(arr).save(stage_dir / png_rel)

            ids_b, lbls_b = build_vqa_batch(tensor_img.unsqueeze(0), torch.tensor([gt_id]), image_token_id=model.image_token_id)
            with torch.no_grad():
                logits, _ = model(tensor_img.unsqueeze(0), ids_b, lbls_b)
                pred_tok = int(logits[0, pred_pos, :].argmax(dim=-1).item())
            pred_cls = pred_tok - 10
            pred_name = CIFAR10_LABELS[pred_cls] if 0 <= pred_cls < len(CIFAR10_LABELS) else f"token_{pred_tok}"
            sample_entries.append({
                "index": idx,
                "file": png_rel,
                "gt_label": gt_name,
                "expected_pred_token": pred_tok,
                "expected_pred_label": pred_name,
            })

        cifar_root = Path(cifar10_dir)
        uses_parquet = (
            (cifar_root / "train-00000-of-00001.parquet").is_file()
            and (cifar_root / "test-00000-of-00001.parquet").is_file()
        )
        manifest = {
            "package": f"minillava-cifar10-v{version}",
            "version": version,
            "dataset": {
                "name": "CIFAR-10",
                "loader": "parquet" if uses_parquet else "torchvision",
                "training": training,
            },
            "single_image_infer_command": "python docs/chapter11/code/infer_minillava.py --ckpt ./ckpt --image ./samples/sample_3_airplane.png",
            "fixed_samples": sample_entries,
        }
        (stage_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        # 写入 SHA256SUMS.txt（按相对路径排序）
        checksum_lines: list[str] = []
        for fpath in sorted(p for p in stage_dir.rglob("*") if p.is_file()):
            rel = fpath.relative_to(stage_dir).as_posix()
            checksum_lines.append(f"{sha256_file(fpath)}  {rel}")
        (stage_dir / "SHA256SUMS.txt").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

        out_zip.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for fpath in sorted(p for p in stage_dir.rglob("*") if p.is_file()):
                zf.write(fpath, arcname=fpath.relative_to(stage_dir).as_posix())

    finally:
        shutil.rmtree(stage_dir)
    return out_zip


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, default=Path("output/minillava_cifar10_ckpt"))
    parser.add_argument("--hf-dir", type=Path, default=Path("output/minillava_cifar10_hf_export"))
    parser.add_argument("--cifar10-dir", type=str, default="output/cifar10_data")
    parser.add_argument("--version", type=str, default="1.0.0")
    parser.add_argument("--out-zip", type=Path, default=Path("output/releases/minillava-cifar10-v1.0.0.zip"))
    args = parser.parse_args()

    out = build_release_bundle(args.ckpt, args.hf_dir, args.cifar10_dir, args.version, args.out_zip)
    print(f"[MiniLLaVA Package] Created {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
