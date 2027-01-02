"""第十一章（3/3）：从零搭建 MiniLLaVA（ViT + 2 层 MLP + RMSNorm/RoPE/GQA/SwiGLU LLM）。

对应论文：LLaVA (arXiv:2304.08485)、LLaVA-1.5 (arXiv:2310.03744)、TinyLLaVA (arXiv:2402.14289)。
完整演示：
  1. IMAGE_TOKEN_ID -> N_v 个连续视觉 embedding 的序列展开，以及 attention_mask / -100 labels 对齐
  2. 两阶段训练循环（Stage 1 仅训练 Connector 验证 LLM 无梯度 -> Stage 2 解冻 LLM 联合微调）
  3. 视觉证据敏感度对照（原图、换图与全零遮图，观察模型对图像变化的响应）

从仓库根运行：python docs/chapter11/code/mini_llava.py --stage1-epochs 6 --stage2-epochs 12
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys


def expand_multimodal_sequence_spec(
    input_ids: list[int],
    labels: list[int],
    image_token_id: int,
    num_vision_tokens: int,
) -> tuple[int, list[int], list[int]]:
    """纯标准库规格函数：把单个 image_token_id 展开为 num_vision_tokens 个占位并同步对齐 labels。

    返回 (image_insert_pos, expanded_attention_mask, expanded_labels)。
    视觉特征位置不参与文本预测监督，labels 全部填入 -100。
    """
    if len(input_ids) != len(labels):
        raise ValueError("input_ids 与 labels 长度必须一致")
    positions = [idx for idx, tid in enumerate(input_ids) if tid == image_token_id]
    if len(positions) != 1:
        raise ValueError(f"单图样本要求恰好含 1 个 image_token_id={image_token_id}，实际找到 {len(positions)} 个")
    if num_vision_tokens <= 0:
        raise ValueError("num_vision_tokens 必须大于 0")
    pos = positions[0]
    expanded_labels = labels[:pos] + [-100] * num_vision_tokens + labels[pos + 1:]
    expanded_mask = [1] * len(expanded_labels)
    return pos, expanded_mask, expanded_labels


try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - 仅在无 PyTorch 环境下保持纯标准库函数可导入
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


if torch is not None:
    _HERE = Path(__file__).resolve().parent
    if str(_HERE) not in sys.path:
        sys.path.insert(0, str(_HERE))
    from mini_vit import MiniViT, make_synthetic_shape_dataset

    def make_minillava_splits():
        """训练、推理和导出共用同一划分。合成器生成训练图后才开始抽取留出图的噪声。"""
        return make_synthetic_shape_dataset(n_train=160, n_test=40, seed=42)

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return x * inv_rms * self.weight

    def apply_rope_torch(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """对 [B, H, T, d_h] 张量应用旋转位置编码。"""
        _, _, seq_len, d_head = q.shape
        pos = torch.arange(seq_len, device=q.device, dtype=q.dtype).unsqueeze(1)
        freq_idx = torch.arange(0, d_head, 2, device=q.device, dtype=q.dtype)
        freqs = pos / (10000.0 ** (freq_idx / d_head))
        cos = freqs.cos()[None, None, :, :]
        sin = freqs.sin()[None, None, :, :]

        def rotate(x: torch.Tensor) -> torch.Tensor:
            x_even, x_odd = x[..., 0::2], x[..., 1::2]
            out_even = x_even * cos - x_odd * sin
            out_odd = x_even * sin + x_odd * cos
            return torch.stack((out_even, out_odd), dim=-1).flatten(-2)

        return rotate(q), rotate(k)

    class GroupedQueryAttention(nn.Module):
        def __init__(self, dim: int, num_q_heads: int, num_kv_heads: int) -> None:
            super().__init__()
            assert dim % num_q_heads == 0 and num_q_heads % num_kv_heads == 0
            self.num_q_heads = num_q_heads
            self.num_kv_heads = num_kv_heads
            self.head_dim = dim // num_q_heads
            self.q_proj = nn.Linear(dim, num_q_heads * self.head_dim, bias=False)
            self.k_proj = nn.Linear(dim, num_kv_heads * self.head_dim, bias=False)
            self.v_proj = nn.Linear(dim, num_kv_heads * self.head_dim, bias=False)
            self.o_proj = nn.Linear(dim, dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            bsz, seq_len, dim = x.shape
            q = self.q_proj(x).view(bsz, seq_len, self.num_q_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            q, k = apply_rope_torch(q, k)
            repeats = self.num_q_heads // self.num_kv_heads
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            causal = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(causal, float("-inf"))
            attn = F.softmax(scores, dim=-1)
            out = (attn @ v).transpose(1, 2).contiguous().view(bsz, seq_len, dim)
            return self.o_proj(out)

    class SwiGLU(nn.Module):
        def __init__(self, dim: int, hidden_dim: int) -> None:
            super().__init__()
            self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
            self.w_up = nn.Linear(dim, hidden_dim, bias=False)
            self.w_down = nn.Linear(hidden_dim, dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

    class ModernDecoderBlock(nn.Module):
        def __init__(self, dim: int, num_q_heads: int, num_kv_heads: int) -> None:
            super().__init__()
            self.norm1 = RMSNorm(dim)
            self.attn = GroupedQueryAttention(dim, num_q_heads, num_kv_heads)
            self.norm2 = RMSNorm(dim)
            self.ffn = SwiGLU(dim, dim * 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.attn(self.norm1(x))
            x = x + self.ffn(self.norm2(x))
            return x

    class MiniCausalLM(nn.Module):
        """与 happy-llm LLaMA2 同构的现代小型解码器。"""

        def __init__(self, vocab_size: int = 32, dim: int = 64, depth: int = 2) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab_size, dim)
            self.layers = nn.ModuleList([ModernDecoderBlock(dim, num_q_heads=4, num_kv_heads=2) for _ in range(depth)])
            self.norm = RMSNorm(dim)
            self.lm_head = nn.Linear(dim, vocab_size, bias=False)

        def forward_embeds(self, inputs_embeds: torch.Tensor, labels: torch.Tensor | None = None):
            h = inputs_embeds
            for layer in self.layers:
                h = layer(h)
            logits = self.lm_head(self.norm(h))
            loss = None
            if labels is not None:
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.shape[-1]),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )
            return logits, loss

    class MLPConnector(nn.Module):
        """LLaVA-1.5 两层 MLP 连接器。"""

        def __init__(self, d_vis: int, d_lm: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(d_vis, d_lm),
                nn.GELU(),
                nn.Linear(d_lm, d_lm),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    class MiniLLaVA(nn.Module):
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
        ) -> None:
            super().__init__()
            self.config = {
                "model_type": "mini_llava",
                "image_token_id": int(image_token_id),
                "vocab_size": int(vocab_size),
                "d_vis": int(d_vis),
                "d_lm": int(d_lm),
                "patch_size": int(patch_size),
                "vision_depth": int(vision_depth),
                "llm_depth": int(llm_depth),
                "num_classes": int(num_classes),
            }
            self.image_token_id = image_token_id
            self.vision_encoder = MiniViT(
                image_size=32,
                patch_size=patch_size,
                embed_dim=d_vis,
                depth=vision_depth,
                num_heads=4,
                num_classes=num_classes,
            )
            self.connector = MLPConnector(d_vis, d_lm)
            self.llm = MiniCausalLM(vocab_size=vocab_size, dim=d_lm, depth=llm_depth)

        def save_pretrained(self, save_dir: str | Path) -> Path:
            """以 Hugging Face 风格目录保存 config.json 与权重文件 model.pt。"""
            out = Path(save_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "config.json").write_text(json.dumps(self.config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            torch.save(self.state_dict(), out / "model.pt")
            return out

        @classmethod
        def from_pretrained(cls, load_dir: str | Path, map_location: str | torch.device = "cpu") -> "MiniLLaVA":
            """从 save_pretrained 导出的目录重建结构并恢复权重。"""
            src = Path(load_dir)
            cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
            model = cls(
                image_token_id=cfg["image_token_id"],
                vocab_size=cfg["vocab_size"],
                d_vis=cfg["d_vis"],
                d_lm=cfg["d_lm"],
                patch_size=cfg.get("patch_size", 8),
                vision_depth=cfg.get("vision_depth", 2),
                llm_depth=cfg.get("llm_depth", 2),
                num_classes=cfg.get("num_classes", 4),
            )
            state = torch.load(src / "model.pt", map_location=map_location, weights_only=True)
            model.load_state_dict(state)
            return model

        def set_training_stage(self, stage: int, *, unfreeze_vision_in_stage2: bool = False) -> None:
            for p in self.vision_encoder.parameters():
                p.requires_grad = (stage == 2 and unfreeze_vision_in_stage2)
            for p in self.connector.parameters():
                p.requires_grad = True
            for p in self.llm.parameters():
                p.requires_grad = (stage == 2)

        def prepare_multimodal_embeds(self, images: torch.Tensor, input_ids: torch.Tensor, labels: torch.Tensor):
            if input_ids.ndim != 2 or labels.shape != input_ids.shape or len(images) != len(input_ids):
                raise ValueError("单图批次要求 input_ids 和 labels 同为 [B,T]，每行对应一张图片")
            is_image = input_ids.eq(self.image_token_id)
            if not is_image.sum(dim=1).eq(1).all():
                raise ValueError("每条单图样本要求恰好含 1 个 image_token_id")
            # 视觉编码器全冻结时用 no_grad 提特征；若 Stage 2 显式解冻视觉塔则保留梯度
            vis_trainable = any(p.requires_grad for p in self.vision_encoder.parameters())
            if vis_trainable:
                vis_feats = self.vision_encoder.forward_features(images)  # [B, N_v, D_vis]
            else:
                with torch.no_grad():
                    vis_feats = self.vision_encoder.forward_features(images)
            vis_embeds = self.connector(vis_feats)  # [B, N_v, D_lm]
            n_vis = vis_embeds.shape[1]

            # 用同一张索引表展开 embedding 和监督标签。逐行参考答案见 expand_multimodal_sequence_spec。
            # 先将占位符替换为合法 ID，允许使用词表外的图像标记。该位置的词向量不会被选中。
            bsz, n_text = input_ids.shape
            text = self.llm.embed_tokens(input_ids.masked_fill(is_image, 0))
            source = torch.cat([text, vis_embeds], dim=1)
            targets = torch.cat([labels, labels.new_full((bsz, n_vis), -100)], dim=1)
            pos = is_image.long().argmax(dim=1, keepdim=True)
            col = torch.arange(n_text + n_vis - 1, device=input_ids.device)[None, :]
            offset = col - pos
            # 前缀沿用原列，视觉区取末尾追加的特征，后缀跳过原占位符。
            index = torch.where(offset < 0, col, torch.where(offset < n_vis, n_text + offset, col - n_vis + 1))
            embeds = source.gather(1, index.unsqueeze(-1).expand(-1, -1, source.size(-1)))
            return embeds, targets.gather(1, index)

        def forward(self, images: torch.Tensor, input_ids: torch.Tensor, labels: torch.Tensor):
            embeds, aligned_labels = self.prepare_multimodal_embeds(images, input_ids, labels)
            return self.llm.forward_embeds(embeds, aligned_labels)

    def build_vqa_batch(images: torch.Tensor, class_ids: torch.Tensor, image_token_id: int = 1):
        """构造极简 VQA 序列：[BOS=2, IMG=1, QUESTION=3, ANS_TOKEN=(10+cls), EOS=4]。"""
        bsz = images.shape[0]
        device = class_ids.device
        ans = 10 + class_ids
        input_ids = torch.stack(
            [
                torch.full((bsz,), 2, dtype=torch.long, device=device),
                torch.full((bsz,), image_token_id, dtype=torch.long, device=device),
                torch.full((bsz,), 3, dtype=torch.long, device=device),
                ans,
                torch.full((bsz,), 4, dtype=torch.long, device=device),
            ],
            dim=1,
        )
        labels = input_ids.clone()
        labels[:, :3] = -100  # 仅监督答案与 EOS，屏蔽 BOS/IMG/问题
        return input_ids, labels

    def load_cifar10_vqa_tensors(data_dir: str, max_train: int, max_test: int, device: torch.device):
        """加载经典真实自然图像数据集 CIFAR-10（优先读取本地 parquet 镜像，否则调用 torchvision）。"""
        if max_train < 1 or max_test < 1:
            raise ValueError("max_train 和 max_test 必须为正整数")
        import io
        from PIL import Image

        root = Path(data_dir)
        tr_pq = root / "train-00000-of-00001.parquet"
        te_pq = root / "test-00000-of-00001.parquet"
        if tr_pq.is_file() and te_pq.is_file():
            import numpy as np
            import pyarrow.parquet as pq  # type: ignore

            def _read_pq(path: Path, limit: int):
                table = pq.read_table(path, columns=["img", "label"]).slice(0, limit)
                imgs_col = table["img"].to_pylist()
                lbls_col = table["label"].to_pylist()
                tensors = []
                for item in imgs_col:
                    raw = item["bytes"] if isinstance(item, dict) else item
                    arr = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.float32) / 255.0
                    tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
                return torch.stack(tensors, dim=0).to(device), torch.tensor(lbls_col, dtype=torch.long, device=device)

            tr_imgs, tr_cls = _read_pq(tr_pq, max_train)
            te_imgs, te_cls = _read_pq(te_pq, max_test)
            return tr_imgs, tr_cls, te_imgs, te_cls

        from torchvision import datasets, transforms  # type: ignore

        tfm = transforms.ToTensor()
        train_raw = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=tfm)
        test_raw = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=tfm)
        n_tr = min(max_train, len(train_raw))
        n_te = min(max_test, len(test_raw))
        tr_imgs = torch.stack([train_raw[i][0] for i in range(n_tr)], dim=0).to(device)
        tr_cls = torch.tensor([train_raw[i][1] for i in range(n_tr)], dtype=torch.long, device=device)
        te_imgs = torch.stack([test_raw[i][0] for i in range(n_te)], dim=0).to(device)
        te_cls = torch.tensor([test_raw[i][1] for i in range(n_te)], dtype=torch.long, device=device)
        return tr_imgs, tr_cls, te_imgs, te_cls

    def _write_model_card(
        saved_dir: Path,
        *,
        dataset_name: str,
        config: dict,
        stage1_epochs: int,
        stage2_epochs: int,
        unfreeze_vision: bool,
        acc_before: float,
        loss_before: float,
        acc: float,
        loss_normal: float,
        loss_swapped: float,
        loss_zero: float,
        swapped_labels: int,
        heldout_size: int,
        max_diff: float,
        resumed: bool,
    ) -> None:
        card = f"""---
tags:
  - multimodal
  - vision-language
  - mini-llava
  - start-mllm
datasets:
  - {dataset_name}
---

# MiniLLaVA ({dataset_name})

由 [Start-MLLM](https://github.com/datawhalechina/start-mllm) 第十一章手写训练导出的轻量多模态语言模型检查点，用于教学演示 `MiniViT + MLPConnector + MiniCausalLM` 两阶段训练与 `<image>` 占位展开对齐。

## 模型配置

```json
{json.dumps(config, ensure_ascii=False, indent=2)}
```

## 训练前后对照与留出集验收结果

- **数据集**：`{dataset_name}`
- **训练轮次**：Stage 1 = `{stage1_epochs}` epochs（仅 Connector），Stage 2 = `{stage2_epochs}` epochs（Connector + LLM{' + Vision' if unfreeze_vision else ''}）
- **本次训练前（{'恢复的检查点' if resumed else '随机初始化'}）→ 本次训练后**：
  - 留出集 Loss：`{loss_before:.4f}` → **`{loss_normal:.4f}`**
  - 留出集准确率：`{acc_before * 100:.2f}%` → **`{acc * 100:.2f}%`**
- **视觉证据反事实检验**：`normal loss={loss_normal:.4f}` / `swapped={loss_swapped:.4f}` / `zero={loss_zero:.4f}`
- **换图范围**：留出集循环移位一位，{swapped_labels}/{heldout_size} 条的图片类别发生变化。始终按原标签计损失。
- **权重重载一致性**：`max_diff={max_diff:.2e}`

## 使用范围

固定问题、固定候选类别的教学模型。准确率只统计答案 token，损失还包含 EOS。
不能据此推断开放式问答能力。发布前请单独核对数据与权重的授权范围。

## 加载与推理示例

```python
from docs.chapter11.code.mini_llava import MiniLLaVA

model = MiniLLaVA.from_pretrained("path/to/checkpoint", map_location="cpu").eval()
```
"""
        (saved_dir / "README.md").write_text(card, encoding="utf-8")

    def main() -> None:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--stage1-epochs", type=int, default=6)
        parser.add_argument("--stage2-epochs", type=int, default=12)
        parser.add_argument("--batch-size", type=int, default=128)
        parser.add_argument("--cifar10-dir", type=str, default="", help="可选：使用真实 CIFAR-10 自然图像数据集训练")
        parser.add_argument("--max-train", type=int, default=5000, help="CIFAR-10 训练子集样本数")
        parser.add_argument("--max-test", type=int, default=1000, help="CIFAR-10 留出测试集样本数")
        parser.add_argument("--unfreeze-vision-stage2", action="store_true", help="Stage 2 同步解冻视觉塔（真实图像推荐开启）")
        parser.add_argument("--save-dir", type=str, default="", help="可选：保存 config.json、model.pt、training_state.pt、train_metrics.jsonl 与 Model Card README.md")
        parser.add_argument("--resume-from", type=str, default="", help="可选：从已保存目录恢复 MiniLLaVA 权重与优化器状态继续训练")
        parser.add_argument("--overwrite", action="store_true", help="允许覆盖 --save-dir 中已存在的 checkpoint")
        args = parser.parse_args()

        if args.batch_size < 1:
            parser.error("--batch-size 必须为正整数")
        if min(args.stage1_epochs, args.stage2_epochs) < 0:
            parser.error("epochs cannot be negative")
        if args.cifar10_dir.strip() and min(args.max_train, args.max_test) < 1:
            parser.error("--max-train 和 --max-test 必须为正整数")

        if args.save_dir:
            _docs_dir = Path(__file__).resolve().parents[2]
            if str(_docs_dir) not in sys.path:
                sys.path.insert(0, str(_docs_dir))
            from learner_io import validate_checkpoint_dir

            try:
                validate_checkpoint_dir(
                    Path(args.save_dir),
                    resume_from=Path(args.resume_from) if args.resume_from else None,
                    overwrite=args.overwrite,
                )
            except (ValueError, FileExistsError) as exc:
                parser.error(str(exc))

        torch.manual_seed(42)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_cifar = bool(args.cifar10_dir.strip())
        if use_cifar:
            tr_imgs, tr_cls, te_imgs, te_cls = load_cifar10_vqa_tensors(
                args.cifar10_dir, args.max_train, args.max_test, device
            )
            dataset_name = f"cifar10-{len(tr_imgs)}train-{len(te_imgs)}test"
        else:
            train_ds, test_ds = make_minillava_splits()
            tr_imgs, tr_cls = train_ds.tensors[0].to(device), train_ds.tensors[1].to(device)
            te_imgs, te_cls = test_ds.tensors[0].to(device), test_ds.tensors[1].to(device)
            dataset_name = "synthetic-shapes-4class"

        completed1 = completed2 = 0
        resumed_state: dict | None = None
        if args.resume_from:
            resume_dir = Path(args.resume_from)
            model = MiniLLaVA.from_pretrained(resume_dir, map_location=device).to(device)
            state_path = resume_dir / "training_state.pt"
            if not state_path.is_file():
                parser.error(f"续训需要完整训练检查点中的 training_state.pt，未在 {resume_dir} 找到")
            resumed_state = torch.load(state_path, map_location=device, weights_only=True)
            if "stage1_epochs" not in resumed_state or "stage2_epochs" not in resumed_state:
                parser.error("需要第十一章的两阶段训练状态。第十二章的检查点请用 ddp_minillava_train.py 续训。")
            completed1 = resumed_state["stage1_epochs"]
            completed2 = resumed_state["stage2_epochs"]
            if (resumed_state.get("dataset", dataset_name) != dataset_name
                    or model.config["num_classes"] != (10 if use_cifar else 4)):
                parser.error("checkpoint dataset mismatch")
            if completed2:
                if args.stage1_epochs:
                    print("Stage 2 checkpoint: skipping Stage 1")
                args.stage1_epochs = 0
                if resumed_state.get("unfreeze_vision", args.unfreeze_vision_stage2) != args.unfreeze_vision_stage2:
                    parser.error("checkpoint vision freeze policy mismatch")
            if "rng" in resumed_state:
                torch.set_rng_state(resumed_state["rng"].cpu())
                if device.type == "cuda" and "cuda_rng" in resumed_state:
                    torch.cuda.set_rng_state(resumed_state["cuda_rng"].cpu())
            print(
                f"[MiniLLaVA] Resumed checkpoint from {resume_dir} "
                f"(optimizer_state={'loaded' if resumed_state is not None else 'fresh'})"
            )
        elif use_cifar:
            model = MiniLLaVA(
                image_token_id=1,
                vocab_size=32,
                d_vis=128,
                d_lm=128,
                patch_size=4,
                vision_depth=4,
                llm_depth=2,
                num_classes=10,
            ).to(device)
        else:
            model = MiniLLaVA(image_token_id=1, vocab_size=20, d_vis=64, d_lm=64).to(device)

        metrics_log: list[dict] = []
        if args.resume_from:
            history = resume_dir / "train_metrics.jsonl"
            if history.exists():
                metrics_log = [json.loads(row) for row in history.read_text(encoding="utf-8").splitlines() if row]
        bs = min(args.batch_size, len(tr_imgs))
        pred_pos = 1 + model.vision_encoder.num_patches

        def _eval_split(imgs_eval: torch.Tensor) -> tuple[float, float]:
            model.eval()
            tot_loss, correct, count = 0.0, 0, 0
            with torch.no_grad():
                for start in range(0, len(imgs_eval), bs):
                    xb = imgs_eval[start : start + bs]
                    yb = te_cls[start : start + bs]
                    ids_b, lbls_b = build_vqa_batch(xb, yb)
                    logits_b, loss_b = model(xb, ids_b, lbls_b)
                    n_b = len(xb)
                    tot_loss += float(loss_b.item()) * n_b
                    preds_b = logits_b[:, pred_pos, :].argmax(dim=-1)
                    correct += int((preds_b == (10 + yb)).sum().item())
                    count += n_b
            return tot_loss / max(1, count), correct / max(1, count)

        loss_before, acc_before = _eval_split(te_imgs)
        print(f"[MiniLLaVA Before Train] heldout loss={loss_before:.4f} acc={acc_before*100:.1f}%")

        def _run_epoch(opt, check_stage1_grad: bool = False) -> float:
            model.train()
            perm = torch.randperm(len(tr_imgs), device=device) if use_cifar else torch.arange(len(tr_imgs), device=device)
            total_loss = 0.0
            for start in range(0, len(tr_imgs), bs):
                idx = perm[start : start + bs]
                xb, yb = tr_imgs[idx], tr_cls[idx]
                ids_b, lbls_b = build_vqa_batch(xb, yb)
                _, loss = model(xb, ids_b, lbls_b)
                opt.zero_grad()
                loss.backward()
                if check_stage1_grad:
                    assert all(p.grad is None for p in model.llm.parameters())
                    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.connector.parameters())
                opt.step()
                # 每条样本都监督答案和 EOS 两个 token。短尾批按真实样本数加权。
                total_loss += float(loss.item()) * len(idx)
            return total_loss / len(tr_imgs)

        # Stage 1: 冻结 Vision + LLM，只训练 Connector
        model.set_training_stage(stage=1)
        opt1 = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=4e-3 if not use_cifar else 2e-3)
        if resumed_state is not None:
            opt1.load_state_dict(resumed_state["opt1_state_dict"])
        for epoch in range(completed1 + 1, completed1 + args.stage1_epochs + 1):
            avg_loss = _run_epoch(opt1, check_stage1_grad=True)
            metrics_log.append({"stage": 1, "epoch": epoch, "loss": round(avg_loss, 6)})
            print(f"[MiniLLaVA Stage 1] epoch {epoch}/{completed1 + args.stage1_epochs} loss={avg_loss:.4f}")

        # Stage 2: 联合训练 Connector + LLM（真实图像可开启 --unfreeze-vision-stage2）
        model.set_training_stage(stage=2, unfreeze_vision_in_stage2=args.unfreeze_vision_stage2)
        opt2 = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-3 if not use_cifar else 1e-3)
        if completed2:
            opt2.load_state_dict(resumed_state["opt2_state_dict"])
        for epoch in range(completed2 + 1, completed2 + args.stage2_epochs + 1):
            avg_loss = _run_epoch(opt2, check_stage1_grad=False)
            metrics_log.append({"stage": 2, "epoch": epoch, "loss": round(avg_loss, 6)})
            if epoch % 3 == 0 or epoch == completed2 + args.stage2_epochs:
                print(f"[MiniLLaVA Stage 2] epoch {epoch}/{completed2 + args.stage2_epochs} loss={avg_loss:.4f}")

        # 阶段 3 视觉证据敏感度对照：原图 vs 换图 vs 遮图（分批评测避免大 batch 占显存）
        swapped_imgs = torch.roll(te_imgs, shifts=1, dims=0)
        swapped_labels = int(te_cls.ne(te_cls.roll(1)).sum().item())
        zero_imgs = torch.zeros_like(te_imgs)

        loss_normal, acc = _eval_split(te_imgs)
        loss_swapped, _ = _eval_split(swapped_imgs)
        loss_zero, _ = _eval_split(zero_imgs)

        print(f"Visual evidence check ({dataset_name}): normal loss={loss_normal:.4f} (acc={acc*100:.1f}%), swapped={loss_swapped:.4f}, zero={loss_zero:.4f}")
        print(f"swapped_label_changes={swapped_labels}/{len(te_cls)}")
        if args.save_dir:
            saved = model.save_pretrained(args.save_dir)
            torch.save(
                {
                    "dataset": dataset_name,
                    "rng": torch.get_rng_state(),
                    **({"cuda_rng": torch.cuda.get_rng_state()} if device.type == "cuda" else {}),
                    "unfreeze_vision": args.unfreeze_vision_stage2,
                    "stage1_epochs": completed1 + args.stage1_epochs,
                    "stage2_epochs": completed2 + args.stage2_epochs,
                    "opt1_state_dict": opt1.state_dict(),
                    "opt2_state_dict": opt2.state_dict(),
                },
                saved / "training_state.pt",
            )
            (saved / "train_metrics.jsonl").write_text(
                "\n".join(json.dumps(m, ensure_ascii=False) for m in metrics_log) + "\n",
                encoding="utf-8",
            )
            reloaded = MiniLLaVA.from_pretrained(saved, map_location=device).to(device).eval()
            te_ids4, te_lbls4 = build_vqa_batch(te_imgs[:4], te_cls[:4])
            with torch.no_grad():
                logits_ref, _ = model(te_imgs[:4], te_ids4, te_lbls4)
                logits_reloaded, _ = reloaded(te_imgs[:4], te_ids4, te_lbls4)
            max_diff = float((logits_ref - logits_reloaded).abs().max().item())
            assert max_diff < 1e-6, f"导出重载前后 logits 偏差过大: {max_diff}"
            _write_model_card(
                saved,
                dataset_name=dataset_name,
                config=model.config,
                stage1_epochs=completed1 + args.stage1_epochs,
                stage2_epochs=completed2 + args.stage2_epochs,
                unfreeze_vision=args.unfreeze_vision_stage2,
                acc_before=acc_before,
                loss_before=loss_before,
                acc=acc,
                loss_normal=loss_normal,
                loss_swapped=loss_swapped,
                loss_zero=loss_zero,
                swapped_labels=swapped_labels,
                heldout_size=len(te_cls),
                max_diff=max_diff,
                resumed=resumed_state is not None,
            )
            print(f"[MiniLLaVA] Saved & verified reload consistency at {saved} (max_diff={max_diff:.2e}, training_state.pt + README.md saved)")
        if swapped_labels == 0:
            print("循环换图没有改变任何类别，无法验收异类图片对照。")
            return
        total_stage2 = completed2 + args.stage2_epochs
        if not use_cifar and total_stage2 >= 10:
            assert acc >= 0.85
            assert loss_normal < loss_swapped
            assert loss_normal < loss_zero
        elif use_cifar and total_stage2 >= 5:
            assert loss_normal < loss_swapped
            assert loss_normal < loss_zero
        else:
            print("本次训练轮次较少，仅展示视觉对照结果，未执行阈值验收。")
            return
        print("self-test: PASS (visual counterfactual thresholds)")


if __name__ == "__main__":
    if torch is None:
        raise SystemExit("Please install torch (python -m pip install -r docs/chapter11/code/requirements.txt) to run MiniLLaVA training.")
    main()
