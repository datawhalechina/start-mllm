"""第十一章（2/3）：从零搭建 MiniCLIP（支持对称 InfoNCE 与 SigLIP 目标）。

对应论文：CLIP (arXiv:2103.00020)、SigLIP (arXiv:2303.15343)。
从仓库根运行：python docs/chapter11/code/mini_clip.py --loss infonce --epochs 12
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from mini_vit import MiniViT, make_synthetic_shape_dataset


class TinyTextEncoder(nn.Module):
    def __init__(self, vocab_size: int = 32, embed_dim: int = 64, max_len: int = 12) -> None:
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, embed_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=4, dim_feedforward=embed_dim * 2, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = input_ids.shape[1]
        x = self.token_emb(input_ids) + self.pos_emb[:, :seq_len, :]
        mask = torch.triu(torch.full((seq_len, seq_len), float("-inf"), device=x.device), diagonal=1)
        x = self.encoder(x, mask=mask)
        # 取序列末尾位置（对应 <eos>）作为全局文本特征
        return self.norm(x[:, -1, :])


class MiniCLIP(nn.Module):
    def __init__(self, proj_dim: int = 64) -> None:
        super().__init__()
        self.vision = MiniViT(image_size=32, patch_size=8, embed_dim=64, depth=2, num_heads=4, num_classes=4)
        self.text = TinyTextEncoder(vocab_size=32, embed_dim=64, max_len=8)
        self.img_proj = nn.Linear(64, proj_dim, bias=False)
        self.txt_proj = nn.Linear(64, proj_dim, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        self.siglip_bias = nn.Parameter(torch.tensor(-5.0))

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        cls_feat = self.vision.encode_sequence(images)[:, 0, :]
        return F.normalize(self.img_proj(cls_feat), dim=-1)

    def encode_text(self, token_ids: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.txt_proj(self.text(token_ids)), dim=-1)

    def forward(self, images: torch.Tensor, token_ids: torch.Tensor):
        img_emb = self.encode_image(images)
        txt_emb = self.encode_text(token_ids)
        scale = self.logit_scale.exp().clamp(max=100.0)
        sim = img_emb @ txt_emb.T
        return sim * scale, img_emb, txt_emb


def compute_clip_loss(logits: torch.Tensor, mode: str, siglip_bias: torch.Tensor | None = None) -> torch.Tensor:
    bsz = logits.shape[0]
    if mode == "infonce":
        targets = torch.arange(bsz, device=logits.device)
        return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))
    if mode == "siglip":
        if siglip_bias is not None:
            logits = logits + siglip_bias
        labels = 2.0 * torch.eye(bsz, device=logits.device) - 1.0  # 对角线 +1，非对角 -1
        return -F.logsigmoid(labels * logits).mean()
    raise ValueError(f"未知对比损失模式: {mode}")


def make_paired_shape_tokens():
    # 4 类形状对应 4 条固定词表 ID 序列（含末尾 EOS=9）
    prompts = torch.tensor(
        [
            [1, 2, 9],  # red horizontal bar
            [3, 4, 9],  # green vertical bar
            [5, 6, 9],  # blue diagonal
            [7, 8, 9],  # yellow box
        ],
        dtype=torch.long,
    )
    return prompts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loss", choices=("infonce", "siglip"), default="infonce")
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds, test_ds = make_synthetic_shape_dataset(n_train=120, n_test=40)
    train_imgs, _ = train_ds.tensors
    test_imgs, test_labels = (t.to(device) for t in test_ds.tensors)
    prompts = make_paired_shape_tokens().to(device)

    model = MiniCLIP(proj_dim=32).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-2)

    # 每步从 4 类各抽 1 张构造无重复类别冲突的 4x4 对比批次
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = len(train_imgs) // 4
        for step in range(n_batches):
            idx = torch.tensor([step * 4 + c for c in range(4)], dtype=torch.long)
            xb = train_imgs[idx].to(device)
            logits, _, _ = model(xb, prompts)
            loss = compute_clip_loss(logits, args.loss, model.siglip_bias)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
        # 每张留出图从 4 条固定文本中检索一条，用真实类别核对命中。
        model.eval()
        with torch.no_grad():
            logits, _, _ = model(test_imgs, prompts)
            i2t_acc = (logits.argmax(dim=1) == test_labels).float().mean().item()
        print(f"[MiniCLIP-{args.loss}] epoch {epoch}/{args.epochs} loss={total_loss/n_batches:.4f} test R@1={i2t_acc*100:.1f}%")

    if (args.loss == "infonce" and args.epochs >= 10) or (args.loss == "siglip" and args.epochs >= 18):
        # 四选一的学习自检要求达到随机基线的两倍（50%），不要求每张留出图都命中。
        assert i2t_acc >= 2 / len(prompts), "留出集图检文 R@1 低于随机基线的两倍"


if __name__ == "__main__":
    main()
