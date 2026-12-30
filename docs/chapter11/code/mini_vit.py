"""第十一章（1/3）：从零搭建 MiniViT（Dosovitskiy et al., arXiv:2010.11929）。

包含：
  - PatchEmbedding（等价 Conv2d(kernel_size=P, stride=P)）
  - 可学习 CLS token 与二维序列位置嵌入
  - Pre-Norm 多头自注意力编码块
  - forward_features() 输出去掉 CLS 的 [B, N, D_v] patch 序列供下游 VLM 复用

默认在合成 4 类 32x32 视觉形状数据集上运行。传入 --cifar10-dir 可在 CIFAR-10 上训练并测量准确率。
从仓库根运行：python docs/chapter11/code/mini_vit.py --epochs 4
"""

from __future__ import annotations

import argparse
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def compute_patch_grid(image_size: int, patch_size: int) -> tuple[int, int]:
    """校验尺寸整除并返回 (grid_size, num_patches)。"""
    if image_size <= 0 or patch_size <= 0 or image_size % patch_size != 0:
        raise ValueError(f"image_size={image_size} 必须能被 patch_size={patch_size} 整除")
    grid = image_size // patch_size
    return grid, grid * grid


class TransformerEncoderBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim 必须能被 num_heads 整除")
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class MiniViT(nn.Module):
    """教学版 ViT：支持图像分类 head 与返回 [B, N, D_v] patch 特征。"""

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 8,
        in_channels: int = 3,
        embed_dim: int = 64,
        depth: int = 3,
        num_heads: int = 4,
        num_classes: int = 4,
    ) -> None:
        super().__init__()
        _, num_patches = compute_patch_grid(image_size, patch_size)
        self.num_patches = num_patches
        self.embed_dim = embed_dim
        self.patch_embed = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim) * 0.02)
        self.blocks = nn.ModuleList([TransformerEncoderBlock(embed_dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def encode_sequence(self, x: torch.Tensor) -> torch.Tensor:
        # [B, C, H, W] -> [B, D_v, H_p, W_p] -> [B, N, D_v]
        patches = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(patches.shape[0], -1, -1)
        seq = torch.cat([cls, patches], dim=1) + self.pos_embed
        for block in self.blocks:
            seq = block(seq)
        return self.norm(seq)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """返回去掉 CLS token 后的视觉 patch 序列 [B, N, D_v]，供 Connector 消费。"""
        return self.encode_sequence(x)[:, 1:, :]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cls_out = self.encode_sequence(x)[:, 0, :]
        return self.head(cls_out)


def make_synthetic_shape_dataset(
    n_train: int = 240,
    n_test: int = 80,
    image_size: int = 32,
    seed: int = 42,
):
    """生成 4 类 32x32 RGB 形状图像（红横条、绿竖条、蓝斜线、黄色上下两条边）。"""
    gen = torch.Generator().manual_seed(seed)

    def build_split(count: int):
        xs = torch.zeros(count, 3, image_size, image_size)
        ys = torch.zeros(count, dtype=torch.long)
        for i in range(count):
            cls = i % 4
            ys[i] = cls
            shift = (i // 4) % 3 - 1
            c = image_size // 2 + shift
            if cls == 0:
                xs[i, 0, c - 3:c + 3, 4:-4] = 1.0  # 红横条
            elif cls == 1:
                xs[i, 1, 4:-4, c - 3:c + 3] = 1.0  # 绿竖条
            elif cls == 2:
                for p in range(4, image_size - 4):
                    xs[i, 2, p, min(image_size - 1, max(0, p + shift))] = 1.0  # 蓝对角
            else:
                xs[i, 0, 5:9, 5:-5] = 1.0
                xs[i, 1, 5:9, 5:-5] = 1.0
                xs[i, 0, -9:-5, 5:-5] = 1.0
                xs[i, 1, -9:-5, 5:-5] = 1.0
            xs[i] += 0.12 * torch.randn((3, image_size, image_size), generator=gen)
        return TensorDataset(xs, ys)

    return build_split(n_train), build_split(n_test)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            preds = model(xb).argmax(dim=-1)
            correct += int((preds == yb).sum().item())
            total += yb.shape[0]
    return correct / max(1, total)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--cifar10-dir", default="", help="可选：提供 CIFAR-10 数据目录以替代内置合成形状集")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs 和 --batch-size 必须为正整数")

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.cifar10_dir:
        import torchvision
        import torchvision.transforms as T

        transform = T.Compose([T.ToTensor(), T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        train_ds = torchvision.datasets.CIFAR10(args.cifar10_dir, train=True, download=True, transform=transform)
        test_ds = torchvision.datasets.CIFAR10(args.cifar10_dir, train=False, download=True, transform=transform)
        num_classes, patch_size, embed_dim, depth = 10, 4, 128, 6
    else:
        train_ds, test_ds = make_synthetic_shape_dataset()
        num_classes, patch_size, embed_dim, depth = 4, 8, 64, 3

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=64)

    model = MiniViT(
        image_size=32,
        patch_size=patch_size,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=4,
        num_classes=num_classes,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = F.cross_entropy(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(xb)
        acc = evaluate(model, test_loader, device)
        print(f"[MiniViT] epoch {epoch}/{args.epochs} loss={total_loss / len(train_ds):.4f} test_acc={acc*100:.1f}%")

    sample_x = next(iter(test_loader))[0][:2].to(device)
    feats = model.forward_features(sample_x)
    assert feats.shape == (2, model.num_patches, model.embed_dim)
    print(f"forward_features shape: {tuple(feats.shape)} (excludes CLS)")
    if not args.cifar10_dir and args.epochs >= 4:
        assert evaluate(model, test_loader, device) >= 0.85


if __name__ == "__main__":
    main()
