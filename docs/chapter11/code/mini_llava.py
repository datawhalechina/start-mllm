"""第十一章（3/3）：从零搭建 MiniLLaVA（ViT + 2 层 MLP + RMSNorm/RoPE/GQA/SwiGLU LLM）。

对应论文：LLaVA (arXiv:2304.08485)、LLaVA-1.5 (arXiv:2310.03744)、TinyLLaVA (arXiv:2402.14289)。
完整演示：
  1. IMAGE_TOKEN_ID -> N_v 个连续视觉 embedding 的序列展开，以及 attention_mask / -100 labels 对齐
  2. 两阶段训练循环（Stage 1 仅训练 Connector 验证 LLM 无梯度 -> Stage 2 解冻 LLM 联合微调）
  3. 视觉证据敏感度对照（原图 vs 换图 vs 全零遮图，证明模型确实读取图像）

从仓库根运行：python docs/chapter11/code/mini_llava.py --stage1-epochs 6 --stage2-epochs 12
"""

from __future__ import annotations

import argparse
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
        def __init__(self, image_token_id: int = 1, vocab_size: int = 32, d_vis: int = 64, d_lm: int = 64) -> None:
            super().__init__()
            self.image_token_id = image_token_id
            self.vision_encoder = MiniViT(image_size=32, patch_size=8, embed_dim=d_vis, depth=2, num_heads=4, num_classes=4)
            self.connector = MLPConnector(d_vis, d_lm)
            self.llm = MiniCausalLM(vocab_size=vocab_size, dim=d_lm, depth=2)

        def set_training_stage(self, stage: int) -> None:
            for p in self.vision_encoder.parameters():
                p.requires_grad = False
            for p in self.connector.parameters():
                p.requires_grad = True
            for p in self.llm.parameters():
                p.requires_grad = (stage == 2)

        def prepare_multimodal_embeds(self, images: torch.Tensor, input_ids: torch.Tensor, labels: torch.Tensor):
            # 注意：若前有可训练参数需梯度，不能把 LLM 包进 no_grad；视觉编码器全冻结可用 no_grad 提特征
            with torch.no_grad():
                vis_feats = self.vision_encoder.forward_features(images)  # [B, N_v, D_vis]
            vis_embeds = self.connector(vis_feats)  # [B, N_v, D_lm]
            n_vis = vis_embeds.shape[1]

            batch_embeds, batch_labels = [], []
            for i in range(input_ids.shape[0]):
                ids_list = input_ids[i].tolist()
                lbl_list = labels[i].tolist()
                pos, _, aligned_lbl = expand_multimodal_sequence_spec(ids_list, lbl_list, self.image_token_id, n_vis)
                prefix_emb = self.llm.embed_tokens(input_ids[i, :pos])
                suffix_emb = self.llm.embed_tokens(input_ids[i, pos + 1:])
                batch_embeds.append(torch.cat([prefix_emb, vis_embeds[i], suffix_emb], dim=0))
                batch_labels.append(torch.tensor(aligned_lbl, dtype=labels.dtype, device=labels.device))
            return torch.stack(batch_embeds, dim=0), torch.stack(batch_labels, dim=0)

        def forward(self, images: torch.Tensor, input_ids: torch.Tensor, labels: torch.Tensor):
            embeds, aligned_labels = self.prepare_multimodal_embeds(images, input_ids, labels)
            return self.llm.forward_embeds(embeds, aligned_labels)

    def build_vqa_batch(images: torch.Tensor, class_ids: torch.Tensor, image_token_id: int = 1):
        """构造极简 VQA 序列：[BOS=2, IMG=1, QUESTION=3, ANS_TOKEN=(10+cls), EOS=4]。"""
        bsz = images.shape[0]
        ans = 10 + class_ids
        input_ids = torch.stack(
            [torch.full((bsz,), 2), torch.full((bsz,), image_token_id), torch.full((bsz,), 3), ans, torch.full((bsz,), 4)],
            dim=1,
        )
        labels = input_ids.clone()
        labels[:, :3] = -100  # 仅监督答案与 EOS，屏蔽 BOS/IMG/问题
        return input_ids, labels

    def main() -> None:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--stage1-epochs", type=int, default=6)
        parser.add_argument("--stage2-epochs", type=int, default=12)
        args = parser.parse_args()

        torch.manual_seed(42)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        train_ds, test_ds = make_synthetic_shape_dataset(n_train=160, n_test=40)
        tr_imgs, tr_cls = train_ds.tensors[0].to(device), train_ds.tensors[1].to(device)
        te_imgs, te_cls = test_ds.tensors[0].to(device), test_ds.tensors[1].to(device)

        model = MiniLLaVA(image_token_id=1, vocab_size=20, d_vis=64, d_lm=64).to(device)

        # Stage 1: 冻结 Vision + LLM，只训练 Connector
        model.set_training_stage(stage=1)
        opt1 = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=4e-3)
        tr_ids, tr_lbls = build_vqa_batch(tr_imgs, tr_cls)
        for epoch in range(1, args.stage1_epochs + 1):
            model.train()
            _, loss = model(tr_imgs, tr_ids, tr_lbls)
            opt1.zero_grad()
            loss.backward()
            # 验收 Stage 1：LLM 参数被冻结无梯度，而 Connector 从答案损失收到反向梯度！
            assert all(p.grad is None for p in model.llm.parameters())
            assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.connector.parameters())
            opt1.step()
            print(f"[MiniLLaVA Stage 1] epoch {epoch}/{args.stage1_epochs} loss={loss.item():.4f}")

        # Stage 2: 联合训练 Connector + LLM
        model.set_training_stage(stage=2)
        opt2 = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-3)
        for epoch in range(1, args.stage2_epochs + 1):
            model.train()
            _, loss = model(tr_imgs, tr_ids, tr_lbls)
            opt2.zero_grad()
            loss.backward()
            opt2.step()
            if epoch % 3 == 0 or epoch == args.stage2_epochs:
                print(f"[MiniLLaVA Stage 2] epoch {epoch}/{args.stage2_epochs} loss={loss.item():.4f}")

        # 阶段 3 视觉证据敏感度对照：原图 vs 换图 vs 遮图
        model.eval()
        te_ids, te_lbls = build_vqa_batch(te_imgs, te_cls)
        swapped_imgs = torch.roll(te_imgs, shifts=1, dims=0)
        zero_imgs = torch.zeros_like(te_imgs)
        with torch.no_grad():
            _, loss_normal = model(te_imgs, te_ids, te_lbls)
            _, loss_swapped = model(swapped_imgs, te_ids, te_lbls)
            _, loss_zero = model(zero_imgs, te_ids, te_lbls)
            logits_norm, _ = model(te_imgs, te_ids, te_lbls)
            # 展开后序列：[BOS(0), IMG(1..16), QUESTION(17), ANS(18), EOS(19)]；位置 17 的 logits 预测位置 18 的答案
            pred_pos = 1 + model.vision_encoder.num_patches
            ans_preds = logits_norm[:, pred_pos, :].argmax(dim=-1)
            acc = float((ans_preds == (10 + te_cls)).float().mean().item())

        print(f"Visual evidence check: normal loss={loss_normal.item():.4f} (acc={acc*100:.1f}%), swapped={loss_swapped.item():.4f}, zero={loss_zero.item():.4f}")
        if args.stage2_epochs >= 10:
            assert acc >= 0.85
            assert loss_normal.item() < loss_swapped.item()
            assert loss_normal.item() < loss_zero.item()
        print("self-test: PASS (2-stage freeze/unfreeze grad flow + visual counterfactual test)")


if __name__ == "__main__":
    if torch is None:
        raise SystemExit("Please install torch (pip install -r docs/chapter11/code/requirements.txt) to run MiniLLaVA training.")
    main()
