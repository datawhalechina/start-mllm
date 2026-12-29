# 第十一章 从零搭建 ViT、CLIP 与 Mini-LLaVA

承接 [第十章](../chapter10/第十章%20学习路线与开源项目实战建议.md) 的实践规划：前十章侧重原理推导与接口调用，本章用 PyTorch `nn.Module` 从零实现多模态视觉语言的三个核心骨架——`MiniViT`、`MiniCLIP` 与两阶段训练的 `MiniLLaVA`，并在正文逐段拆解最关键的源码。

> **先修分工**：若此前只在文本 LLM 上动手实现过组件，可先按 [前言](../前言.md#advanced-build-route) 配合 Datawhale [happy-llm](https://github.com/datawhalechina/happy-llm) 熟悉手写 `RMSNorm / RoPE / GQA / SwiGLU` 与分词器；本章把这套现代语言解码器同构移植进来，再亲手把视觉分支接通。

> 恢复时轮数表示追加训练量。已进入第二阶段时自动跳过第一阶段，需保留 training_state.pt 和原解冻配置。下文训练表保留旧版记录，旧版续训曾重新进入第一阶段。

## 一、学习目标与环境准备

学完本章，你应当独立做到：

1. 不调用现成 `timm` / `transformers` 模型类，手写实现 `MiniViT`，理解切块卷积等价性与 `forward_features()` 去掉 `[CLS]` 的接口约定（[Dosovitskiy 等，2020](https://arxiv.org/abs/2010.11929)）。
2. 手写 `MiniCLIP`，在同一个双塔代码里切换对称 InfoNCE（[Radford 等，2021](https://arxiv.org/abs/2103.00020)）与逐对 Sigmoid（[Zhai 等，2023](https://arxiv.org/abs/2303.15343)），理解 `logit_scale` 限幅与 `Recall@1` 收敛。
3. 手写 `MiniLLaVA`（[Liu 等，2023a](https://arxiv.org/abs/2304.08485)；[LLaVA-1.5](https://arxiv.org/abs/2310.03744)；[TinyLLaVA](https://arxiv.org/abs/2402.14289)），完成图像特征替换 `<image>` 占位与 `-100` 标签同步对齐、严格两阶段冻结训练，以及**原图 vs 换图 vs 遮图**视觉证据对照。

本章配套代码位于 `docs/chapter11/code/`：
- [`mini_vit.py`](https://github.com/datawhalechina/start-mllm/blob/main/docs/chapter11/code/mini_vit.py)
- [`mini_clip.py`](https://github.com/datawhalechina/start-mllm/blob/main/docs/chapter11/code/mini_clip.py)
- [`mini_llava.py`](https://github.com/datawhalechina/start-mllm/blob/main/docs/chapter11/code/mini_llava.py)
- [`requirements.txt`](https://github.com/datawhalechina/start-mllm/blob/main/docs/chapter11/code/requirements.txt)
- 交互式 Notebook（CPU 即可逐格跑通 ViT/CLIP/MiniLLaVA 训练、权重保存与重载验收）：[minillava_walkthrough.ipynb](./code/minillava_walkthrough.ipynb)

安装依赖（CPU 即可跑通全部合成数据实验）：

```bash
pip install -r docs/chapter11/code/requirements.txt
```

---

## 二、模块 1：从零写 `MiniViT`

按 [ViT 原论文 §3.1](https://arxiv.org/abs/2010.11929)，把 `[B, 3, H, W]` 切成不重叠的 `P×P` 图像块再乘投影矩阵，在工程上等价于步幅等于 `patch_size` 的二维卷积 `nn.Conv2d(3, embed_dim, kernel_size=P, stride=P)`，计算效率更高且省去手动展平拷贝。

设计 `MiniViT` 时必须显式分离两个出口：

```text
[B, 3, 32, 32]
  └─ Conv2d(k=8, s=8) -> flatten -> transpose ─▶ [B, 16, D_v]
  └─ cat(CLS) + pos_embed -> TransformerBlocks ─▶ [B, 17, D_v]
       ├─ [:, 0, :]  -> head()                  ─▶ [B, num_classes]  (MiniViT / MiniCLIP 用)
       └─ [:, 1:, :] -> forward_features()       ─▶ [B, 16, D_v]     (MiniLLaVA Connector 用)
```

### 核心代码拆解（摘自 `mini_vit.py`）

```python
class MiniViT(nn.Module):
    def __init__(self, image_size=32, patch_size=8, in_channels=3, embed_dim=64, depth=3, num_heads=4, num_classes=4):
        super().__init__()
        _, num_patches = compute_patch_grid(image_size, patch_size)
        self.patch_embed = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim) * 0.02)
        self.blocks = nn.ModuleList([TransformerEncoderBlock(embed_dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def encode_sequence(self, x: torch.Tensor) -> torch.Tensor:
        # [B, 3, 32, 32] -> [B, 64, 4, 4] -> [B, 64, 16] -> [B, 16, 64]
        patches = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(patches.shape[0], -1, -1)
        seq = torch.cat([cls, patches], dim=1) + self.pos_embed  # [B, 17, 64]
        for block in self.blocks:
            seq = block(seq)
        return self.norm(seq)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode_sequence(x)[:, 1:, :]  # 去掉 CLS，返回 [B, 16, 64] 供 VLM 接 Connector

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode_sequence(x)[:, 0, :])  # 取 CLS 做分类
```

### 运行与预期输出（CPU 实测）

用仓库自带的 4 类 32×32 RGB 形状数据集在 CPU 上秒级跑通：

```bash
python docs/chapter11/code/mini_vit.py --epochs 6
```

典型输出：

```text
[MiniViT] epoch 1/6 loss=0.5139 test_acc=100.0%
[MiniViT] epoch 6/6 loss=0.0042 test_acc=100.0%
forward_features shape: (2, 16, 64) (excludes CLS)
```

有 GPU 时安装 `torchvision` 并传入 `--cifar10-dir ./data`，脚本会自动切换为 `patch_size=4, embed_dim=128, depth=6` 在真实 CIFAR-10 上训练。

---

## 三、模块 2：从零写 `MiniCLIP`（InfoNCE 与 SigLIP 切换）

`MiniCLIP` 把 `MiniViT` 的 `[CLS]` 特征与一个因果文本 Transformer 的末尾 token（`<eos>` 位置）分别经无偏置线性层投影到共同维度，做 L2 归一化后乘可学习标度 `logit_scale.exp().clamp(max=100.0)`。把标度上限卡在 $100$ 来自 [CLIP 官方实现](https://arxiv.org/abs/2103.00020)，用来防止温度过低导致 `logits` 数值溢出与梯度爆炸。

### 核心代码拆解（摘自 `mini_clip.py`）

下面这段 10 行函数把 **CLIP 对称 InfoNCE** 与 **[SigLIP](https://arxiv.org/abs/2303.15343) 逐对 Sigmoid** 的差别直接摊开：

```python
def compute_clip_loss(logits: torch.Tensor, mode: str, siglip_bias: torch.Tensor | None = None) -> torch.Tensor:
    bsz = logits.shape[0]
    if mode == "infonce":
        # 行方向（图找文）+ 列方向（文找图）双向交叉熵，分母依赖整批 softmax
        targets = torch.arange(bsz, device=logits.device)
        return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))
    if mode == "siglip":
        # 逐元素二分类：对角配对标签 +1，非对角标签 -1，无需跨全批 softmax 分母
        if siglip_bias is not None:
            logits = logits + siglip_bias
        labels = 2.0 * torch.eye(bsz, device=logits.device) - 1.0
        return -F.logsigmoid(labels * logits).mean()
    raise ValueError(f"未知对比损失模式: {mode}")
```

### 运行与指标解读

```bash
python docs/chapter11/code/mini_clip.py --loss infonce --epochs 12
python docs/chapter11/code/mini_clip.py --loss siglip --epochs 12
```

每轮结束时，脚本用 `model.eval()` 关闭 dropout，再用 40 张留出图分别检索 4 条固定类别文本。每张图只有一条正确文本，所以 `test R@1` 就是排在第一位的文本与真实类别匹配的图片比例。例如命中 38 张时，`test R@1 = 38 / 40 = 95.0%`。下一轮训练会切回 `model.train()`。

这是**图检文**的单向指标。比较两种损失时，观察留出集表现随训练轮数的变化即可，单次跑到 100% 也不能说明文检图的效果。

---

## 四、模块 3：从零写 `MiniLLaVA` 与两阶段训练流程

`MiniLLaVA` 由三段组成，刻意与真实开源 VLM 及 `happy-llm` 现代语言架构完全同构：

1. **视觉塔**：冻结的 `MiniViT.forward_features(images)`，输出 `[B, N_v, D_vis]`（本例 `N_v=16`）。
2. **连接器**：[LLaVA-1.5 §3.3](https://arxiv.org/abs/2310.03744) 两层 GELU MLP（`Linear(D_vis, D_lm) -> GELU -> Linear(D_lm, D_lm)`）。
3. **现代因果解码器**：`MiniCausalLM`，包含 Pre-Norm [**RMSNorm**](https://arxiv.org/abs/1910.07467)、旋转位置编码 [**RoPE**](https://arxiv.org/abs/2104.09864)、分组查询注意力 [**GQA**](https://arxiv.org/abs/2305.13245) 与门控前馈 [**SwiGLU**](https://arxiv.org/abs/2002.05202)。真实项目里（参考 [TinyLLaVA](https://arxiv.org/abs/2402.14289)），只需把 `MiniCausalLM` 换为 `AutoModelForCausalLM.from_pretrained(...)`、把视觉塔换为 `SigLIP`，即可平滑升级到实用规模。

### 核心代码拆解（摘自 `mini_llava.py`）

最容易写错的两处逻辑，都在下面这 25 行代码里——**`<image>` 占位符展开 + `-100` 标签同步对齐**，以及 **Stage 1 / Stage 2 冻结边界**：

```python
def set_training_stage(self, stage: int) -> None:
    for p in self.vision_encoder.parameters():
        p.requires_grad = False          # 两阶段均冻结视觉编码器
    for p in self.connector.parameters():
        p.requires_grad = True           # 两阶段均训练 Connector
    for p in self.llm.parameters():
        p.requires_grad = (stage == 2)   # Stage 1 冻结 LLM，Stage 2 解冻联合训练

def prepare_multimodal_embeds(self, images, input_ids, labels):
    # 视觉塔在最前端且全冻结，可以用 no_grad 省显存
    with torch.no_grad():
        vis_feats = self.vision_encoder.forward_features(images)  # [B, 16, D_vis]
    # Connector 必须保留计算图；后续传进 llm.forward_embeds 时也绝不能套 no_grad
    vis_embeds = self.connector(vis_feats)                        # [B, 16, D_lm]
    n_vis = vis_embeds.shape[1]

    batch_embeds, batch_labels = [], []
    for i in range(input_ids.shape[0]):
        pos, _, aligned_lbl = expand_multimodal_sequence_spec(
            input_ids[i].tolist(), labels[i].tolist(), self.image_token_id, n_vis
        )
        prefix_emb = self.llm.embed_tokens(input_ids[i, :pos])
        suffix_emb = self.llm.embed_tokens(input_ids[i, pos + 1:])
        batch_embeds.append(torch.cat([prefix_emb, vis_embeds[i], suffix_emb], dim=0))
        batch_labels.append(torch.tensor(aligned_lbl, dtype=labels.dtype, device=labels.device))
    return torch.stack(batch_embeds, dim=0), torch.stack(batch_labels, dim=0)
```

展开前后每条样本的长度与标签对齐关系如下：

```text
原始 input_ids : [BOS,  IMG_ID,              Q, ANS, EOS]            (len = 5)
原始 labels    : [-100, -100,                -100, ANS, EOS]
展开后 embeds  : [e(BOS), v_0..v_{15},       e(Q), e(ANS), e(EOS)]  (len = 20)
展开后 labels  : [-100, -100 x 16,           -100, ANS, EOS]         (len = 20)
```

### 运行与预期输出（CPU 实测）

```bash
# 训练并保存 config.json + model.pt + train_metrics.jsonl，同时自动校验重载一致性
python docs/chapter11/code/mini_llava.py --stage1-epochs 6 --stage2-epochs 12 --save-dir output/mini_llava_ckpt

# 从已保存目录恢复权重继续训练或推理验证
python docs/chapter11/code/mini_llava.py --resume-from output/mini_llava_ckpt --stage1-epochs 0 --stage2-epochs 2
```

典型输出：

```text
[MiniLLaVA Stage 1] epoch 1/6 loss=3.0325
[MiniLLaVA Stage 1] epoch 6/6 loss=2.2705
[MiniLLaVA Stage 2] epoch 3/12 loss=1.1392
[MiniLLaVA Stage 2] epoch 12/12 loss=0.0775
Visual evidence check: normal loss=0.0658 (acc=100.0%), swapped=2.7001, zero=2.0174
self-test: PASS (2-stage freeze/unfreeze grad flow + visual counterfactual test)
```

注意最后两道硬验收：
- **Stage 1 梯度检查**：脚本自动断言每次反向传播后 `llm` 所有参数 `.grad is None`，而 `connector` 收到非零梯度——用代码实证“冻结 LLM 不等于给 LLM 前向套 `no_grad()`”。
- **视觉证据反事实对照**：`normal loss = 0.0658 (acc=100.0%)` 远低于错位换图（`swapped = 2.7001`）和全零黑图（`zero = 2.0174`），证明模型确实在靠图像特征作答，而不是背文本模板。

---

## 五、章末练习与离线验证

从仓库根目录运行本章离线自测（无 PyTorch 时自动执行纯标准库序列展开与标签掩码测试；已安装 PyTorch 时同步检验 `MiniViT`/`MiniCLIP`/`MiniLLaVA` 前向与 Stage 1 梯度流）：

```bash
python -m unittest discover -s docs/chapter11/code/tests -v
```

1. 为什么 `MiniLLaVA` 调 `self.vision_encoder.forward_features()` 可以包裹在 `with torch.no_grad():` 里，而调用 `self.llm.forward_embeds()` 时却绝不能包裹在 `no_grad()` 里？
2. `expand_multimodal_sequence_spec` 在 `N_v=16` 时，如果忘记把 `labels` 在视觉插入位置同样扩展成 16 个 `-100`，会在 `F.cross_entropy` 报错还是悄然错位监督？
3. 在 `MiniCLIP` 中，如果把 `logit_scale.exp().clamp(max=100.0)` 去掉，训练后期可能会发生什么现象？

<details>
<summary>参考答案</summary>

1. 视觉编码器在前向最前端且没有上游可训练参数，不需要反向图；而 `connector` 位于 `llm` 上游，损失由 `llm` 输出头算出，必须让梯度流回 `connector`。
2. 序列总长会比 `labels` 长度多 15，在 `shift_logits.view(-1)` 与 `shift_labels.view(-1)` 对齐时触发元素总数不匹配的 `RuntimeError`。
3. 对比损失会持续推高 `logit_scale` 让温度趋近于 0，导致 `logits` 数值急剧放大、softmax 饱和甚至梯度爆炸或 `NaN`。

</details>

### 单卡 GPU 实测参考记录（RTX 4060 Laptop 8GB，2026-12-07）

> 下表中 MiniCLIP 的历史 `R@1` 取自训练模式下的前 4 张训练图，与当前脚本的 40 张留出图 `test R@1` 口径不同。

环境：`NVIDIA GeForce RTX 4060 Laptop GPU` · Driver `560.94` · CUDA `12.6` · Python `3.10.20` · `torch 2.6.0+cu124`：

| 实验脚本 | 关键参数 | 总耗时 | 最终指标 / 验收结果 |
| --- | --- | ---: | --- |
| `mini_vit.py` | `--epochs 6` | `8.50s` | `loss=0.0042`，`test_acc=100.0%` |
| `mini_clip.py` | `--loss infonce --epochs 12` | `20.04s` | `loss=0.0001`，`R@1=100.0%` |
| `mini_clip.py` | `--loss siglip --epochs 20` | `28.33s` | `loss=0.0168`，`R@1=100.0%` |
| `mini_llava.py` | `--stage1-epochs 15 --stage2-epochs 20 --save-dir ...` | `16.79s` | `normal loss=0.0296 (acc=97.5%)`，`swapped=3.1478`，`zero=2.3659`，重载 `max_diff=0.00e+00` |
| `mini_llava.py` | `--resume-from ... --stage1-epochs 1 --stage2-epochs 2` | `8.30s` | `normal loss=0.0145 (acc=100.0%)`，`swapped=3.1791`，`zero=2.5627`（完整优化器状态恢复） |
| `mini_llava.py` | `--cifar10-dir ... --max-train 5000 --max-test 1000 --stage1-epochs 3 --stage2-epochs 18 --unfreeze-vision-stage2 --save-dir ...` | `124.1s` | 真实 10 类自然图像（随机基线 10%）：留出集 `acc=27.7%`，`normal=0.9454 < swapped=1.4101 < zero=1.6261`，重载 `max_diff=0.00e+00`，自动生成 Hugging Face 风格 Model Card `README.md` |
| `hf_export_minillava.py` | `--ckpt output/minillava_cifar10_clean_pkg --cifar10-dir output/cifar10_data --export-dir output/minillava_cifar10_hf_export` | `< 3s` | 用**真实 CIFAR-10 权重**从干净目录导出标准 `Transformers PreTrainedModel` 并重载验收 `max_diff=0.00e+00`，固定样本预测 `[15, 19, 10, 10]` 与 `infer_minillava.py` 完全一致 |
| `infer_minillava.py` | `--ckpt output/minillava_cifar10_clean_pkg --cifar10-dir output/cifar10_data --num-samples 5` | `< 2s` | 从仅含 `config.json / model.pt / README.md` 的干净目录加载权重完成预处理与固定样例推理 |
| `../chapter12/code/ddp_minillava_train.py` | `--epochs 8 --batch-size 32`（含奇数分批等长对齐修复与断点续训） | `2.1s` | 第 12 章统一多卡/单卡脚本复用 `MiniLLaVA` + 分桶采样，留出集 `acc=100.0%` |

## 参考文献

1. Dosovitskiy 等，2020，[An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929)（ViT 架构与切块编码）。
2. Radford 等，2021，[Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)（CLIP 对称对比目标与 logit 缩放上限）。
3. Zhai 等，2023，[Sigmoid Loss for Language Image Pre-Training](https://arxiv.org/abs/2303.15343)（SigLIP 逐对 Sigmoid 对比损失）。
4. Liu 等，2023，[Visual Instruction Tuning](https://arxiv.org/abs/2304.08485)（LLaVA 视觉占位拼接与两阶段训练）。
5. Liu 等，2023，[Improved Baselines with Visual Instruction Tuning](https://arxiv.org/abs/2310.03744)（LLaVA-1.5 两层 MLP 连接器）。
6. Jia 等，2024，[TinyLLaVA: A Framework of Small-scale Large Multimodal Models](https://arxiv.org/abs/2402.14289)（轻量级 VLM 模块化配方）。
7. 现代因果解码器组件：[RMSNorm](https://arxiv.org/abs/1910.07467)、[SwiGLU](https://arxiv.org/abs/2002.05202)、[RoPE](https://arxiv.org/abs/2104.09864)、[GQA](https://arxiv.org/abs/2305.13245)。

## 章节跳转

- 上一篇：[第十章 学习路线与开源项目实战建议](../chapter10/第十章%20学习路线与开源项目实战建议.md)
- 下一篇：[第十二章 经典模型复现与多卡分布式训练](../chapter12/第十二章%20经典模型复现与多卡分布式训练.md)
- 配套代码：[code 目录](https://github.com/datawhalechina/start-mllm/tree/main/docs/chapter11/code)（仓库路径 `docs/chapter11/code`）
