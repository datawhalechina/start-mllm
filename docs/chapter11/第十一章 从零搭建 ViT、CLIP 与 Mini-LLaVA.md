# 第十一章 从零搭建 ViT、CLIP 与 Mini-LLaVA

承接 [第十章](../chapter10/第十章%20学习路线与开源项目实战建议.md) 的实践规划：前十章侧重原理推导与接口调用，本章用 PyTorch `nn.Module` 从零实现多模态视觉语言的三个核心骨架——`MiniViT`、`MiniCLIP` 与两阶段训练的 `MiniLLaVA`，并在正文逐段拆解最关键的源码。

> **先修分工**：若此前只在文本 LLM 上动手实现过组件，可先按 [前言](../前言.md#advanced-build-route) 配合 Datawhale [happy-llm](https://github.com/datawhalechina/happy-llm) 熟悉手写 `RMSNorm / RoPE / GQA / SwiGLU` 与分词器；本章把这套现代语言解码器同构移植进来，再亲手把视觉分支接通。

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

仅训练与推理时安装基础依赖（CPU 即可跑通合成数据实验）。

```bash
python -m pip install -r docs/chapter11/code/requirements.txt
```

要完成 CIFAR-10 导出与打包，请在训练前按[完整交付步骤](#cifar-delivery)安装并预检导出依赖。

---

<a id="one-update"></a>
### 先补一次更新，再读模型结构

只需要 CPU 和 PyTorch（已有训练经验可直接进入下一节）。先在纸上补完下面三处空白：`TensorDataset` 把图片和标签按下标配对，`DataLoader` 一次取一批；模型有四个类别，这里只用两张图（一张左半边亮、一张上半边亮），只验证一次参数更新与形状变化，不评价分类准确率。

```python
# 填空示意。x、y、model、optimizer 的定义见下面的完整脚本。
optimizer.____()                         # 清除上次反传留下的梯度
logits = model(x)                        # 调用 forward
loss = torch.nn.functional.cross_entropy(logits, y)
loss.____()                              # 计算梯度
optimizer.____()                         # 更新参数
```

猜一猜，哪一行之后分类头权重才会改变？只改批大小，视觉位置数量会变吗？

```bash
python docs/chapter11/code/one_update.py
python docs/chapter11/code/one_update.py --batch-size 1
```

<details>
<summary>核对梯度、四个形状与重载结果</summary>

依次填 `zero_grad`、`backward`、`step`。在 `step` 后比较分类头权重与更新前的副本。`B=2` 时，卷积输出 `[2,64,4,4]`，含 CLS 为 `[2,17,64]`，给连接器的是 `[2,16,64]`，分类分数为 `[2,4]`。第二次仅取首个样本，四个形状只变第一维。

[完整脚本](./code/one_update.py)把参数写入内存再装进新模型，两者均用 `eval()` 和同一批输入比较更新后的输出；若先保存再更新，重载验证会暴露顺序错误。

</details>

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

仓库自带 4 类 32×32 RGB 合成图，在 CPU 上即可完成训练。

```bash
python docs/chapter11/code/mini_vit.py --epochs 6
```

典型输出：

```text
[MiniViT] epoch 1/6 loss=0.5452 test_acc=100.0%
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

这里的 SigLIP 教学损失对整个 `B × B` 矩阵取均值。[论文](https://arxiv.org/abs/2303.15343)按样本数 `B` 归一化。同一组 logits 和偏置下，前者是后者的 `1/B`。批次大小变化会影响梯度尺度，两种损失的日志数值不能直接比较。脚本每批恰有四个不同类别，避免把相同类别提示当作负例。

### 运行与指标解读

```bash
python docs/chapter11/code/mini_clip.py --loss infonce --epochs 12
python docs/chapter11/code/mini_clip.py --loss siglip --epochs 12
```

每轮结束时，脚本用 `model.eval()` 关闭 dropout，再用 40 张留出图分别检索 4 条固定类别文本。每张图只有一条正确文本，所以 `test R@1` 就是排在第一位的文本与真实类别匹配的图片比例。例如命中 38 张时，`test R@1 = 38 / 40 = 95.0%`。下一轮训练会切回 `model.train()`。

这是**图检文**的单向指标。比较两种损失时，观察留出集表现随训练轮数的变化即可，单次跑到 100% 也不能说明文检图的效果。

---

## 四、模块 3：从零写 `MiniLLaVA` 与两阶段训练流程

这里用三段小网络演示 LLaVA 式的视觉前缀和两阶段冻结。默认的视觉塔和解码器均从随机参数开始，问题固定，目标只有一个类别 token 和 EOS。它能检验梯度、对齐与换图响应，不能代替预训练模型的开放问答实验。

1. **视觉塔**：冻结的 `MiniViT.forward_features(images)`，输出 `[B, N_v, D_vis]`（本例 `N_v=16`）。
2. **连接器**：[LLaVA-1.5 §3.3](https://arxiv.org/abs/2310.03744) 两层 GELU MLP（`Linear(D_vis, D_lm) -> GELU -> Linear(D_lm, D_lm)`）。
3. **现代因果解码器**：`MiniCausalLM`，包含 Pre-Norm [**RMSNorm**](https://arxiv.org/abs/1910.07467)、旋转位置编码 [**RoPE**](https://arxiv.org/abs/2104.09864)、分组查询注意力 [**GQA**](https://arxiv.org/abs/2305.13245) 与门控前馈 [**SwiGLU**](https://arxiv.org/abs/2002.05202)。真实项目里（参考 [TinyLLaVA](https://arxiv.org/abs/2402.14289)），只需把 `MiniCausalLM` 换为 `AutoModelForCausalLM.from_pretrained(...)`、把视觉塔换为 `SigLIP`，即可平滑升级到实用规模。

### 用同一组索引取特征和标签

先看 [mini_llava.py](./code/mini_llava.py) 的 `expand_multimodal_sequence_spec`。它给出单样本参考答案。真实训练在张量上构建整批索引，避免每张图两次 `.tolist()` 搬回 CPU。为了看清列号，先把视觉长度缩成 3，假设占位符在下标 1。

```text
候选列       0    1    2    3    4    5    6    7
特征        BOS  占位   Q    A   EOS   V0   V1   V2
监督        忽略 忽略 忽略   A   EOS  忽略 忽略 忽略
应取的列     0    5    6    7    2    3    4
```

两次 `gather` 共用下标，图像位置从追加的视觉区取值，文本后缀跳过占位符。代码只支持每行恰好一张图、固定视觉长度且没有文本 padding 的教学批次。

```python
# pos 的形状为 [B, 1]，表示每行图像标记的位置
col = torch.arange(n_text + n_vis - 1, device=input_ids.device)[None, :]
offset = col - pos
index = torch.where(offset < 0, col, torch.where(offset < n_vis, n_text + offset, col - n_vis + 1))
embeds = source.gather(1, index.unsqueeze(-1).expand(-1, -1, source.size(-1)))
aligned_labels = targets.gather(1, index)
```

`set_training_stage(1)` 只打开连接器的梯度。冻结视觉塔时可在 `no_grad` 内提取特征。冻结解码器参数时仍需记录其输入梯度，否则损失无法训练连接器。第二阶段开启解码器，只有传入 `--unfreeze-vision-stage2` 才同时训练视觉塔。

展开前后每条样本的长度与标签对齐关系如下：

```text
原始 input_ids : [BOS,  IMG_ID,              Q, ANS, EOS]            (len = 5)
原始 labels    : [-100, -100,                -100, ANS, EOS]
展开后 embeds  : [e(BOS), v_0..v_{15},       e(Q), e(ANS), e(EOS)]  (len = 20)
展开后 labels  : [-100, -100 x 16,           -100, ANS, EOS]         (len = 20)
```

### 用同一批留出图复核训练、推理和续训

在仓库根目录执行。保存目录应是新的，Notebook 会为每次训练创建独立目录。

```bash
python docs/chapter11/code/mini_llava.py --stage1-epochs 6 --stage2-epochs 12 --save-dir output/mini_llava_ckpt
python docs/chapter11/code/infer_minillava.py --ckpt output/mini_llava_ckpt --num-samples 40
python docs/chapter11/code/mini_llava.py --resume-from output/mini_llava_ckpt --stage1-epochs 0 --stage2-epochs 2 --save-dir output/mini_llava_resumed
python docs/chapter11/code/infer_minillava.py --ckpt output/mini_llava_resumed --num-samples 40
```

| 先看哪里 | 应怎样核对 |
| --- | --- |
| 训练后 `normal loss` 与推理的 `fixed_samples_loss` | 同一检查点、同一设备、同一批 40 张图应在数值精度内吻合。`fixed_samples_correct` 只数答案命中，损失还包含 EOS |
| `swapped_label_changes` | 换图采用循环移动，保留原标签计算损失。合成数据应为 40/40，真实图可能换到同一类。原图损失更低说明模型对这次干预敏感，仍可能只看颜色等捷径 |
| `train_metrics.jsonl` 和 `training_state.pt` | 续训追加两轮，原目录保留 18 行记录，新目录应有 20 行，最后一行是 Stage 2 的第 14 轮 |
| 保存后重载 | 校验固定输入的最大 logits 偏差小于 `1e-6`。这只验证序列化一致。轮次不足时会明确跳过视觉阈值验收 |

**固定种子为何还不够**　合成器在同一个随机数生成器上先生成 160 张训练图，再生成 40 张留出图。若为节省时间只生成前 16 张就开始抽取测试噪声，第 4 张测试图会与第 20 张训练图相同。训练、推理和导出现在共用 `make_minillava_splits()`。对照[回归测试](./code/tests/test_minillava_repro.py)可以看到这个反例。

CIFAR-10 检查点有 10 个类别，评测留出集时须指定 `--cifar10-dir`。传入 `--image` 只做单图预测，不能计算留出集准确率。

**一次 CPU 复核记录**　Windows、Python 3.12、PyTorch 2.6.0+cpu、2 个计算线程、种子 42，按上述命令训练与续训。对照关注同一检查点的两次读数，不要求不同平台的末位小数一致。

| 检查点 | 原图 loss | 独立推理 loss | 答案命中 | 换图 loss | 全零图 loss | 重载最大偏差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 1 跑 6 轮，Stage 2 跑 12 轮 | 0.0165 | 0.0165 | 40/40 | 3.2559 | 2.4416 | 0 |
| Stage 2 追加 2 轮 | 0.0109 | 0.0109 | 40/40 | 3.4104 | 2.5438 | 0 |

两行准确率相同，损失仍在变。预测概率可以改变而最高概率的类别不变，且这里还监督 EOS。继续调参请另设验证集，反复查看同一批留出题会影响对泛化的判断。

### 可选实验 · 导出前后能否得到同一组预测

若要使用 Transformers 的保存与重载接口，额外安装对应依赖（归档实测版本 `transformers==4.57.6`），再用上一节保存的合成检查点做一次对照：

```bash
python -m pip install -r docs/chapter11/code/requirements-export.txt
python docs/chapter11/code/hf_export_minillava.py --ckpt output/mini_llava_ckpt --export-dir output/mini_llava_hf
```

导出目录要新建或留空。核对四张固定样本的 `fixed_preds` 和 `max_diff`。省略 `--ckpt` 只会演示随机模型的序列化，指定不存在的路径会报错。这里用脚本中的自定义模型类重载，换到另一台机器时仍需带上相应代码。

### 为什么要单独检查问题位置和末批损失

从 `[BOS, IMG, Q, A, EOS]` 开始，16 个视觉向量插入后，`A` 和 `EOS` 位于 18、19。损失函数内部已移位，所以用 17 的 logits 预测 A，用 18 预测 EOS。**只替换 A 的输入，位置 17 的 logits 应保持不变。** 即使训练损失很低，这个测试仍能抓住因果掩码错误。

再看记录的 epoch loss。假设 128 条样本的批均值为 1，末批 32 条为 3，真实样本均值是 `(128 × 1 + 32 × 3) / 160 = 1.4`。本例每条恰有两个监督 token。若答案变长且训练目标为 token 平均，汇总时应使用有效目标数加权。

### 给手写 Patch Embedding 加一个数值测试

只取一个刚好覆盖卷积核的图块，保留同一份权重和偏置，比较卷积输出与展平后线性层的结果。先在 CPU 的双精度下做，再换实际训练精度。[参考实现](../projects/evidence_lab/patch_probe.py)还保留了真实模型的输入形状。若双精度也出现大偏差，先检查展平顺序、分组和填充，再检查混合精度。

### 测试 MiniLLaVA 会不会只看提示猜颜色

[九次从头训练](../projects/evidence_lab/TRAINING.md#train)直接复用本章的 `MiniLLaVA`。同一个背景上只换方块颜色，测试时再把方块换成圆。跑完试着解释，为什么一个模型在单张图上能答对 96/128，却在 32 组换色测试中一组也没全对？

---

## 五、章末练习与离线验证

从仓库根目录运行本章离线自测（无 PyTorch 时自动执行纯标准库序列展开与标签掩码测试；已安装 PyTorch 时同步检验 `MiniViT`/`MiniCLIP`/`MiniLLaVA` 前向与 Stage 1 梯度流）：

```bash
python -m unittest discover -s docs/chapter11/code/tests -v
```

1. 在 Stage 1 冻结视觉塔和 LLM、仅训练连接器时，为什么 `MiniLLaVA` 调 `self.vision_encoder.forward_features()` 可以包裹在 `with torch.no_grad():` 里，而调用 `self.llm.forward_embeds()` 时却绝不能包裹在 `no_grad()` 里？如果在 Stage 2 传入 `--unfreeze-vision-stage2`，视觉塔前向还能用 `no_grad()` 吗？
2. `expand_multimodal_sequence_spec` 在 `N_v=16` 时，如果忘记把 `labels` 在视觉插入位置同样扩展成 16 个 `-100`，会在 `F.cross_entropy` 报错还是悄然错位监督？
3. 在 `MiniCLIP` 中，如果把 `logit_scale.exp().clamp(max=100.0)` 去掉，训练后期可能会发生什么现象？

<details>
<summary>参考答案</summary>

1. Stage 1 冻结视觉塔时，视觉编码器在前向最前端且上游无任何可训练参数，不需要构图；而 `connector` 位于 `llm` 上游，损失由 `llm` 输出头算出，必须让梯度流回 `connector`。一旦 Stage 2 传入 `--unfreeze-vision-stage2` 解冻视觉塔，就必须关闭 `no_grad()`（脚本通过检查 `vision_encoder` 是否含 `requires_grad=True` 参数动态切换），否则视觉塔拿不到梯度。
2. 序列总长会比 `labels` 长度多 15，在 `shift_logits.reshape(-1, vocab_size)` 与 `shift_labels.view(-1)` 对齐时因预测数和目标数不同而报错。
3. 对比损失会持续推高 `logit_scale` 让温度趋近于 0，导致 `logits` 数值急剧放大、softmax 饱和甚至梯度爆炸或 `NaN`。

</details>

<a id="cifar-delivery"></a>
### 连续复现路径：CIFAR-10 训练 → 推理 → HF 导出 → 复现包验收

想先验证已有模型，可以[下载 CPU 检查点并复核 1,000 条预测](../experiments/minillava_cpu/README.md)。`CPU-20270101` 命中 258/1000（25.8%）。下表 `RTX4060-20261207` 的 27.7% 只保留了历史摘要，原权重未随记录归档。两次训练独立计分。

即便跳过合成模型导出，完整交付也需要 Transformers 与 safetensors。在仓库根目录先装[交付依赖](./code/requirements-export.txt)，验证导出脚本能加载后再开始训练。

```bash
python -m pip install -r docs/chapter11/code/requirements-export.txt
python -m pip check
python -c "import torchvision, safetensors.torch"
python docs/chapter11/code/hf_export_minillava.py --help
```

默认由 `torchvision` 自动下载到 `output/cifar10_data`。若在该目录放置 Parquet 镜像（`train-00000-of-00001.parquet` 与 `test-00000-of-00001.parquet`），先执行 `python -m pip install pyarrow`，脚本会优先使用它们。下面四步生成压缩包。

```bash
# 1. 训练并保存完整检查点（含 training_state.pt 与 train_metrics.jsonl）
python docs/chapter11/code/mini_llava.py --cifar10-dir output/cifar10_data --max-train 5000 --max-test 1000 --stage1-epochs 3 --stage2-epochs 18 --unfreeze-vision-stage2 --save-dir output/minillava_cifar10_ckpt
# 2. 留出集与固定样例推理
python docs/chapter11/code/infer_minillava.py --ckpt output/minillava_cifar10_ckpt --cifar10-dir output/cifar10_data --num-samples 5
# 3. 导出并重载，要求 max_diff < 1e-6 且固定样例预测一致
python docs/chapter11/code/hf_export_minillava.py --ckpt output/minillava_cifar10_ckpt --cifar10-dir output/cifar10_data --export-dir output/minillava_cifar10_hf_export
# 4. 生成带 SHA256SUMS.txt 与固定样图的发布压缩包
python docs/chapter11/code/package_minillava_release.py --ckpt output/minillava_cifar10_ckpt --hf-dir output/minillava_cifar10_hf_export --cifar10-dir output/cifar10_data --version 1.0.0 --out-zip output/releases/minillava-cifar10-v1.0.0.zip
```

**第 5 步**　按[本地实验验收清单](../projects/OFFLINE_LAB_MANUAL.md#verify-bundle)从解压开始，核对文件摘要，再用包内固定图片对照 `manifest.json` 的预测。

**CIFAR-10 训练过程关键节点（来自该次 RTX 4060 运行的 `train_metrics.jsonl`）**：

| 阶段与轮次 | 训练集 loss | 观察说明 |
| --- | ---: | --- |
| Stage 1 · Epoch 1（仅训连接器） | `2.8083` | 冻结视觉塔与 LLM，初步建立跨模态映射 |
| Stage 1 · Epoch 3（Stage 1 结束） | `2.7259` | 相比前一轮，训练损失下降幅度减小，准备进入全量微调 |
| Stage 2 · Epoch 1（解冻视觉塔 + LLM） | `1.3799` | 联合更新后 loss 显著跳降 |
| Stage 2 · Epoch 9（中段） | `1.1606` | 持续稳步下降 |
| Stage 2 · Epoch 18（末轮） | `0.9271` | 末轮训练 loss 与留出集 `normal=0.9454` 接近（当前只记录最终留出集结果） |

### 单卡 GPU 实测参考记录（RTX 4060 Laptop 8GB，2026-12-07）

> 下表中历史 `MiniCLIP` `R@1` 取自当时 4 张训练图口径（现行脚本已统一为 40 张留出图 `test R@1`），历史续训行取自旧版续训记录（现行脚本已跳过 Stage 1 且恢复时轮数为追加量）。

环境：`NVIDIA GeForce RTX 4060 Laptop GPU` · Driver `560.94` · CUDA `12.6` · Python `3.10.20` · `torch 2.6.0+cu124`：

| 实验脚本 | 关键参数 | 总耗时 | 最终指标 / 验收结果 |
| --- | --- | ---: | --- |
| `mini_vit.py` | `--epochs 6` | `8.50s` | `loss=0.0042`，`test_acc=100.0%` |
| `mini_clip.py` | `--loss infonce --epochs 12` | `20.04s` | `loss=0.0001`，`R@1=100.0%` |
| `mini_clip.py` | `--loss siglip --epochs 20` | `28.33s` | `loss=0.0168`，`R@1=100.0%` |
| `mini_llava.py` | `--stage1-epochs 15 --stage2-epochs 20 --save-dir output/minillava_gpu_ckpt` | `16.79s` | `normal loss=0.0296 (acc=97.5%)`，`swapped=3.1478`，`zero=2.3659`，重载 `max_diff=0.00e+00` |
| `mini_llava.py` | `--resume-from output/minillava_gpu_ckpt --stage1-epochs 1 --stage2-epochs 2` | `8.30s` | `normal loss=0.0145 (acc=100.0%)`，`swapped=3.1791`，`zero=2.5627`（完整优化器状态恢复） |
| `mini_llava.py` | `--cifar10-dir output/cifar10_data --max-train 5000 --max-test 1000 --stage1-epochs 3 --stage2-epochs 18 --unfreeze-vision-stage2 --save-dir output/minillava_cifar10_ckpt` | `124.1s` | 真实 10 类自然图像（随机基线 10%）：留出集 `acc=27.7%`，`normal=0.9454 < swapped=1.4101 < zero=1.6261`，重载 `max_diff=0.00e+00` |
| `hf_export_minillava.py` | `--ckpt output/minillava_cifar10_ckpt --cifar10-dir output/cifar10_data --export-dir output/minillava_cifar10_hf_export` | `< 3s` | 导出标准 `Transformers PreTrainedModel` 并重载验收 `max_diff=0.00e+00`，固定样本预测 `[15, 19, 10, 10]` 与 `infer_minillava.py` 一致 |
| `infer_minillava.py` | `--ckpt output/minillava_cifar10_ckpt --cifar10-dir output/cifar10_data --num-samples 5` | `< 2s` | 从仅含 `config.json / model.pt / README.md` 的干净目录（或完整检查点）加载权重完成固定样例推理 |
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
