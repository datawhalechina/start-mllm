# Extra07 统一理解与生成及视觉生成专题（Unified MLLM & Diffusion / Flow Matching）

## 与正文如何对照读

前文（第 1～12 章）解决的是「**多模态理解**（看图说话）」，但现代多模态大模型正在向「**既能看懂图，也能直接画图、改图、续写图文交错内容**」演进。本专题补齐视觉生成底座（VAE / Diffusion / Flow Matching / DiT）与统一多模态架构三大流派的核心原理。阅读前建议已掌握 [第三章 多模态生成架构](../chapter3/第三章%20多模态生成架构.md)。

---

## 一、为什么“看懂图”和“画好图”长期分家？

- **看图分类**常要求模型在视角或光照变化时仍能认出同一个物体。[CLIP](https://arxiv.org/abs/2103.00020) 的训练目标鼓励图文匹配，并不要求从全局向量还原每个像素。定位和读字任务则对位置敏感。
- **按图编辑**需要保留用户没要求改动的细节。生成器常借助 VAE 连续潜变量或离散视觉码，在计算量与重建保真度之间取舍。

如何把这两种“一个要抽象、一个要保真”的表征放进同一个大模型，是统一多模态架构的核心挑战。

---

## 二、视觉生成底座：DDPM、Flow Matching 与 DiT 直觉

### 1. 扩散模型（DDPM）与潜扩散
在 [DDPM](https://arxiv.org/abs/2006.11239) 中，前向过程逐步往真实图像（或 VAE 潜变量 $z_0$）里加高斯噪声直至变成纯噪声 $\epsilon \sim \mathcal{N}(0, I)$；训练时让网络预测噪声 $\epsilon_\theta(z_t, t, c)$，推理时从纯噪声出发迭代去噪 $T$ 步还原图像。

### 2. 流匹配（Flow Matching / Rectified Flow）
[Flow Matching](https://arxiv.org/abs/2210.02747) 可以选不同的概率路径。这里用直线插值，约定 $t=0$ 是噪声、$t=1$ 是数据，方向与上面 DDPM 加噪过程的编号相反。独立抽取噪声 $x_0$ 和数据 $x_1$，取 $t$ 在 $[0,1]$ 上均匀分布。

$$x_t = (1 - t)\,x_0 + t\,x_1, \quad t \in [0, 1]$$

给定这一对端点，训练目标 $v^*=x_1-x_0$ 沿直线保持不变。模型只能看到当前位置、时刻和可选条件 $c$，通过均方误差回归速度。

$$\mathcal{L}_{\text{FM}} = \mathbb{E}_{t, x_0, x_1} \left\| v_\theta(x_t, t, c) - (x_1 - x_0) \right\|_2^2$$

想象两条线在同一时刻相交，一条向左，一条向右。模型无法从交点知道样本来自哪条线。平方损失下，最优预测是给定 $(x_t,t,c)$ 时目标速度的**条件均值**。因此，训练用的直线不保证推理轨迹也是直线。步数是否够用，可以固定网络和起点做数值实验。

### 3. DiT（Diffusion Transformer）
[DiT](https://arxiv.org/abs/2212.09748) 把潜变量切成 patch，让 Transformer 处理这些 token。原论文的 ImageNet 实验使用时间步和**类别标签**，在 [models.py](https://github.com/facebookresearch/DiT/blob/main/models.py) 中可查 `t_embedder`、`y_embedder` 和 adaLN-Zero。读后续文生图模型时，再分别确认文本条件的注入方式、训练目标和采样器。

---

## 三、读统一模型时分开看编码、损失和注意力

```mermaid
flowchart TD
    U["统一理解与生成 (Unified MLLM)"] --> A["视觉码是否离散？Chameleon / Janus"]
    U --> B["语言和图像各用什么损失？Transfusion"]
    U --> C["理解和生成是否共享视觉编码？Janus / BAGEL"]
```

| 架构流派 | 代表工作 | 视觉输入/输出表示 | 优点 | 核心短板 |
| --- | --- | --- | --- | --- |
| 离散码自回归 | [Chameleon](https://arxiv.org/abs/2405.09818)、[Emu3](https://arxiv.org/abs/2409.18869) | 图像量化为离散 ID，逐 token 预测 | 可以接续输出图文序列 | 量化误差与串行解码成本 |
| 文本自回归与图像扩散 | [Transfusion](https://arxiv.org/abs/2408.11039) | 文本用因果注意力和交叉熵，单幅图的潜块内部可双向交互 | 同一骨干处理离散词和连续图像块 | 需要分别处理掩码和损失权重 |
| 分开编码，生成离散码 | [Janus](https://arxiv.org/abs/2410.13848) | 理解走语义编码器，生成端逐个预测离散图像码 | 两种任务可用不同的视觉表示 | 图像码仍需依次生成 |
| 分开编码，生成连续潜变量 | [BAGEL](https://arxiv.org/abs/2505.14683) | 理解用 ViT 表征，生成在 VAE 潜空间训练速度预测，见[实现](https://github.com/ByteDance-Seed/Bagel/blob/main/modeling/bagel/bagel.py) | 可结合原图和文本作为编辑条件 | 需要反复计算速度场 |

这些维度可以交叉。只知道模型把理解和生成分开编码，还无法据此推断它采用哪种生成目标。

---

## 四、图像编辑与一致性：统一模型真正的杀手级场景
用户说“把红杯子换成玻璃杯，保留桌上的字”，实际提出了两个约束。生成器要改对目标，还要保留其余区域。把原图作为条件有助于传递布局，能否保住小字仍需逐项测量。

---

## 五、实测直线训练，比较弯曲的采样路径

[不到 100 行的 PyTorch 实验](./code/flow_matching_2d.py) 学习把二维标准高斯搬到两个等权点簇，中心为 $(-2,0)$ 和 $(2,0)$，各方向标准差均为 0.3。只需安装 PyTorch，不下载模型。在仓库根目录运行下面的命令。

```bash
python docs/Extra-Chapter/code/flow_matching_2d.py --device cpu --output output/flow.json
```

训练 1,500 次更新前另抽出 2,048 对验证样本。固定网络和同一批噪声，显式 Euler 每步只计算一次速度，$x \leftarrow x + v_\theta(x,i/N)/N$。这里 NFE 等于步数，0 表示直接返回噪声。换用多阶段求解器后两者可能不同。

| NFE | CPU 投影距离 ↓ | 右半平面占比 |
| ---: | ---: | ---: |
| 0 | 0.69734 | 50.24% |
| 1 | 1.10102 | 56.93% |
| 5 | 0.15937 | 47.90% |
| 20 | 0.06162 | 49.71% |

**为什么只走一步反而变差？** 在 $t=0$，终点与噪声独立，两个簇的总体均值为零。理想的条件平均速度是 $-x_0$。若一步跨到终点，样本会向原点聚拢。拆成小步后，网络能在中间位置重新判断方向。先用 `--updates 10` 再测一次，区分速度没学好和积分步长太大的影响。

**为什么不能只看左右各一半？** 原始噪声已经近似满足它。脚本沿 16 个方向分别投影生成点和目标点，排序后求对应数值之差的绝对值均值，再跨方向平均。这是有限方向的一维 Wasserstein-1 均值。目标分布对自身为零，不要求每个噪声点找回训练配对的终点。留出集速度 MSE 为 1.49352，恒预测零速度为 3.03306。[实测记录及环境](../experiments/single_gpu/README.md) 可复查数值。想换路径和求解器，可以对读 [Flow Matching 官方实现](https://github.com/facebookresearch/flow_matching)。

<a id="condition-probe"></a>
### 扩展实验：模型对指令有响应，能说明改对了吗？

用 `render_sample("product")` 的[合成商品图](../sample_images.py)做起点。以 [InstructPix2Pix 的固定快照](https://huggingface.co/timbrooks/instruct-pix2pix/tree/31519b5cb02a7fd89b906d88731cd4d6a7bbf88d)为例，每轮把输入和种子重置为相同值。先写下五条指令各自的改动和保留要求，再比较潜变量，最后用[解码后的图片](../experiments/single_gpu/visual/README.md)逐项验收。

| 指令 | 必须改对 | 应保持 |
| --- | --- | --- |
| 把最左格改成橙色 | 只改第一格 | 另两格颜色和标题 |
| 把收纳盒换成水杯 | 主体为水杯 | 背景和原文字 |
| 把标题改为“文具盒” | 逐字核对三个汉字 | 盒子和下方说明 |
| 把盒子画成铅笔线稿 | 线稿风格 | 三格布局和两处文字 |
| 只在中间格放一支红笔 | 位置、数量和颜色 | 两侧格和盒子轮廓 |

**先给自己一把尺。** 遮住[记录表](./README.md#compare-media)的参考判断，写下哪些格子允许变色。哪怕改对了目标格，只要其他格也被染色，就不通过。

### 先用空指令做对照

```bash
# 在已安装 PyTorch 的环境中
python -m pip install "diffusers==0.36.0" "transformers==4.57.6" "accelerate==1.12.0"
for n in 1 10; do
  python docs/Extra-Chapter/code/edit_condition_probe.py --device cuda --steps "$n" \
    --output "output/condition_$n.json"
done
```

2026-12-31，代码 `3c5da21`，[RTX 5060 Ti 环境](../experiments/single_gpu/README.md)，FP16，原图 920 × 680，种子 42，Euler Ancestral 调度器。实际使用 `--weights` 加载上述本地快照，所以日志中的自动下载版本字段为空。每批先跑空指令，再逐条跑表中五项。空指令也经过了去噪。计时包含条件编码和去噪，未计权重加载和 VAE 解码。

| 记录 | 每条 U-Net 前向次数 | 每条分支样本总数 | 五条非空指令耗时范围 | 峰值 MiB |
| --- | ---: | ---: | ---: | ---: |
| [1 步](../experiments/single_gpu/condition_1.json) | 1 | 3 | 0.395～0.674 秒 | 3568.29 |
| [10 步](../experiments/single_gpu/condition_10.json) | 10 | 30 | 2.822～3.137 秒 | 3568.29 |

一次 U-Net 前向把文本与图像、仅图像、无条件三支合成一个批次。[探针](./code/edit_condition_probe.py)用前向钩子分别累计调用次数和批量大小，避免把 10 次调用与 30 个分支样本混为一谈。

对每条指令，在 `4 × 85 × 115` 的末步潜变量上计算与同一步数空指令的平均绝对差。按原图三格坐标向内缩 8 像素，以网格中心选区域。10 步时，“左格橙色”的左、中、右差值约为 1.442、1.439、1.443。三格都在变化，仅凭差值不能断言颜色、汉字或局部保持是否合格。

<a id="decoded-review"></a>
### 逐图验收，增加步数救回了哪一项？

看下面的红笔题。要求只在中间格放一支红笔。多跑 40 步后，图中终于有了笔，为什么两张图都要判错？

| 输入 | 10 步 | 50 步 |
| --- | --- | --- |
| ![蓝色收纳盒](../experiments/single_gpu/visual/source.png) | ![染红的盒子](../experiments/single_gpu/visual/10/pen.webp) | ![边框变成多支笔](../experiments/single_gpu/visual/50/pen.webp) |

10 步染红了盒子，50 步把多支笔放在了边框上。两次都没达到指定的位置和数量要求，盒子也没有保持原样。在[五项逐图验收表](../experiments/single_gpu/visual/README.md)中，两档均只有线稿通过改动与保留两项检查。左格改色一题尤其适合写回归测试。若只查左格是否为橙色，两档都能得分。检查另外两格才会发现三个窗口全变成橙色。

```bash
# 沿用上一节的环境，另需带 WebP 支持的 Pillow。本次使用 11.3.0。
for n in 10 50; do
  python docs/Extra-Chapter/code/edit_condition_probe.py --device cuda --steps "$n" \
    --review-dir "output/review-$n" --output "output/review-$n.json"
done
```

代码 `4616091`，同卡、同快照和种子，文本引导 7.5，图像引导 1.5。实测用 `--weights` 指向本地快照。两档峰值均为 4101.83 MiB。传入 `--review-dir` 后重新运行管线，计时包括 VAE 解码和安全检查，排除保存和读回。每档保存原图、空指令和五张结果，遇到旧文件拒绝覆盖。可对照 [InstructPix2Pix 论文](https://arxiv.org/abs/2211.09800)与 [Diffusers 的两个引导参数](https://huggingface.co/docs/diffusers/v0.36.0/en/api/pipelines/pix2pix)，试着固定步数只改图像引导，再用同一张表验收。

### 同一张图要通过哪些独立检查？

将指令“把左边红杯改成蓝杯，右边的书保持不变”拆成四问。杯子是否存在？颜色是否正确？改动是否落在左边的杯子上？右边的书是否保留？若杯子消失，记录对象缺失，颜色与位置绑定记为不可判，同时整条指令不通过。这样就能区分没有生成对象、改错对象和破坏背景。

[QC-T2I-Bench](https://arxiv.org/abs/2608.24112)把评估拆到问题与依赖关系，[Imago](https://arxiv.org/abs/2612.16496)从组合生成的后训练讨论奖励、提示和采样。回到[已有编辑图](../experiments/single_gpu/visual/README.md)，先独立记录每条要求，再看联合通过率。扩展到多种子时，记得每个种子都保留失败图。

[27 张配对生成图](../projects/evidence_lab/results/edits/README.md)固定 20 步，用收纳格、柱状图和按钮比较三个种子。先只查目标区域，能找到 5 次橙色增幅达标。加上[其他对象的保留要求](../projects/evidence_lab/EDITS.md#edits)就变成 0/18。尝试写出一种固定框打分会冤枉好结果的情况。

---

## 六、章末练习

1. 为什么用 [CLIP](https://arxiv.org/abs/2103.00020) 特征直接重建图像往往丢失精确纹理，而用 VAE 潜特征直接做视觉问答又往往语义理解偏弱？
2. 在 [Flow Matching](https://arxiv.org/abs/2210.02747) 中，若 $x_0 = (-1, 2)$、$x_1 = (3, -2)$、$t = 0.25$，请手算插值点 $x_t$ 和网络在该点要预测的目标速度向量 $v^*$。
3. 对比 [Chameleon](https://arxiv.org/abs/2405.09818)（纯自回归离散 token）与 [Transfusion](https://arxiv.org/abs/2408.11039)（AR + Diffusion 混合）在“图像内部注意力掩码”上的核心区别。

<details>
<summary>参考答案与排查提示</summary>

1. 图文对比目标未要求恢复每个像素，VAE 重建目标也未直接要求回答问题。可以分别用重建误差和问答正确率来检查这两项能力。
2. $x_{0.25} = 0.75\times(-1, 2) + 0.25\times(3, -2) = (0, 1)$；目标速度 $v^* = x_1 - x_0 = (4, -4)$（与 $t$ 无关，这就是直线流轨迹简洁的原因）。
3. Chameleon 对图像离散 token 使用**单向因果掩码**（按光栅顺序从左到右、从上到下逐个预测）；Transfusion 对文本 token 用因果掩码，但在同一张图像的连续潜块内部切换为**双向全注意力掩码**，使整张图的去噪过程能全局协同。

</details>

## 参考文献

1. Ho 等，2020，[Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)（DDPM 扩散生成模型基础）。
2. Lipman 等，2022，[Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)（流匹配与直线插值速度场回归）。
3. Peebles & Xie，2022，[Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748)（DiT：以 Transformer 替代 U-Net 的可扩展扩散骨干）。
4. Chameleon Team，2024，[Chameleon: Mixed-Modal Early-Fusion Foundation Models](https://arxiv.org/abs/2405.09818)（纯离散 token 早期融合统一多模态模型）。
5. Zhou 等，2024，[Transfusion: Predict the Next Token and Diffuse Images with One Multi-Modal Model](https://arxiv.org/abs/2408.11039)（单骨干自回归 + 扩散混合统一范式）。
6. Wang 等，2024，[Emu3: Next-Token Prediction is All You Need](https://arxiv.org/abs/2409.18869)（以纯自回归下一词预测统一图像、视频与文本生成）。
7. Brooks、Holynski 与 Efros，2022，[InstructPix2Pix: Learning to Follow Image Editing Instructions](https://arxiv.org/abs/2211.09800)（本章逐图实验所用的指令编辑模型）。

## 专题导航

- 上一专题：[Extra06 音频语音与全模态大模型专题](./Extra06-音频语音与全模态大模型专题.md)
- 下一专题：[Extra08 多模态推理与 RLVR 强化学习专题](./Extra08-多模态推理与RLVR强化学习专题.md)
- 返回：[专题目录](./README.md) | [全书验证状态矩阵](../VERIFICATION_MATRIX.md)
