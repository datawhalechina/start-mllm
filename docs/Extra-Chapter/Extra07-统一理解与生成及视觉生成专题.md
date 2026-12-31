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

### 扩展实验：图像编辑还要单独验证

用 `render_sample("product")` 的[合成商品图](../sample_images.py) 做起点。每次从原图开始，记录模型版本、分辨率、种子、NFE、耗时和峰值显存。下面的五条指令尚未跑生成模型，二维实验无法回答它们。

| 指令 | 必须改对 | 应保持 |
| --- | --- | --- |
| 把最左格改成橙色 | 只改第一格 | 另两格颜色和标题 |
| 把收纳盒换成水杯 | 主体为水杯 | 背景和原文字 |
| 把标题改为“文具盒” | 逐字核对三个汉字 | 盒子和下方说明 |
| 把盒子画成铅笔线稿 | 线稿风格 | 三格布局和两处文字 |
| 只在中间格放一支红笔 | 位置、数量和颜色 | 两侧格和盒子轮廓 |

### 一个编辑任务需要两张评分表

在合成商品图上只改一个属性，例如把三个格子中**最左侧**改成橙色。预先圈出允许改动的区域。第一张表记录是否改对对象、颜色和数量。第二张表检查右侧两个格子、标题、画布尺寸和背景是否保持。

令原图直接返回作对照。它的保留项可能全部通过，目标改动却为零。若用像素误差检查区域外变化，先对齐尺寸与位置，单列边缘过渡带，并附上人工复核。读 [DiT](https://arxiv.org/abs/2212.09748) 时分清生成骨干的实验与这里的指令编辑评测，二者需要不同数据。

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

## 专题导航

- 上一专题：[Extra06 音频语音与全模态大模型专题](./Extra06-音频语音与全模态大模型专题.md)
- 下一专题：[Extra08 多模态推理与 RLVR 强化学习专题](./Extra08-多模态推理与RLVR强化学习专题.md)
- 返回：[专题目录](./README.md) | [全书验证状态矩阵](../VERIFICATION_MATRIX.md)
