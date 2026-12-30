# Extra07 统一理解与生成及视觉生成专题（Unified MLLM & Diffusion / Flow Matching）

## 与正文如何对照读

前文（第 1～12 章）解决的是「**多模态理解**（看图说话）」，但现代多模态大模型正在向「**既能看懂图，也能直接画图、改图、续写图文交错内容**」演进。本专题补齐视觉生成底座（VAE / Diffusion / Flow Matching / DiT）与统一多模态架构三大流派的核心原理。阅读前建议已掌握 [第三章 多模态生成架构](../chapter3/第三章%20多模态生成架构.md)。

---

## 一、为什么“看懂图”和“画好图”长期分家？

- **视觉理解（Understanding）**需要的是**高层语义不变性**：不管猫在左边还是右边、光线偏黄还是偏蓝，[CLIP](https://arxiv.org/abs/2103.00020) / [SigLIP](https://arxiv.org/abs/2303.15343) 编码器都希望映射到相近的语义向量，主动丢弃像素级纹理细节。
- **视觉生成（Generation）**恰恰相反：需要保留精确的**像素级空间布局、高频纹理与颜色细节**，通常在潜空间（Latent Space，由 VAE / VQ-VAE 压缩 $8\times$ 或 $16\times$）中重建整张图像。

如何把这两种“一个要抽象、一个要保真”的表征放进同一个大模型，是统一多模态架构的核心挑战。

---

## 二、视觉生成底座：DDPM、Flow Matching 与 DiT 直觉

### 1. 扩散模型（DDPM）与潜扩散
在 [DDPM](https://arxiv.org/abs/2006.11239) 中，前向过程逐步往真实图像（或 VAE 潜变量 $z_0$）里加高斯噪声直至变成纯噪声 $\epsilon \sim \mathcal{N}(0, I)$；训练时让网络预测噪声 $\epsilon_\theta(z_t, t, c)$，推理时从纯噪声出发迭代去噪 $T$ 步还原图像。

### 2. 流匹配（Flow Matching / Rectified Flow）
当代主流图像/视频生成模型（如 SD3、Flux 与多模态统一模型）普遍从 DDPM 转向 [Flow Matching](https://arxiv.org/abs/2210.02747)。它在噪声 $x_0 \sim \mathcal{N}(0, I)$ 与真实数据 $x_1$ 之间构造一条**直线插值路径**：

$$x_t = (1 - t)\,x_0 + t\,x_1, \quad t \in [0, 1]$$

对应的真实速度场极其简洁，就是一条常数向量 $v^* = x_1 - x_0$。网络只需最小化速度回归损失：

$$\mathcal{L}_{\text{FM}} = \mathbb{E}_{t, x_0, x_1} \left\| v_\theta(x_t, t, c) - (x_1 - x_0) \right\|_2^2$$

因为轨迹更笔直，推理时只需 10～30 步常微分方程（ODE）积分即可生成高质量图像，训练也比传统扩散更稳定。

### 3. DiT（Diffusion Transformer）
[DiT](https://arxiv.org/abs/2212.09748) 用标准 Vision Transformer 替代了传统 U-Net：把 VAE 潜变量切块成 patch token，时间步 $t$ 与文本条件 $c$ 通过自适应层归一化（adaLN-Zero）注入每个 Transformer 块。**这一步把图像生成的骨干结构彻底统一到了 Transformer 上，为“理解+生成合一”铺平了道路。**

---

## 三、统一多模态架构（Unified MLLM）的三大主流流派

```mermaid
flowchart TD
    U["统一理解与生成 (Unified MLLM)"] --> A["流派 1：纯自回归离散 Token<br/>(Chameleon / Emu3)"]
    U --> B["流派 2：单骨干混合目标 (AR + Diffusion)<br/>(Transfusion / Show-o)"]
    U --> C["流派 3：双视觉编码器解耦 + 共享 LLM + DiT 头<br/>(Semantic ViT 理解 + VAE/DiT 生成)"]
```

| 架构流派 | 代表工作 | 视觉输入/输出表示 | 优点 | 核心短板 |
| --- | --- | --- | --- | --- |
| **1. 纯自回归离散 Token** | [Chameleon](https://arxiv.org/abs/2405.09818)、[Emu3](https://arxiv.org/abs/2409.18869) | 图像经 VQ-VAE 量化为离散码本 ID，与文本共用一套 Next-Token Prediction 交叉熵损失 | 架构最纯粹，天然支持任意图文交错生成与统一 KV Cache 加速 | 离散量化损失细节，理解精度常弱于连续 ViT，且生图需逐 token 生成上千步 |
| **2. 单骨干 AR + Diffusion 混合** | [Transfusion](https://arxiv.org/abs/2408.11039) | 文本 token 用因果注意力 + 交叉熵损失；同一 Transformer 内的图像连续潜块用双向注意力 + 扩散/流匹配损失 | 同时保有离散语言推理与连续潜空间高画质生成 | 训练调度与多任务损失权重平衡难度高 |
| **3. 双视觉塔 + 共享主干 + DiT 生成头** | 主流工业界混合统一路线（如 Janus / BAGEL 思路） | **理解走连续语义 ViT**（SigLIP/Qwen-ViT），**生成走 VAE 潜空间 + Flow Matching / DiT**，在主干 LLM 中交换语义条件 | 理解与生成互不妥协，图像编辑与指令跟随一致性极高 | 参数量与显存开销更大，系统工程更复杂 |

---

## 四、图像编辑与一致性：统一模型真正的杀手级场景

相比单纯“文生图”，统一多模态模型最核心的优势是**多轮指令图像编辑与上下文一致生成**（例如：“把图里的红色杯子换成玻璃杯，同时保持桌面反光和文字不变”）：
- 传统文生图模型只能看到一句简短 prompt，缺乏对原图空间与语义的深度理解；
- 统一 MLLM 先用理解分支读懂原图的物体关系、文字与光照，再将原图潜特征与编辑指令共同作为条件喂给生成分支，显著提升**主体保持（Subject Consistency）**与**文字渲染准确度**。

---

## 五、参考实验设计（🚧 待实测）

> 以下实验协议已固定，欢迎在配备对应统一/生图模型权重与显存的环境中复跑并通过「复现报告」提交结果。

- **实验目标**：
  1. **离线手写验证**：用极简 2D 玩具数据验证 Flow Matching 直线插值速度场训练（100 行以内 PyTorch，CPU/RTX 4060 秒级收敛）。
  2. **开源轻量统一/生图模型实测**：在固定 5 条中文图文指令（含主体替换、文字渲染、风格迁移）上记录生成耗时、显存占用与指令遵循人工评分。

| 实验项 | 模型 / 路线 | 步数 (NFE) | 单图耗时 (s) | 峰值显存 (MiB) | 指令遵循与一致性评价 |
| --- | --- | ---: | ---: | ---: | --- |
| Flow Matching 2D 玩具流场 | 手写 MLP 速度网络 | 20 | _待实测_ | _待实测_ | _待实测_ |
| 开源轻量统一/生成模型 | _待选定 8GB/24GB 配方_ | 20 | _待实测_ | _待实测_ | _待实测_ |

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

1. CLIP 的对比学习目标是语义不变性，会主动过滤颜色微差、背景纹理和精确像素坐标；VAE 的重建目标是像素保真，保留了高频细节但缺乏高层跨模态语义对齐。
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
