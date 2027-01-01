# Extra10 推理量化与视觉 Token 剪枝专题（AWQ / FP8 / FastV / ToMe）

## 与正文如何对照读

本专题承接 [第九章 推理部署与 Serving](../chapter9/第九章%20推理部署与%20Serving.md) 与 [Extra04 主流开源 VLM 单卡部署与微调配方](./Extra04-主流开源VLM单卡部署与微调配方.md)。在 8GB～24GB 单卡上部署 4B～8B 多模态模型时，**模型权重显存**与**视觉长序列 Prefill 计算量**是最常撞墙的两道天花板；本专题拆解 VLM 专属的量化坑点与视觉 Token 剪枝/合并加速技术。

---

## 一、为什么 VLM 不能“一刀切”全模型量化？

文本 LLM 常用的 4-bit 权重量化（[GPTQ](https://arxiv.org/abs/2210.17323)、[AWQ](https://arxiv.org/abs/2306.00978)、[QLoRA](https://arxiv.org/abs/2305.14314) 的 NF4）和 W8A8 激活量化（[SmoothQuant](https://arxiv.org/abs/2211.10438)）直接套到多模态大模型上时，常常出现**OCR 掉点严重或视觉幻觉暴增**，根因有三：

1. **先保留视觉塔和连接器精度作为基线**。逐模块统计参数占比，在目标设备上对比显存、速度和小字识别准确率，再决定是否量化视觉侧。
2. **校准集（Calibration Set）不能只用纯文本**：[AWQ](https://arxiv.org/abs/2306.00978) 与 [SmoothQuant](https://arxiv.org/abs/2211.10438) 依赖激活值统计来保护显著通道（Salient Channels）。如果只用纯文本做校准，视觉 token 触发的独特激活离群值（Outliers）不会被保护，可能损害多模态任务精度。建议使用**图文混合校准集**。
3. **区分权重与输入开销**。DocQA 同时限制图片边长和 OCR 字符后，峰值显存下降。这组实验没有对照 INT4，也没有测模型内部剪枝。

---

## 二、主流 VLM 量化格式速查

| 量化方案 | 精度表示 | 相对 BF16 权重显存 | 硬件与引擎支持 | VLM 工程建议 |
| --- | --- | ---: | --- | --- |
| **NF4 / bitsandbytes** | W4A16 | ~28% | 消费级 NVIDIA 卡（`Transformers`） | 8GB 卡快速体验 4B/7B 推理与 QLoRA，吞吐一般 |
| **AWQ / GPTQ** | W4A16 | ~28% | `vLLM` / `SGLang` / `LMDeploy` | 生产单卡首选，**跳过 `visual` 与 `merger/projector` 层** |
| **FP8（W8A8）** | W8A8 | ~50% | Ada（RTX 40 系列）/ Hopper（H100）原生支持 | 精度几乎无损，同时加速 Prefill 与 Decode |
| **GGUF（Q4_K_M / Q8_0）** | 混合 4～8 bit | ~30%～55% | `llama.cpp` / `Ollama`（含独立 `mmproj` 视觉权重） | 本地 CPU/笔记本/Mac 统一内存部署最省心 |

---

## 三、视觉 Token 剪枝与合并：削减 Prefill 与 KV Cache 的第二把刀

图像与视频中大量视觉 patch 是纯色背景（白纸留白、天空、墙面），但它们在 LLM 每一层都要参与 $O(L^2)$ 注意力计算并占据 KV Cache。

```mermaid
flowchart LR
    V["视觉编码器输出 N_v 个视觉 Token"] --> M1["编码器内合并：ToMe<br/>(相邻层二分软匹配合并相似背景 Patch)"]
    M1 --> L1["进入 LLM 浅层 (Layer 0~2)<br/>完成视觉-问题跨模态聚合"]
    L1 --> M2["LLM 中层剪枝：FastV<br/>(按注意力分数丢弃低权重视觉 Token)"]
    M2 --> L2["LLM 深层 (Layer 3~End)<br/>计算量与 KV Cache 减半"]
```

1. **ToMe（Token Merging，[Bolya 等，2022](https://arxiv.org/abs/2210.09461)）**：在 ViT 内部每一层用极轻量的二分图软匹配（Bipartite Soft Matching）找出最相似的 $r$ 对冗余 patch 并加权平均合并，无需重新训练即可直接压缩 ViT 输出长度。
2. **FastV（[Chen 等，2024](https://arxiv.org/abs/2403.06764)）**在语言模型的浅层之后用注意力分数筛选视觉位置。在其他架构上，先检查哪些层能取到全注意力，以及如何处理保留位置的坐标与 KV 缓存。论文的层号、预算和计算量变化需要随具体模型重新验证。
3. **小字与计数题**可能只依赖少数图块。先对照整页与按需裁剪，再固定像素做剪枝，同时报告逐题翻转、首 token 延迟与真实缓存长度。比例应根据任务的可接受错误率选择。

---

> **离线交互式 Notebook**：可在无 GPU 环境下直接运行 [fastv_tome_pruning_lab.ipynb](./code/fastv_tome_pruning_lab.ipynb)，动手跑通 ToMe 二分图合并、FastV 第 2 层剪枝与计算量节省估算。

---

## RTX 4060 8GB 实验

本表只改变 DocQA 输入图像最长边，模型保持 BF16。缩小图像后，4 道小字题中答对的题数从 2 降到 0。另有 [5060 Ti 的 4B NF4 训练与重载](./Extra04-主流开源VLM单卡部署与微调配方.md#nf4-run)。下文用另外的固定题集单独检查量化和视觉特征压缩。

| 最长边 (px) | 总分 | 小字题 | P50 (ms) | 峰值 (MiB) |
| --- | ---: | ---: | ---: | ---: |
| 1280 | 13/16 | 2/4 | 488.7 | 4547.8 |
| 768 | 11/16 | 0/4 | 430.1 | 4243.0 |
| 512 | 11/16 | 0/4 | 369.5 | 4164.0 |

[实验脚本](./code/run_extra_8gb_experiments.py) · [逐题记录与汇总](./results/rtx4060_qwen3_vl_2b_extra_experiments.json) · [环境与复跑步骤](./README.md)

### 给显存变化找一个可核算的来源

假设 24 层解码器，每层有 8 个 KV 头，每头 64 维，缓存为每元素 2 字节，单条序列。每保留一个位置，常规稠密 KV 缓存需 `2 × 24 × 8 × 64 × 2 = 49152` 字节。若从第一层之前就少送 512 个视觉位置，理论差额为 `24 MiB`。

若前两层仍保留全部位置，只有后 22 层减少同样数量，账面差额变成 `22 MiB`。前提是实现真的缩短了存储，打掩码可能仍分配完整张量。对照 [FastV](https://arxiv.org/abs/2403.06764) 的裁剪位置，单列权重精度、KV 精度、实际缓存长度与峰值分配。

### 固定像素，在语言模型入口删去一半视觉位置

[Qwen3.5-2B 单卡对照](../projects/evidence_lab/README.md#prune)让视觉编码器先完整运行，再按原始位置切片。20 道题的视觉位置总数从 17728 降到 8864。两个等间距方案只差一个起点，参考答案平均 NLL 分别为 1.9405 和 2.2921，全量为 1.6044。这里只用正确答案的前缀计算损失。

[独立生成](../projects/evidence_lab/INFERENCE.md#decode)与[第四层后的删减和合并](../projects/evidence_lab/INFERENCE.md#layers)改用完整问题作答。注意力筛选、二分合并和随机取半都对了 6/16，但具体丢掉的题不同。再看[固定 KV 预算的 FP16 与 AWQ](../projects/evidence_lab/INFERENCE.md#awq)，区分权重文件大小、预热后的进程占用与单次调用峰值。

接着读 [HyperPrune](https://arxiv.org/abs/2612.42791) 如何区分语言模型对位置的依赖和问题相关性，再读 [Reading More from the Kept Tokens](https://arxiv.org/abs/2612.38367) 如何固定压缩器并研究接收侧适配。对照时一次只换一端。

---

## 章末练习

1. 为什么在用 [AWQ](https://arxiv.org/abs/2306.00978) 量化 VLM 时，通常把 `vision_encoder` 和 `connector` 列入忽略列表（保持 BF16/FP16）？
2. [FastV](https://arxiv.org/abs/2403.06764) 为什么选择在 LLM 第 2 层之后而不是进入 LLM 之前（第 0 层）按注意力剪枝视觉 token？
3. 在 RTX 4060 8GB 显卡上跑一张 `1800×2400` 密集账单图发生 OOM，你应该优先把 2B 模型从 BF16 量化到 INT4，还是先做输入分辨率/视觉 token 预算控制？为什么？

<details>
<summary>参考答案与排查提示</summary>

1. 若视觉侧占比较低，保留较高精度可以降低细节损失风险。具体收益需要逐模型验证。
2. 第 0 层尚未完成图像 patch 与用户问题文本之间的跨模态交互，模型还不知道“问题到底在问图中哪一块”；经过前 2 层自注意力后，与问题高度相关的视觉区域已获得高注意力权重，此时再剪掉低权重背景 token 才能保住关键证据。
3. 优先做**输入分辨率与上下文预算控制**。权重从 BF16 压到 4-bit 对 2B 模型最多省 ~3 GiB，而高分图叠加长上下文的注意力激活矩阵单次就可冲破 6～8 GiB（如本仓库实测中未控预算的 `real_ocr` 飙到 `12067 MiB`，控预算后直接降到 `5056 MiB`）。

</details>

## 参考文献

1. Frantar 等，2022，[GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323)（二阶海森感知权重量化）。
2. Xiao 等，2022，[SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](https://arxiv.org/abs/2211.10438)（激活离群值平滑与 W8A8 量化）。
3. Lin 等，2023，[AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978)（激活感知显著通道保护 W4A16 量化）。
4. Dettmers 等，2023，[QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)（NF4 量化与消费级单卡微调）。
5. Bolya 等，2022，[Token Merging: Your ViT But Faster](https://arxiv.org/abs/2210.09461)（ToMe：免训练 ViT 视觉 token 合并加速）。
6. Chen 等，2024，[An Image is Worth 1/2 Tokens After Layer 2: Plug-and-Play Inference Acceleration for Large Vision-Language Models](https://arxiv.org/abs/2403.06764)（FastV：LLM 浅层后视觉 token 剪枝）。

## 专题导航

- 上一专题：[Extra09 多模态 RAG 与视觉文档检索专题](./Extra09-多模态RAG与视觉文档检索专题.md)
- 下一专题：[Extra11 多模态安全、幻觉机理与防注入专题](./Extra11-多模态安全幻觉机理与防注入专题.md)
- 返回：[专题目录](./README.md) | [全书验证状态矩阵](../VERIFICATION_MATRIX.md)
