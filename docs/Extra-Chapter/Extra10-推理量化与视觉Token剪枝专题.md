# Extra10 推理量化与视觉 Token 剪枝专题（AWQ / FP8 / FastV / ToMe）

## 与正文如何对照读

本专题承接 [第九章 推理部署与 Serving](../chapter9/第九章%20推理部署与%20Serving.md) 与 [Extra04 主流开源 VLM 单卡部署与微调配方](./Extra04-主流开源VLM单卡部署与微调配方.md)。部署时先记下模型加载后的占用，再送入一张小票，观察处理图片、建立前缀缓存和逐字生成时的变化。

<a id="optimization-choices"></a>

### 量化、剪枝、权重卸载，先试哪一种？

| 观察到的现象 | 先改变什么 | 可能的收益与代价 | 怎样复核 |
| --- | --- | --- | --- |
| 尚未发图，模型权重已占满显存 | **权重量化**，减少每个权重的存储位数 | 权重更小，低精度误差可能影响金额或编号，速度还取决于算子支持 | 固定输入、视觉侧精度与 KV 预算，对比加载占用和逐题输出 |
| 小图能跑，长图在语言模型前缀处理时变慢 | **视觉 token 剪枝**，减少送往后续层的位置数 | 后续计算和部分 KV 存储可减少，票据小数点也可能被删掉 | 固定原图和权重，记录剪枝层、各层实际 KV 长度与小字错题 |
| 目标精度下，整套专家权重仍放不进设备内存 | **权重卸载**，把部分专家放在 RAM 或 SSD，按需取用 | 降低常驻显存需求，缓存未命中时要等待搬运或读盘 | 固定同一套 GGUF 与视觉投影，只改专家驻留预算，记录内存峰值、读取字节与等待时间 |

三种方法可以叠加。先在同一台机器上固定题目、提示词、输出上限和并发，每次只改一项，分别记录首次与重复请求的首 token 延迟、完整回答耗时和正确率。全驻留组若加载失败，保留失败记录，再比较两档能运行的驻留预算。

---

## 一、为什么 VLM 不能“一刀切”全模型量化？

文本 LLM 常用的 4-bit 权重量化（[GPTQ](https://arxiv.org/abs/2210.17323)、[AWQ](https://arxiv.org/abs/2306.00978)、[QLoRA](https://arxiv.org/abs/2305.14314) 的 NF4）和 W8A8 激活量化（[SmoothQuant](https://arxiv.org/abs/2211.10438)）直接套到多模态大模型上时，常常出现**OCR 掉点严重或视觉幻觉暴增**，根因有三：

1. **先保留视觉塔和连接器精度作为基线**。逐模块统计参数占比，在目标设备上对比显存、速度和小字识别准确率，再决定是否量化视觉侧。
2. **校准集（Calibration Set）不能只用纯文本**：[AWQ](https://arxiv.org/abs/2306.00978) 与 [SmoothQuant](https://arxiv.org/abs/2211.10438) 依赖激活值统计来保护显著通道（Salient Channels）。如果只用纯文本做校准，视觉 token 触发的独特激活离群值（Outliers）不会被保护，可能损害多模态任务精度。建议使用**图文混合校准集**。
3. **区分权重与输入开销**。DocQA 同时限制图片边长和 OCR 字符后，峰值显存明显下降，说明推理优化要先区分瓶颈在权重还是在输入序列长度。

---

## 二、主流 VLM 量化格式速查

| 量化方案 | 精度表示 | 相对 BF16 权重显存 | 硬件与引擎支持 | VLM 工程建议 |
| --- | --- | ---: | --- | --- |
| **NF4 / bitsandbytes** | W4A16 | ~28% | 消费级 NVIDIA 卡，核对算子支持 | 先测试能否加载基座，再测 QLoRA 峰值和训练速度 |
| **AWQ / GPTQ** | W4A16 | ~28% | `vLLM` / `SGLang` / `LMDeploy` | 核对模型的量化范围，比较保留视觉塔与连接器原精度的效果 |
| **FP8（W8A8）** | W8A8 | ~50% | 核对 GPU、内核与缩放方案 | 本节未实测。固定模型版本、引擎、输入与批量，对照 BF16 分测任务质量、预填充与解码时间 |
| **GGUF（Q4_K_M / Q8_0）** | 混合 4～8 bit | ~30%～55% | `llama.cpp` / `Ollama` | 检查视觉投影文件，记录 CPU 与 GPU 的权重分布 |

表中比例仅粗估权重存储量。缩放因子、保留高精度的层、KV 缓存和临时张量都会影响实际占用。[逐层实验](../projects/evidence_lab/INFERENCE.md)中，借鉴 FastV 的注意力选择减少了后续位置，但五组峰值均为 4866.8 MiB，严格答对从 8/16 变为 6/16。这个实验只比较位置处理策略，FP8 要单独测量。

---

## 三、视觉 Token 剪枝与合并：削减 Prefill 与 KV Cache 的第二把刀

图像与视频中可能有大块相似的背景。对采用全注意力的语言模型层，前缀注意力计算量随序列长度近似平方增长，常规 KV 存储则随长度线性增长。可以在视觉编码器内合并相似图块，也可以等语言模型读到问题后再选择位置。

```mermaid
flowchart LR
    V["图像分块"] --> M1["视觉编码器内可选 ToMe<br/>合并相似图块"]
    M1 --> L1["连接器与语言模型浅层<br/>视觉位置与问题共同参与计算"]
    L1 --> M2["浅层后可选 FastV<br/>按注意力分数筛选视觉位置"]
    M2 --> L2["后续层处理较短序列<br/>核对各层实际 KV 长度"]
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

<a id="pruning-io"></a>

### 如果剪掉一半视觉位置，SSD 读取量也会减半吗？

先看上面的 8GB 缩图实验和 16GB 固定像素实验。前者改变了送进视觉编码器的像素，后者在视觉编码完成后才删位置。若显存峰值出现在视觉编码阶段，后面的剪枝就来不及降低这次峰值。

再看 [InferSSD 小票实验](../projects/moe_serving/README.md)的第 0 层。假设进入这一层前从 255 个视觉位置中保留 128 个，每个位置仍选 8 个路由专家，选择次数就从 `255 × 8 = 2040` 降到 `128 × 8 = 1024`。如果保留的位置仍覆盖原来那批专家，所需权重可能几乎不变。按[第九章的分层调度方法](../chapter9/第九章%20推理部署与%20Serving.md#ssd-moe)核对不同专家的数量、缓存命中和实际读取字节，才能判断省了多少读取。这里的 128 个位置是手算假设，归档只测了原图。

---

## 章末练习

1. 为什么在用 [AWQ](https://arxiv.org/abs/2306.00978) 量化 VLM 时，通常把 `vision_encoder` 和 `connector` 列入忽略列表（保持 BF16/FP16）？
2. [FastV](https://arxiv.org/abs/2403.06764) 为什么选择在 LLM 第 2 层之后而不是进入 LLM 之前（第 0 层）按注意力剪枝视觉 token？
3. 在 RTX 4060 8GB 显卡上跑一张 `1800×2400` 密集账单图发生 OOM，你应该优先把 2B 模型从 BF16 量化到 INT4，还是先做输入分辨率/视觉 token 预算控制？为什么？

<details>
<summary>参考答案与排查提示</summary>

1. 若视觉侧占比较低，保留较高精度可以降低细节损失风险。具体收益需要逐模型验证。
2. 在浅层发生图文交互后，可以利用问题对图像各位置的注意力来排序。低分位置也可能含有关键小字，需用逐题对照检查。换模型时还要确认第几层能取得全注意力。
3. 先定位 OOM 阶段。小图能跑、换密集页才失败时，先控制分辨率与 OCR 文本长度，逐项检查小字题。若加载权重时已失败，先评估量化或权重卸载。[8GB DocQA 配方](../projects/docqa_flagship/README.md)同时限制了图片和 OCR 文本，并在题间清理缓存，`real_ocr` 的 OOM 从 2 例降到 0 例。要区分三项各自的作用，还需分别对照。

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
