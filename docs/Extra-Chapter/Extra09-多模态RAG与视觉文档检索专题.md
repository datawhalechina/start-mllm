# Extra09 多模态 RAG 与视觉文档检索专题（Multimodal RAG & ColPali）

## 与正文如何对照读

本专题承接 [Extra01 OCR 与文档理解专题](./Extra01-OCR与文档理解专题.md) 与 [旗舰文档问答项目](../projects/docqa_flagship/README.md)。旗舰项目解决的是“拿到 1～4 页目标文档后怎么读准”，但在真实企业知识库里，你面对的是**成百上千页 PDF、财报、PPT 与产品手册**——第一步必须先从海量页面里精准召回 Top-K 证据页，再交给 VLM 细读回答。这就是**多模态 RAG（Multimodal Retrieval-Augmented Generation）**的核心命题。

---

## 一、传统文本 RAG 在富版面文档上的四大痛点

传统文档 RAG 流水线高度依赖前置解析：**PDF → 版面分析 → OCR 识别 → 表格/图表转文字 → 文本切片（Chunking）→ 文本 Embedding 检索**。一旦文档包含复杂版面，就会在检索前发生不可逆的丢损：

1. **图表与流程图信息蒸发**：折线图趋势、结构框图箭头、红色高亮标注在纯文本切片里几乎完全消失。
2. **跨栏与密集表格错位**：OCR 顺序错乱或切片把表头与数据行切开，导致检索不到正确数字。
3. **误差级联与维护成本高**：解析链路包含 4～5 个独立模型，任何一环出错都会污染向量库。
4. **建库慢**：重型版面分析 + OCR + 图表摘要建库往往需要每页数秒。

---

## 二、两条主流多模态 RAG 路线对比

```mermaid
flowchart LR
    subgraph T["路线 1：OCR/解析 + 文本 RAG"]
        P1["海量 PDF 页"] --> PARSE["版面分析 + OCR + 表格抽取"] --> CH["文本切片"] --> VEC1["单向量文本检索"] --> LLM1["LLM/VLM 作答"]
    end
    subgraph V["路线 2：端到端视觉检索 (ColPali / ColQwen)"]
        P2["海量 PDF 页转图"] --> VLM["VLM 图像编码 -> 多向量 Patch 矩阵"] --> MS["Late Interaction (MaxSim) 召回 Top-K 页"] --> VLM2["把 Top-K 原图直接喂给 VLM 作答"]
    end
```

### 端到端视觉文档检索：ColPali 与 Late Interaction（MaxSim）

[ColPali](https://arxiv.org/abs/2407.01449) 把信息检索中经典的 [ColBERT](https://arxiv.org/abs/2004.12832) **延迟交互（Late Interaction）**机制嫁接到视觉语言模型上，彻底跳过 OCR 与文本切片：

1. **离线建库**：把每一页 PDF 直接渲染成图像，送入 VLM 视觉编码器+语言主干，投影输出该页的多向量表征矩阵 $E_d \in \mathbb{R}^{N_d \times D}$（例如每页 $N_d = 1024$ 个 patch 向量，每个 $D=128$ 维）。
2. **在线检索**：用户问题编码为查询 token 向量矩阵 $E_q \in \mathbb{R}^{N_q \times D}$，通过 **MaxSim** 算子计算查询与整页的细粒度相关性：

$$\text{Score}(q, d) = \sum_{i=1}^{N_q} \max_{j=1}^{N_d} \left\langle E_q^{(i)},\ E_d^{(j)} \right\rangle$$

3. **为什么比单向量 CLIP 检索强得多？**
   - [CLIP](https://arxiv.org/abs/2103.00020) 把整页压缩成 1 个全局向量，页面角落里的小字编号或某行表格数字在全局平均池化后几乎被淹没；
   - `MaxSim` 让问题里的每一个关键词（如 `SKU-020`、`2026Q4`、`滞纳金`）都能直接匹配到页面上对应的局部视觉 patch，召回精度大幅领先单向量检索。

---

## 三、工程选型与混合检索（Hybrid Multimodal RAG）

| 维度 | 传统文本 RAG（BM25 + 文本向量） | 端到端视觉检索（ColPali / ColQwen） | 混合检索（文本 + 视觉 RRF 融合） |
| --- | --- | --- | --- |
| 建库速度 | 慢（需复杂版面/OCR 解析） | 快（直接图像前向编码） | 中等 |
| 索引存储开销 | 极低（每切片 1 个向量） | 较高（每页数百～上千个 128 维向量，需二值量化/池化压缩） | 中高 |
| 精确编号/长尾专有名词 | BM25 字面精确命中极强 | 极小字偶有视觉混淆 | 兼得字面与版面图表优势 |
| 图表/PPT/扫描件召回 | 丢图丢版面 | 直接理解版面与视觉图表 | 综合最优 |

**工业界务实建议**：在十万页级知识库中，常用「**粗排（BM25 / 压缩视觉向量）→ 精排（MaxSim 多向量重排）→ Top-K 原图送 VLM 精读（必要时配合 `auto_crop`）**」三级漏斗，既控住存储成本又保住复杂版面召回率。

---

> **离线交互式 Notebook**：可在无 GPU 环境下直接运行 [colpali_maxsim_lab.ipynb](./code/colpali_maxsim_lab.ipynb)，直观对比单向量池化与 ColPali MaxSim 延迟交互、RRF 融合与二值量化索引体积。

---

## RTX 4060 8GB 实验

用 DocQA 的 10 张 PNG 和 12 条单页查询。视觉检索直接使用 Qwen3-VL 的图像特征和文本嵌入，未训练 ColPali。BM25 行只算 UTF-8 文本，视觉行只算 FP32 张量，两者均未计入索引结构开销。两种视觉方法共享同一次特征构建。

| 方案 | 预处理 (s) | 数据量 (MiB) | Recall@1 | Recall@3 |
| --- | ---: | ---: | ---: | ---: |
| RapidOCR + BM25 | 36.61 | 0.004 | 11/12 | 11/12 |
| 单向量池化 | 0.92 | 0.078 | 1/12 | 6/12 |
| 多向量 MaxSim | 0.92 | 20.938 | 4/12 | 7/12 |

[实验脚本](./code/run_extra_8gb_experiments.py) · [逐题记录与汇总](./results/rtx4060_qwen3_vl_2b_extra_experiments.json) · [环境与复跑步骤](./README.md)

### 检索到了证据，读者模型就一定能答对吗

设 10 道单页题中有 8 道的证据页进入 Top-3，这 8 道里 6 道答对，另 2 道未召回的题里还有 1 道碰巧答对。检索 Recall@3 为 `8/10`，证据在场时的答对率为 `6/8`，端到端答对率为 `7/10`。若要求引用正确证据页，那道未召回的答案不能算有依据的命中。

再喂一次人工真值页，测阅读器瓶颈。读 [ColPali 的 score_multi_vector](https://github.com/illuin-tech/colpali/blob/main/colpali_engine/utils/processing_utils.py) 时，用两行得分 `[0.9, 0.1]`、`[0.2, 0.8]` 模拟两个查询 token 对两个图块。逐行取最大值再求和得到 `1.7`，检查实际实现在哪个轴上取最大值。

### 当两条检索路线都拿满分

[共享页库实验](../projects/evidence_lab/README.md#retrieve)把 20 道题放进同一个候选库。原问的三种检索方法前两页都找齐证据，改成中文释义后，英文词和数字的 BM25 只找齐 5 题，页面向量找齐 19 题。原问上给阅读器前两页图只答对 2 题。换纯 OCR 后答对 10 题，应继续检查图像分辨率与读字错误。

[Qwen3-VL-Embedding 技术报告](https://arxiv.org/abs/2601.04720)可以帮助区分单向量召回、精排和前面的多向量交互。[DocLayout-MM-RAG Bench](https://arxiv.org/abs/2612.38955)进一步连接文档结构、证据检索与回答生成。它覆盖 80 份报告和 1559 个问答实例。本书只标了页级证据，下一步可以补表格与单元格级的来源。

---

## 章末练习

1. 写出 [ColPali](https://arxiv.org/abs/2407.01449) 的 `MaxSim` 计算步骤：若问题有 $N_q = 12$ 个 token，某页文档有 $N_d = 1024$ 个 patch 向量，计算单页相关性分数需要做多少次向量点积？
2. 为什么在“搜索包含某个精确 12 位发票流水号 `INV-20260418` 的页面”时，纯视觉检索往往不如「BM25 + 视觉检索」混合方案稳妥？
3. 如果每页存储 $1024$ 个 `float16` 的 128 维向量，10 万页文档的原始索引大约占多少 GB 内存？工程上有哪些压缩手段？

<details>
<summary>参考答案与排查提示</summary>

1. 每个查询 token 需与全部 $1024$ 个文档 patch 算点积再取最大值，共 $12 \times 1024 = 12{,}288$ 次 128 维点积（一次极小的矩阵乘法 `[12, 128] @ [128, 1024]`）。
2. 长串无语义规律的字母数字编号在全局/低分辨率视觉编码下易发生单字符混淆（如 `0/O`、`5/6`），而 BM25 对清晰文本具备精确字面倒排匹配能力；两者用 RRF（倒数排名融合）结合可互补。
3. 单页为 $1024 \times 128 \times 2 = 262144$ 字节，即 256 KiB。10 万页共 `26,214,400,000 B`，除以 $10^9$ 得 **26.2144 GB**，除以 $2^{30}$ 得 **约 24.41 GiB**。每维从 16 位二值化为 1 位，原始载荷缩小到 1/16，约 1.53 GiB。还可按行列池化减少向量数。估算均未计入索引结构和元数据，压缩后要复查召回。

</details>

## 参考文献

1. Faysse 等，2024，[ColPali: Efficient Document Retrieval with Vision Language Models](https://arxiv.org/abs/2407.01449)（基于 VLM 与延迟交互的端到端视觉文档检索）。
2. Khattab & Zaharia，2020，[ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT](https://arxiv.org/abs/2004.12832)（MaxSim 延迟交互多向量检索原论文）。
3. Radford 等，2021，[Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)（单向量双塔图文检索基线）。
4. Mathew 等，2020，[DocVQA: A Dataset for VQA on Document Images](https://arxiv.org/abs/2007.00398)（文档视觉问答经典基准）。

## 专题导航

- 上一专题：[Extra08 多模态推理与 RLVR 强化学习专题](./Extra08-多模态推理与RLVR强化学习专题.md)
- 下一专题：[Extra10 推理量化与视觉 Token 剪枝专题](./Extra10-推理量化与视觉Token剪枝专题.md)
- 返回：[专题目录](./README.md) | [全书验证状态矩阵](../VERIFICATION_MATRIX.md)
