---
marp: true
theme: default
paginate: true
header: "Start-MLLM · 从零开始学习多模态大模型"
footer: "https://github.com/datawhalechina/start-mllm"
---

# Start-MLLM
## 从零开始学习多模态大模型（课程演示大纲）

- **定位**：一套覆盖「数学与工程底座 → 核心原理 → 评测/Agent/部署 → 手写模型与多卡复现 → 前沿专题」的中文开源 MLLM 实战教程
- **特色**：全书离线可测、9+3 个交互式 Notebook、RTX 4060 8GB 消费级单卡真机实测与独立复现包
- **在线阅读**：支持 GitHub Pages（Docsify + KaTeX + Mermaid + 代码一键复制）

---

## 一、全书 4 大板块与 4 条学习路线

| 板块 | 章节范围 | 核心产出 |
| --- | --- | --- |
| **基础篇（00～09）** | 数学、PyTorch、Tokenizer、Transformer、ViT、CLIP | 零基础补齐多模态前置底座 |
| **理论篇（第 1～4 章）** | 概览、视觉编码与对齐、生成架构、数据与微调 | 建立模型与训练机制心智模型 |
| **实战篇（第 5～10 章）** | 首个 VLM、评测、Demo、多模态 Agent、Serving、实战路线 | 从单次调用走到可评测、可部署系统 |
| **手写与复现（第 11～12 章）** | 从零写 ViT/CLIP/Mini-LLaVA、LLaVA-1.5 与 ZeRO/DDP | 看懂视觉 token 拼接与多卡显存账本 |
| **前沿专题（Extra01～12）** | OCR/多图/长图/单卡配方 → 视频/音频/生图/RLVR/RAG/量化/安全/VLA | 按业务场景即查即用 |

> 路线入口见 [前言](../前言.md) 与 [毕业项目模板与三条验收路线](../projects/CAPSTONE_TEMPLATE.md)。

---

## 二、多模态大模型的核心骨架：图像如何进入 LLM？

```mermaid
flowchart LR
    IMG["输入图像 (H×W×3)"] --> VE["视觉编码器 (ViT / SigLIP)"]
    VE --> CONN["连接器 (MLP / Pixel-Shuffle / Resampler)"]
    CONN --> MERGE["替换 <image> 占位符并拼接文本 Embedding"]
    TXT["用户文本 Prompt"] --> MERGE
    MERGE --> LLM["自回归语言模型 (LLM Decoder)"]
    LLM --> OUT["回答 / 工具调用 / 结构化 JSON"]
```

- **训练关键**：Stage 1 冻结 ViT 与 LLM、只训 Connector；Stage 2 放开 LLM/LoRA，**损失函数只监督助手回复区（`ignore_index=-100`）**。
- **手写验证**：见 [第十一章](../chapter11/第十一章%20从零搭建%20ViT、CLIP%20与%20Mini-LLaVA.md) 与 [Mini-LLaVA 交互式 Notebook](../chapter11/code/minillava_walkthrough.ipynb)。

---

## 三、旗舰项目：DocQA 多模态文档问答（RTX 4060 8GB 实测）

**核心问题**：同一款开源模型（`Qwen3-VL-2B-Instruct`），在普通文本、密集表格、低清扫描件、跨页文档上，**整页输入、自主裁剪、预算版 OCR** 谁更准、显存差多少？

| 评测集与配置（RTX 4060 8GB） | 整页 (`full_page`) | 自主裁剪 (`auto_crop`) | 预算 OCR (`real_ocr`) | 关键发现 |
| --- | :---: | :---: | :---: | --- |
| **DocQA v1.1.0（16 题 PNG）** | `14/16` | `15/16` | `12/16`（预算版 0 OOM） | 未控预算 OCR 飙到 `12067 MiB` OOM；加上 `1280px` + 逐页 `900` 字符预算后降至 `5056 MiB` |
| **PDF 冻结留出集（8 题）** | `2/8` | `4/8` | `4/8` | 裁剪与 OCR 总分相同但优势互补；两道小字表格题保留为高难回归样例 |

- 一页复现入口：[DocQA 8GB 快速启动指南](../projects/docqa_flagship/QUICKSTART_8GB.md)
- 本地 HTTP 并发压测：串行与并发 2 各预热 2 次，正式请求各 `20/20` 成功，峰值显存 `4154.7 MiB`，完整汇总见 [旗舰项目 README](../projects/docqa_flagship/README.md)。

---

## 四、手写模型闭环：Mini-LLaVA（CIFAR-10 真实图像训练与复现包）

- **同一套代码贯穿第 11、12 章**：
  1. 两阶段训练（Stage 1 投影层对齐 → Stage 2 指令微调）与优化器状态断点续训；
  2. 标准 Hugging Face 权重目录导出（81 个参数张量逐项对齐，`max_diff = 0.00e+00`）；
  3. 打包为 `minillava-cifar10-v1.0.0.zip`（含 SHA-256 校验清单、模型卡、固定样图），解包后配合仓库的 infer_minillava.py 复现预期预测。
- **离线实操讲义**：见 [离线实验讲义（DocQA + MiniLLaVA）](../projects/OFFLINE_LAB_MANUAL.md)。

---

## 五、视觉 Agent 与工程防线（第 8～9 章）

- **第 8 章视觉 Agent 三路径对照**（RTX 4060 实测）：
  - 直接回答：`0/4`
  - 定位后裁剪：`2/4`
  - 强制定位失败后降级 OCR：`2/4`（完整工具轨迹已归档）
- **第 9 章 Serving 工程化**：
  - 离线估算 GQA KV Cache 与动态分辨率视觉 token 数：[serving_budget_lab.ipynb](../chapter9/code/serving_budget_lab.ipynb)
  - 本地 HTTP 服务与 `vLLM` 压测脚本：[benchmark_vllm_load.py](../projects/docqa_flagship/benchmark_vllm_load.py)

---

## 六、前沿全景地图（Extra05～Extra12）

| 专题 | 核心主题 | 离线交互式 Notebook |
| --- | --- | --- |
| **Extra05 / Extra06** | 视频时空建模（M-RoPE）与音频全模态（RVQ / Thinker-Talker） | 多图抽帧对照已测，音频待测 |
| **Extra07** | 统一理解与生成（Chameleon / Transfusion / DiT / Flow Matching） | 纯理论与实验设计预留 |
| **Extra08** | 多模态推理、Visual CoT 与 RLVR / GRPO | [rlvr_grpo_lab.ipynb](../Extra-Chapter/code/rlvr_grpo_lab.ipynb) |
| **Extra09** | 多模态 RAG 与 ColPali MaxSim 延迟交互检索 | [colpali_maxsim_lab.ipynb](../Extra-Chapter/code/colpali_maxsim_lab.ipynb) |
| **Extra10** | VLM 量化避坑（跳过视觉塔）与 FastV / ToMe 剪枝 | [fastv_tome_pruning_lab.ipynb](../Extra-Chapter/code/fastv_tome_pruning_lab.ipynb) |
| **Extra11 / Extra12** | 幻觉诊断（VCD）、防间接注入与 GUI Agent / 具身 VLA | 合成发票与 GUI 定位已测，机器人待测 |

---

## 七、三条毕业验收路线与社区共创

1. **无 GPU 路线**：跑通 API 评测与 DocQA 留出集对比，交付错误分类与路线选型报告。
2. **消费级单卡路线（8GB/24GB）**：按 8GB 启动指南跑通 PDF 上传问答 Demo 与本地服务压测。
3. **模型实现路线**：复现 Mini-LLaVA 训练、导出与第 12 章分桶采样/显存审计，提交训练曲线与验证结果。

- 提交规范：[毕业项目模板](../projects/CAPSTONE_TEMPLATE.md) | 进度透明化：[全书验证矩阵](../VERIFICATION_MATRIX.md)
- 演示导出命令（需安装 Marp CLI）：`npx @marp-team/marp-cli docs/slides/start_mllm_course_deck.md --pdf`
