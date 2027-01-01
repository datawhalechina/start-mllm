<div align="center">
  <img src="./docs/images/banner.png" width="100%" alt="Start-MLLM Banner">
  <br>
  <h1>Start-MLLM（⚠️ Alpha内测版）</h1>
  <p><strong>从零开始学习多模态大模型（MLLM）</strong> · 数学与编程基础 → 多模态架构 → 应用与评测 → 手写模型 → 前沿探索</p>
  <p>
    <a href="https://datawhalechina.github.io/start-mllm/"><strong>在线阅读</strong></a> ·
    <a href="./docs/前言.md"><strong>学习路线</strong></a> ·
    <a href="#projects"><strong>实战项目</strong></a> ·
    <a href="./docs/VERIFICATION_MATRIX.md"><strong>验证矩阵</strong></a> ·
    <a href="./CONTRIBUTING.md"><strong>参与贡献</strong></a>
  </p>
</div>

## 项目介绍

`Start-MLLM` 是一套面向多模态大模型初学者的开源中文教程：从图像如何转化为视觉 Token 开始，逐步打通视觉编码器、跨模态对齐、生成架构、微调评测与服务部署，最终亲手搭建一个小型多模态大模型（`MiniLLaVA`），并延伸至文档、视频、音频、统一生成、多模态推理、RAG、压缩、安全与 GUI/VLA 等前沿专题。

全书包含 **12 章核心课程**、**10 篇零基础先修**、**12 篇扩展专题**与 **12 个交互式 Notebook**：

- **从零起步**：提供 Python、数学、PyTorch、Transformer 与视觉基础的配套 CPU 自测脚本与共享 Notebook。
- **动手实现**：从 `MiniViT`、`MiniCLIP` 到 `MiniLLaVA`，逐模块手写并完成 CIFAR-10 训练与 Hugging Face 导出重载。
- **低门槛实践**：支持纯 CPU 零依赖实验、OpenAI 兼容 API 调用，以及 `RTX 4060 8GB` / `RTX 5060 Ti 16GB` 消费级单卡实测。
- **可复核实验**：公开逐题预测、失败案例与归档日志，学习如何判断模型是否真正解决了问题。

## 从哪里开始？

| 你的情况 | 推荐入口 |
| --- | --- |
| 只有 Python 基础 | [基础篇 00～09](./docs/foundation/README.md)（零基础先修与 CPU 自测） |
| 没有 GPU，也没有 API | [六张小票离线实验](./docs/projects/RECEIPT_LAB.md) · [从找页到回答归档复算](./docs/projects/evidence_lab/README.md) |
| 已有 PyTorch / LLM 基础 | [第二章 视觉编码器与跨模态对齐](./docs/chapter2/第二章%20视觉编码器与跨模态对齐.md) |
| 想快速调用真实模型 | [第五章 动手跑通你的第一个 VLM](./docs/chapter5/第五章%20动手跑通你的第一个%20VLM.md)（先按[基础篇 00](./docs/foundation/00-环境命令行与Python项目基础.md)配 `.env`） |
| 有 8GB NVIDIA 显卡 | [DocQA 8GB 单卡快速启动](./docs/projects/docqa_flagship/QUICKSTART_8GB.md) |
| 有 16GB NVIDIA 显卡 | [16GB 单卡部署、微调与实测总览](./docs/experiments/single_gpu/README.md)（[4B LoRA](./docs/Extra-Chapter/Extra04-主流开源VLM单卡部署与微调配方.md#swift-16gb) · [8B NF4](./docs/Extra-Chapter/Extra04-主流开源VLM单卡部署与微调配方.md#nf4-8b) · [vLLM 压测](./docs/projects/docqa_flagship/results/rtx5060ti_vllm/README.md)） |
| 想从零实现多模态模型 | [第十一章 手写 ViT、CLIP 与 Mini-LLaVA](./docs/chapter11/第十一章%20从零搭建%20ViT、CLIP%20与%20Mini-LLaVA.md) |

> 完整四条学习路线与跳读建议见[前言](./docs/前言.md)。

## 课程目录

<details>
<summary><strong>基础篇｜零基础先修（00～09，共 10 讲，已有 PyTorch 与 Transformer 基础可跳过）</strong></summary>

| 学习阶段 | 课程入口 |
| --- | --- |
| **工程与数学基础** | [00 环境与 Python](./docs/foundation/00-环境命令行与Python项目基础.md) · [01 向量与矩阵](./docs/foundation/01-向量矩阵与张量基础.md) · [02 NumPy 基础](./docs/foundation/02-NumPy基础.md) |
| **神经网络基础** | [03 PyTorch 与自动求导](./docs/foundation/03-PyTorch张量与自动求导.md) · [04 神经网络与学习过程](./docs/foundation/04-神经网络与学习过程.md) |
| **大语言模型基础** | [05 Embedding 与 Tokenizer](./docs/foundation/05-Embedding与Tokenizer.md) · [06 Transformer 与 LLM 基础](./docs/foundation/06-Transformer基础.md) |
| **视觉与多模态入口** | [07 CV 基础与 ViT](./docs/foundation/07-CV基础与ViT.md) · [08 CLIP 与图文对齐](./docs/foundation/08-CLIP与图文对齐.md) · [09 多模态大模型入口](./docs/foundation/09-多模态大模型入口.md) |

完整分阶段清单、10 份 CPU 自测脚本与共享交互式 Notebook 见[基础篇总览](./docs/foundation/README.md)。

</details>

| 章节 | 核心内容 |
| --- | --- |
| **第一部分 · 理解多模态大模型** | |
| [第一章 多模态大模型概览](./docs/chapter1/第一章%20多模态大模型概览.md) | MLLM 的基本概念、任务地图、系统模块与能力边界 |
| [第二章 视觉编码器与跨模态对齐](./docs/chapter2/第二章%20视觉编码器与跨模态对齐.md) | 视觉 Token、动态分辨率、ViT、CLIP 与对比学习对齐 |
| [第三章 多模态生成架构](./docs/chapter3/第三章%20多模态生成架构.md) | Projector、Cross-Attention、Q-Former 与主流 VLM 架构 |
| [第四章 数据、训练与微调](./docs/chapter4/第四章%20数据、训练与微调.md) | 数据构建、两阶段训练、SFT、LoRA/QLoRA 与 DPO/GRPO 偏好对齐 |
| **第二部分 · 应用、评测与部署** | |
| [第五章 动手跑通你的第一个 VLM](./docs/chapter5/第五章%20动手跑通你的第一个%20VLM.md) | 本地推理、OpenAI 兼容 API、8192 上下文与流式图文请求 |
| [第六章 评测体系与工程选型](./docs/chapter6/第六章%20评测体系与工程选型.md) | 评测协议、OCRBench 全量双提示词对照、截断与错误分析 |
| [第七章 构建一个图像问答 Demo](./docs/chapter7/第七章%20构建一个图像问答%20Demo.md) | Gradio 四模式交互、流式输出与跨机接口验证 |
| [第八章 从单模态 Agent 到多模态 Agent](./docs/chapter8/第八章%20从单模态%20Agent%20到多模态%20Agent.md) | 截图错误码、工具调用、OCR 证据、视觉裁剪与失败回退 |
| [第九章 推理部署与 Serving](./docs/chapter9/第九章%20推理部署与%20Serving.md) | 显存预算、16GB vLLM 部署、并发压测与延迟分析 |
| [第十章 学习路线与开源项目实战建议](./docs/chapter10/第十章%20学习路线与开源项目实战建议.md) | 五大细分方向开源生态、选题模板与四步工作法 |
| **第三部分 · 手写模型与训练复现** | |
| [第十一章 从零搭建 ViT、CLIP 与 Mini-LLaVA](./docs/chapter11/第十一章%20从零搭建%20ViT、CLIP%20与%20Mini-LLaVA.md) | 从零实现两阶段 VLM、CIFAR-10 真实图像训练与 HF 导出重载 |
| [第十二章 经典模型复现与多卡分布式训练](./docs/chapter12/第十二章%20经典模型复现与多卡分布式训练.md) | LLaVA-1.5 配方、显存账本、分桶 DDP、ZeRO 与 FSDP2（真实多 GPU 待验） |

> 课程已覆盖离线单测与消费级单卡（8GB / 16GB）实测；第十二章已完成单卡重载与 CPU 双进程 DDP/FSDP2 对照，真实多 GPU 训练等各模块详细边界见[全书验证状态矩阵](./docs/VERIFICATION_MATRIX.md)。

<details>
<summary><strong>扩展篇｜12 个场景与前沿专题（Extra01～12，按需选读，点击展开）</strong></summary>

| 技术方向 | 专题入口 |
| --- | --- |
| **文档理解与复杂视觉输入** | [Extra01 OCR 与文档理解](./docs/Extra-Chapter/Extra01-OCR与文档理解专题.md) · [Extra02 多图输入与比较](./docs/Extra-Chapter/Extra02-多图输入与比较专题.md) · [Extra03 长图处理与切块](./docs/Extra-Chapter/Extra03-长图处理与切块策略专题.md) · [Extra09 多模态 RAG 与检索](./docs/Extra-Chapter/Extra09-多模态RAG与视觉文档检索专题.md) |
| **视频、音频与统一生成** | [Extra05 视频理解大模型](./docs/Extra-Chapter/Extra05-视频理解大模型专题.md) · [Extra06 音频语音与全模态](./docs/Extra-Chapter/Extra06-音频语音与全模态大模型专题.md) · [Extra07 统一理解与视觉生成](./docs/Extra-Chapter/Extra07-统一理解与生成及视觉生成专题.md) |
| **模型部署与推理优化** | [Extra04 主流 VLM 单卡配方](./docs/Extra-Chapter/Extra04-主流开源VLM单卡部署与微调配方.md) · [Extra10 量化与视觉 Token 剪枝](./docs/Extra-Chapter/Extra10-推理量化与视觉Token剪枝专题.md) |
| **推理、安全与智能体** | [Extra08 多模态推理与 RLVR](./docs/Extra-Chapter/Extra08-多模态推理与RLVR强化学习专题.md) · [Extra11 安全、幻觉与防注入](./docs/Extra-Chapter/Extra11-多模态安全幻觉机理与防注入专题.md) · [Extra12 GUI Agent 与具身 VLA](./docs/Extra-Chapter/Extra12-GUI-Agent与具身智能VLA专题.md) |

按场景选专题、查论文源码与实验地图见[扩展阅读与源码导读](./docs/扩展阅读.md)；8GB 六组实验复跑入口见[专题目录](./docs/Extra-Chapter/README.md)。

</details>

<a id="projects"></a>

## 实战项目

通过同一批可复查的输入、逐题预测与失败案例，学习如何评估与改进多模态模型：

| 项目 | 你能学到什么 | 运行条件 |
| --- | --- | --- |
| [六张小票跨章实验](./docs/projects/RECEIPT_LAB.md) | 为什么两个准确率相同的系统，实际表现却截然不同？ | 纯 Python（无需 GPU/API） |
| [从找页到回答（跨章对照）](./docs/projects/evidence_lab/README.md) | 模型答错一道文档题，问题出在检索、读图、切块、计算还是剪枝？ | CPU 复算 / 16GB GPU 实测 |
| [DocQA 旗舰项目](./docs/projects/docqa_flagship/README.md) | 搭建完整文档问答系统，对比 PNG 五路线、PDF 三路线、Web Demo 与并发压测 | API / 8GB / 16GB 单卡 |

> **延伸实验**：[一张小票，会用到多少个专家？](./docs/projects/moe_serving/README.md)（标准库复算 40 层 MoE 路由） · [在 Windows 启动 InferSSD，验收 2B 图文与 35B 专家调度](./docs/projects/moe_serving/START.md)。
>
> 完成实战后，按[本地实验验收清单](./docs/projects/OFFLINE_LAB_MANUAL.md)逐项自检，再套用[毕业项目模板与验收路线](./docs/projects/CAPSTONE_TEMPLATE.md)提交你的完整作品。

## 学习资源

- **导读与速查**：[前言与学习路线](./docs/前言.md) · [术语表](./docs/术语表.md) · [在线完整阅读目录](./docs/README.md)
- **延伸与验证**：[扩展阅读与源码导读](./docs/扩展阅读.md) · [全书验证状态与兼容矩阵](./docs/VERIFICATION_MATRIX.md)
- **Datawhale 联动教程**：[Happy-LLM](https://github.com/datawhalechina/happy-llm) · [Hello-Agents](https://github.com/datawhalechina/hello-agents) · [Self-LLM](https://github.com/datawhalechina/self-llm)

## 参与贡献

欢迎提交 Issue 或 Pull Request（提交前请按 [贡献指南](./CONTRIBUTING.md) 跑通离线单测与文档校验）：

- **报告 Bug / 提建议**：直接提 [Issue](https://github.com/datawhalechina/start-mllm/issues)，附上环境、复现步骤与报错。
- **提交代码 / 实战专题**：欢迎修正示例、补充单卡/多卡复现报告，或向 `Extra-Chapter` 投稿场景实战专题。

## 贡献者名单

### 核心贡献者

| 姓名 | 职责 | 简介 |
| :---- | :---- | :---- |
| [ZXJC-niusile](https://github.com/ZXJC-niusile) | 项目负责人 / 核心作者 | 和大家一起学习多模态大模型，把复杂知识拆成能读懂、能跑通的教程 |

### 社区贡献者

感谢每一位为本项目提交 PR、反馈问题或补充实验的社区同学！

<a href="https://github.com/datawhalechina/start-mllm/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=datawhalechina/start-mllm" alt="Start-MLLM contributors" />
</a>

## Star History

[![Star History Chart](https://api.star-history.com/chart?repos=datawhalechina/start-mllm&type=date&legend=top-left&sealed_token=KU5qjLH1rvwlDW3BMK8q2a4_qcMFTxKsHT8X29Pe3EsnM0l_iwiTi5t4TSFvuqj3etqzPTR-3fncqgcM7a4Gv3z9ZZpxbbt2JPPvEds6t7-WzVq_1N_v0w)](https://www.star-history.com/?type=date&repos=datawhalechina%2Fstart-mllm)

## 关注我们

<div align="center">
  <p>扫描下方二维码关注公众号：Datawhale</p>
  <img src="https://raw.githubusercontent.com/datawhalechina/pumpkin-book/master/res/qrcode.jpeg" width="180" height="180" alt="Datawhale 公众号二维码">
</div>

## LICENSE

<a rel="license" href="http://creativecommons.org/licenses/by-nc-sa/4.0/"><img alt="知识共享许可协议" style="border-width:0" src="https://img.shields.io/badge/license-CC%20BY--NC--SA%204.0-lightgrey" /></a><br />当前仓库中的教程文档与配套示例代码暂统一采用<a rel="license" href="http://creativecommons.org/licenses/by-nc-sa/4.0/">知识共享署名-非商业性使用-相同方式共享 4.0 国际许可协议</a>进行许可。
