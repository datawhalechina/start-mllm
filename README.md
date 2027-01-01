<div align="center">
  <img src="./docs/images/banner.png" width="100%" alt="Start-MLLM Banner">
  <br>
  <h1>Start-MLLM（⚠️ Alpha内测版）</h1>
  <p><strong>从零开始学习多模态大模型（MLLM）</strong> · 数学基础 → 核心架构 → 应用评测 → 手写复现 → 前沿专题</p>
  <p>
    <a href="https://datawhalechina.github.io/start-mllm/"><strong>在线阅读</strong></a> ·
    <a href="./docs/前言.md"><strong>学习路线</strong></a> ·
    <a href="#projects"><strong>实战项目</strong></a> ·
    <a href="./docs/VERIFICATION_MATRIX.md"><strong>验证矩阵</strong></a> ·
    <a href="./CONTRIBUTING.md"><strong>参与贡献</strong></a>
  </p>
</div>

## 项目介绍

`Start-MLLM` 是一套面向多模态大模型初学者的开源中文教程，以**图文视觉语言模型（VLM）**为主线，覆盖零基础数学与 PyTorch 底座、核心原理、推理评测与部署、从零手写 `Mini-LLaVA` 与分布式训练，并在 `Extra01～12` 延伸至文档、视频、音频、统一生成、多模态推理、RAG、压缩、安全与 GUI/VLA。

全书包含 **10 篇零基础先修**、**12 章核心正文**、**12 篇扩展专题**与 **12 个交互式 Notebook**（集中索引见[阅读目录](./docs/README.md)）：

- **零基础起步**：`00～09` 均配纯 CPU 自测脚本与共享 Notebook，只有 Python 基础也能顺畅入门。
- **亲手写模型**：从零实现 `MiniViT`、`MiniCLIP` 与 `Mini-LLaVA`，跑通 CIFAR-10 训练与 Hugging Face 导出重载。
- **低门槛实战**：支持纯 CPU 零依赖实验、OpenAI 兼容 API，以及 `RTX 4060 8GB` / `RTX 5060 Ti 16GB` 单卡实测。
- **证据可复核**：公开逐题预测、失败案例与原始归档，用受控对照判断模型是否真正看图解决问题。

## 快速开始

| 你的情况 | 第一步入口 | 推荐路径 |
| --- | --- | --- |
| 只有 Python 基础 | [基础篇总览](./docs/foundation/README.md) | 按序学完 `00～09`，再进入 `第 1～10 章` |
| 没有 GPU，也没有 API | [六张小票离线实验](./docs/projects/RECEIPT_LAB.md) | 5 分钟纯标准库热身，接着离线复算[从找页到回答](./docs/projects/evidence_lab/README.md) |
| 已有 PyTorch / LLM 基础 | [第二章 视觉编码器与跨模态对齐](./docs/chapter2/第二章%20视觉编码器与跨模态对齐.md) | 跳过基础篇，从 `第 2～6 章` 起步并按需选修专题 |
| 想快速调用真实模型 | [第五章 动手跑通你的第一个 VLM](./docs/chapter5/第五章%20动手跑通你的第一个%20VLM.md) | 先按[基础篇 00](./docs/foundation/00-环境命令行与Python项目基础.md)配 `.env`，再跑 `第 6～8 章` |
| 有 8GB NVIDIA 显卡 | [DocQA 8GB 单卡快速启动](./docs/projects/docqa_flagship/QUICKSTART_8GB.md) | PNG 五路线、PDF 三路线、Web Demo 与本地 HTTP 压测 |
| 有 16GB NVIDIA 显卡 | [16GB 单卡实测总览](./docs/experiments/single_gpu/README.md) | [4B/8B 微调](./docs/Extra-Chapter/Extra04-主流开源VLM单卡部署与微调配方.md#swift-16gb) → [vLLM 并发压测](./docs/projects/docqa_flagship/results/rtx5060ti_vllm/README.md) → 跨章对照 |
| 想从零实现与训练复现 | [第十一章 手写 Mini-LLaVA](./docs/chapter11/第十一章%20从零搭建%20ViT、CLIP%20与%20Mini-LLaVA.md) | `第 1～6 章` → 联动 [Happy-LLM](https://github.com/datawhalechina/happy-llm) → `第 11～12 章` |

> 完整四条学习路线与跳读建议见[前言](./docs/前言.md)，高频概念速查见[术语表](./docs/术语表.md)。

## 课程目录

> **状态说明**：`✅ 正文完成` 表示纯正文导读章；`✅ 已验证` 表示正文与对应离线或单卡实验已完成；`🚧` 表示正文与基础验证已完成，标注的进阶实验仍在补充中。详细验证口径见[全书验证状态矩阵](./docs/VERIFICATION_MATRIX.md)。

### 一、基础篇（00～09 · 零基础先修）

已有 PyTorch 与 Transformer 基础可直接跳过，从核心正文第二章起步；完整自测脚本与共享 Notebook 见[基础篇总览](./docs/foundation/README.md)。

| 章节 | 核心内容 | 状态 |
| --- | --- | :---: |
| [00 环境、命令行与 Python 项目基础](./docs/foundation/00-环境命令行与Python项目基础.md) | 独立 conda 环境、相对路径、API 配置与显存估算 | ✅ 已完成 |
| [01 向量、矩阵与张量基础](./docs/foundation/01-向量矩阵与张量基础.md) | 点积、矩阵乘法与 `[B, N, D]` 视觉特征投影 | ✅ 已完成 |
| [02 NumPy 基础](./docs/foundation/02-NumPy基础.md) | 索引、广播陷阱、轴变换与 SVD 低秩近似 | ✅ 已完成 |
| [03 PyTorch 张量与自动求导](./docs/foundation/03-PyTorch张量与自动求导.md) | 设备迁移、链式法则、混合精度与冻结边界 | ✅ 已完成 |
| [04 神经网络与学习过程](./docs/foundation/04-神经网络与学习过程.md) | 损失与梯度直觉、手写 MLP 反向传播与 AdamW | ✅ 已完成 |
| [05 Embedding 与 Tokenizer](./docs/foundation/05-Embedding与Tokenizer.md) | BPE 合并、Chat Template 与 `<image>` 占位展开 | ✅ 已完成 |
| [06 Transformer 与 LLM 基础](./docs/foundation/06-Transformer基础.md) | QKV 手算、因果掩码、采样、KV Cache 与 RoPE/GQA | ✅ 已完成 |
| [07 CV 基础与 ViT](./docs/foundation/07-CV基础与ViT.md) | 像素切块、Patch Embedding 与 2D 位置编码 | ✅ 已完成 |
| [08 CLIP 与图文对齐](./docs/foundation/08-CLIP与图文对齐.md) | 双塔匹配、InfoNCE 与 SigLIP 损失对比 | ✅ 已完成 |
| [09 多模态大模型入口](./docs/foundation/09-多模态大模型入口.md) | 串联视觉编码器、连接器与自回归语言模型 | ✅ 已完成 |

### 二、核心正文（第 1～12 章）

学习顺序见[前言](./docs/前言.md)。表中括号对应[毕业验收路线](./docs/projects/CAPSTONE_TEMPLATE.md#routes)，可按自己的算力选做。

| 章节 | 核心内容 | 状态 | 本章产物 → 复用位置（验收路线） |
| --- | --- | :---: | --- |
| **第一部分 · 理解多模态大模型** | | |  |
| [第一章 多模态大模型概览](./docs/chapter1/第一章%20多模态大模型概览.md) | 任务地图、系统模块与能力边界 | ✅ 正文完成 | 换图与缺行预期 → 第 6 章（1A） |
| [第二章 视觉编码器与跨模态对齐](./docs/chapter2/第二章%20视觉编码器与跨模态对齐.md) | 视觉 Token、动态分辨率、ViT、CLIP 与对比学习 | ✅ 已验证 | 手算与脚本对照 → 评分测试（1A） |
| [第三章 多模态生成架构](./docs/chapter3/第三章%20多模态生成架构.md) | Projector、Cross-Attention、Q-Former 与 MoE 路由 | ✅ 已验证 | 视觉位置与路由计数 → 第 9 章（2） |
| [第四章 数据、训练与微调](./docs/chapter4/第四章%20数据、训练与微调.md) | 数据构建、SFT、LoRA/QLoRA、视觉依赖与偏好对齐 | ✅ 已验证 | 数据清单、掩码与适配器 → 第 5、11 章（2、3） |
| **第二部分 · 应用、评测与部署** | | |  |
| [第五章 动手跑通你的第一个 VLM](./docs/chapter5/第五章%20动手跑通你的第一个%20VLM.md) | 本地推理、OpenAI 兼容 API、8192 上下文与流式请求 | ✅ 已验证 | 请求记录 → 第 6、7 章（1B、2） |
| [第六章 评测体系与工程选型](./docs/chapter6/第六章%20评测体系与工程选型.md) | 评测协议、OCRBench 全量对照、截断与错误分析 | ✅ 已验证 | 逐题日志、分组表 → 第 10 章（1A、1B、2） |
| [第七章 构建一个图像问答 Demo](./docs/chapter7/第七章%20构建一个图像问答%20Demo.md) | Gradio 四模式交互、流式输出与跨机接口验证 | ✅ 已验证 | 可启动的 Demo → 项目展示（1B、2） |
| [第八章 从单模态 Agent 到多模态 Agent](./docs/chapter8/第八章%20从单模态%20Agent%20到多模态%20Agent.md) | 工具调用、OCR 证据、视觉定位裁剪与失败回退 | ✅ 已验证 | 工具轨迹与失败分析 → 项目复盘（1B、2） |
| [第九章 推理部署与 Serving](./docs/chapter9/第九章%20推理部署与%20Serving.md) | 显存预算、vLLM 并发压测、延迟拆解与 MoE 权重调度 | ✅ 已验证 | 并发、显存与延迟记录 → 部署报告（2） |
| [第十章 学习路线与开源项目实战建议](./docs/chapter10/第十章%20学习路线与开源项目实战建议.md) | 五大方向开源生态、选题模板与四步工作法 | ✅ 正文完成 | 立项卡与验收条件 → 毕业报告（各路线） |
| **第三部分 · 手写模型与训练复现** | | |  |
| [第十一章 从零搭建 ViT、CLIP 与 Mini-LLaVA](./docs/chapter11/第十一章%20从零搭建%20ViT、CLIP%20与%20Mini-LLaVA.md) | 从零实现两阶段 VLM、CIFAR-10 训练与 HF 导出重载 | ✅ 已验证 | 权重包、重载与换图记录 → 第 12 章（3） |
| [第十二章 经典模型复现与多卡分布式训练](./docs/chapter12/第十二章%20经典模型复现与多卡分布式训练.md) | LLaVA-1.5 配方、显存账本、分桶 DDP、ZeRO 与 FSDP2 | 🚧 多卡 GPU 待验 | 配方审计与分片核对 → 复现报告（3） |

### 三、扩展专题（Extra01～12 · 按需选读）

按问题选专题、追读论文源码与实验地图见[扩展阅读与源码导读](./docs/扩展阅读.md)；8GB 六组实验复跑入口见[专题目录](./docs/Extra-Chapter/README.md)。

| 专题 | 核心内容 | 状态 |
| --- | --- | :---: |
| **工程场景专题（Extra01～04）** | | |
| [Extra01 OCR 与文档理解](./docs/Extra-Chapter/Extra01-OCR与文档理解专题.md) | 票据/合同版面理解、公开空白表单与 OCR+VLM 组合 | ✅ 已验证 |
| [Extra02 多图输入与比较](./docs/Extra-Chapter/Extra02-多图输入与比较专题.md) | 多图交错输入、前后对比与分批汇总策略 | ✅ 已验证 |
| [Extra03 长图处理与切块策略](./docs/Extra-Chapter/Extra03-长图处理与切块策略专题.md) | 长网页/长截图分层阅读与重叠滑窗切块 | ✅ 已验证 |
| [Extra04 主流开源 VLM 单卡配方](./docs/Extra-Chapter/Extra04-主流开源VLM单卡部署与微调配方.md) | 16GB 单卡 4B 导出、8B NF4 训练与 MoE 容量估算 | 🚧 24GB 配方待验 |
| **前沿扩展专题（Extra05～12）** | | |
| [Extra05 视频理解大模型](./docs/Extra-Chapter/Extra05-视频理解大模型专题.md) | 时空位置编码、原生视频正倒序与 120s 稀疏事件采样 | ✅ 已验证 |
| [Extra06 音频语音与全模态](./docs/Extra-Chapter/Extra06-音频语音与全模态大模型专题.md) | 带噪问答、Omni 流式首包、串音识别与停说决策 | ✅ 已验证 |
| [Extra07 统一理解与视觉生成](./docs/Extra-Chapter/Extra07-统一理解与生成及视觉生成专题.md) | Flow Matching、DiT 与多种子局部图像编辑验收 | ✅ 已验证 |
| [Extra08 多模态推理与 RLVR](./docs/Extra-Chapter/Extra08-多模态推理与RLVR强化学习专题.md) | Visual CoT、裁剪推理与 Mini-LLaVA 可验证奖励训练对照 | ✅ 迷你 RLVR 实测 |
| [Extra09 多模态 RAG 与视觉检索](./docs/Extra-Chapter/Extra09-多模态RAG与视觉文档检索专题.md) | ColPali MaxSim 延迟交互、RRF 融合与改问检索实测 | ✅ 已验证 |
| [Extra10 量化与视觉 Token 剪枝](./docs/Extra-Chapter/Extra10-推理量化与视觉Token剪枝专题.md) | AWQ 量化、FastV/ToMe 逐层压缩、剪枝解码与权重卸载 | ✅ 已验证 |
| [Extra11 安全、幻觉与防注入](./docs/Extra-Chapter/Extra11-多模态安全幻觉机理与防注入专题.md) | 幻觉机理、视觉对比解码（VCD）与图像防注入实测 | ✅ 已验证 |
| [Extra12 GUI Agent 与具身 VLA](./docs/Extra-Chapter/Extra12-GUI-Agent与具身智能VLA专题.md) | GUI 定位与禁用/缺失拒答实测，VLA 架构导读 | ✅ GUI 实测 · VLA 导读 |

<a id="projects"></a>

## 实战项目与验收

从六张小票到多页文档，结合逐题预测与失败案例，学习如何定位模型错误并改进多模态系统：

| 项目 | 你能学到什么 | 运行条件 |
| --- | --- | --- |
| [六张小票跨章实验](./docs/projects/RECEIPT_LAB.md) | 为什么两个准确率相同的系统，实际表现却截然不同？ | 纯 Python（无需 GPU/API） |
| [从找页到回答（跨章对照）](./docs/projects/evidence_lab/README.md) | 模型答错一道文档题，问题出在检索、读图、切块、计算还是剪枝？ | CPU 复算 / 16GB GPU 实测 |
| [DocQA 旗舰项目](./docs/projects/docqa_flagship/README.md) | 搭建完整文档问答系统，对比 PNG 五路线、PDF 三路线、Web Demo 与并发压测 | API / 8GB / 16GB 单卡 |
| [延伸实验：一张小票的专家路由](./docs/projects/moe_serving/README.md) | 单位置只选 8 个专家，为什么整张图会触发上百份权重与 SSD 读取？ | 纯 Python 复算 40 层路由 · [Windows 启动 InferSSD 并验收 2B / 35B](./docs/projects/moe_serving/START.md) |

- **实验验收**：[本地实验验收清单](./docs/projects/OFFLINE_LAB_MANUAL.md) · [毕业项目模板与验收路线](./docs/projects/CAPSTONE_TEMPLATE.md)
- **导航与延伸**：[前言](./docs/前言.md) · [术语表](./docs/术语表.md) · [完整课程目录](./docs/README.md) · [扩展阅读与源码导读](./docs/扩展阅读.md) · [全书验证状态矩阵](./docs/VERIFICATION_MATRIX.md)
- **Datawhale 联动**：[Happy-LLM](https://github.com/datawhalechina/happy-llm) · [Hello-Agents](https://github.com/datawhalechina/hello-agents) · [Self-LLM](https://github.com/datawhalechina/self-llm)

## 参与贡献

欢迎提交 Issue 或 Pull Request（提交前请按 [贡献指南](./CONTRIBUTING.md) 跑通离线单测与文档校验）：

- **报告 Bug / 提建议**：直接提 [Issue](https://github.com/datawhalechina/start-mllm/issues)，附上环境、复现步骤与报错。
- **提交代码 / 实战专题**：欢迎修正示例、补充单卡/多卡复现报告（特别是上方标为 `🚧` 的进阶实验），或向 `Extra-Chapter` 投稿场景实战专题。

## 致谢

### 核心贡献者

<div align="center">
<table>
  <tr>
    <td align="center" width="320">
      <a href="https://github.com/ZXJC-niusile">
        <img src="https://github.com/ZXJC-niusile.png?size=128" width="64" height="64" alt="ZXJC-niusile" /><br />
        <strong>ZXJC-niusile</strong>
      </a><br />
      <sub>项目负责人</sub><br />
      <sub>项目发起人，BISTU 本科生，负责全书框架与主线编写</sub>
    </td>
    <td align="center" width="320">
      <a href="https://github.com/Micheal024">
        <img src="https://github.com/Micheal024.png?size=128" width="64" height="64" alt="Micheal024" /><br />
        <strong>Micheal024</strong>
      </a><br />
      <sub>核心贡献者</sub><br />
      <sub>Datawhale 成员，WiCi 开发者生态运营，负责单卡实测、跨章实验与评测完善</sub>
    </td>
  </tr>
</table>
</div>

### 社区贡献者

感谢每一位为本项目提交 PR、反馈问题或补充实验的开发者！

<div align="center">
  <a href="https://github.com/datawhalechina/start-mllm/graphs/contributors">
    <img src="https://contrib.rocks/image?repo=datawhalechina/start-mllm&max=100&columns=12&v=20270101" alt="Start-MLLM contributors" />
  </a>
</div>

## Star History

[![Star History Chart](https://api.star-history.com/chart?repos=datawhalechina/start-mllm&type=date&legend=top-left&sealed_token=KU5qjLH1rvwlDW3BMK8q2a4_qcMFTxKsHT8X29Pe3EsnM0l_iwiTi5t4TSFvuqj3etqzPTR-3fncqgcM7a4Gv3z9ZZpxbbt2JPPvEds6t7-WzVq_1N_v0w)](https://www.star-history.com/?type=date&repos=datawhalechina%2Fstart-mllm)

## 关注我们

<div align="center">
  <p>扫描下方二维码关注公众号：Datawhale</p>
  <img src="https://raw.githubusercontent.com/datawhalechina/pumpkin-book/master/res/qrcode.jpeg" width="180" height="180" alt="Datawhale 公众号二维码">
</div>

## LICENSE

<a rel="license" href="http://creativecommons.org/licenses/by-nc-sa/4.0/"><img alt="知识共享许可协议" style="border-width:0" src="https://img.shields.io/badge/license-CC%20BY--NC--SA%204.0-lightgrey" /></a><br />当前仓库中的教程文档与配套示例代码暂统一采用<a rel="license" href="http://creativecommons.org/licenses/by-nc-sa/4.0/">知识共享署名-非商业性使用-相同方式共享 4.0 国际许可协议</a>进行许可。
