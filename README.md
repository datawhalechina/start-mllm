<div align="center">
  <img src="./docs/images/banner.png" width="100%" alt="Start-MLLM Banner">
  <br>

  <h1>Start-MLLM（⚠️ Alpha内测版）</h1>
  <h3>从零开始学习多模态大模型</h3>
  <p><em>从数学底座、架构原理、训练评测到从零手写模型与多卡复现，系统搭建你的 MLLM 知识与工程体系</em></p>
</div>

<div align="center">
  <img src="./docs/images/readme-learning-roadmap.svg" width="860" alt="Start-MLLM 学习路线总览">
</div>

## 项目介绍

`Start-MLLM` 是面向具备 Python 基础的中文学习者的多模态大模型教程，主线为**图像与文本输入、文本输出的生成式视觉语言模型（VLM）**。全书按顺号组织为四大板块：

- **基础篇（00～09）**：零基础 0→1 完整地基——环境与显存估算、张量与 NumPy/PyTorch 代码实操、自动求导与手写 MLP、BPE 与 Chat Template、QKV/采样/KV Cache/移位损失完整手算、ViT、CLIP/SigLIP 与多模态入口（每章均配零依赖 CPU 自测脚本）。
- **理论篇（第 1～4 章）**：任务版图、视觉编码与高分辨率压缩、跨模态连接架构、SFT / LoRA / DPO / mDPO / GRPO 与分布式显存优化。
- **实战篇（第 5～10 章）**：本地（含 LoRA 挂载与 `vLLM` 服务速通）与 API 推理、场景与学术标准评测、Gradio Demo、支持局部裁剪放大的多轮多模态 Agent、Serving 观测，以及五大细分方向开源生态地图与项目实战路线。
- **手写模型与复现篇（第 11～12 章）**：逐段拆解并用 PyTorch `nn.Module` 从零实现 `MiniViT` / `MiniCLIP` / `MiniLLaVA`，以及 LLaVA-1.5 / TinyLLaVA 配方对齐、7B ZeRO 显存账本与多卡变长分桶训练；另附 `Extra01～12`，涵盖文档、多图、部署、视频、音频、生成、推理、检索、安全与具身智能，按需选读。

概念学习从基础篇开始；API 实践需要支持图像输入的接口、密钥和调用额度；本地推理与选学微调还需满足相应设备和环境要求。具体准备见[基础篇 00 环境、命令行与 Python 项目基础](./docs/foundation/00-环境命令行与Python项目基础.md)。

## 快速开始：3 秒选对你的入口

不知道先点哪个文件？按背景直接进入对应起点，详细路线与跳读规则见 [前言](./docs/前言.md)（也是[在线教程](https://datawhalechina.github.io/start-mllm/)默认首页）：

| 你的背景与目标 | 第一步入口 | 后续主线顺序 |
| --- | --- | --- |
| 只有 Python 基础，系统学透 | [基础篇总览](./docs/foundation/README.md) | `基础篇 00～09` → `第 1～4 章` → `第 5～10 章`（全程顺号） |
| 没本地 GPU，想先跑通一次图文问答 | [基础篇 00（API 配置）](./docs/foundation/00-环境命令行与Python项目基础.md) | `基础篇 00` → `第 5 章` → `第 6～8 章`（按需回补第 1～4 章） |
| 已有 PyTorch / LLM 基础，快速转多模态 | [第二章 视觉编码器与跨模态对齐](./docs/chapter2/第二章%20视觉编码器与跨模态对齐.md) | `第 2～6 章` → 按需选 `第 7～10 章` 或直接进 `第 11～12 章`（忘概念查 [06 Transformer 与自回归 LLM 基础](./docs/foundation/06-Transformer基础.md)） |
| 想从零手写模型与掌握多卡训练复现 | [前言 · 底层实现与复现路线](./docs/前言.md#advanced-build-route) | `基础篇 01～09` → `第 1～6 章` → 联动 `happy-llm` → `第 11～12 章` |

## 目录

> 状态说明：`✅ 已完成` 表示正文与离线自测已就绪；`🚧 建设中` 表示章节内的模型 / API / GPU 实测实验尚未完成。

### 入门导航

<table>
<thead>
  <tr>
    <th width="300" align="left">章节名</th>
    <th width="480" align="left">简介</th>
    <th width="100" align="center">状态</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td valign="top"><a href="./docs/前言.md">前言</a></td>
    <td valign="top">全书总路线图：四条学习路径、前置页分工与跳读规则</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/术语表.md">术语表</a></td>
    <td valign="top">全书高频术语与缩写速查</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
</tbody>
</table>

### 基础篇（00～09，零基础 0→1 阶梯）

<table>
<thead>
  <tr>
    <th width="300" align="left">章节名</th>
    <th width="480" align="left">简介</th>
    <th width="100" align="center">状态</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td valign="top"><a href="./docs/foundation/README.md">基础篇总览</a></td>
    <td valign="top">为只有 Python 基础的学习者补齐工程、数学、语言与视觉底座</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/foundation/00-环境命令行与Python项目基础.md">00 环境、命令行与 Python 项目基础</a></td>
    <td valign="top">路径、终端、conda/pip、GPU 显存估算、API 配置与依赖总表</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/foundation/01-向量矩阵与张量基础.md">01 向量、矩阵与张量基础</a></td>
    <td valign="top">手算点积与矩阵乘法，用 CPU 脚本检查视觉特征形状与批量投影</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/foundation/02-NumPy基础.md">02 NumPy 基础</a></td>
    <td valign="top">数组类型、索引、广播陷阱、轴变换与低秩 SVD 实操</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/foundation/03-PyTorch张量与自动求导.md">03 PyTorch 张量与自动求导</a></td>
    <td valign="top">设备迁移、矩阵求导、混合精度、梯度累积与冻结边界</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/foundation/04-神经网络与学习过程.md">04 神经网络与学习过程</a></td>
    <td valign="top">MLE/KL/Softmax 梯度直觉、手写 2 层 MLP 反向传播与 AdamW</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/foundation/05-Embedding与Tokenizer.md">05 Embedding 与 Tokenizer</a></td>
    <td valign="top">BPE 合并手算、Chat Template 与 <code>&lt;image&gt;</code> 占位展开对齐</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/foundation/06-Transformer基础.md">06 Transformer 与自回归 LLM 基础</a></td>
    <td valign="top">QKV 手算、因果掩码反例、采样解码、KV Cache 与现代 LLM 积木</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/foundation/07-CV基础与ViT.md">07 CV 基础与 ViT</a></td>
    <td valign="top">像素切块代码、MAE/DINOv2/NaViT 与动态宽高比 2D 位置坐标</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/foundation/08-CLIP与图文对齐.md">08 CLIP 与图文对齐</a></td>
    <td valign="top">对比 CLIP 对称 InfoNCE 与 SigLIP 逐对 Sigmoid 损失及检索边界</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/foundation/09-多模态大模型入口.md">09 多模态大模型入口</a></td>
    <td valign="top">串联视觉编码器、MLP/Pixel-Shuffle/Query 连接器与语言模型</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
</tbody>
</table>

### 理论篇（第 1～4 章）

<table>
<thead>
  <tr>
    <th width="300" align="left">章节名</th>
    <th width="480" align="left">简介</th>
    <th width="100" align="center">状态</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td valign="top"><a href="./docs/chapter1/第一章%20多模态大模型概览.md">第一章 多模态大模型概览</a></td>
    <td valign="top">建立任务地图，理解多模态能力边界与常见误区</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/chapter2/第二章%20视觉编码器与跨模态对齐.md">第二章 视觉编码器与跨模态对齐</a></td>
    <td valign="top">理解视觉 token、CLIP、对齐训练与输入表示</td>
    <td align="center" valign="top">🚧 建设中</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/chapter3/第三章%20多模态生成架构.md">第三章 多模态生成架构</a></td>
    <td valign="top">对照双塔匹配与生成模型的连接方式，理解 Projector 与训练范式</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/chapter4/第四章%20数据、训练与微调.md">第四章 数据、训练与微调</a></td>
    <td valign="top">数据格式、SFT/LoRA/QLoRA、DPO/mDPO/GRPO 与显存优化</td>
    <td align="center" valign="top">🚧 建设中</td>
  </tr>
</tbody>
</table>

### 实战篇（第 5～10 章）

<table>
<thead>
  <tr>
    <th width="300" align="left">章节名</th>
    <th width="480" align="left">简介</th>
    <th width="100" align="center">状态</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td valign="top"><a href="./docs/chapter5/第五章%20动手跑通你的第一个%20VLM.md">第五章 动手跑通你的第一个 VLM</a></td>
    <td valign="top">本地 <code>Transformers</code>（含 LoRA 挂载）、<code>vLLM</code> 与兼容 API</td>
    <td align="center" valign="top">🚧 建设中</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/chapter6/第六章%20评测体系与工程选型.md">第六章 评测体系与工程选型</a></td>
    <td valign="top">场景小评测（数值/JSON 评分）与 <code>VLMEvalKit</code> / <code>lmms-eval</code></td>
    <td align="center" valign="top">🚧 建设中</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/chapter7/第七章%20构建一个图像问答%20Demo.md">第七章 构建一个图像问答 Demo</a></td>
    <td valign="top">基于 <code>Gradio</code> 构建可交互图文 Demo 与结构化字段校验</td>
    <td align="center" valign="top">🚧 建设中</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/chapter8/第八章%20从单模态%20Agent%20到多模态%20Agent.md">第八章 从单模态 Agent 到多模态 Agent</a></td>
    <td valign="top">图像感知、本地查表、<code>crop_image</code> 局部放大与受控多轮循环</td>
    <td align="center" valign="top">🚧 建设中</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/chapter9/第九章%20推理部署与%20Serving.md">第九章 推理部署与 Serving</a></td>
    <td valign="top">推理引擎部署、显存 OOM 调参、性能观测与结构化日志</td>
    <td align="center" valign="top">🚧 建设中</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/chapter10/第十章%20学习路线与开源项目实战建议.md">第十章 学习路线与开源项目实战建议</a></td>
    <td valign="top">五大细分方向开源生态地图、三档实战选题与四步项目工作法</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
</tbody>
</table>

### 手写模型与复现篇（第 11～12 章）

<table>
<thead>
  <tr>
    <th width="300" align="left">章节名</th>
    <th width="480" align="left">简介</th>
    <th width="100" align="center">状态</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td valign="top"><a href="./docs/chapter11/第十一章%20从零搭建%20ViT、CLIP%20与%20Mini-LLaVA.md">第十一章 从零搭建 ViT、CLIP 与 Mini-LLaVA</a></td>
    <td valign="top">用 PyTorch <code>nn.Module</code> 从零实现视觉塔、双塔对齐与两阶段 VLM</td>
    <td align="center" valign="top">🚧 建设中</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/chapter12/第十二章%20经典模型复现与多卡分布式训练.md">第十二章 经典模型复现与多卡分布式训练</a></td>
    <td valign="top">LLaVA-1.5/TinyLLaVA 配方对齐、ZeRO 显存账本与变长分桶采样</td>
    <td align="center" valign="top">🚧 建设中</td>
  </tr>
</tbody>
</table>

### Extra-Chapter（专题扩展）

<table>
<thead>
  <tr>
    <th width="300" align="left">章节名</th>
    <th width="480" align="left">简介</th>
    <th width="100" align="center">状态</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td valign="top"><a href="./docs/Extra-Chapter/Extra01-OCR与文档理解专题.md">Extra01 OCR 与文档理解专题</a></td>
    <td valign="top">票据/合同/截图版面理解、OCR+VLM 组合 Prompt 与勾稽校验</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/Extra-Chapter/Extra02-多图输入与比较专题.md">Extra02 多图输入与比较专题</a></td>
    <td valign="top">商品多图、版本对比与图文交错多图 API 构造代码</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/Extra-Chapter/Extra03-长图处理与切块策略专题.md">Extra03 长图处理与切块策略专题</a></td>
    <td valign="top">长截图/长网页分层阅读与 Pillow 滑动重叠切块实现</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/Extra-Chapter/Extra04-主流开源VLM单卡部署与微调配方.md">Extra04 主流开源 VLM 单卡部署与微调配方</a></td>
    <td valign="top">Qwen3-VL / InternVL3.5 / MiniCPM-V / Gemma 3 单卡 24GB 配方</td>
    <td align="center" valign="top">🚧 建设中</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/Extra-Chapter/Extra05-视频理解大模型专题.md">Extra05 视频理解大模型专题</a></td>
    <td valign="top">抽帧策略、M-RoPE / 绝对时间编码、时空 Token 压缩与显存账本</td>
    <td align="center" valign="top">🚧 建设中</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/Extra-Chapter/Extra06-音频语音与全模态大模型专题.md">Extra06 音频、语音与全模态大模型专题</a></td>
    <td valign="top">Mel / Whisper / RVQ 音频表征、Thinker-Talker 与音画同步架构</td>
    <td align="center" valign="top">🚧 建设中</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/Extra-Chapter/Extra07-统一理解与生成及视觉生成专题.md">Extra07 统一理解与生成及视觉生成专题</a></td>
    <td valign="top">DDPM / Flow Matching / DiT 基础与统一多模态三大流派对比</td>
    <td align="center" valign="top">🚧 建设中</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/Extra-Chapter/Extra08-多模态推理与RLVR强化学习专题.md">Extra08 多模态推理与 RLVR 强化学习专题</a></td>
    <td valign="top">Visual CoT、GRPO 可验证奖励设计（数学/IoU）与边看边想范式</td>
    <td align="center" valign="top">🚧 建设中</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/Extra-Chapter/Extra09-多模态RAG与视觉文档检索专题.md">Extra09 多模态 RAG 与视觉文档检索专题</a></td>
    <td valign="top">传统文本 RAG 痛点、ColPali 延迟交互（MaxSim）与混合检索选型</td>
    <td align="center" valign="top">🚧 建设中</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/Extra-Chapter/Extra10-推理量化与视觉Token剪枝专题.md">Extra10 推理量化与视觉 Token 剪枝专题</a></td>
    <td valign="top">VLM 量化禁区（保护视觉塔）、AWQ/FP8/GGUF 与 ToMe/FastV 剪枝</td>
    <td align="center" valign="top">🚧 建设中</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/Extra-Chapter/Extra11-多模态安全幻觉机理与防注入专题.md">Extra11 多模态安全、幻觉机理与防注入专题</a></td>
    <td valign="top">多模态幻觉成因、视觉对比解码 VCD、图像越狱与间接提示词注入防线</td>
    <td align="center" valign="top">🚧 建设中</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/Extra-Chapter/Extra12-GUI-Agent与具身智能VLA专题.md">Extra12 GUI Agent 与具身智能 VLA 专题</a></td>
    <td valign="top">屏幕视觉定位（GUI Grounding）、RT-2/OpenVLA 离散动作与 π0 流匹配</td>
    <td align="center" valign="top">🚧 建设中</td>
  </tr>
</tbody>
</table>

### 旗舰项目、毕业验收与验证矩阵

<table>
<thead>
  <tr>
    <th width="300" align="left">模块名</th>
    <th width="480" align="left">简介</th>
    <th width="100" align="center">状态</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td valign="top"><a href="./docs/projects/docqa_flagship/README.md">旗舰项目：多模态文档问答三路线</a></td>
    <td valign="top">v1.1.0 + PDF 扩展/冻结留出集、五路线对照、8GB 启动指南与本地 HTTP 压测</td>
    <td align="center" valign="top">🚧 建设中</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/projects/CAPSTONE_TEMPLATE.md">毕业项目模板与三条验收路线</a></td>
    <td valign="top">无 GPU / 单卡 / 模型实现三条验收路线与标准项目提交模板</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/VERIFICATION_MATRIX.md">全书验证状态与配方兼容矩阵</a></td>
    <td valign="top">如实区分正文、离线单测、真实 API、单卡与多卡五级验证进度</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
</tbody>
</table>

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

## 开发检查

提交修改前运行离线测试与文档检查，命令见 [开发检查说明](./TESTING.md)；社区分工、复现报告与投稿规范见 [贡献指南](./CONTRIBUTING.md)。

## 参与贡献

我们欢迎任何形式的参与，每一条 Issue 和 PR 都会让这份教程变得更好：

- **报告 Bug**：发现内容错误、表达不清、代码跑不通？直接提 [Issue](https://github.com/datawhalechina/start-mllm/issues)，请附上运行环境、复现步骤和报错；维护者会按影响范围逐步处理。
- **提出建议**：对章节结构、学习路径、内容深度有想法？欢迎在 Discussion 或 Issue 中交流。
- **完善内容**：修正示例、补充解释、优化脚手架？欢迎提 Pull Request。
- **贡献实战经验**：把你日常使用 MLLM 的踩坑记录、场景适配经验、评测心得整理成文档，贡献到 `Extra-Chapter`。像社区博客一样，让后来者少走弯路。


## Star History

[![Star History Chart](https://api.star-history.com/chart?repos=datawhalechina/start-mllm&type=date&legend=top-left&sealed_token=KU5qjLH1rvwlDW3BMK8q2a4_qcMFTxKsHT8X29Pe3EsnM0l_iwiTi5t4TSFvuqj3etqzPTR-3fncqgcM7a4Gv3z9ZZpxbbt2JPPvEds6t7-WzVq_1N_v0w)](https://www.star-history.com/?type=date&repos=datawhalechina%2Fstart-mllm)

## 关注我们

<div align="center">
  <p>扫描下方二维码关注公众号：Datawhale</p>
  <img src="https://raw.githubusercontent.com/datawhalechina/pumpkin-book/master/res/qrcode.jpeg" width="180" height="180" alt="Datawhale 公众号二维码">
</div>

## LICENSE

<a rel="license" href="http://creativecommons.org/licenses/by-nc-sa/4.0/"><img alt="知识共享许可协议" style="border-width:0" src="https://img.shields.io/badge/license-CC%20BY--NC--SA%204.0-lightgrey" /></a><br />当前仓库中的教程文档与配套示例代码暂统一采用<a rel="license" href="http://creativecommons.org/licenses/by-nc-sa/4.0/">知识共享署名-非商业性使用-相同方式共享 4.0 国际许可协议</a>进行许可。
