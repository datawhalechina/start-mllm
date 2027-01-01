<div align="center">
  <img src="./docs/images/banner.png" width="100%" alt="Start-MLLM Banner">
  <br>
  <h1>Start-MLLM（⚠️ Alpha内测版）</h1>
  <p><strong>从零开始学习多模态大模型（MLLM）</strong> · 数学底座 → 架构原理 → 工程评测 → 手写复现 → 前沿专题</p>
  <p>
    <a href="https://datawhalechina.github.io/start-mllm/"><strong>在线阅读</strong></a> ·
    <a href="./docs/前言.md"><strong>学习路线</strong></a> ·
    <a href="./docs/projects/docqa_flagship/README.md"><strong>旗舰项目</strong></a> ·
    <a href="./docs/VERIFICATION_MATRIX.md"><strong>验证矩阵</strong></a> ·
    <a href="./CONTRIBUTING.md"><strong>参与贡献</strong></a>
  </p>
</div>

## 项目介绍

`Start-MLLM` 是一套面向具备 Python 基础学习者的中文多模态大模型实战教程：以**图文视觉语言模型（VLM）为主线**，覆盖从零基础数学与 PyTorch 底座、核心架构与训练机制、评测与部署工程、到从零手写 `MiniLLaVA` 与多卡复现的完整闭环，并在 `Extra01～12` 延伸至**文档/多图/长图、视频、音频全模态、统一生成、多模态推理（RLVR）、多模态 RAG、量化剪枝、安全防注入与 GUI/VLA**。

> **核心特色**：`10` 篇零基础地基 · `12` 章核心正文 · `12` 篇前沿专题 · `12` 个交互式 Notebook · 零依赖 CPU 实验与 `RTX 4060 8GB` / `RTX 5060 Ti 16GB` 单卡实测。

## 快速开始

| 我的情况 | 从这里开始 | 接下来做什么 |
| --- | --- | --- |
| 只有 Python 基础 | [基础篇总览](./docs/foundation/README.md) | `基础篇 00～09` → `第 1～10 章`（进阶接 `第 11～12 章`） |
| 无 GPU，也没有 API | [六张小票实验](./docs/projects/RECEIPT_LAB.md) | 5 分钟纯标准库热身，再离线复算[从找页到回答](./docs/projects/evidence_lab/README.md)与 [OCR 归档](./docs/projects/docqa_flagship/README.md#ocr-paired-replay) |
| 想快速体验真实模型 | [第五章 API 调用](./docs/chapter5/第五章%20动手跑通你的第一个%20VLM.md) | 先按[基础篇 00](./docs/foundation/00-环境命令行与Python项目基础.md)配好 `.env`，再跑 `第 6～8 章` |
| 有 8GB NVIDIA 显卡 | [DocQA 8GB 启动指南](./docs/projects/docqa_flagship/QUICKSTART_8GB.md) | PNG 五路线评测 → PDF 三路线问答 → Web Demo 与本地压测 |
| 有 16GB NVIDIA 显卡 | [16GB 单卡部署与实测](./docs/projects/docqa_flagship/results/rtx5060ti_vllm/README.md) | [4B/8B 微调与导出](./docs/Extra-Chapter/Extra04-主流开源VLM单卡部署与微调配方.md#swift-16gb) → 文档评测 → vLLM 并发压测 |
| 想手写多模态模型 | [底层实现路线](./docs/前言.md#advanced-build-route) | `第 1～6 章` → 联动 `happy-llm` → `第 11～12 章` |

> 已有 PyTorch 与 Transformer 基础，可直接从[第二章 视觉编码与对齐](./docs/chapter2/第二章%20视觉编码器与跨模态对齐.md)起步，或先看[前言](./docs/前言.md)按需跳读。

## 课程目录

> `✅ 已完成` 表示正文和主要离线或单卡实验已验证。`🚧 建设中` 表示主实验仍有关键步骤待跑。各项覆盖范围和复现入口见[验证状态矩阵](./docs/VERIFICATION_MATRIX.md)。

### 一、主线课程（0→1 系统学习）

<table>
<thead>
  <tr>
    <th width="300" align="left">章节</th>
    <th width="480" align="left">核心内容</th>
    <th width="100" align="center">状态</th>
  </tr>
</thead>
<tbody>
  <tr><td colspan="3"><strong>入门导航</strong></td></tr>
  <tr>
    <td valign="top"><a href="./docs/前言.md">前言</a></td>
    <td valign="top">四条学习路线、工具页入口与跳读建议</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/术语表.md">术语表</a></td>
    <td valign="top">全书高频术语与前沿缩写速查</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr><td colspan="3"><strong>基础篇（00～09 · 零基础地基）</strong></td></tr>
  <tr>
    <td valign="top"><a href="./docs/foundation/README.md">基础篇总览</a></td>
    <td valign="top">脚本清单、交互式 Notebook 与一键自测</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/foundation/00-环境命令行与Python项目基础.md">00 环境与 Python 项目基础</a></td>
    <td valign="top">独立 conda 环境、显存估算、API 配置与依赖总表</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/foundation/01-向量矩阵与张量基础.md">01 向量、矩阵与张量基础</a></td>
    <td valign="top">点积、矩阵乘法与视觉特征形状投影</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/foundation/02-NumPy基础.md">02 NumPy 基础</a></td>
    <td valign="top">索引、广播陷阱、轴变换与低秩 SVD</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/foundation/03-PyTorch张量与自动求导.md">03 PyTorch 张量与自动求导</a></td>
    <td valign="top">设备迁移、自动求导、混合精度与冻结边界</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/foundation/04-神经网络与学习过程.md">04 神经网络与学习过程</a></td>
    <td valign="top">损失梯度直觉、手写 MLP 反向传播与 AdamW</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/foundation/05-Embedding与Tokenizer.md">05 Embedding 与 Tokenizer</a></td>
    <td valign="top">BPE 合并、Chat Template 与 <code>&lt;image&gt;</code> 占位对齐</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/foundation/06-Transformer基础.md">06 Transformer 与 LLM 基础</a></td>
    <td valign="top">QKV 手算、因果掩码、采样、KV Cache 与 RoPE/GQA</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/foundation/07-CV基础与ViT.md">07 CV 基础与 ViT</a></td>
    <td valign="top">像素切块、MAE/DINOv2/NaViT 与 2D 位置编码</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/foundation/08-CLIP与图文对齐.md">08 CLIP 与图文对齐</a></td>
    <td valign="top">双塔匹配、InfoNCE 与 SigLIP 损失对比</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/foundation/09-多模态大模型入口.md">09 多模态大模型入口</a></td>
    <td valign="top">串联视觉编码器、连接器与自回归语言模型</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr><td colspan="3"><strong>理论篇（第 1～4 章）</strong></td></tr>
  <tr>
    <td valign="top"><a href="./docs/chapter1/第一章%20多模态大模型概览.md">第一章 多模态大模型概览</a></td>
    <td valign="top">任务地图、能力边界与常见误区</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/chapter2/第二章%20视觉编码器与跨模态对齐.md">第二章 视觉编码器与跨模态对齐</a></td>
    <td valign="top">视觉 token、动态分辨率、CLIP 与对齐训练</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/chapter3/第三章%20多模态生成架构.md">第三章 多模态生成架构</a></td>
    <td valign="top">Projector、Cross-Attention 与主流 VLM 架构</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/chapter4/第四章%20数据、训练与微调.md">第四章 数据、训练与微调</a></td>
    <td valign="top">SFT、LoRA/QLoRA、DPO/mDPO/GRPO 与显存优化</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr><td colspan="3"><strong>实战篇（第 5～10 章）</strong></td></tr>
  <tr>
    <td valign="top"><a href="./docs/chapter5/第五章%20动手跑通你的第一个%20VLM.md">第五章 动手跑通你的第一个 VLM</a></td>
    <td valign="top">本地推理、8192 上下文与流式图文请求</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/chapter6/第六章%20评测体系与工程选型.md">第六章 评测体系与工程选型</a></td>
    <td valign="top">OCRBench 全量双提示词对照、截断与选项轮换</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/chapter7/第七章%20构建一个图像问答%20Demo.md">第七章 构建一个图像问答 Demo</a></td>
    <td valign="top">Gradio 四模式流式回答与跨机接口验证</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/chapter8/第八章%20从单模态%20Agent%20到多模态%20Agent.md">第八章 从单模态到多模态 Agent</a></td>
    <td valign="top">截图错误码、OCR 证据、局部裁剪与工具调用</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/chapter9/第九章%20推理部署与%20Serving.md">第九章 推理部署与 Serving</a></td>
    <td valign="top">16GB vLLM 部署、并发压测与延迟分析</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/chapter10/第十章%20学习路线与开源项目实战建议.md">第十章 学习路线与开源项目建议</a></td>
    <td valign="top">五大方向开源生态、选题模板与四步工作法</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr><td colspan="3"><strong>手写模型与复现篇（第 11～12 章）</strong></td></tr>
  <tr>
    <td valign="top"><a href="./docs/chapter11/第十一章%20从零搭建%20ViT、CLIP%20与%20Mini-LLaVA.md">第十一章 手写 ViT/CLIP/MiniLLaVA</a></td>
    <td valign="top">从零手写两阶段 VLM、CIFAR-10 训练与 HF 导出</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/chapter12/第十二章%20经典模型复现与多卡分布式训练.md">第十二章 经典复现与多卡分布式</a></td>
    <td valign="top">分桶 DDP、FSDP2 双进程分片已验，多 GPU 待验</td>
    <td align="center" valign="top">🚧 建设中</td>
  </tr>
</tbody>
</table>

### 二、专题扩展与实战项目（按需选读）

> 按问题查专题、实验地图、近期论文与开源源码，先看 [扩展阅读与源码导读](./docs/扩展阅读.md)。

<table>
<thead>
  <tr>
    <th width="300" align="left">专题 / 项目</th>
    <th width="480" align="left">核心内容</th>
    <th width="100" align="center">状态</th>
  </tr>
</thead>
<tbody>
  <tr><td colspan="3"><strong>工程场景专题（Extra01～04）</strong></td></tr>
  <tr>
    <td valign="top"><a href="./docs/Extra-Chapter/Extra01-OCR与文档理解专题.md">Extra01 OCR 与文档理解</a></td>
    <td valign="top">票据/合同版面理解、OCR+VLM 组合与规则校验</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/Extra-Chapter/Extra02-多图输入与比较专题.md">Extra02 多图输入与比较</a></td>
    <td valign="top">多图交错输入、前后对比与分批汇总策略</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/Extra-Chapter/Extra03-长图处理与切块策略专题.md">Extra03 长图处理与切块策略</a></td>
    <td valign="top">长网页/长截图分层阅读与重叠滑窗切块</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/Extra-Chapter/Extra04-主流开源VLM单卡部署与微调配方.md">Extra04 主流 VLM 单卡配方</a></td>
    <td valign="top">16GB 单卡 4B 导出、8B NF4 训练和重载，24GB 待验</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr><td colspan="3"><strong>前沿扩展专题（Extra05～12）</strong></td></tr>
  <tr>
    <td valign="top"><a href="./docs/Extra-Chapter/Extra05-视频理解大模型专题.md">Extra05 视频理解大模型</a></td>
    <td valign="top">8GB 多图抽帧对照、16GB 原生视频正倒序与时空位置编码</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/Extra-Chapter/Extra06-音频语音与全模态大模型专题.md">Extra06 音频语音与全模态</a></td>
    <td valign="top">带噪问答、响度对照、<a href="./docs/experiments/single_gpu/speech/README.md">Omni 流式首包与 Whisper 回听</a></td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/Extra-Chapter/Extra07-统一理解与生成及视觉生成专题.md">Extra07 统一理解与视觉生成</a></td>
    <td valign="top">二维 Flow Matching、DiT 与<a href="./docs/experiments/single_gpu/visual/README.md">五条编辑指令的逐图验收</a></td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/Extra-Chapter/Extra08-多模态推理与RLVR强化学习专题.md">Extra08 多模态推理与 RLVR</a></td>
    <td valign="top">Visual CoT 与裁剪推理实测，GRPO 奖励离线练习</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/Extra-Chapter/Extra09-多模态RAG与视觉文档检索专题.md">Extra09 多模态 RAG 与检索</a></td>
    <td valign="top">ColPali MaxSim 延迟交互、RRF 融合与实测</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/Extra-Chapter/Extra10-推理量化与视觉Token剪枝专题.md">Extra10 量化与视觉 Token 剪枝</a></td>
    <td valign="top">NF4、缩图与视觉 token 减半实测，FastV 和 ToMe 原理</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/Extra-Chapter/Extra11-多模态安全幻觉机理与防注入专题.md">Extra11 安全、幻觉与防注入</a></td>
    <td valign="top">幻觉机理、VCD 对比解码与图像防注入实测</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/Extra-Chapter/Extra12-GUI-Agent与具身智能VLA专题.md">Extra12 GUI Agent 与具身 VLA</a></td>
    <td valign="top">GUI Grounding、RT-2/OpenVLA/π0 与定位实测</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr><td colspan="3"><strong>实战项目与验收（由浅入深）</strong></td></tr>
  <tr>
    <td valign="top"><a href="./docs/projects/RECEIPT_LAB.md">零依赖热身：六张小票跨章实验</a></td>
    <td valign="top">5 分钟纯标准库受控实验，串联对齐、监督位置与逐题评测</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/projects/evidence_lab/README.md">跨章对照：从找页到回答</a></td>
    <td valign="top">改问检索、证据干预、切块、工具、剪枝、缓存与视频时序</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/projects/moe_serving/README.md">第九章选读 · 一张小票的专家路由</a></td>
    <td valign="top">用 Python 标准库复算 40 层路由，区分专家数、选择次数和 SSD 读取量</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/projects/docqa_flagship/README.md">旗舰项目：DocQA 多路线评测</a></td>
    <td valign="top">PNG 五路线、PDF 三路线、8GB/16GB 部署与并发压测</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/projects/OFFLINE_LAB_MANUAL.md">本地实验验收清单</a></td>
    <td valign="top">离线热身、DocQA 单卡与 MiniLLaVA 复现包验收核对</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/projects/CAPSTONE_TEMPLATE.md">毕业项目模板与验收路线</a></td>
    <td valign="top">无 GPU / 单卡 / 模型实现三条路线与提交模板</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/VERIFICATION_MATRIX.md">全书验证状态与兼容矩阵</a></td>
    <td valign="top">正文、离线、API、单卡、多卡五级验证台账</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
</tbody>
</table>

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
