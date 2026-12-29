<div align="center">
  <img src="./docs/images/banner.png" width="100%" alt="Start-MLLM Banner">
  <br>
  <h1>Start-MLLM</h1>
  <p><strong>从零开始学习多模态大模型（MLLM）</strong> · 数学底座 → 架构原理 → 工程评测 → 手写复现 → 前沿专题</p>
  <p>
    <a href="https://datawhalechina.github.io/start-mllm/"><strong>📖 在线阅读</strong></a> ·
    <a href="./docs/前言.md"><strong>🗺️ 学习路线</strong></a> ·
    <a href="./docs/projects/docqa_flagship/QUICKSTART_8GB.md"><strong>🚀 8GB 旗舰项目</strong></a> ·
    <a href="./docs/VERIFICATION_MATRIX.md"><strong>✅ 验证矩阵</strong></a> ·
    <a href="./CONTRIBUTING.md"><strong>🤝 参与贡献</strong></a>
  </p>
</div>

## 项目介绍

`Start-MLLM` 是一套面向具备 Python 基础学习者的中文多模态大模型实战教程：以**图文视觉语言模型（VLM）为主线**，覆盖从零基础数学与 PyTorch 底座、核心架构与训练机制、评测与部署工程、到从零手写 `MiniLLaVA` 与多卡复现的完整闭环，并在 `Extra01～12` 延伸至**文档/多图/长图、视频、音频全模态、统一生成、多模态推理（RLVR）、多模态 RAG、量化剪枝、安全防注入与 GUI/VLA**。

> **核心特色**：`10` 篇零基础地基 · `12` 章核心正文 · `12` 篇前沿专题 · `12` 个离线可跑 Notebook · `RTX 4060 8GB` 消费级单卡实测与独立复现包。

## 快速开始

| 你的目标 | 第一步入口 | 推荐顺序 |
| --- | --- | --- |
| 零基础系统学透 | [基础篇总览](./docs/foundation/README.md) | `基础篇 00～09` → `第 1～10 章`（进阶接 `第 11～12 章`） |
| 无 GPU，30 分钟跑通 API | [基础篇 00（API 配置）](./docs/foundation/00-环境命令行与Python项目基础.md) | `基础篇 00` → `第 5～8 章`（按需回补 `第 1～4 章`） |
| 已有 PyTorch / LLM 基础 | [第二章 视觉编码与对齐](./docs/chapter2/第二章%20视觉编码器与跨模态对齐.md) | `第 2～6 章` → 按需选 `第 7～12 章` 与 `Extra01～12` |
| 手写模型与多卡复现 | [底层实现路线](./docs/前言.md#advanced-build-route) | `第 1～6 章` → 联动 `happy-llm` → `第 11～12 章` |
| 8GB 单卡直跑旗舰项目 | [DocQA 8GB 启动指南](./docs/projects/docqa_flagship/QUICKSTART_8GB.md) | PDF 五路线对照 → Web Demo → 本地 HTTP 压测 |

## 课程目录

> 状态说明：`✅ 已完成` 表示正文、离线自测或单卡实测已就绪；`🚧 建设中` 表示含待补跑的 24GB / 多卡 / 云端 API 实测（详见 [全书验证状态矩阵](./docs/VERIFICATION_MATRIX.md)）。

<table>
<thead>
  <tr>
    <th width="300" align="left">章节 / 模块</th>
    <th width="480" align="left">核心内容</th>
    <th width="100" align="center">状态</th>
  </tr>
</thead>
<tbody>
  <tr><td colspan="3"><strong>入门导航</strong></td></tr>
  <tr>
    <td valign="top"><a href="./docs/前言.md">前言</a></td>
    <td valign="top">全书学习路线、工具页入口与跳读建议</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/术语表.md">术语表</a></td>
    <td valign="top">全书高频术语与前沿缩写速查</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr><td colspan="3"><strong>基础篇（00～09 · 零基础 0→1 地基）</strong></td></tr>
  <tr>
    <td valign="top"><a href="./docs/foundation/README.md">基础篇总览</a></td>
    <td valign="top">分阶段脚本清单、<code>foundation_labs.ipynb</code> 与一键自测</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/foundation/00-环境命令行与Python项目基础.md">00 环境、命令行与 Python 项目基础</a></td>
    <td valign="top">独立 conda 环境、相对路径、GPU 显存估算、API 配置与依赖总表</td>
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
  <tr><td colspan="3"><strong>理论篇（第 1～4 章）</strong></td></tr>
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
  <tr><td colspan="3"><strong>实战篇（第 5～10 章）</strong></td></tr>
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
  <tr><td colspan="3"><strong>手写模型与复现篇（第 11～12 章）</strong></td></tr>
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
  <tr><td colspan="3"><strong>前沿与场景专题（Extra01～12 · 按需选读）</strong></td></tr>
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
    <td valign="top">抽帧策略、M-RoPE / 绝对时间编码、时空 Token 压缩与 8GB 实测</td>
    <td align="center" valign="top">✅ 已完成</td>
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
    <td valign="top">Visual CoT、GRPO 可验证奖励（数学/IoU）、离线 Notebook 与 8GB 实测</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/Extra-Chapter/Extra09-多模态RAG与视觉文档检索专题.md">Extra09 多模态 RAG 与视觉文档检索专题</a></td>
    <td valign="top">ColPali 延迟交互（MaxSim）、混合检索、离线 Notebook 与 8GB 实测</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/Extra-Chapter/Extra10-推理量化与视觉Token剪枝专题.md">Extra10 推理量化与视觉 Token 剪枝专题</a></td>
    <td valign="top">保护视觉塔量化铁律、ToMe/FastV 剪枝、离线 Notebook 与 8GB 实测</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/Extra-Chapter/Extra11-多模态安全幻觉机理与防注入专题.md">Extra11 多模态安全、幻觉机理与防注入专题</a></td>
    <td valign="top">幻觉成因、VCD 对比解码、图像间接注入防线与 8GB 实测</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr>
    <td valign="top"><a href="./docs/Extra-Chapter/Extra12-GUI-Agent与具身智能VLA专题.md">Extra12 GUI Agent 与具身智能 VLA 专题</a></td>
    <td valign="top">屏幕视觉定位（GUI Grounding）、RT-2/OpenVLA/π0 与 8GB 实测</td>
    <td align="center" valign="top">✅ 已完成</td>
  </tr>
  <tr><td colspan="3"><strong>旗舰项目、毕业验收与验证矩阵</strong></td></tr>
  <tr>
    <td valign="top"><a href="./docs/projects/docqa_flagship/README.md">旗舰项目：多模态文档问答五路线</a></td>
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

## 参与贡献

欢迎提交 Issue 或 Pull Request（提交前请按 [开发检查说明](./TESTING.md) 跑通离线单测与文档校验，详见 [贡献指南](./CONTRIBUTING.md)）：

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
