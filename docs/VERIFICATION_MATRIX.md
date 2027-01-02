# 全书验证状态矩阵与配方兼容表

本页按 **正文完成**、**离线/CPU 测试**、**真实 API 已跑**、**单卡 GPU 已跑** 与 **多卡 GPU 已跑** 五类记录各章节的验证范围与复现入口。

> 纯标准库离线 CI 覆盖 Ubuntu Python 3.10 与 Windows Python 3.13；涉及代码/Notebook/依赖改动时，独立 `cpu-integration` 任务在 Ubuntu Python 3.12 上验证 CPU 训练、重载、双进程 FSDP2 及本机模拟 API。原单卡基线使用 RTX 4060 Laptop 8GB（驱动 560.94、Python 3.10.20、`torch 2.6.0+cu124`、`transformers 4.57.6`）；新增 [RTX 5060 Ti 16GB 与 Windows CPU 对照](./experiments/single_gpu/README.md) 另列环境、版本与实测日期。各批次实验的执行日期以对应归档记录为准。

---

## 一、分章验证状态矩阵

图例　`✅` 已验证通过 · `🚧` 待补跑 · `—` 不涉及。真实 API 一栏注明“本机”时，指通过 HTTP 调用真实本地模型，没有调用外部云服务。“跨机”指 Windows 客户端通过本地端口转发访问 Linux 上的真实模型。

| 章节 / 模块 | 正文完成 | 离线/CPU 测试 | 真实 API 已跑 | 单卡 GPU 已跑 | 多卡 GPU 已跑 | 说明与验收入口 |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| **基础篇 00～09** | ✅ | ✅ | — | — | — | 全部 11 个纯标准库/CPU 脚本纳入 `test_foundation_labs.py` |
| **第一章 概览** | ✅ | — | — | — | — | 理论导读与概念地图（纯正文，无独立代码） |
| **第二章 视觉编码与对齐** | ✅ | ✅ | — | ✅ | — | `clip_alignment_toy.py` 与真实 CLIP 均已跑通。[五图五句](./experiments/single_gpu/clip_gpu.json) 可复算余弦、logit 和重复候选后的分数 |
| **第三章 多模态生成架构** | ✅ | ✅ | — | ✅ | — | [Qwen3.5-2B 动态缓存](./projects/evidence_lab/README.md#cache)检查 512、2048、8192 个位置的 KV、卷积与递归状态 |
| **第四章 数据、训练与微调** | ✅ | ✅ | — | ✅ | — | 5060 Ti 上 [2B](./experiments/single_gpu/lora_excerpt.txt) 与 [4B](./experiments/single_gpu/lora_4b_excerpt.txt) 各做 9 次更新，探针重载最大误差均为 0。4B 开启梯度检查点。另有 [Mini-LLaVA 三种提示条件与三组种子](./projects/evidence_lab/TRAINING.md)，记录盲图与成组反事实预测 |
| **第五章 跑通第一个 VLM** | ✅ | ✅ | ✅ 本机及跨机 | ✅ | — | [三种原生模型](./projects/docqa_flagship/results/rtx5060ti_vllm/README.md#native)与 [8192 上下文](./chapter5/第五章%20动手跑通你的第一个%20VLM.md#context-8192)。7442 token 读图、超限拒绝、流式截断均实测。云端待验 |
| **第六章 评测与工程选型** | ✅ | ✅ | ✅ 本机及跨机 | ✅ | — | [OCRBench v1 两轮全量各 1000 题](./chapter6/第六章%20评测体系与工程选型.md#ocrbench-v1)和 [VLMEvalKit 选项解析](./chapter6/第六章%20评测体系与工程选型.md#rotated-mcq)。云端待验 |
| **第七章 图像问答 Demo** | ✅ | ✅ | ✅ 本机及跨机 | ✅ | — | [空输入与两张合成图](./experiments/single_gpu/gradio_after.json)及 [4B 四种模式的增量事件与图像证据](./experiments/single_gpu/extended/gradio.json)。页面外观和云端待验 |
| **第八章 多模态 Agent** | ✅ | ✅ | ✅ 本机 | ✅ | — | [v1/v2 真实调用](./chapter8/第八章%20从单模态%20Agent%20到多模态%20Agent.md#receipt-ocr)覆盖错误码、变价与总额遮挡。4060 的裁剪三路径实验保留原记录 |
| **第九章 推理部署与 Serving** | ✅ | ✅ | ✅ 本机 | ✅ 16GB / 🚧 24GB | — | [vLLM 本地服务](./projects/docqa_flagship/results/rtx5060ti_vllm/README.md#load)在 5060 Ti 上各跑并发 1、4、8 共 120 个正式请求。[串行推理的排队对照](./projects/evidence_lab/INFERENCE.md#http)另测 64 次请求。24GB 配方待验 |
| **第十章 开源生态与项目路线** | ✅ | — | — | — | — | 五大方向生态地图与三档实战选题（纯正文，无独立代码） |
| **第十一章 手写 ViT/CLIP/Mini-LLaVA** | ✅ | ✅ | — | ✅ | — | RTX 4060 8GB 已跑通合成集 + **CIFAR-10 自然图像**（`124.1s`，`acc=27.7%`）+ **HF 标准导出重载（`max_diff=0`）**；新增 [CPU 独立训练与公开检查点](./experiments/minillava_cpu/README.md)（258/1000），另含 [训练回归测试](./chapter11/code/tests/test_minillava_repro.py) 与 CPU Notebook 续训复核（留出损失 `0.0165 → 0.0109`） |
| **第十二章 复现与多卡分布式** | ✅ | ✅ | — | ✅ | 🚧 | [单卡重载](./experiments/single_gpu/mini_reload.txt)、CPU 双进程 DDP 和 [FSDP2 参数、动量与数值对照](./chapter12/第十二章%20经典模型复现与多卡分布式训练.md#fsdp-parity)已测。NCCL 仅测单进程，多 GPU DeepSpeed/FSDP 待验 |
| **Extra01～03（OCR/多图/长图）** | ✅ | ✅ | — | ✅ | — | 5060 Ti [20 题图文与倒序](./projects/evidence_lab/README.md#read)、[16 题原图与切块](./projects/evidence_lab/README.md#tiles)。另有[十份公开空白表单的 19 个编号](./projects/evidence_lab/INFERENCE.md#forms) |
| **Extra04（单卡配方）** | ✅ | ✅ | ✅ 本机 | ✅ 16GB / 🚧 24GB | — | [16GB 单卡](./Extra-Chapter/Extra04-主流开源VLM单卡部署与微调配方.md#swift-16gb)已测 4B 的 ms-swift LoRA、适配器重载、合并和 vLLM 部署。另测 [8B NF4 训练与新进程重载](./Extra-Chapter/Extra04-主流开源VLM单卡部署与微调配方.md#nf4-8b)。24GB 配方待验 |
| **Extra05（视频理解）** | ✅ | ✅ | — | ✅ | — | 4060 的 2f/4f/8f 合成多图采样对照（`2/4 → 4/4 → 4/4`）。5060 Ti [原生视频正倒序](./projects/evidence_lab/README.md#order)成对正确 6/6，另有 [120 秒合成 MP4 的 48 次稀疏采样对照](./projects/evidence_lab/TIMING.md#video) |
| **Extra06 音频与全模态** | ✅ | ✅ | — | ✅ | — | 3 段输入 × 3 档信噪条件，另测[音量交换](./Extra-Chapter/Extra06-音频语音与全模态大模型专题.md#word-levels)、[单词与整句流式交付](./experiments/single_gpu/speech/README.md)（10 组共 30 条输出均有回听记录），以及[合成语音干扰与停说决策的离线对照实验](./projects/evidence_lab/TIMING.md#speech) |
| **Extra07 统一理解与生成** | ✅ | ✅ | — | ✅ | — | 二维流匹配已跑 [CPU](./experiments/single_gpu/flow_cpu.json) 与 [GPU](./experiments/single_gpu/flow_gpu.json)。[潜变量对照](./Extra-Chapter/Extra07-统一理解与生成及视觉生成专题.md#condition-probe)做了 1 和 10 步。[10 和 50 步逐图复核](./experiments/single_gpu/visual/README.md)各有 1/5 同时满足改动与保留要求。另测[三种源图、三种种子与空指令](./projects/evidence_lab/EDITS.md)，18 次定向编辑均未通过局部改色条件 |
| **Extra08（多模态推理与 RLVR）** | ✅ | ✅ | — | ✅ | — | 离线 GRPO/IoU Notebook 已验；RTX 4060 已跑通 Direct vs Visual CoT vs Crop 对照，及 [Mini-LLaVA 迷你可验证奖励训练对照](./Extra-Chapter/Extra08-多模态推理与RLVR强化学习专题.md#mini-rlvr)（冷启动单色塌缩、偏置提示捷径与 SFT 后视觉/盲图分化） |
| **Extra09（多模态 RAG 与视觉检索）** | ✅ | ✅ | — | ✅ | — | 离线 MaxSim 与 4060 的 BM25（91.7%）、单向量（8.3%）、MaxSim（33.3%）。另有 [5060 Ti 共享页库](./projects/evidence_lab/README.md#retrieve)的 20 道原问与改问、图文阅读及拒答 |
| **Extra10（量化与视觉 Token 剪枝）** | ✅ | ✅ | — | ✅ | — | [FP16 与官方 AWQ](./projects/evidence_lab/INFERENCE.md#awq)在公开编号各 19/19，合成单页题分别为 9/16、11/16。另测[入口剪枝](./projects/evidence_lab/INFERENCE.md#decode)、[第四层注意力筛选和二分合并](./projects/evidence_lab/INFERENCE.md#layers)，逐层核对 KV 长度（均为独立进程，不启 HTTP 服务） |
| **Extra11（多模态安全与防注入）** | ✅ | ✅ | — | ✅ | — | RTX 4060 已跑通 6 题同模板合成图像间接注入（无防护 `6/6` 被攻破 → 系统隔离 `0/6` 被攻破、`6/6` 答对）与首 token 二选一探针，单一模板。另测 [5060 Ti 逐步视觉对比解码](./projects/evidence_lab/INFERENCE.md#vcd)，文档题从 8/16 到 7/16 |
| **Extra12（GUI Agent 与具身智能 VLA）** | ✅ | ✅ | — | ✅ | — | RTX 4060 已跑通 6 控件桌面 GUI Grounding（`Mean IoU=0.5625`、`Acc@0.5=83.3%`、中心命中 `100%`）及 [16 题禁用/缺失按钮拒答对照](./Extra-Chapter/Extra12-GUI-Agent与具身智能VLA专题.md#gui-abstention)（缺失 `2/2` 停手，禁用 `0/8` 停手）。VLA 部分定位为架构原理导读（仿真与实机联动 [every-embodied](https://github.com/datawhalechina/every-embodied) / [how-agentic](https://github.com/datawhalechina/how-agentic/tree/main/code/chapter09)） |
| **[六张小票跨章实验](./projects/RECEIPT_LAB.md)** | ✅ | ✅ | ✅ 本机 | ✅ | — | 保留零依赖手工反例。另测 4B 基座和合并权重，均为 4/6，缺行两题均错 |
| **[跨章对照：从找页到回答](./projects/evidence_lab/README.md)** | ✅ | ✅ | ✅ 本机 | ✅ | — | 2027-01-01 RTX 5060 Ti 16GB 实测，覆盖检索、阅读、切块、计算、剪枝、[本机 HTTP 串行排队（64 次请求）](./projects/evidence_lab/INFERENCE.md#http)、缓存与视频正倒序（[复跑说明](./projects/evidence_lab/REPRODUCE.md) · [回归测试](./tests/test_evidence_lab.py)） |
| **[第九章选读 · 一张小票的专家路由](./projects/moe_serving/README.md)** | ✅ | ✅ | ✅ 本机 | ✅ | — | 2027-01-01 [Windows 启动](./projects/moe_serving/START.md)与[图文实测](./projects/moe_serving/RUNS.md)。[Linux RTX 5060 Ti 16GB 对照](./projects/moe_serving/cuda_lab/README.md)共 64 次，分别开关预填充和解码预读。另有[960 条路由复算](./projects/moe_serving/PREFILL.md) |
| **[旗舰项目：文档问答多路线](./projects/docqa_flagship/README.md)** | ✅ | ✅ | ✅ 本机及跨机 | ✅ 8/16GB / 🚧 24GB | — | [8GB 路线](./projects/docqa_flagship/QUICKSTART_8GB.md)、[16GB 双模型五路线](./projects/docqa_flagship/results/rtx5060ti_vllm/README.md#docqa)和 [两套 PDF 共 100 条答案](./projects/docqa_flagship/README.md#pdf-4b)。24GB 和云端待验 |

### 主要单卡实验证据入口（详细数字以各实验归档为准）

| 实验入口 | 实测硬件与日期 | 覆盖范围 | 原始归档位置 |
| --- | --- | --- | --- |
| [DocQA 8GB 路线](./projects/docqa_flagship/QUICKSTART_8GB.md) | RTX 4060 8GB（2026-12-08） | PNG v1.1.0 五路线、PDF 扩展集与留出集三路线、Transformers HTTP 压测 | [DocQA 旗舰 README](./projects/docqa_flagship/README.md) |
| [16GB 单卡 vLLM 与双模型对照](./projects/docqa_flagship/results/rtx5060ti_vllm/README.md) | RTX 5060 Ti 16GB（2026-12-31） | 2B/4B 五路线、[4B PDF 三路线与分辨率对照](./projects/docqa_flagship/README.md#pdf-4b)、vLLM 并发压测与原生模型对比 | [16GB 专项记录](./projects/docqa_flagship/results/rtx5060ti_vllm/README.md) |
| [16GB 单卡扩展实测总览](./experiments/single_gpu/README.md) | RTX 5060 Ti 16GB（2026-12-31） | CLIP 对齐、2B/4B LoRA、8B NF4 训练、Gradio 四模式、语音流式与局部图像编辑 | [单卡扩展实测目录](./experiments/single_gpu/README.md) |
| [16GB 跨章对照（从找页到回答）](./projects/evidence_lab/README.md) | RTX 5060 Ti 16GB（2027-01-01） | 视觉检索、证据干预、切块、剪枝与 AWQ 量化、混合缓存、120 秒视频与语音干扰、多种子编辑 | [跨章对照归档说明](./projects/evidence_lab/REPRODUCE.md) |

---

## 二、发版前复测入口

离线测试、文档校验、CPU 离线验收与 NVIDIA GPU 完整验收命令统一维护在 [贡献指南](https://github.com/datawhalechina/start-mllm/blob/main/CONTRIBUTING.md)。

---

## 三、主流配方兼容矩阵（维护主线）

| 模型主线 | 推荐后端 | 已实测硬件 / 目标范围 | 核心依赖基线 | 验证状态 | 备注 |
| --- | --- | --- | --- | --- | --- |
| `Qwen/Qwen3-VL-2B-Instruct` | `Transformers`（BF16）/ `vLLM` | 8GB（Windows）/ 16GB（Linux）已实测 | `torch 2.6.0+cu124`（8GB）/ `2.9.1+cu128`（16GB），`transformers 4.57.6` | ✅ 4060 8GB 与 [5060 Ti 16GB vLLM](./projects/docqa_flagship/results/rtx5060ti_vllm/README.md) 实测通过 | 2026-12-07 推理记录与 12-08 的 DocQA v1.1.0 分开使用。高分辨率输入请查[分路线实测表](./projects/docqa_flagship/README.md#ocr-paired-replay) |
| `Qwen/Qwen3-VL-4B-Instruct` | `Transformers` / `vLLM` / `ms-swift` | 16GB 已实测，24GB 待验 | `torch 2.9.1+cu128`、`transformers 4.57.6` | ✅ [16GB 各环节](./Extra-Chapter/Extra04-主流开源VLM单卡部署与微调配方.md#swift-16gb) | 覆盖 4B 推理、ms-swift LoRA、合并与 vLLM 部署 |
| `Qwen/Qwen3-VL-8B-Instruct` | Transformers / PEFT / bitsandbytes | 16GB 已实测（文本线性层 NF4） | `torch 2.9.1+cu128`、`transformers 4.57.6`、`bitsandbytes 0.49.1` | ✅ [3 步训练与重载](./experiments/single_gpu/extended/nf4_8b.json) | 短样本，峰值分配 8.82 GiB |
| `Qwen/Qwen3.5-2B` | `Transformers` | 16GB 已实测 | 见 [跨章复跑说明](./projects/evidence_lab/REPRODUCE.md) | ✅ [2027-01-01 跨章对照](./projects/evidence_lab/README.md) | 覆盖文档阅读、视觉干预、动态缓存与原生视频正倒序 |
| `Qwen/Qwen3-VL-Embedding-2B` | `Transformers` | 16GB 已实测 | 见 [跨章复跑说明](./projects/evidence_lab/REPRODUCE.md) | ✅ [2027-01-01 视觉检索](./projects/evidence_lab/README.md#retrieve) | 覆盖共享页库原问与改问检索对照 |
| `OpenGVLab/InternVL3_5-4B-HF` | `Transformers` / `LMDeploy` / `vLLM` | 16GB 已实测，24GB 待验 | `transformers 4.57.6` | ✅ [16GB 原生推理](./projects/docqa_flagship/results/rtx5060ti_vllm/README.md#native) | 当前实测 Transformers 单图 |
| `google/gemma-3-4b-it` | `Transformers` / `vLLM` | 24GB 待验（BF16） | `transformers>=4.57.0` | 🚧 待实跑回填 | 128K 长上下文备选 |

使用[复现报告模板](https://github.com/datawhalechina/start-mllm/issues/new?template=repro-report.yml)提交 CPU、GPU 或 API 实测结果，保留 `[Repro]` 标题前缀。维护者从[待核对报告](https://github.com/datawhalechina/start-mllm/issues?q=is%3Aissue%20is%3Aopen%20in%3Atitle%20%22Repro%22)复核配置、命令与原始记录，在评论中写明复算结果。通过后将报告链接、适用范围与署名写入本矩阵，再关闭 Issue。毕业作品另见[复核清单](./projects/CAPSTONE_TEMPLATE.md#reviewed)。

## 导航

- [前言](./前言.md) | [旗舰文档问答项目](./projects/docqa_flagship/README.md) | [本地实验验收清单](./projects/OFFLINE_LAB_MANUAL.md) | [毕业项目模板](./projects/CAPSTONE_TEMPLATE.md)
