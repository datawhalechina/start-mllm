# 全书验证状态矩阵与配方兼容表

本页如实追踪 `Start-MLLM` 每一章及旗舰项目的验证进度，明确区分 **正文完成**、**离线单测通过**、**真实 API 已跑**、**单卡 GPU 已跑** 与 **多卡 GPU 已跑**，绝不把离线通过冒充真实硬件实测。

> 最近核对日期为 2026-12-31。离线 CI 为 Ubuntu Python 3.10 和 Windows Python 3.13。原单卡记录使用 RTX 4060 Laptop 8GB、驱动 560.94、Python 3.10.20、`torch 2.6.0+cu124` 和 `transformers 4.57.6`。新增 [RTX 5060 Ti 16GB 与 Windows CPU 对照](./experiments/single_gpu/README.md) 另列环境、版本和逐题输出。

---

## 一、分章验证状态矩阵

图例　`✅` 已验证通过 · `🚧` 待补跑 · `—` 不涉及。真实 API 一栏注明“本机”时，指通过 HTTP 调用真实本地模型，没有调用外部云服务。

| 章节 / 模块 | 正文完成 | 离线/CPU 测试 | 真实 API 已跑 | 单卡 GPU 已跑 | 多卡 GPU 已跑 | 说明与验收入口 |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| **基础篇 00～09** | ✅ | ✅ | — | — | — | 全部 10 个纯标准库/CPU 脚本纳入 `test_foundation_labs.py` |
| **第一章 概览** | ✅ | ✅ | — | — | — | 理论导读与概念地图 |
| **第二章 视觉编码与对齐** | ✅ | ✅ | — | ✅ | — | `clip_alignment_toy.py` 与真实 CLIP 均已跑通。[五图五句](./experiments/single_gpu/clip_gpu.json) 可复算余弦、logit 和重复候选后的分数 |
| **第三章 多模态生成架构** | ✅ | ✅ | — | — | — | 原理推导与主流架构速查 |
| **第四章 数据、训练与微调** | ✅ | ✅ | — | ✅ | — | RTX 5060 Ti 上 Qwen3-VL-2B 的 [LoRA 训练与重载](./experiments/single_gpu/lora_excerpt.txt) 共 9 步，探针重载最大误差为 0。默认 4B 与 QLoRA 未测 |
| **第五章 跑通第一个 VLM** | ✅ | ✅ | 🚧 | ✅ | — | RTX 4060 8GB 已跑通 `transformers_chat.py`（`Qwen3-VL-2B-Instruct`，51.2s）；云端 API 路线待补 |
| **第六章 评测与工程选型** | ✅ | ✅ | ✅ 本机 | ✅ | — | [双模型 HTTP 批量评测](./experiments/single_gpu/README.md#local-http) 各 3 题，记录截断并支持[配对复查](./tests/test_paired_eval.py)。VLMEvalKit 和云端待测 |
| **第七章 图像问答 Demo** | ✅ | ✅ | ✅ 本机 | ✅ | — | Gradio 客户端经本地服务[核对空输入和两张合成图](./experiments/single_gpu/gradio_after.json)。浏览器外观与云端待验 |
| **第八章 多模态 Agent** | ✅ | ✅ | 🚧 | ✅ | — | v1/v2 单测（16 项）已验；RTX 4060 已跑通 `visual_agent_reference.py` 三路径对照（直答 `0/4` vs 定位裁剪 `2/4` vs 强制定位失败降级 OCR `2/4`）并归档轨迹 |
| **第九章 推理部署与 Serving** | ✅ | ✅ | — | 🚧 | — | 本地 Transformers HTTP 已测（预热 2 次，每组 20 请求），vLLM 待 Linux 24GB 验证 |
| **第十章 开源生态与项目路线** | ✅ | ✅ | — | — | — | 五大方向生态地图与三档实战选题 |
| **第十一章 手写 ViT/CLIP/MiniLLaVA** | ✅ | ✅ | — | ✅ | — | RTX 4060 8GB 已跑通合成集 + **CIFAR-10 自然图像**（`124.1s`，`acc=27.7%`）+ **HF 标准导出重载（`max_diff=0`）**；另含 [训练回归测试](./chapter11/code/tests/test_minillava_repro.py) 与 CPU Notebook 续训复核（留出损失 `0.0165 → 0.0109`） |
| **第十二章 复现与多卡分布式** | ✅ | ✅ | — | ✅ | 🚧 | 已通过 `ddp_minillava_train.py` 跑通单卡分桶训练（`2.1s`, `100%`）及 CPU 双进程 Gloo 同步（保留 128 / 丢弃 32）；多卡 GPU DeepSpeed/FSDP 待实跑 |
| **Extra01～03（OCR/多图/长图）** | ✅ | ✅ | — | — | — | 策略拆解、Prompt 与切块代码已补齐 |
| **Extra04（单卡 24GB 配方）** | ✅ | ✅ | — | 🚧 | — | `ms-swift` + `vLLM` 配方待单卡 24GB 实测 |
| **Extra05（视频理解）** | ✅ | ✅ | — | ✅ | — | RTX 4060 8GB 已跑通 2f/4f/8f 合成多图采样对照（`2/4 → 4/4 → 4/4`） |
| **Extra06 音频与全模态** | ✅ | ✅ | — | ✅ | — | 3 段英文合成语音 × 3 档条件，已测 [Whisper 级联](./experiments/single_gpu/cascade_gpu.json) 与 [Omni Thinker](./experiments/single_gpu/omni_gpu.json)。语气与首包出声待测 |
| **Extra07 统一理解与生成** | ✅ | ✅ | — | ✅ | — | 二维流匹配已跑 [CPU](./experiments/single_gpu/flow_cpu.json) 与 [单卡](./experiments/single_gpu/flow_gpu.json) 的 1、5、20 步对照。五条图像编辑任务待测 |
| **Extra08（多模态推理与 RLVR）** | ✅ | ✅ | — | ✅ | — | 离线 GRPO/IoU Notebook 已验；RTX 4060 已跑通 Direct vs Visual CoT vs Crop 对照（不同生成上限，裁剪使用标注框，未训练 RLVR） |
| **Extra09（多模态 RAG 与视觉检索）** | ✅ | ✅ | — | ✅ | — | 离线 MaxSim Notebook 已验；RTX 4060 已跑通 BM25 (`91.7%`) vs 单向量 (`8.3%`) vs 多向量 MaxSim (`33.3%`) |
| **Extra10（量化与视觉 Token 剪枝）** | ✅ | ✅ | — | ✅ | — | 离线 ToMe/FastV Notebook 已验；RTX 4060 已跑通 `1280/768/512px` 输入缩放（`13/16 → 11/16`，`fp 2/4→0/4`）；4B NF4/AWQ 待 24GB/bnb 实测 |
| **Extra11（多模态安全与防注入）** | ✅ | ✅ | — | ✅ | — | RTX 4060 已跑通 6 题同模板合成图像间接注入（无防护 `6/6` 被攻破 → 系统隔离 `0/6` 被攻破、`6/6` 答对）与首 token 二选一探针，单一模板，未运行完整 VCD |
| **Extra12（GUI Agent 与具身智能 VLA）** | ✅ | ✅ | — | ✅ | — | RTX 4060 已跑通 单张合成截图 6 控件桌面 GUI Grounding（`Mean IoU=0.5625`、`Acc@0.5=83.3%`、中心命中 `100%`） |
| **[零依赖热身：六张小票跨章实验](./projects/RECEIPT_LAB.md)** | ✅ | ✅ | — | — | — | 离线单测覆盖 6 张受控 PNG 生成与第 6 章回放校验（两套 4/6 为手工构造反例，不计入模型能力） |
| **[旗舰项目：文档问答多路线](./projects/docqa_flagship/README.md)** | ✅ | ✅ | 🚧 | ✅ | — | 见下表：已在 RTX 4060 8GB 独立完成 PNG 16 题回归集、PDF 12 题扩展集与 PDF 8 题冻结留出集实测（附 [8GB 统一启动指南](./projects/docqa_flagship/QUICKSTART_8GB.md)）；24GB `vLLM` 与真实 API 待补 |

### 旗舰项目 8GB 单卡实验台账（`Qwen/Qwen3-VL-2B-Instruct`，RTX 4060 8GB，2026-12-08）

| 实验集 | 规模 | 输入预算 | 实测结果（`full_page` / `auto_crop` / `real_ocr`） | 原始结果归档 |
| --- | --- | --- | --- | --- |
| PNG 回归集 `v1.1.0` | 16 题 / 10 页 | `real_ocr` 加 `1280px` + 逐页 `900` 字符（另含 `crop_zoom` 93.8% / `ocr_assist` 100%） | `87.5%` / `93.8%` / `75.0%`（OOM `2→0`，峰值显存 `5056 MiB`） | `docs/projects/docqa_flagship/results/rtx4060_qwen3_vl_2b_v1.1/` |
| PDF 扩展集 `v1.0.0` | 12 题 / 4 PDF | 150 DPI · `1280px` · 逐页 `900` 字符 | `25.0%` / `33.3%` / `58.3%`（显存 `5460 / 6666 / 6792 MiB`） | `docs/projects/docqa_flagship/results/rtx4060_qwen3_vl_2b_pdf_ext/` |
| PDF 冻结留出集 `v1.0.0` | 8 题 / 3 PDF | 150 DPI · `1280px` · 逐页 `900` 字符 | `25.0%` / `50.0%` / `50.0%`（显存 `5312 / 6864 / 6646 MiB`） | `docs/projects/docqa_flagship/results/rtx4060_qwen3_vl_2b_pdf_holdout/` |

---

## 二、发版前复测入口

发版前运行统一复测脚本，自动执行文档链接、全量离线单测、格式校验及可选单卡 GPU 冒烟：

```bash
python scripts/release_preflight.py --gpu-smoke --report output/release_preflight.json
```

---

## 三、主流配方兼容矩阵（维护主线）

| 模型主线 | 推荐后端 | 目标硬件 | 核心依赖基线 | 验证状态 | 备注 |
| --- | --- | --- | --- | --- | --- |
| `Qwen/Qwen3-VL-2B-Instruct` | `Transformers`（BF16） | 单卡 8GB+（Windows / Linux） | `torch 2.6.0+cu124`, `transformers 4.57.6` | ✅ 2026-12-07 RTX 4060 实测通过 | 第 5 章推理与早期 P0 三路线记录为 4.3 GiB，含高分辨率页面的 v1.1.0 请查[分路线实测表](./projects/docqa_flagship/README.md#ocr-paired-replay) |
| `Qwen/Qwen3-VL-4B-Instruct` | `Transformers` / `vLLM` / `ms-swift` | 单卡 24GB（BF16） | `torch>=2.5.0`, `transformers>=4.57.0` | 🚧 待 24GB 单卡实跑回填 | 2026 主线默认推荐（Apache 2.0） |
| `OpenGVLab/InternVL3_5-4B-HF` | `Transformers` / `LMDeploy` / `vLLM` | 单卡 24GB（BF16） | `transformers>=4.57.0` | 🚧 待实跑回填 | 密集 OCR 与表格备选主线 |
| `google/gemma-3-4b-it` | `Transformers` / `vLLM` | 单卡 24GB（BF16） | `transformers>=4.57.0` | 🚧 待实跑回填 | 128K 长上下文备选 |

欢迎通过 GitHub **「复现报告」Issue 模板**提交你的单卡/多卡或 API 实测结果，审核后同步更新本矩阵并署名致谢。

## 导航

- [前言](./前言.md) | [旗舰文档问答项目](./projects/docqa_flagship/README.md) | [可离线本地实验讲义](./projects/OFFLINE_LAB_MANUAL.md) | [毕业项目模板](./projects/CAPSTONE_TEMPLATE.md)
