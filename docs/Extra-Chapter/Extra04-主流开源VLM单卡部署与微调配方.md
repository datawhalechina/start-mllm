# Extra04 主流开源 VLM 单卡部署与微调配方

本专题对标工业与社区高频实操场景（单张 24GB 级 NVIDIA GPU，如 RTX 3090 / 4090 / A10），整理三款主流开源视觉语言模型从**原生加载 → 框架 LoRA 微调 → 权重合并 → vLLM 服务化 → 标准基准评测**的最小可执行配方。

## 与正文如何对照读

| 正文 | 对照点 |
| --- | --- |
| [第四章 数据、训练与微调](../chapter4/第四章%20数据、训练与微调.md) | 样本格式、`labels` 对齐与 LoRA 参数配置 |
| [第五章 动手跑通你的第一个 VLM](../chapter5/第五章%20动手跑通你的第一个%20VLM.md) | `transformers_chat.py` 与 `ADAPTER_PATH` 对比微调前后效果 |
| [第六章 评测体系与工程选型](../chapter6/第六章%20评测体系与工程选型.md) | 用 `VLMEvalKit` / `lmms-eval` 对微调前后模型做同口径对比 |
| [第九章 推理部署与 Serving](../chapter9/第九章%20推理部署与%20Serving.md) | `vLLM` / `SGLang` / `LMDeploy` 吞吐与显存观测 |

## 一、三款主流开源 VLM 单卡选型速查

| 模型系列 | 推荐单卡 24GB 规格 | 视觉前端与分辨率策略 | 适用强项 | 原论文 / 技术报告 |
| --- | --- | --- | --- | --- |
| **Qwen3-VL**（兼容 Qwen2.5-VL） | `Qwen3-VL-4B-Instruct` / `8B-Instruct`（4-bit QLoRA） | 动态分辨率 ViT + DeepStack + Interleaved M-RoPE | 中文文档/截图、GUI Agent、256K 上下文 | [Qwen3-VL](https://arxiv.org/abs/2511.21631) / [Qwen2.5-VL](https://arxiv.org/abs/2502.13923) |
| **InternVL3.5 / 3** | `InternVL3_5-4B-HF` / `8B-HF` | InternViT + Pixel-Shuffle + 动态分辨率路由（ViR） | 密集 OCR、表格与中英双语推理 | [InternVL3.5](https://arxiv.org/abs/2508.18265) / [InternVL3](https://arxiv.org/abs/2504.10479) |
| **MiniCPM-V 4.x / Gemma 3** | `MiniCPM-V 4.x` / `gemma-3-4b-it` / `12b-it` | SigLIP / SigLIP2 + Query Resampler 或 MLP | 端侧高压缩多图推理或 128K 多语言图文 | [Gemma 3](https://arxiv.org/abs/2503.19786) / [SigLIP](https://arxiv.org/abs/2303.15343) |

## 二、标准四步实操配方（以 `Qwen3-VL-4B-Instruct` 为例）

> **环境前置**：确保 CUDA 驱动与 PyTorch 匹配，并安装对应版本的 `transformers>=4.57.0`、`ms-swift` 与 `vllm`（建议分别在训练与推理环境按官方文档安装最新稳定版：`pip install -U ms-swift vllm`）。

### 第 1 步：验证原生推理（确认环境与权重无误）

```bash
export MODEL_ID="Qwen/Qwen3-VL-4B-Instruct"
export IMAGE_PATH="docs/chapter4/code/images/sample_receipt.png"
export QUESTION="请提取票据中的商户名与总金额。"
python docs/chapter5/code/transformers_chat.py
```

### 第 2 步：框架化 LoRA 微调（`ms-swift` / `LLaMA-Factory`）

除第四章手写教学脚本 `lora_finetune_minimal.py` 外，在真实项目中可直接使用开源训练框架（自动处理多图打包、梯度检查点与学习率调度）。例如使用 `ms-swift` 对单卡 24GB 做 BF16 LoRA 微调（参数按实际数据集路径与显存调整）：

```bash
CUDA_VISIBLE_DEVICES=0 swift sft \
  --model Qwen/Qwen3-VL-4B-Instruct \
  --train_type lora \
  --dataset docs/chapter4/code/sample_multimodal_sft.jsonl \
  --torch_dtype bfloat16 \
  --num_train_epochs 3 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 1e-4 \
  --lora_rank 16 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --gradient_checkpointing true \
  --output_dir output/qwen3vl_4b_lora
```

> 使用 `LLaMA-Factory` 时，只需将 JSONL 注册到 `dataset_info.json`（指定 `messages` 与 `images` 列），再通过 `llamafactory-cli train` 指定对应模板（如 `qwen3_vl` / `qwen2_vl`）与 `finetuning_type: lora` 启动。

**单卡 24GB 显存 OOM 时的 3 个优先调整项**：
- 降低图像最大像素预算（如 `MAX_PIXELS=501760`），直接砍掉最吃显存的视觉 token 激活；
- 降低 LoRA 秩（`--lora_rank 8`）或缩短 `--max_length`；
- 仍超显存时，加上 `--quant_bits 4 --quant_method bnb` 切到 4-bit QLoRA。

### 第 3 步：挂载对比与权重合并

先用第五章脚本直接挂载适配器对比同一张图微调前后的输出（注意将下面的 `checkpoint-last` 替换为 `output/qwen3vl_4b_lora/` 下实际生成的 checkpoint 目录，如 `v0-.../checkpoint-100`）：

```bash
export ADAPTER_PATH="output/qwen3vl_4b_lora/checkpoint-last"
python docs/chapter5/code/transformers_chat.py
```

确认独立验证集有正向收益后，将 LoRA 权重合并为完整目录（便于交由 `vLLM` 直接部署）：

```bash
swift export \
  --adapters output/qwen3vl_4b_lora/checkpoint-last \
  --merge_lora true \
  --output_dir output/qwen3vl_4b_merged
```

### 第 4 步：一键 `vLLM` 服务化并接入第 6～8 章脚本与标准评测

```bash
# 启动本地 OpenAI 兼容服务（复用 PagedAttention 管理 KV cache；多卡可追加 --mm-encoder-tp-mode data）
vllm serve output/qwen3vl_4b_merged \
  --served-model-name qwen3vl-merged \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --port 8000
```

服务启动后，在仓库根目录用[第六章的场景评测](../chapter6/第六章%20评测体系与工程选型.md#paired-eval)检查接口。示例集的三条参考答案均为文字，默认按子串粗筛。只有参考答案都是数值且单位统一时才加 `--match-mode numeric`。

```bash
python -m pip install -r docs/chapter6/code/requirements.txt
python docs/chapter6/code/create_placeholder_images.py
python docs/chapter6/code/eval_vlm_dataset.py --dataset docs/chapter6/code/sample_eval_dataset.jsonl --base-url http://127.0.0.1:8000/v1 --model qwen3vl-merged --output eval_results.jsonl
python docs/chapter6/code/summarize_eval_results.py eval_results.jsonl
```

验证微调收益时，用相同题目分别评测基线与微调模型，保留两份结果再逐题对比。公开基准可用 [VLMEvalKit](https://arxiv.org/abs/2407.11691) 或 [LMMs-Eval](https://arxiv.org/abs/2407.12772) 跑 `MMBench_DEV_CN`、`OCRBench` 与 `POPE`，记录前后分差与耗时变化。

## 三、InternVL3.5 与 MiniCPM-V 4.x / Gemma 3 适配差异提示

| 模型 | 微调与模板注意项 | 推荐部署引擎 |
| --- | --- | --- |
| **InternVL3.5 / 3** | 动态分块上限 `max_dynamic_patch` 直接影响显存，24GB 单卡建议先设为 `6`；HF 版可直接走 `AutoModelForImageTextToText` | [LMDeploy](https://lmdeploy.readthedocs.io/en/latest/multi_modal/vl_pipeline.html) 或 `vLLM` |
| **MiniCPM-V 4.x / Gemma 3** | MiniCPM-V 视觉压缩比高适合多图；Gemma 3 4B/12B 原生支持 128K 上下文与 `AutoModelForImageTextToText` | `vLLM` / `SGLang` |

### 先做一次最小可复现试跑

用同一组[六题](../projects/RECEIPT_LAB.md)比较两条启动命令。第一轮固定权重与处理器版本、单图尺寸上限、生成上限和解码方式，只改一种精度选项。每次单独加载、预热，保存实际输入尺寸、视觉 token 数、可用显存与峰值。加载失败也记一行，不填零延迟。

第二轮再单独改变分辨率。若同时换了模型、量化和图片尺寸，表里只能比较整套配置。参考 [self-llm](https://github.com/datawhalechina/self-llm) 的环境与推理步骤拆分方式，给每份结果附上可重建的版本清单和原始命令。

## 四、章末练习

1. 在 24GB 单卡上微调 4B～8B VLM 时，为什么通常先冻结视觉编码器、只对 LLM 线性层加 LoRA，并在验证集收益明确后再考虑解冻连接器或视觉塔？
2. 合并 LoRA 权重后用 `vLLM` 部署时，如果遇到显存 OOM 或吞吐骤降，按优先级列出最先检查的 3 个参数。

<details>
<summary>参考答案与排查提示</summary>

1. **先冻结视觉塔的原因**：视觉编码器已经在大规模图文数据上对齐良好，全参或过早解冻容易在小数据集上破坏通用视觉表征并显著推高激活显存；先用 LoRA 验证任务格式与领域知识增益，再按留出集错例决定是否解冻 Projector/ViT，成本最低且最易排查过拟合。
2. **`vLLM` 部署 OOM/吞吐排查顺序**：① `--max-model-len` 与单请求图像像素上限（`max_pixels` / `max_dynamic_patch`）是否过大导致 KV Cache 预留不足；② `--gpu-memory-utilization` 与并发数（`--max-num-seqs`）是否超出物理显存余量；③ `--dtype`（如 `bfloat16`）或量化选项是否与当前 GPU 算力匹配。

</details>

## 参考文献

1. Qwen Team，2025，[Qwen3-VL Technical Report](https://arxiv.org/abs/2511.21631)；Bai 等，2025，[Qwen2.5-VL Technical Report](https://arxiv.org/abs/2502.13923)。
2. Wang 等，2025，[InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency](https://arxiv.org/abs/2508.18265)；Zhu 等，2025，[InternVL3](https://arxiv.org/abs/2504.10479)。
3. Gemma Team，2025，[Gemma 3 Technical Report](https://arxiv.org/abs/2503.19786)。
4. Hu 等，2021，[LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)；Dettmers 等，2023，[QLoRA](https://arxiv.org/abs/2305.14314)。
5. Kwon 等，2023，[Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM)](https://arxiv.org/abs/2309.06180)。
6. Duan 等，2024，[VLMEvalKit](https://arxiv.org/abs/2407.11691)；Zhang 等，2024，[LMMs-Eval](https://arxiv.org/abs/2407.12772)。

## 专题导航

- 返回：[扩展阅读（按场景选专题）](../扩展阅读.md) | [专题目录](./README.md)
- 上一篇：[Extra03 长图处理与切块策略专题](./Extra03-长图处理与切块策略专题.md)
- 下一篇：[Extra05 视频理解大模型专题](./Extra05-视频理解大模型专题.md)
- 全书导读：[前言](../前言.md)
