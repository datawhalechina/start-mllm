# Extra04 主流开源 VLM 单卡部署与微调配方

本专题面向消费级单卡（16GB～24GB NVIDIA GPU）实操场景，整理主流开源视觉语言模型从**原生加载 → 框架 LoRA 微调 → 权重合并 → vLLM 服务化 → 标准基准评测**的最小可执行配方。本页已实测命令均运行于 **RTX 5060 Ti 16GB**；24GB 级扩展配置仍在补充实测中。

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

<a id="swift-16gb"></a>
### 先分开准备训练环境和服务环境

以下训练命令实测于 RTX 5060 Ti 16GB。原 24GB 配方仍待同规格复测。实测版本为 Python 3.12.3、PyTorch 2.9.1+cu128、Transformers 4.57.6、Accelerate 1.12.0、PEFT 0.18.0。训练环境另用 [ms-swift 3.12.6](https://swift.readthedocs.io/en/v3.12/Customization/Custom-dataset.html)、datasets 3.6.0、TRL 0.24.0、qwen-vl-utils 0.0.14。以下命令假定已安装匹配显卡驱动的 PyTorch 和 torchvision，已按[权重版本](../projects/docqa_flagship/results/rtx5060ti_vllm/README.md#native)把模型下载到本地。

```bash
python -m pip install "ms-swift==3.12.6" "transformers==4.57.6" "accelerate==1.12.0" \
  "peft==0.18.0" "datasets==3.6.0" "trl==0.24.0" "qwen-vl-utils==0.0.14" "python-dotenv"
python docs/chapter4/code/create_placeholder_images.py
```

在另一个环境安装 vLLM 0.14.1。分开启动训练和服务，确认显存释放后再加载下一份权重。

如果还没有 4B 权重，先按[16GB 权重版本表](../projects/docqa_flagship/results/rtx5060ti_vllm/README.md#native)只准备 4B 一行，检查 `output/models/Qwen3-VL-4B-Instruct/config.json`。已有自定义目录时修改下方路径即可。8B 步骤需要另一份权重。启动 vLLM 后，客户端改用[服务返回的别名](../chapter9/第九章%20推理部署与%20Serving.md#backend-check)。

### 第 1 步：验证原生推理（确认环境与权重无误）

```bash
export MODEL_ID="$PWD/output/models/Qwen3-VL-4B-Instruct"
export IMAGE_PATH="docs/chapter4/code/images/sample_receipt.png"
export QUESTION="请只输出小票上的商户名称、日期、总金额，不要解释。"
export MAX_NEW_TOKENS=64 SHOW_RUNTIME=1
unset ADAPTER_PATH
python docs/chapter5/code/transformers_chat.py
```

### 第 2 步：框架化 LoRA 微调（`ms-swift` / `LLaMA-Factory`）

第四章把图像放在用户消息的内容数组里。这里的 ms-swift 输入用 `<image>` 标出图片位置，另用顶层 `images` 数组依次列出路径。先在训练机运行[转换器](../chapter4/code/convert_swift_dataset.py)，它会检查角色顺序、图片存在性和占位符数量。转换文件含绝对路径，搬机器后应重新生成，也不要把它提交到仓库。

```bash
python docs/chapter4/code/convert_swift_dataset.py --output output/swift/train.jsonl
CUDA_VISIBLE_DEVICES=0 PYTORCH_ALLOC_CONF=expandable_segments:True swift sft \
  --model "$MODEL_ID" --model_type qwen3_vl --use_hf true --train_type lora \
  --dataset "$PWD/output/swift/train.jsonl" --split_dataset_ratio 0 \
  --torch_dtype bfloat16 --attn_impl sdpa --num_train_epochs 3 \
  --per_device_train_batch_size 1 --gradient_accumulation_steps 8 \
  --learning_rate 1e-4 --lora_rank 16 --lora_alpha 32 --target_modules all-linear \
  --gradient_checkpointing true --output_dir "$PWD/output/swift/run" \
  --max_length 1024 --dataloader_num_workers 0 --logging_steps 1 --report_to none \
  --save_only_model true --save_total_limit 1 --seed 42
```

[逐步日志](../experiments/single_gpu/swift_4b.jsonl)来自代码 `e912889` 的转换结果。10 条样本、单卡每批 1 条、累计 8 批，末尾 2 条也更新一次，所以 3 轮有 6 步。总训练时间 232.99 秒，日志报告 10.85 GiB，训练损失 2.295。没有单独划验证集。本例 `--save_only_model true` 只用于后续推理与合并，需要恢复优化器状态时应保存完整训练检查点。

LLaMA-Factory 使用自己的注册文件和模板，迁移时再按目标框架的多模态格式检查一条样本。

显存不足时，先缩小图片预算并确认小字仍可读。再尝试降低 LoRA 的秩或缩短输入，注意核对保留样本数。也可以单独跑下面的低比特实验。

<a id="nf4-run"></a>
#### 4-bit QLoRA 的训练和重载

在相同环境另装 [bitsandbytes 0.49.1](https://pypi.org/project/bitsandbytes/0.49.1/)。复用第 2 步的转换文件和命令，只把 `--num_train_epochs` 改为 1，`--output_dir` 改为 `"$PWD/output/swift/nf4"`，再加上以下参数。保留 `--train_type lora`。

```bash
--quant_method bnb --quant_bits 4 --bnb_4bit_quant_type nf4 \
  --bnb_4bit_compute_dtype bfloat16 --bnb_4bit_use_double_quant true
```

本轮日志里 `q_proj` 的基座变为 `Linear4bit`，量化排除列表包含 `model.visual`、两个视觉合并模块和 `lm_head`。视觉部分仍要占用显存。[10 条样本、2 步更新](../experiments/single_gpu/swift_qlora.jsonl)用时 76.33 秒，日志报告 5.90 GiB。与上面 BF16 的轮数不同，不能直接用总训练时间、损失或最终回答判断两种精度孰优。

```bash
set -e
quant_ckpts=( "$PWD"/output/swift/nf4/*/checkpoint-2 )
test "${#quant_ckpts[@]}" -eq 1
test -f "${quant_ckpts[0]}/adapter_model.safetensors"
head -n 1 output/swift/train.jsonl > output/swift/probe.jsonl
swift infer --adapters "${quant_ckpts[0]}" --use_hf true \
  --val_dataset "$PWD/output/swift/probe.jsonl" --stream false \
  --temperature 0 --max_new_tokens 64 --result_path "$PWD/output/swift/quant-check.jsonl"
```

[重载探针](../experiments/single_gpu/qlora_reload.json)保留原回答和参考标注，三个字段一致，格式有差别。它只用了首条训练样本。下面的权重合并流程回到第 2 步的 BF16 适配器。

<a id="nf4-8b"></a>
#### 8B 的 16GB 单卡路线，检查一次保存和两次加载

这里改用第四章的 Transformers 脚本。单独准备训练环境，使用本页记录的 PyTorch、Transformers、PEFT 和 Accelerate 版本，加装 `bitsandbytes==0.49.1`。先停止占用同一张卡的推理服务。基座使用 [Qwen3-VL-8B-Instruct 固定版本](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b)。以下命令从仓库根目录执行，假定权重已在本地。

```bash
export CUDA_VISIBLE_DEVICES=0 PYTORCH_ALLOC_CONF=expandable_segments:True
M=output/models/Qwen3-VL-8B-Instruct
T=output/nf4-8b
python docs/chapter4/code/create_placeholder_images.py
python docs/chapter4/code/lora_finetune_minimal.py --model-id "$M" --nf4 --epochs 1 --dry-run
python docs/chapter4/code/lora_finetune_minimal.py --model-id "$M" --nf4 --epochs 1 \
  --gradient-checkpointing --verify-reload --output-dir "$T"
```

[实测日志摘要](../experiments/single_gpu/extended/nf4_8b.json)记录了 252 个 NF4 文本线性层。视觉塔与输出头保持 BF16。LoRA 的秩为 16，缩放参数为 32，训练参数共 43646976 个。图片也占序列预算，首条样本展开后有 665 个 token，其中 33 个参与监督。

- **训练**　10 条样本，单步微批 1，梯度累积 4，最后两条也贡献一次更新，共 3 步。训练用时 89.22 秒，训练损失 2.2494，PyTorch 峰值分配 8.82 GiB。缓存、驱动和其他进程另占显存，不宜按此数值购买显卡。
- **同进程重载**　禁用适配器后，首个答案位置的整行 logits 与训练后最大绝对差为 7.40625。在同一基座上重新加载磁盘中的适配器和处理器，最大绝对差为 0。
- **新进程重载**　下面的脚本重新量化基座，加载适配器后依次禁用和启用它，以贪心解码对照[六张小票](../projects/RECEIPT_LAB.md)。输出目录必须是新目录。

```bash
python docs/chapter4/code/check_nf4_receipts.py --model-id "$M" \
  --adapter "$T/lora_adapter" --output-dir "$T/probes"
python docs/projects/receipt_lab.py --results "$T/probes/receipts_base.jsonl"
python docs/projects/receipt_lab.py --results "$T/probes/receipts_adapter.jsonl"
```

新进程中，[禁用适配器](../experiments/single_gpu/extended/receipts_base.jsonl)和[启用适配器](../experiments/single_gpu/extended/receipts_adapter.jsonl)均命中 6/6：两对金额变化、两对位置平移全部答对，两张缺行票据均回答 `MISSING`（用于验证重载与行为回归）。以下合并步骤继续使用第 2 步的 BF16 适配器。

### 第 3 步：挂载对比与权重合并

找到本轮日志中的 `last_model_checkpoint`。下面的 Bash 命令仅在新输出目录中有唯一匹配时继续。先挂载适配器，再导出到独立目录。将路径传给单条命令，避免 `ADAPTER_PATH` 残留使合并权重重复挂载适配器。

```bash
set -e
checkpoints=( "$PWD"/output/swift/run/*/checkpoint-6 )
test "${#checkpoints[@]}" -eq 1
adapter="${checkpoints[0]}"
test -f "$adapter/adapter_model.safetensors"
ADAPTER_PATH="$adapter" python docs/chapter5/code/transformers_chat.py
swift export --adapters "$adapter" --merge_lora true --device_map cuda:0 \
  --use_hf true --output_dir "$PWD/output/swift/merged"
MODEL_ID="$PWD/output/swift/merged" python docs/chapter5/code/transformers_chat.py
python docs/chapter4/code/compare_processors.py "$MODEL_ID" output/swift/merged
```

[两次回答](../experiments/single_gpu/swift_reload.json)的三个字段一致，合并后多输出了 `CNY`。Transformers 4.57.6 在加载导出目录时提示分词正则警告。[输入对照](../chapter4/code/compare_processors.py)检查这条样本的 636 个文本与视觉位置、掩码、图像网格和像素张量，四项逐元素相同。单例不能证明所有文本的分词都相同，也不能保证两种浮点计算路径逐 token 等价。小票来自训练集，判断收益要另留独立测试集。

### 第 4 步：一键 `vLLM` 服务化并接入第 6～8 章脚本与标准评测

```bash
# 服务环境，16GB 实验使用 6144 上下文、最多 4 条序列
MODEL_ID=qwen3vl-merged bash docs/projects/docqa_flagship/serve_vllm_single_gpu.sh output/swift/merged
```

[第五章的单卡实验](../chapter5/第五章%20动手跑通你的第一个%20VLM.md#context-8192)用 16GB 跑通了 8192 上下文，另测了超限请求。24GB 的可用并发仍需单独测量。需要工具调用时，同步启用与模型兼容的工具解析器。先确认模型名、图片数上限和一条实际图文请求，再开始评测。

服务启动后，在仓库根目录用[第六章的场景评测](../chapter6/第六章%20评测体系与工程选型.md#paired-eval)检查接口。示例集的三条参考答案均为文字，默认按子串粗筛。只有参考答案都是数值且单位统一时才加 `--match-mode numeric`。

```bash
python -m pip install -r docs/chapter6/code/requirements.txt
python docs/chapter6/code/create_placeholder_images.py
python docs/chapter6/code/eval_vlm_dataset.py --dataset docs/chapter6/code/sample_eval_dataset.jsonl --base-url http://127.0.0.1:8000/v1 --model qwen3vl-merged --output output/eval_results.jsonl
python docs/chapter6/code/summarize_eval_results.py output/eval_results.jsonl
```

验证微调收益时，用相同题目分别评测基线与微调模型，保留两份结果再逐题对比。公开基准可用 [VLMEvalKit](https://arxiv.org/abs/2407.11691) 或 [LMMs-Eval](https://arxiv.org/abs/2407.12772) 跑 `MMBench_DEV_CN`、`OCRBench` 与 `POPE`，记录前后分差与耗时变化。

## 三、InternVL3.5 与 MiniCPM-V 4.x / Gemma 3 适配差异提示

| 模型 | 微调与模板注意项 | 推荐部署引擎 |
| --- | --- | --- |
| **InternVL3.5 / 3** | 动态分块上限 `max_dynamic_patch` 直接影响显存，请按实测显卡余量从小调大；HF 版可直接走 `AutoModelForImageTextToText` | [LMDeploy](https://lmdeploy.readthedocs.io/en/latest/multi_modal/vl_pipeline.html) 或 `vLLM` |
| **MiniCPM-V 4.x / Gemma 3** | MiniCPM-V 视觉压缩比高适合多图；Gemma 3 4B/12B 原生支持 128K 上下文与 `AutoModelForImageTextToText` | `vLLM` / `SGLang` |

### 先做一次最小可复现试跑

用同一组[六题](../projects/RECEIPT_LAB.md)比较两条启动命令。第一轮固定权重与处理器版本、单图尺寸上限、生成上限和解码方式，只改一种精度选项。每次单独加载、预热，保存实际输入尺寸、视觉 token 数、可用显存与峰值。加载失败也记一行，不填零延迟。

第二轮再单独改变分辨率。若同时换了模型、量化和图片尺寸，表里只能比较整套配置。参考 [self-llm](https://github.com/datawhalechina/self-llm) 的环境与推理步骤拆分方式，给每份结果附上可重建的版本清单和原始命令。

<a id="moe-budget"></a>

### 从模型名到可执行的显存估算

一台只有 32 GiB 内存的核显笔记本，能用超过 32 GiB 的模型文件读小票吗？先回顾[第三章的激活参数与候选权重](../chapter3/第三章%20多模态生成架构.md#moe-activation)。[Qwen4-35B-A3B 的模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B)还单列了 n-gram 嵌入和多 token 预测模块。估算时直接清点所用版本的文件，再分开核算运行时占用。

| [InferSSD 小票记录](../projects/moe_serving/README.md#trace-files)中的项目 | 大小 | 怎样理解 |
| --- | ---: | --- |
| UD-Q4_K_M 的两片 GGUF | 32.77 GiB | 两个文件都要备齐。映射文件后，进程可以按需访问其中的片段 |
| 配套的 `mmproj-F16.gguf` | 0.84 GiB | 视觉侧另有权重，运行时还需要图像编码工作区 |
| 启动时的专家缓存容量 | 12.63 GiB | 从运行时内存预算中分配，可随内存压力收缩。它只描述专家缓存这一项 |

前两行按原始字节数合计约 **33.61 GiB**，这是磁盘上的文件大小。[第九章的分层调度](../chapter9/第九章%20推理部署与%20Serving.md#ssd-moe)让完整的专家权重保留在 SSD 上，内存里只保留一部分供复用，其余按需读入。因此，文件总量超过物理内存的模型仍有机会完成推理。缓存太小时，频繁等待权重也会让生成变慢。

**在自己的机器上先做三项检查。**

1. **看可用空间**。扣除系统和其他进程占用后再估算。独显机器分列 RAM 和 VRAM，核显共享的系统内存只算一次。
2. **给运行时留余量**。先预留常驻权重、视觉编码、KV 与其他序列状态、计算工作区和读入缓冲，再看还剩多少空间可以缓存专家。可先在小模型上[读取缓存张量](../projects/evidence_lab/README.md#cache)，换架构后按新模型重算。常驻部分与临时峰值已经超出预算时，仅减少专家缓存也可能无法运行。
3. **用图文请求验收**。用本例的 InferSSD 版本加载本地文件时，`-m` 指向第一片 GGUF，`--mmproj` 指向[与模型匹配的视觉投影](https://github.com/wici-ai/inferssd/blob/57813ccbcdc571afc5a6167a3a14c032330ece27/docs/models/compatibility.md)。先用一张已知答案的图，记录输出、流式首字延迟和内存峰值，再单独增加图片分辨率或并发。需要选择优化手段时，参照 [Extra10 的三种方案](./Extra10-推理量化与视觉Token剪枝专题.md#optimization-choices)。

这台 32 GiB 核显机器完成过[可离线复算的图文请求](../projects/moe_serving/README.md)，RTX 5060 Ti 16GB 独显上也已完成 64 次预填充与解码预读对照部署实测（见 [16GB InferSSD 预读实验](../projects/moe_serving/cuda_lab/README.md)）。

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
