# 从合成样本到真实权重的复现实验

2026-12-31，首轮代码版本 `761d016feeb622f965d5bb1126896cce1a86a945`。下面每组记录只回答一个有限的问题。合成图片与合成语音都没有覆盖真实用户的数据分布。

| 要核对什么 | CPU 记录 | RTX 5060 Ti 记录 | GPU 峰值分配 |
| --- | --- | --- | ---: |
| 同一条描述复制一次，CLIP 的分数会怎样变化 | [五图 × 五句](./clip_cpu.json) | [五图 × 五句](./clip_gpu.json) | 600.79 MiB |
| Whisper 转写出错后，文本模型是否仍能猜对 | [逐条转写和回答](./cascade_cpu.json) | [逐条转写和回答](./cascade_gpu.json) | 1,153.67 MiB |
| 固定速度场，增加 Euler 步数能否接近目标分布 | [四档 NFE](./flow_cpu.json) | [四档 NFE](./flow_gpu.json) | 18.54 MiB |

峰值用各自独立进程的 `torch.cuda.max_memory_allocated()` 记录，含模型权重和计算张量，不含驱动、CUDA 上下文和缓存分配器保留的空闲块。不能据此直接推算最低显存。固定种子后，不同设备的随机数流和低精度算子仍可能不同。CPU 与 GPU 的 20 步投影距离分别为 0.06162 和 0.08412，均低于各自的 5 步结果。

## 第二轮，单卡能支持哪些实际任务？

同日使用相同硬件和驱动。第二轮模型端使用 Python 3.12.3、PyTorch 2.9.1+cu128、Transformers 4.57.6、Accelerate 1.12.0、PEFT 0.18.0、NumPy 2.2.6 和 Pillow 11.3.0。各实验的版本以本表和对应章节为准。生成音频仅在本机回听，仓库保留输入与输出 PCM 摘要。

| 问题 | 代码版本与复现入口 | 核对材料 |
| --- | --- | --- |
| 三款模型看同一张图，各要多少显存 | `699eb3f`，[原生推理](../../projects/docqa_flagship/results/rtx5060ti_vllm/README.md#native) | [设备、长度和输出](../../projects/docqa_flagship/results/rtx5060ti_vllm/native.json) |
| 并发与切图能改善什么 | `12d2ce9`，[本地 vLLM](../../projects/docqa_flagship/results/rtx5060ti_vllm/README.md#reproduce) | 2 个模型 × 5 条路线 × 16 题，另有 120 条固定负载和 2B 长回答复测 |
| 选项顺序与评分规则是否影响结果 | `d778a2d`，[选项轮换](../../chapter6/第六章%20评测体系与工程选型.md#rotated-mcq) | [2B](../../projects/docqa_flagship/results/rtx5060ti_vllm/2b/score_mcq.json) 与 [4B](../../projects/docqa_flagship/results/rtx5060ti_vllm/4b/score_mcq.json) |
| 抽取结果为何又被改写 | `9aafc88` → `3d52166`，[工具调用](../../chapter8/第八章%20从单模态%20Agent%20到多模态%20Agent.md#receipt-ocr) | [两版 Agent 的问题、调用和工具证据](./receipt_tools.json) |
| 4B 教学脚本的训练能否重载 | `856d716`，[第 4 章](../../chapter4/第四章%20数据、训练与微调.md) | [重载差异与峰值显存](./lora_4b_excerpt.txt) |
| 框架训练能否导出再服务 | `e912889` 数据转换，`0c24a08` 核对处理器，[Extra04](../../Extra-Chapter/Extra04-主流开源VLM单卡部署与微调配方.md#swift-16gb) | [训练日志](./swift_4b.jsonl)、[重载与合并](./swift_reload.json)、[六题复核](../../projects/RECEIPT_LAB.md) |
| 输出声音是否遵守单词要求 | `37bd996`，[语音输出与回听](../../Extra-Chapter/Extra06-音频语音与全模态大模型专题.md#speech-output) | [原始波形指标](./omni_speech.json)、[句号停止后](./omni_period.json) |
| 多久能交付首包，之后会不会断音 | `e49a875` 单词、`55aaa8a` 整句，[逐包解码](../../Extra-Chapter/Extra06-音频语音与全模态大模型专题.md#streaming-pcm) | [10 组分包、整段与回听记录](./speech/README.md)，含首包时间、预计停顿和逐包摘要 |
| 词序不变，只交换音量能答对吗 | `b5f164b`，[响度对照](../../Extra-Chapter/Extra06-音频语音与全模态大模型专题.md#word-levels) | [8 段语音](./speech/levels.json)中有 7 次选了第一个词 |
| NF4 能否重载 | `e912889` 数据转换，[ms-swift 3.12.6 与 bitsandbytes 0.49.1](../../Extra-Chapter/Extra04-主流开源VLM单卡部署与微调配方.md#nf4-run) | [训练两步](./swift_qlora.jsonl)和[回答](./qlora_reload.json) |
| 扩散条件改变了哪些区域 | `3c5da21`，[五条指令](../../Extra-Chapter/Extra07-统一理解与生成及视觉生成专题.md#condition-probe) | [1 步](./condition_1.json)与 [10 步](./condition_10.json)的潜变量差值 |
| 生成图像满足了哪些要求 | `4616091`，[解码与复算](../../Extra-Chapter/Extra07-统一理解与生成及视觉生成专题.md#decoded-review) | [原图、空指令和五组逐图对照](./visual/README.md)，同时检查改动和保留项 |
| MiniLLaVA 模型能否保存和续训 | `3856f9d`，单独执行下列三条 GPU 冒烟命令 | [保存、重载与续训记录](./mini_reload.txt) |

```bash
python docs/chapter11/code/mini_llava.py --stage1-epochs 4 --stage2-epochs 10 --save-dir output/preflight_minillava_ckpt
python docs/chapter12/code/ddp_minillava_train.py --epochs 4 --save-dir output/preflight_ch12_ckpt
python docs/chapter12/code/ddp_minillava_train.py --epochs 2 --resume-from output/preflight_ch12_ckpt --save-dir output/preflight_ch12_ckpt_resumed
```

第 11 章的 40 张合成图中，交换视觉输入后预测标签变化 40 次，保存重载的最大差值为零。第 12 章按 `world=1` 训练，留出损失从 0.1653 降到 0.0675。多卡同步和跨机通信仍需单独验证。

## 继续复现，哪些任务可以在 16GB 上完成？

| 场景 | 复现入口与观察 |
| --- | --- |
| 接口与应用 | [实测长输入和截断](../../chapter5/第五章%20动手跑通你的第一个%20VLM.md#context-8192)和 [Gradio 四种模式的逐次更新统计](./extended/gradio.json) |
| 完整公开评测 | [OCRBench v1 双提示词对照](../../chapter6/第六章%20评测体系与工程选型.md#ocrbench-v1)，两组各 1000 题，评分规则改变了排序 |
| 文档问答 | [PDF 三路线与分辨率对照](../../projects/docqa_flagship/README.md#pdf-4b)，60 条主实验答案，40 条分辨率对照答案 |
| 训练和重载 | [8B NF4 配方](../../Extra-Chapter/Extra04-主流开源VLM单卡部署与微调配方.md#nf4-8b)，10 条样本，3 次更新，首个答案位置的重载误差为 0 |
| 分布式数值检查 | [FSDP2](../../chapter12/第十二章%20经典模型复现与多卡分布式训练.md#fsdp-parity) 用双进程 CPU 验分片，单卡走 NCCL，尚缺真实多卡实测 |

以上实验分时使用一张 RTX 5060 Ti。先停止 vLLM，再运行 8B 训练，释放训练进程后才独立加载适配器。推理和训练的预算不能直接相加后假设可同时运行。

## 首轮环境与权重

- CPU 端为 Windows 11、Core i7-1185G7、Python 3.12.16、PyTorch 2.6.0+cpu。语音由 Windows PowerShell 5.1 与 Microsoft Zira Desktop 生成，未录音。
- 单卡端为 Ubuntu 24.04、GeForce RTX 5060 Ti（16,311 MiB）、驱动 595.99.02、Python 3.12.3、PyTorch 2.9.1+cu128、torchvision 0.24.1+cu128。训练还使用 PEFT 0.18.0、Accelerate 1.12.0。
- 两端的模型环境均使用 Transformers 4.57.6、NumPy 2.5.5、Pillow 13.0.0、safetensors 0.8.0。推理在权重就绪后离线执行，限制 OMP 与 MKL 各 2 个线程。命令从仓库根目录运行，输出请使用新文件名。

以下是在独立 Linux GPU 环境中安装本次依赖的示例。仅做 CPU 实验，安装与机器适配的 PyTorch 和第二行依赖即可。

```bash
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install transformers==4.57.6 numpy==2.5.5 pillow==13.0.0 safetensors==0.8.0
python -m pip install peft==0.18.0 accelerate==1.12.0
```

只下载要跑的行，使用 `hf download 模型ID --revision 完整版本号 --local-dir output/models/模型短名`。短名取 ID 最后一段。模型文件、音频与训练产物均不入库。

| 实验 | 模型 ID | 权重版本 |
| --- | --- | --- |
| CLIP | [openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32) | `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` |
| 语音转写 | [openai/whisper-tiny.en](https://huggingface.co/openai/whisper-tiny.en) | `87c7102498dcde7456f24cfd30239ca606ed9063` |
| 文本回答 | [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | `c1899de289a04d12100db370d81485cdf75e47ca` |
| 音频直接问答 | [Qwen/Qwen2.5-Omni-3B](https://huggingface.co/Qwen/Qwen2.5-Omni-3B) | `f75b40e3da2003cdd6e1829b1f420ca70797c34e` |
| 训练和推理 | [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) | `89644892e4d85e24eaac8bacfd4f463576704203` |
| 推理对照 | [HuggingFaceTB/SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) | `d039ab0d4b9311b617e8ffec1d06c8464364aeb3` |

## 复跑前三组

按 [Extra06](../../Extra-Chapter/Extra06-音频语音与全模态大模型专题.md) 生成三段 WAV，放到 `output/lamps`。跨机比较时复制同一批 WAV，并核对 JSON 中的 `pcm_sha256`。若换了朗读者或语音引擎，请把它记为新的输入条件。

```bash
python docs/chapter2/code/clip_similarity_demo.py --model output/models/clip-vit-base-patch32 --device cuda --output output/clip_gpu.json
python docs/Extra-Chapter/code/lamp_audio.py output/lamps --weights output/models --device cuda --output output/cascade_gpu.json
python docs/Extra-Chapter/code/flow_matching_2d.py --device cuda --output output/flow_gpu.json
```

把 `cuda` 换成 `cpu` 并另选输出文件名即可跑 CPU。检查归档记录时，无需下载模型，运行 `python docs/tests/test_lab_results.py` 即可复算 softmax、候选重复后的分数、WER 和逐组答对题数。

## 训练和停止条件

- [第 4 章](../../chapter4/第四章%20数据、训练与微调.md) 用同一代码版本在 2B 基座上做 LoRA 训练。[日志摘录](./lora_excerpt.txt) 保留 Trainer 的更新统计和 `--verify-reload` 输出，略去进度条与本机路径。显存峰值包括重载检查，训练时间取 Trainer 的 `train_runtime`。
- [Extra06](../../Extra-Chapter/Extra06-音频语音与全模态大模型专题.md) 首次单独加载 Thinker 的[输出](./omni_before_eos.json) 出现跨轮续写。版本 `2992896ff98b2985525e32b9e786ea9509dde44c` 指定 tokenizer 的停止与填充 ID 后，按同样的单词规则[复测](./omni_gpu.json)。CPU 跑级联时文本模型用 FP32，GPU 上文本模型与 Thinker 用 BF16。这里不测语音输出或首包出声。

```bash
python docs/Extra-Chapter/code/lamp_audio.py output/lamps --weights output/models --route omni --device cuda --output output/omni_gpu.json
```

<a id="local-http"></a>

## 本地模型、批量评测和 Gradio 联调

版本 `438f4e57f39c27aae896aca36a60fb55aef1bd1c`。同一张显卡依次启动两个基座，均未加载第 4 章的适配器。后端为 BF16、单进程串行、最长边 1,280 像素、贪心解码。全程只监听 `127.0.0.1`。客户端用 OpenAI Python SDK 2.54.0 和 python-dotenv 1.2.5。界面环境使用 Gradio 5.50.0、gradio-client 1.14.0、Pillow 11.3.0。将前后端依赖分装在两个虚拟环境，避免 Pillow 版本冲突。

**第一步**。模型环境生成评测图并启动服务。下面以 Qwen 为例，换模型前先停止旧服务。服务按完整的 `--model` 字符串检查请求。

```bash
python docs/chapter6/code/create_placeholder_images.py
python docs/projects/docqa_flagship/serve_transformers_http.py --port 28087 --model output/models/Qwen3-VL-2B-Instruct
```

**第二步**。在另一个终端的客户端环境中执行。这里的 `EMPTY` 仅用于本机服务。若需重跑另一组，将两端的模型目录一同改为 `output/models/SmolVLM-256M-Instruct`，另选结果文件名。归档中权重父目录为 `output/maintenance/weights`。

```bash
python -m pip install gradio==5.50.0 gradio-client==1.14.0 openai==2.54.0 python-dotenv==1.2.5 pillow==11.3.0
python docs/chapter6/code/eval_vlm_dataset.py --dataset docs/chapter6/code/sample_eval_dataset.jsonl --base-url http://127.0.0.1:28087/v1 --api-key EMPTY --model output/models/Qwen3-VL-2B-Instruct --max-tokens 256 --output output/qwen_eval.jsonl --fail-on-error
```

**第三步**。使用 Qwen 服务，在 Linux 客户端环境中启动 Demo。Windows 可按[第 7 章](../../chapter7/第七章%20构建一个图像问答%20Demo.md) 设置相同的环境变量。

```bash
export OPENAI_BASE_URL=http://127.0.0.1:28087/v1 OPENAI_API_KEY=EMPTY
export MODEL_ID=output/models/Qwen3-VL-2B-Instruct GRADIO_SERVER_PORT=27862
python docs/chapter7/code/app.py
```

保持两个服务运行，在客户端环境另开终端执行 `python docs/chapter7/code/check_demo.py --port 27862`。这一步通过 Gradio 客户端触发事件，没有使用浏览器。

| 路径 | 到达模型的请求 | HTTP 服务内部推理错误 | 峰值分配 |
| --- | ---: | ---: | ---: |
| [SmolVLM 批量](./smolvlm.jsonl) | 3 | 0 | 879.6 MiB |
| [Qwen 批量](./qwen3_vl.jsonl) 与 [Gradio 问答](./gradio_after.json) | 3 + 2 | 0 | 4,198.9 MiB |

服务 `/metrics` 的计数只涵盖进入推理的请求。原版 [Gradio 检查](./gradio_before.json) 中越界的 512 个 token 请求被参数检查提前拒绝，因此还须查看客户端日志。版本 `ec9a6c411ce61534b71389651ac1f4c16c278d68` 把请求上限对齐为 256。随后补了达到长度上限的识别和传递，重新执行上表全部请求。批量评测没有预热，每个模型只跑三题。日志保留了截断处的原始文本，请勿据耗时做吞吐量排行。
