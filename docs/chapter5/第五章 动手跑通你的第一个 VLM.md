# 第五章 动手跑通你的第一个 VLM


本章演示一次图文问答的完整调用：准备图片和问题、发送请求、读取并检查回答。

已有图文接口时可直接选择 API 路线；准备了兼容设备与环境时可选择本地路线。完成调用后，进入[第六章](../chapter6/第六章%20评测体系与工程选型.md)检查回答质量；需要分析服务成本时再读[第九章](../chapter9/第九章%20推理部署与%20Serving.md)。

本章提供两种方式：

1. 直接用 `Transformers` 调本地模型
2. 用 OpenAI 兼容接口调用多模态服务

## 一、代码位置

本章配套代码位于：

- `docs/chapter5/code/transformers_chat.py`
- `docs/chapter5/code/openai_compatible_client.py`
- `docs/chapter5/code/check_context.py`
- `docs/chapter5/code/requirements.txt`（本地推理）/ `docs/chapter5/code/requirements-api.txt`（纯 API 客户端）
- 交互式 Notebook（适合 Jupyter / AutoDL / Colab 逐格运行）：[first_vlm_quickstart.ipynb](./code/first_vlm_quickstart.ipynb)

## 二、方式一：用 Transformers 本地推理

### 1. 安装依赖

本地路线使用 `Transformers` 通用多模态接口 `AutoModelForImageTextToText` 与 `processor.apply_chat_template(..., tokenize=True)`，基础图文推理无需额外安装 `qwen-vl-utils` 或 `torchvision`。请先按 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/) 安装与系统、驱动适配的 CUDA 版 `torch>=2.5.0`，再安装其余依赖：

```bash
python -m pip install -r docs/chapter5/code/requirements.txt
python -m pip check
python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
```

最后一条检查依赖导入与 CUDA 可见性，不下载模型；显存估算见基础篇 00。若导入失败，先解决缺包或 CUDA 驱动匹配问题，再加载模型。

### 2. 准备模型和图片

你需要准备：

- 任意支持 `AutoModelForImageTextToText` 的开源 VLM（默认 `Qwen/Qwen3-VL-4B-Instruct`，Apache 2.0 许可；也可直接替换为 `Qwen/Qwen2.5-VL-3B-Instruct`、`OpenGVLab/InternVL3_5-4B-HF`、`google/gemma-3-4b-it` 等）
- 一张待测试图片；若手头没有现成图片，可先生成仓库自带的示例图（以下所有命令默认在**仓库根目录**执行）：

```bash
python docs/chapter6/code/create_placeholder_images.py
```

脚本默认使用环境变量：

- `MODEL_ID`：开源 VLM 模型名称或本地权重路径（默认 `Qwen/Qwen3-VL-4B-Instruct`）
- `ADAPTER_PATH`（选做）指向第四章产出的 `lora_adapter`。先运行 `python -m pip install peft`。用 `Qwen/Qwen3-VL-4B-Instruct` 时选 `output/lora-4b/lora_adapter`，用 `Qwen/Qwen3-VL-2B-Instruct` 时选 `output/lora-2b/lora_adapter`。脚本先读取 `adapter_config.json` 中的基座标识和 `revision`。未记录版本时，请自行核对训练快照，可通过 `MODEL_REVISION` 指定同一 Hub 提交。
- `IMAGE_PATH`：图片路径
- `QUESTION`：用户问题
- `MAX_NEW_TOKENS`（可选）：最大生成长度，默认 `256`（必须为正整数，非法值会在加载模型前直接报错）

推荐做法：把 `docs/chapter5/code/.env.example` 复制为同目录 `.env` 后直接改值，脚本会自动读取。若你暂时不想建 `.env`，也可以直接在终端里逐行写：

```powershell
$env:MODEL_ID="Qwen/Qwen3-VL-4B-Instruct"
$env:IMAGE_PATH="你的图片路径"
$env:QUESTION="你想问模型的问题"
```

### 3. 运行示例

```powershell
$env:MODEL_ID="Qwen/Qwen3-VL-4B-Instruct"
$env:IMAGE_PATH="docs/chapter6/code/images/sample_ui.png"
$env:QUESTION="请详细描述这张图，并指出其中最重要的视觉元素。"
python docs/chapter5/code/transformers_chat.py
```

Linux / macOS：

```bash
export MODEL_ID="Qwen/Qwen3-VL-4B-Instruct"
export IMAGE_PATH="docs/chapter6/code/images/sample_ui.png"
export QUESTION="请详细描述这张图，并指出其中最重要的视觉元素。"
python docs/chapter5/code/transformers_chat.py
```

### 4. 脚本流程

本章默认模型的架构来源是 [Qwen3-VL 技术报告](https://arxiv.org/abs/2511.21631)（前代 [Qwen2.5-VL](https://arxiv.org/abs/2502.13923) 同样直接兼容）；实际调用细节需对照 [官方模型卡](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) 与 [Transformers 多模态模板文档](https://huggingface.co/docs/transformers/main/en/chat_templating_multimodal)。

脚本包含四个步骤：

1. 加载模型和 processor
2. 构造图文消息
3. 让 processor 把消息变成模型输入
4. 调 `generate` 输出答案

建议你别只盯“命令成功”，而是重点看这三个点：

- 图像消息在代码里是如何表示的
- chat template 是怎么把图文消息拼接成输入的
- 生成后怎样把 prompt 部分裁掉，只保留模型新增输出

### 同一张图，为什么两款 4B 的输入长度相差五倍？

在仓库根目录生成小票，换用现有的模型路径。`SHOW_RUNTIME=1` 将设备、数据类型、输入长度、生成长度和计时写入标准错误，标准输出保留答案，方便接到自己的脚本中。

```bash
python docs/chapter4/code/create_placeholder_images.py
IMAGE_PATH=docs/chapter4/code/images/sample_receipt.png \
  QUESTION='请只输出小票上的商户名称、日期、总金额，不要解释。' \
  MODEL_ID=OpenGVLab/InternVL3_5-4B-HF MAX_NEW_TOKENS=64 SHOW_RUNTIME=1 \
  python docs/chapter5/code/transformers_chat.py
```

[5060 Ti 同图记录](../projects/docqa_flagship/results/rtx5060ti_vllm/README.md#native)中，Qwen3-VL-4B 和 InternVL3.5-4B 都读对了 58.60。输入长度分别为 636 和 3356，PyTorch 峰值分别为 8656.9 和 9814.0 MiB。比较前，打印两款处理器的分块数、视觉标记和聊天模板，区分图像处理与文本分词带来的差异。换成两页长文档后，先估计输入和回复能否同时放进上下文。

## 三、方式二：调用 OpenAI 兼容接口

很多时候你的模型并不直接由业务代码加载，而是由某个服务提供 OpenAI 兼容接口。这时候应用层只需要做两件事：

1. 把图片转成 URL 或 base64 data URL
2. 用 `chat.completions` 方式提交图文消息

### 1. 运行方式

只走 API 路线时，从仓库根目录执行下面两条命令。第二条在本地生成三张教学图，包括下文要发的 `sample_ui.png`。使用自己的图片可跳过第二条。

```bash
python -m pip install -r docs/chapter5/code/requirements-api.txt
python docs/chapter6/code/create_placeholder_images.py
```

不设 `IMAGE_PATH` 时，[路径解析器](../learner_paths.py)会查找生成的 `docs/chapter6/code/images/sample_ui.png`。使用自有图片时，把下方的路径换成你的文件。

推荐先把 `docs/chapter5/code/.env.example` 复制为 `.env`，把接口地址、模型名和图片路径填进去，再直接运行脚本。若想临时在终端里配置，可以直接按下面这样写：

```powershell
$env:OPENAI_BASE_URL="https://api.example.com/v1"
$env:OPENAI_API_KEY="your-api-key"
$env:MODEL_ID="your-vlm"
$env:IMAGE_PATH="docs/chapter6/code/images/sample_ui.png"
$env:QUESTION="这张图传递了什么信息？"
python docs/chapter5/code/openai_compatible_client.py
```

Linux / macOS（连本地 vLLM/SGLang 服务时，接口填 `http://127.0.0.1:8000/v1`、密钥填 `EMPTY`）：

```bash
export OPENAI_BASE_URL="https://api.example.com/v1"
export OPENAI_API_KEY="your-api-key"
export MODEL_ID="your-vlm"
export IMAGE_PATH="docs/chapter6/code/images/sample_ui.png"
export QUESTION="这张图传递了什么信息？"
python docs/chapter5/code/openai_compatible_client.py
```

<a id="api-handoff"></a>
**把一次成功的请求带到下一章。** 如果使用上面的终端环境变量，在同一个终端继续运行第六章即可；若只编辑了 `docs/chapter5/code/.env`，第六章不会自动读取相邻子目录，请复制第六章自己的 `.env.example` 为同目录 `.env` 并填入相同配置，再执行[第六章发图前预检](../chapter6/第六章%20评测体系与工程选型.md#config-preview)。

### 2. 为什么最好保留这一层

如果你后续要做：

- Web Demo
- API 服务
- Agent 工作流
- 多模型路由

那 OpenAI 兼容接口会比直接在业务层加载模型更灵活。

在 Windows 上只有核显，也可以跟着 [InferSSD 启动教程](../projects/moe_serving/START.md)运行 2B 图文服务。先用标准库验收，再将本节客户端指向 `http://127.0.0.1:18961/v1`，核对同一张合成小票的总金额。

### 3. 本地 GPU 速通：1 条命令暴露 `:8000` 兼容接口（供第六～八章复用）

在装有 vLLM 的 Linux 环境启动基础图文服务。第六、七章和第八章的关键词路由可以复用它。第八章自动工具调用还需[启用工具解析](../chapter8/第八章%20从单模态%20Agent%20到多模态%20Agent.md#receipt-ocr)。

以实测的 vLLM 0.14.1 为例，[`--max-model-len`](https://docs.vllm.ai/en/v0.14.1/cli/serve/) 限制单条序列的输入与输出总长度。引擎需要足够空间容纳满长请求。[KV 缓存池](https://docs.vllm.ai/en/v0.14.1/api/vllm/config/cache/)默认根据显存预算和运行时测量结果确定，也可单独指定容量。`--max-num-batched-tokens` 控制一次调度处理的 token 数。下面先把单条上限设为 8192。

```bash
vllm serve Qwen/Qwen3-VL-4B-Instruct --dtype bfloat16 --max-model-len 8192 --port 8000
```

服务就绪后，安装客户端依赖（`python -m pip install -r docs/chapter5/code/requirements-api.txt`），并在 `.env` 中设置 `OPENAI_BASE_URL=http://127.0.0.1:8000/v1`、`OPENAI_API_KEY=EMPTY` 与 `MODEL_ID=Qwen/Qwen3-VL-4B-Instruct` 即可对接。

<a id="context-8192"></a>
### 4. 16GB 单卡上，怎样确认长上下文真的可用？

只看启动参数容易漏掉两个问题：服务可能留不出一条长请求所需的 KV 缓存，客户端也可能悄悄截断输入。下面用同一张图做一次正常请求和一次超限请求。

本次归档实测在 Linux 服务端使用 [vLLM 0.14.1 的分块预填充](https://docs.vllm.ai/en/v0.14.1/configuration/optimization/)（历史实测版本；若使用更新版 vLLM 请核对对应参数），单条请求上限设为 8192，每次调度至多处理 2048 个 token。

```bash
MODEL_ID=qwen4b MAX_MODEL_LEN=8192 MAX_BATCHED_TOKENS=2048 GPU_MEMORY_UTILIZATION=0.72 \
  bash docs/projects/docqa_flagship/serve_vllm_single_gpu.sh Qwen/Qwen3-VL-4B-Instruct \
  --enable-chunked-prefill --mm-processor-kwargs '{"max_pixels":1638400}'
```

另开终端（确保已安装 `requirements-api.txt` 中的 `openai`）。服务监听回环地址，跨机器可用 SSH 端口转发，端口不同时传 `--port`。

```bash
python docs/chapter5/code/check_context.py --model qwen4b
```

[5060 Ti 实测记录](../experiments/single_gpu/extended/context.json)中，第一条请求包含 7442 个输入 token，模型返回 Q4 柱顶数字 `40` 并正常停止；第二条请求超过 8192，服务返回长度相关的 HTTP 400。若两条都返回 200，先核对分词器、实际服务上限和自动截断行为。

**遇到启动失败时先看日志。** 同一台机器上，按 0.70 显存比例、8192 批预算和默认图像预算启动，日志只剩 0.05 GiB KV 缓存（满长请求需 1.12 GiB）；联合调整上面三处参数后，缓存增至 2.28 GiB（约 16560 token）。

解码参数要按调用路径记录。

- 本地 `transformers_chat.py` 给 `generate` 传 `do_sample=False`。
- [API 客户端](./code/openai_compatible_client.py)发送 `temperature=0.0`，实际解码由服务端实现。若后端支持流式输出，设 `STREAM=1`。用第六章的 `sample_error.png` 只问报错码，实测 `MAX_TOKENS=32` 时拿到 `E_DB_CONNECT`，改成 1 时保留了 `E` 并以 1 退出。

## 四、实践时最常见的报错

先按现象粗分一层，再进下面的细项（与第二章“先输入/预处理/协议、再模型与提示”的链路排查互补）：

| 你看到的 | 优先怀疑 |
| --- | --- |
| 回答空白、极短、或明显复读模板 | `apply_chat_template`、消息结构、`processor` 是否吃到图 |
| HTTP 400/422、或服务端报缺图/格式错 | `image_url` / `data:` URL、字段名、多模态 schema |
| 显存溢出、进程被 kill | 分辨率、`max_new_tokens`、模型体量与量化 |

### 1. 模型能加载，但回答空白或很奇怪

优先检查：

- 是否用了正确的对话模板（Chat Template）
- 图像是否真的传给了 processor
- 输入消息里的 `type` 字段是否符合模型要求

### 2. 接口调用成功，但服务端说图像格式不对

优先检查：

- 是不是把本地路径直接当 URL 发了
- data URL 是否包含 MIME 类型前缀
- 服务端是否真的支持多模态消息

### 3. 显存不够

可以从这些方向降低压力：

- 更换小参数模型
- 量化部署
- 降低输入图像分辨率
- 减少 `max_new_tokens`

## 五、基础实践：完成一次有图像证据的问答

选择一张自己能核对内容的真实图片（仓库示例图适合跑通链路与基础核对，复杂内容判断建议用自有图片），使用前面任一条路线完成调用。

1. 先写下一个有明确图像依据的问题，以及你从原图读出的答案。
2. 运行脚本，保存图片路径、问题、模型名、实际输出和调用配置。
3. 对照原图，标记回答中哪些内容有证据、哪些内容错误或无法确认。接口返回成功和答案正确要分别判断。

## 六、受控比较：只改变问题的表达

沿用第五节的图片与问题，保持要询问的事实不变，把问题改写得更明确。例如，将“金额是多少？”改为“票据的总金额是多少？请不要把小计或税额当作总金额”。选择与你的图片相符的表述，不在提示词中泄露答案。

保持模型、图片、预处理和可设置的生成参数一致，只改变提示词。保留两组原始输出，并按同一标准检查目标事实是否正确、是否夹带无依据的内容。若要观察输出波动，可在各组内重复相同请求并记录每次结果；服务端实现也可能造成输出波动。

| 条件 | 提示词 | 实际输出 | 图像证据与错误 |
| --- | --- | --- | --- |
| 原始提问 | 填第五节的问题 | 复用第五节的输出 | 对照原图填写 |
| 明确提问 | 填改写后的问题 | 同图改问，新增一次调用 | 使用相同判定标准 |

单张图上答得更好，不代表模型整体更强；对比本地推理与 API 效果时，也要确认两边用的是同一套权重、对话模板和采样参数。需要扩大样本时，按[第六章](../chapter6/第六章%20评测体系与工程选型.md)建立固定评测集。

### 图片进了请求，是否也进了模型

先用[六张小票](../projects/RECEIPT_LAB.md)中的 A1 和 B1 做**同问换图**，两次都开启新会话。只换图像，保持模型版本、提示词、解码参数和输出上限不变。

| 检查位置 | 做法 | 可以判断什么 |
| --- | --- | --- |
| API 客户端 | 设置 `SHOW_IMAGE_HASH=1`，在标准错误流比较两次 `image_sha256` | 实际提交的图片数据 URL 应不同。HTTP 200 只能说明请求成功 |
| 本地 [Transformers 处理器](https://huggingface.co/docs/transformers/main/en/chat_templating_multimodal) | 在 `transformers_chat.py` 调用 `generate` 前打印 `inputs.keys()`，若有 `pixel_values` 则比较两次张量内容 | 同尺寸输入可以形状相同，像素内容应有差异 |
| 模型输入记录 | 在[读图脚本](../projects/evidence_lab/read_pages.py)区分总长度 `prompt_tokens` 和图像占位数 `image_tokens` | [原始记录](../projects/evidence_lab/results/answers.jsonl)中 `pdf-ext-001` 单独给 `D7P1` 时有 736 个图像位置，空输入为 0。计数方式因模型而异 |

用 API 路线时，先按第三节配置好接口和 `IMAGE_PATH`。Bash 可用 `SHOW_IMAGE_HASH=1 python docs/chapter5/code/openai_compatible_client.py`，PowerShell 先设置 `$env:SHOW_IMAGE_HASH="1"` 再运行脚本。

如果有图和空输入的图像位置都为 0，先查图片路径、消息结构和处理器。若换图后两次回答相同，排除旧响应被重复显示，再用缺行的 A3 检查模型是否自行补算。

## 七、完成记录后的自查与可选扩展

对照第五、六节的记录逐项检查。

- 能否沿代码指出图片、问题分别在哪一步进入请求或 processor？
- 本地路线中，`apply_chat_template` 起什么作用，为什么生成后要裁掉输入部分？走 API 路线时，能否解释消息中的文本与 `image_url` 字段？
- 两组比较改变了什么、保持了什么？结论是否超出了当前样本支持的范围？

希望练习代码扩展时，可增加输出保存逻辑，将 `image_path / question / answer` 写入 JSONL，并关联模型与调用配置。之后再扩展到固定图片列表；第六章已有批量评测脚本，可先阅读再决定是否自己实现。

<details>
<summary>参考答案、常见报错与进阶改动</summary>

- **关键代码定位**：图片通过 `messages` 中的 `{"type": "image", "image": image_path}`（本地）或 `{"type": "image_url", ...}`（API）传入；`apply_chat_template` 负责插入模型专用 `<image>` 占位符与角色边界；生成后裁掉 `inputs.input_ids` 长度是为了只保留模型新增回复而不重复打印 prompt。
- **常见报错排查**：
  1. `OSError: [WinError 1314]`（Windows 无开发者模式建软链失败）：用 `huggingface_hub.snapshot_download(model_id, local_dir="output/models/...")` 落盘后再指向本地目录。
  2. `CUDA out of memory`：8GB 显卡改用 `Qwen/Qwen3-VL-2B-Instruct`（BF16 实测约 4.3 GiB）并调小 `MAX_NEW_TOKENS`。
- **进阶改动**：把环境变量 `MODEL_ID` 切换到 2B / 4B 或不同云端模型，对同一张 `sample_ui.png` 固定相同生成预算（本地脚本设 `MAX_NEW_TOKENS=128`，API 客户端设 `MAX_TOKENS=128`），对比回答准确率与耗时。

</details>

## 八、本章小结

本章把图片、问题、消息模板和模型输出连接成一次可检查的调用，再用受控比较观察提示词的影响。读懂请求与输出，比只看到命令成功更接近独立排错。

接下来可用第六章检查回答质量，或进入第七章把调用封装成交互界面。不同示例的消息构造应逐项核对，不能因都能返回文本就假定请求完全一致。

## 参考文献与扩展阅读

- Qwen Team，2025，[Qwen3-VL Technical Report](https://arxiv.org/abs/2511.21631)；Bai 等，2025，[Qwen2.5-VL Technical Report](https://arxiv.org/abs/2502.13923)（默认本地模型的动态分辨率、DeepStack 与视频时间定位）。
- Vaswani 等，2017，[Attention Is All You Need](https://arxiv.org/abs/1706.03762)（自回归生成与解码底座机制）。
- Frantar 等，2022，[GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323)；Lin 等，2023，[AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978)（后训练量化延伸阅读，部署前须单独核查视觉编码器兼容性）。
- **接口文档**：[Transformers 多模态模板](https://huggingface.co/docs/transformers/main/en/chat_templating_multimodal) 与 [OpenAI 图像输入指南](https://developers.openai.com/api/docs/guides/images-vision)。

## 章节跳转

- 上一篇：[第四章 数据、训练与微调](../chapter4/第四章%20数据、训练与微调.md)
- 下一篇：[第六章 评测体系与工程选型](../chapter6/第六章%20评测体系与工程选型.md)
- 配套代码：[code 目录](https://github.com/datawhalechina/start-mllm/tree/main/docs/chapter5/code)（仓库路径 `docs/chapter5/code`）
