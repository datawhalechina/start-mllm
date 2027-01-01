# 第九章 推理部署与 Serving

前面四章已经走通了模型推理、评测、Gradio Demo 与多模态 Agent；本章切到服务端视角，讨论一次多模态请求怎样被引擎处理、如何规划显存与吞吐，以及线上变慢或出错时如何定位。尚未调通模型时，可先完成[第五章](../chapter5/第五章%20动手跑通你的第一个%20VLM.md)。

> **交互式离线实验**：可在无 GPU 环境下直接打开 [serving_budget_lab.ipynb](./code/serving_budget_lab.ipynb)，动手估算 GQA KV Cache 显存、动态分辨率视觉 token 数以及串行/并发排队延迟。

## 一、把一次请求拆成可观察的阶段

Serving 指把模型推理组织成可供应用调用的服务。除模型计算外，还涉及请求接收、排队、输入校验、设备资源、结果传输与错误处理。使用远端 API 时，部分环节由服务商管理；自行部署时，这些职责需要由自己的服务承担。

```mermaid
flowchart LR
    A[上传图片与问题] --> B[校验与排队]
    B --> C[预处理与视觉编码]
    C --> D[处理输入前缀]
    D --> E[逐步生成文本]
    E --> F[传输与结果校验]
```

处理输入前缀通常称为 **prefill**，模型读取视觉与文本条件并建立相应缓存；后续逐 token 生成称为 **decode**。这是理解成本的分解方式，实际引擎可能并行、批处理或复用缓存，不能把图中阶段直接等同于某个实现的线程。

例如同一张票据离线能读出金额，在线却读错，应先比较收到的图片、缩放结果、模板和模型版本。若证据相同，再比较生成配置和输出差异。仅凭回答质量下降，无法确定是模型、链路还是输入分布变化。

## 二、选择调用方式与服务后端

本地库调用和远端接口调用是应用接入方式；推理引擎则是实现服务后端的一种选择。使用 OpenAI 兼容接口时，后面也可能运行着这些引擎，三者不是互斥的模型类型。

### 1. 直接用 `Transformers` 本地推理

优点：

- 最直观
- 方便学习模型输入输出结构
- 适合做单机实验和最小 Demo

局限：

- 并发能力一般
- 服务化能力需要自己补
- 大模型场景下资源利用不一定最好

### 2. 用 OpenAI 兼容接口调用服务

优点：

- 上层应用接入简单
- 方便和现有聊天框架、Agent 框架整合
- 可以替换底层服务而不大改业务代码

局限：

- 需要服务端正确支持多模态 content schema
- 不同服务实现细节可能略有差异

### 3. 自建后端时选择推理服务框架

下表列出三种推理引擎及统一监听 `8000` 端口的启动示例（SGLang 默认 `30000`、LMDeploy 默认 `23333`，故此处显式指定端口以便与下方验证命令对齐）。运行前请按对应引擎文档安装服务端依赖并核对模型兼容版本：

| 引擎 | 核心特点 | 多模态支持 | 统一监听 `:8000` 的启动命令示例 |
|---|---|---|---|
| **vLLM** | [PagedAttention](https://arxiv.org/abs/2309.06180)：分页管理 KV Cache（多卡可加 `--mm-encoder-tp-mode data`） | Qwen3-VL、Qwen2.5-VL、InternVL3.5、Gemma 3 等 | `vllm serve Qwen/Qwen3-VL-4B-Instruct --dtype bfloat16 --max-model-len 8192 --port 8000` |
| **SGLang** | [RadixAttention](https://arxiv.org/abs/2312.07104)：复用共享前缀的 KV Cache | Qwen3-VL、Qwen2.5-VL、LLaVA 等 | `python -m sglang.launch_server --model-path Qwen/Qwen3-VL-4B-Instruct --port 8000` |
| **LMDeploy** | [官方多模态部署文档](https://lmdeploy.readthedocs.io/en/latest/multi_modal/vl_pipeline.html)，按模型选择支持的后端 | 原生支持 Qwen-VL、InternVL 系列 | `lmdeploy serve api_server Qwen/Qwen3-VL-4B-Instruct --server-port 8000` |

这类方案适合模型较大、并发较高或需要统一管理多模型的场景。**选型建议**：先核对目标模型与多模态接口支持，再在相同硬件、输入图像、上下文长度和并发下测首 token 延迟、吞吐与峰值显存。PagedAttention、RadixAttention 与底层的 IO 感知精确注意力（[FlashAttention-2](https://arxiv.org/abs/2307.08691)）共同决定 KV Cache 与长上下文推理解码效率。

#### 从服务就绪到第一条有效回答

先确认端口与模型名，再发送一条有已知答案的图文请求（客户端需安装 `docs/chapter5/code/requirements-api.txt`；Windows PowerShell 请改用 `$env:KEY="VAL"` 设置环境变量）。冷启动的首条请求还可能触发算子编译，不能只凭 `/health` 返回 200 判断能否完成看图任务。

```bash
# 1. 确认引擎已暴露 OpenAI 兼容接口与模型名
curl http://127.0.0.1:8000/v1/models

# 2. 直接用第五章脚本发一条图文请求
OPENAI_BASE_URL=http://127.0.0.1:8000/v1 OPENAI_API_KEY=EMPTY \
MODEL_ID=Qwen/Qwen3-VL-4B-Instruct IMAGE_PATH=docs/chapter4/code/images/sample_receipt.png \
QUESTION="请只回答小票总金额。" MAX_TOKENS=32 \
python docs/chapter5/code/openai_compatible_client.py
```

示例图片由 `python docs/chapter4/code/create_placeholder_images.py` 生成，预期金额为 58.60。若用了 `--served-model-name`，`MODEL_ID` 也要改为同一别名。客户端对空回答和 `finish_reason=length` 返回非零退出码。

#### 16GB 实测与容量边界

[单卡启动脚本](../projects/docqa_flagship/serve_vllm_single_gpu.sh)在回环地址提供 vLLM 服务。多页裁剪会同时发送两张原页和一张局部图。第一次把图片数限制为 2，三道跨页题都返回 HTTP 400，改为 3 后才通过。遇到类似错误先数请求里的图片，增加显存预算解决不了图片数量上限。

[实测负载和原始记录](../projects/docqa_flagship/results/rtx5060ti_vllm/README.md#load)中，4B 从并发 4 提到 8，吞吐从 17.84 升到 19.87 请求/秒，P95 从 272.0 增到 409.8 ms。服务仅允许同时调度 4 条序列。练习时可先定一个 P95 目标，再选并发数。相同问题的热缓存结果无法预测长尾文档的速度。

#### 单卡 24GB 显存 OOM 时优先调这 3 个启动参数

| 参数（以 `vllm serve` 为例） | 作用 | 24GB 单卡保守起点 |
| --- | --- | --- |
| `--max-model-len` | 限制单请求最大上下文（含视觉 token），直接砍掉预分配 KV Cache | `8192`（文档长图按需再升） |
| `--gpu-memory-utilization` | 限制引擎占用显存比例，给桌面/系统留余量 | `0.85` |
| `--limit-mm-per-prompt` | 限制单条请求最多携带的图片数，防止多图请求撑爆视觉缓存 | `'{"image": 2}'` |

自建服务时，可先按第五章确认模型输入输出，再选择兼容引擎启动服务，然后把 `OPENAI_BASE_URL` 指向本地地址，直接接入前面第七章 Demo 与第八章 Agent。使用已有云端 API 的读者可以跳过自建后端，直接看下面的观测与排障方法。

## 三、资源与性能指标怎样解释

### 显存和输入预算

显存包含模型权重、视觉与语言计算的中间状态、KV Cache 和运行时开销。视觉 token 增多可能增加前缀处理与缓存成本；最终数量还受模型的缩放、切块和压缩策略影响。估算方法见 [基础篇 00](../foundation/00-环境命令行与Python项目基础.md)，不能只按模型名称中的参数量决定能否运行。

<a id="ssd-moe"></a>

### 一张图用到上百个专家，权重从哪里来？

在[第三章的 MoE 例子](../chapter3/第三章%20多模态生成架构.md#moe-activation)里，每个位置只选择少数几个专家。现在把一张小票送进服务。路由器决定每个位置用哪些专家，推理引擎还要决定**去哪里取权重、用 CPU 还是 GPU 计算、哪些权重留给下一批复用**。

以 [InferSSD 的专家调度](https://github.com/wici-ai/inferssd/blob/57813ccbcdc571afc5a6167a3a14c032330ece27/docs/architecture/overview.md)为例，沿着一次图像预填充看三个步骤。

1. **把需要同一专家的位置分组**。视觉编码器先产生一批视觉表示。它们进入语言模型后，同一层里选中了同一专家的多个位置可以共用一份权重。下一层即使专家编号相同，也要取那一层自己的参数。
2. **查找权重**。可用的显存或内存缓存命中时直接复用。未命中时，引擎根据索引定位 SSD 上的权重片段，读入缓冲区。读取可以和其他专家的计算重叠。预取能减少等待，提前读入的专家如果没被用到，也会消耗带宽和缓存空间。
3. **安排计算并合并结果**。CPU 可以处理内存中的权重。独显可让一部分专家常驻显存，支持共享内存的核显也能参与计算。最后按路由权重合并各位置的输出。日志里标成 SSD 来源的专家，仍由 CPU 或 GPU 计算。

下面是这张小票在第 0 层的实际分组。两条支路按权重来源区分，图中只统计路由专家。

```mermaid
flowchart TD
    A["255 个视觉位置<br/>每个选 8 个专家"] --> B["2,040 次选择<br/>按专家编号分组"]
    B --> C["内存命中 125 个<br/>1,411 次选择"]
    B --> D["SSD 读取 56 个<br/>629 次选择"]
    C --> E["CPU 或 GPU 计算<br/>按位置合并结果"]
    D --> E
```

如果看到 629 就按 629 份完整权重估算读盘量，会把同一批里的复用漏掉。试着换到第 19 层，再看[全部 40 层的离线复算](../projects/moe_serving/README.md)。

```bash
python docs/projects/moe_serving/replay.py --layer 19
```

预填充一次可处理多个位置，生成阶段的单条序列通常每步只增加一个位置。此时一份缺失权重如果没能及时读完，就可能拉长相邻输出之间的间隔。遇到卡顿，分开记录图像编码、预填充与生成阶段的耗时，再查同阶段的缓存命中、读取字节和等待 I/O 的时间。并行的读盘与计算耗时不能直接相加。

做对照时，固定同一模型文件、视觉投影、图片、提示模板、上下文和并发，只改变专家缓存预算。分别测首次请求、重复图片、换新图片，并交换两组运行顺序。重复图片还可能复用输入前缀。专家缓存保存的是模型权重，判断它是否生效要看逐层记录。若全驻留时无法加载，记录失败阶段，改比两档能运行的预算。详见 [Extra04 的容量估算](../Extra-Chapter/Extra04-主流开源VLM单卡部署与微调配方.md#moe-budget)。

**自己动手验证**　按 [InferSSD 启动教程](../projects/moe_serving/START.md)用 2B 做同图与换图对照，看看[实际重算了多少位置](../projects/moe_serving/RUNS.md)。再选做 35B 单次图文事件核对。如果只想分析路由，可直接打开[四批预填充实验](../projects/moe_serving/PREFILL.md)，找出按需字节为零、仍用到预取权重的层。

**读一次配对实验**　[RTX 5060 Ti 的 64 次图文请求](../projects/moe_serving/cuda_lab/README.md)中，首图开启预读后，引擎按需读取量的配对降幅中位数为 25.45%，同期进程读取量却增加了 3.42%。先解释这两个计数器分别覆盖什么，再看换图时的总耗时，以及生成阶段单独开关预读的结果。

### 延迟、吞吐和并发

| 指标 | 含义 | 比较时需要固定或说明 |
| --- | --- | --- |
| 端到端延迟 | 从请求发起到结果接收完成的时间 | 是否包含上传、排队和后处理 |
| 首 token 延迟（TTFT） | 从约定起点到第一个输出 token 可见的时间 | 客户端或服务端计时；是否流式输出 |
| 生成速度 | decode 阶段单位时间生成的 token 数 | token 计数方式、首 token 是否计入 |
| 吞吐 | 单位时间完成的请求数或 token 数 | 两者不能混用，需说明负载与统计窗口 |
| 并发 | 同时在处理或等待的请求数量 | 排队与执行的统计范围 |

以一组教学计时示例说明口径差异：请求发出后 0.8 秒收到首 token，2.8 秒收到第 40 个也是最后一个 token。端到端延迟为 2.8 秒，TTFT 为 0.8 秒；由于第 1 个 token 已计入 TTFT，剩余 39 个 token 共耗时 `2.8 - 0.8 = 2.0` 秒，因此 decode 平均速度为 `39 / 2.0 = 19.5 token/s`。若用 `40 / 2.8`，得到的是包含首 token 等待的端到端平均速率，比较时需固定同一口径。

增加并发可能提高总吞吐，也可能增加排队和单次请求延迟。平均值会掩盖少数慢请求，因此还要看延迟分布，例如 p95 表示 95% 请求延迟不超过的值。压测请求数太少时 p95 波动很大，线上容量评估需要足够多的样本。

## 四、输入协议与错误处理

应用需明确每个字段的含义：图像通过 URL 还是 base64 传递，文本与图片怎样排序，模型名与 chat template 是否匹配，以及返回值是自由文本还是待解析字段。HTTP 成功只说明请求层成功，非空回答也不等于任务完成。

| 现象 | 优先检查 | 后续处理 |
| --- | --- | --- |
| 图片无法解码、字段被拒绝 | 路径、文件内容、消息结构和服务支持范围 | 修正输入后再请求 |
| 超时或限流 | 上传、排队、服务负载和接口配额 | 按服务约定限制重试与等待 |
| JSON 无法解析或字段缺失 | 输出约定与实际返回 | 保留原始输出，标记失败或人工复核 |
| 回答完整但事实错误 | 原图证据、预处理、任务与模型适配 | 纳入第六章的内容评测 |

超时不一定表示服务端没有执行。重试可能产生重复调用与费用；涉及工具写操作时，还需要独立处理重复执行。教学 Demo 只做了基础异常捕获，上线前还需补齐超时、重试与幂等恢复机制。

## 五、怎样用日志定位问题

先给请求分配标识，再把输入版本、处理配置和结果关联起来。下面是一组用途明确的字段：

| 字段 | 排查用途 |
| --- | --- |
| request_id、样本 id | 把应用日志与评测记录对应起来 |
| 模型与配置版本 | 判断权重、模板或生成参数是否变化 |
| 图片摘要、处理后尺寸、切块信息 | 检查是否丢失内容或改变输入规模 |
| 各阶段耗时、状态和错误类型 | 区分上传、排队、推理和解析问题 |
| 脱敏留存的输入与输出记录 | 回放具体失败案例 |

一条可直接落地的结构化推理日志（JSONL 单行）大致长这样：

```json
{
  "request_id": "req-20261207-001",
  "model_id": "Qwen/Qwen3-VL-4B-Instruct",
  "image_sha256": "8f3a...c21e",
  "image_size": [1280, 720],
  "prompt_tokens": 642,
  "completion_tokens": 48,
  "ttft_ms": 420,
  "total_ms": 1850,
  "status": "ok",
  "error_type": null
}
```

日志无需默认复制全部用户图片和问题。根据复现需要保存必要内容，避免记录密钥；涉及个人或业务数据时明确访问范围与保留期限。仅记录文件名也可能不足以区分图片版本，可以关联内容摘要或脱敏记录。

只看客户端总耗时，没法拆出服务端视觉编码花了多久。远端 API 没有提供阶段指标时，应标为不可观测，不用估计值填充日志。第六章脚本记录请求结果和总耗时；排队、视觉编码等阶段耗时需要服务端额外记录。

## 六、从单模型到路由

首次使用可以直接接已有 API，也可以在本地运行模型。需要让多个应用共享后端时，再考虑服务封装；需要交互界面时接第七章 Demo。按现有设备与接口条件选择接入方式即可。

只有在任务差异确实需要时，再引入模型路由。例如文档抽取和自然图像描述可能使用不同模型；路由本身也会误判，应保留所选后端与原因。统一接口可以降低应用修改成本，但不同后端的图像预算、工具调用和输出行为仍需分别验证。

## 七、把一次失败接回离线评测

假设票据总金额在原图可见，但应用把图片缩得很小。可以沿以下证据解释问题：原图和离线配置能保留数字；在线预处理后的数字已模糊；同一模型在这两种输入上的输出不同。这支持“预处理影响结果”的判断，但仍需更多同类样本判断影响范围。

修正后，将该样本及预处理配置加入固定对照，检查是否恢复字段正确性，以及是否增加耗时与成本。第六章负责质量判定，第五章提供调用入口，第七章提供用户界面；本章把它们关联到同一请求和配置记录。

### 先手算一次再压测

四次请求共用 2 秒，成功耗时分别为 100、200、900 毫秒，另一次超时。本仓库用成功请求数除以整段墙钟时间，得到 `1.5 QPS`，错误率 `25%`。成功请求按最近秩法取第 `ceil(0.95 × 3) = 3` 项，P95 为 900 毫秒。**若四次全失败，QPS 为 0，P50 和 P95 都为 `null`**，命令以非零状态结束。部分失败也要中断时加 `--fail-on-error`。

```bash
python docs/projects/docqa_flagship/benchmark_vllm_load.py --mock --num-requests 8 --warmup 2 --concurrency 2
```

预热不进统计，`mock` 只检查管线。脚本计时覆盖整次非流式请求，不能从它还原首 token 时间。需要 TTFT、逐 token 延迟或到达率控制时，对照 [vLLM bench serve](https://docs.vllm.ai/en/stable/cli/bench/serve/) 的指标定义与负载参数，保留相同输入再测。

### 用单请求的状态量估算并发下限

[混合缓存实测](../projects/evidence_lab/README.md#cache)给出单条 8192 token 序列的逻辑状态量 105.84375 MiB。假设 8 条同长请求的缓存独立且精度与布局相同，合计为 846.75 MiB。把长度减半时，只有随位置增长的部分减半。

这只是容量规划的一项。迁移到服务框架还需记录缓存块大小、前缀共享、实际活跃序列数和预留比例。比较首 token 延迟时另记图像读取、预处理和视觉编码耗时，否则可能把一个[卷积内核的耗时](../projects/evidence_lab/README.md#patch)归到排队上。

用[回环 HTTP 实验](../projects/evidence_lab/INFERENCE.md#http)定位排队。在推理线程数固定为 1 时，随机减半组从 1 个客户端增加到 4 个，吞吐从 0.959 变为 0.951 请求/秒，排队中位数却从 0.1 ms 增至 3014.2 ms。比较服务实现之前，先说明客户端并发、模型批量和排队策略。

## 八、章末练习

本节练习调用方式的选择、输入处理与日志设计，用于定位线上请求与离线评测的差异。

**接回第三章**　能估算普通 KV 缓存后，再回[专家路由问题](../chapter3/第三章%20多模态生成架构.md#moe-activation)，区分路由次数和实际读取字节。

<a id="backend-check"></a>
### 发图前把四件事分开

客户端构造请求，协议约定输入输出，后端执行推理，权重决定加载哪个模型。先按下表核对每一列，再看吞吐。表中限制只针对随书示例。

| 调用入口 | 协议与后端 | `MODEL_ID` 从哪里来 | 图片与生成预算 |
| --- | --- | --- | --- |
| [第五章本地脚本](../chapter5/code/transformers_chat.py) | 进程内 Transformers | 模型仓库 ID 或实际权重目录 | 单图，`MAX_NEW_TOKENS` 默认 256 |
| [随书 HTTP 服务](../projects/docqa_flagship/serve_transformers_http.py) | Chat Completions → Transformers | 与启动时 `--model` 相同，用 `GET /health` 核对 | 每个请求体最多 32 MiB，只收内嵌图片，`max_tokens` 为 1～256，非流式、温度 0 |
| [单卡 vLLM 脚本](../projects/docqa_flagship/serve_vllm_single_gpu.sh) | Chat Completions → vLLM | `/v1/models` 返回的服务名，默认 `qwen3vl`，可指定 `qwen4b` | 该脚本最多 3 张图，输入和生成共享上下文预算 |

例题。把 512 个输出 token 的双图请求转到第二行服务，先把输出上限降到 256 以内。即使接口路径相同，换服务后仍需核对别名和图片预算。用[同页改一处的对照](../Extra-Chapter/Extra02-多图输入与比较专题.md#paired-screens)测试顺序。

### 必做（约 15 分钟）

1. 同一份 Transformers 权重既能直接调用，也能通过 HTTP 服务访问。比较两条路径的调试开销，再解释换成 vLLM 后哪些并发特性需要重新实测。
2. 处理长截图时，哪些任务适合整图缩放，哪些任务需要保留更高的局部清晰度？（可结合 [Extra03](../Extra-Chapter/Extra03-长图处理与切块策略专题.md) 思考）

### 进阶（约 30 分钟）

1. 设计一个最小日志字段集合，用于排查多模态请求问题（至少包含：时间、模型、图片标识、问题摘要、耗时、错误码）。

### 挑战（1 小时左右）

1. 为你准备做的 Demo 画一个简单服务链路图，并标出“最可能放大第六章离线结论偏差的两个环节”（常见是预处理与协议）。

<details>
<summary>参考答案、常见报错与进阶改动</summary>

- **比较具体的推理实现**。第五章的 Transformers `generate` 逐次处理请求，方便调试前向和 LoRA。[回环 HTTP 服务](../projects/evidence_lab/INFERENCE.md#http)提供兼容接口，单推理线程仍会排队。Linux 上的 [vLLM 0.14.1 实验](../projects/docqa_flagship/results/rtx5060ti_vllm/README.md#load)测了多并发调度。OpenAI 兼容描述的是请求与响应格式。新版 [Transformers 也提供连续批处理](https://huggingface.co/docs/transformers/continuous_batching)，需要核对具体版本和模型支持，再用同一负载比较。
- **常见报错排查**：
  1. 8GB 显卡高分图叠加长上下文出现显存溢出与尾延迟飙升：按分辨率路由，仅对低置信度或极小字区域触发局部裁剪。
  2. 线上准确率低于离线评测：优先核查两边的图片缩放上限、JPEG 压缩质量与 `temperature` 采样设置是否一致。
- **进阶改动**：用 [benchmark_vllm_load.py](../projects/docqa_flagship/benchmark_vllm_load.py) 分别在并发 `1 / 4 / 8` 下采集 QPS、错误率与 P95，画出吞吐-延迟拐点。

</details>

## 参考文献与部署文档

- Kwon 等，2023，[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)（vLLM 分页 KV cache 管理）。
- Zheng 等，2023，[SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104)（RadixAttention 前缀缓存复用）。
- Dao，2023，[FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691)（长上下文注意力加速算子）。
- **官方实现文档**：[vLLM 多模态输入](https://docs.vllm.ai/en/stable/features/multimodal_inputs/)、[SGLang 视觉接口](https://docs.sglang.io/docs/basic_usage/openai_api_vision)、[LMDeploy Qwen2.5-VL 部署](https://lmdeploy.readthedocs.io/en/latest/multi_modal/qwen2_5_vl.html)。

## 章节跳转

- 上一篇：[第八章 从单模态 Agent 到多模态 Agent](../chapter8/第八章%20从单模态%20Agent%20到多模态%20Agent.md)
- 下一篇：[第十章 学习路线与开源项目实战建议](../chapter10/第十章%20学习路线与开源项目实战建议.md)
- 延伸专题：[Extra03 长图处理与切块策略专题](../Extra-Chapter/Extra03-长图处理与切块策略专题.md)
