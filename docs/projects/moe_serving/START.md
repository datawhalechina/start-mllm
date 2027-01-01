# 在 Windows 启动 InferSSD，读出第一张小票

目标是让本机的图文服务抄出 `TOTAL CNY` 后面的金额，并能判断一次请求有没有进入专家调度。先按你的目标选一条路线。

| 想做什么 | 需要准备 | 跟着做 |
| --- | --- | --- |
| 看懂专家路由 | Python 3.10+ 或离线 HTML | 直接做[入门](./README.md)和[四批预填充](./PREFILL.md)，不下载引擎或模型 |
| 跑通第一张图 | Windows x64，Vulkan 驱动，Python 3.10+，2B 权重和投影共约 1.79 GiB | 第 1～3 步。可选第 4 步，复用第五章客户端 |
| 采集 MoE 事件 | 同一套运行时，本地 SSD，35B 分片和投影另需 33.61 GiB | 第 1 步后可直接跳到[第 5 步](#start-moe) |

<a id="before-download"></a>
## 下载前先练一次判定

在仓库根目录回放现成记录。只需要 Python 标准库。

```bash
python docs/projects/moe_serving/replay.py
python docs/projects/moe_serving/prefill.py
python docs/projects/moe_serving/cuda_lab/report.py
```

第 0 层有 255 个视觉位置，每个选 8 个专家，共 2040 次选择。同一专家可以被多次选中，选择次数不能直接换算成磁盘读取量。第二条按四批预填充分别统计，第三条只复算已有的 CUDA 记录。

**小测。** 两次请求都答对金额，哪一次还有证据表明新发生了专家预填充？下面用两段构造记录练习[验收脚本](./check_server.py)的判断。保存为根目录下的 `try_events.py`，运行 `python try_events.py`。不会启动服务。

```python
from io import StringIO
from docs.projects.moe_serving.check_server import CheckError, mark, summarize_events

before = '{"v":1,"seq":0,"ev":"ssd.settings","values":{"expert.source":["demo"]}}\n'
graph = '{"v":1,"seq":1,"ev":"ssd.prefill.graph","requested_tokens":16}\n'
layer = '{"v":1,"seq":2,"ev":"ssd.prefill.layer","read_bytes":32}\n'
start = mark(StringIO(before))
for window in (graph + layer, graph):
    try:
        print(summarize_events(StringIO(window), start))
    except CheckError as error:
        print("证据不足", error)
```

<details>
<summary>核对两个请求窗口</summary>

第一段恰好新增一个 graph，`requested_tokens=16`，有一条 layer，读取 32 字节。截断后的第二段缺 layer。把 `seq` 从 2 改成 4 再跑，第一段也会被拒绝。真实采集只算请求开始后新增的事件，启动时已有的记录不能抵数。

</details>

只想读懂路由，到这里就可以停。只要一张图的回答，完成下面第 3 步即可。要验证 35B 专家调度，再按第 5 步或 [Linux CUDA 路线](./cuda_lab/README.md#reproduce-cuda)操作。

使用 Linux 和 NVIDIA 显卡时，可直接转到 [RTX 5060 Ti 的 CUDA 启动与采集步骤](./cuda_lab/README.md#reproduce-cuda)。下文保留 Windows 指令。

**用两个新的 PowerShell 窗口**，都先进入 Start-MLLM 仓库根目录。终端 A 准备文件、运行服务，终端 B 发请求。以下使用 Windows 自带的 `curl.exe` 和 PowerShell 5.1 或 7。先确认 `python --version` 可用。下载和日志放在被 Git 忽略的 `output/inferssd-lab`，额外留出解压、日志和系统运行空间。下载前请阅读各模型仓库的许可条款。

实测机为 Windows 11、i7-1185G7、32 GiB 内存、Iris Xe 核显和 NVMe SSD。用同一份 Vulkan 包，显式指定 `-ngl 0` 和 `--no-mmproj-offload`，不需要独显。其他平台请按[上游安装指引](https://github.com/wici-ai/inferssd/blob/8d39d2187cab37b096b5cbf04e35bdde6742867f/docs/getting-started/quickstart.md)选择二进制。下面的路径和启动命令仅在 Windows 验证。

## 1　在终端 A 准备固定版本的原生服务

使用 [InferSSD 261229.900](https://github.com/wici-ai/inferssd/releases/tag/261229.900) 里的 `bin\inferssd-server.exe`。下方函数先核对已有文件，缺文件时才下载。中断后可以重跑，完成并校验 SHA-256 后才将 `.part` 改成正式文件名。若换了终端 A，请重新运行整段，恢复变量和函数。

```powershell
$lab = Join-Path (Get-Location) 'output\inferssd-lab'
$name = 'inferssd-261229.900-windows-x64-vulkan'
$server = Join-Path $lab "runtime\$name\bin\inferssd-server.exe"
$zip = Join-Path $lab "$name.zip"

function Get-InferLabFile([string]$Url, [string]$File, [string]$Sha256) {
    New-Item -ItemType Directory -Path (Split-Path $File -Parent) -Force -ErrorAction Stop | Out-Null
    $path = $File
    if (-not (Test-Path -LiteralPath $File -PathType Leaf)) {
        $path = "$File.part"
        curl.exe -fL --retry 2 -C - -o $path $Url
        if ($LASTEXITCODE -ne 0) { throw "Download failed: $path" }
    }
    if ((Get-FileHash -LiteralPath $path -Algorithm SHA256 -ErrorAction Stop).Hash -ne $Sha256) {
        throw "SHA256 mismatch: $path"
    }
    if ($path -ne $File) { Move-Item -LiteralPath $path -Destination $File -ErrorAction Stop }
}

$release = 'https://github.com/wici-ai/inferssd/releases/download/261229.900'
Get-InferLabFile "$release/$name.zip" $zip '8d91e7920fa5ad33c9a7ffc818524ed5a92d0cbee08d6c1a37c40bf745eed3df'
if (-not (Test-Path -LiteralPath $server -PathType Leaf)) {
    Expand-Archive -LiteralPath $zip -DestinationPath (Join-Path $lab 'runtime') -ErrorAction Stop
}
& $server --version
```

应看到 `InferSSD (8d39d218)`。保持解压目录完整，程序需要同目录的运行库。可以用 `& $server --help` 检查 `--mmproj` 和 `--ssd-telemetry`。本页全部参数都传给这个原生程序，其他版本或 `inferssd serve` 包装命令请单独检查帮助。

## 2　终端 A 启动 Qwen3-VL-2B

在[同一版模型仓库](https://huggingface.co/unsloth/Qwen3-VL-2B-Instruct-GGUF/tree/8dcb98e52a1d1d02dce9249e5ab15bae8121c666)取两份文件。`-m` 指向语言模型，`--mmproj` 指向视觉编码和投影所需的 GGUF。已有文件可将 `$weights` 换成它们的目录，保留校验步骤。

```powershell
$repo = 'https://huggingface.co/unsloth/Qwen3-VL-2B-Instruct-GGUF/resolve/8dcb98e52a1d1d02dce9249e5ab15bae8121c666'
$weights = Join-Path $lab '2b'
$file = 'Qwen3-VL-2B-Instruct-Q4_K_M.gguf'
$model = Join-Path $weights $file
$proj = Join-Path $weights 'mmproj-F16.gguf'
Get-InferLabFile "$repo/$file" $model '858fcf2a39dc73b26dd86592cb0a5f949b59d1edb365d1dea98e46b02e955e56'
Get-InferLabFile "$repo/mmproj-F16.gguf" $proj 'cd5a851d3928697fa1bd76d459d2cc409b6cf40c9d9682b2f5c8e7c6a9f9630f'

& $server -m $model --mmproj $proj --host 127.0.0.1 --port 18961 --no-webui --no-warmup -c 4096 -np 1 -ngl 0 -t 4 --timeout 300 --no-mmproj-offload
```

看到 `server is listening on http://127.0.0.1:18961` 后保持窗口打开。`-c 4096` 指上下文长度，`-np 1` 只设一个并发槽位，`-t 4` 指定生成线程数。`--no-webui` 关闭网页界面。这里没有配置鉴权，保持本机回环地址，勿暴露到局域网或公网。

## 3　终端 B 先探活，再送图

```powershell
python docs/projects/moe_serving/check_server.py --check-only --wait 90
python docs/projects/moe_serving/check_server.py
$LASTEXITCODE
```

第一条会依次检查三项。遇到服务尚未启动或加载中返回的 HTTP 503，会在等待时间内重试健康检查。

| 地址（相对于 `http://127.0.0.1:18961`） | 通过条件 | 能排除什么问题 |
| --- | --- | --- |
| `/health` | `status` 为 `ok` | 端口未通、模型尚未就绪 |
| `/props` | `modalities.vision` 为 `true` | 只启用了文本服务 |
| `/v1/models` | 返回一个非空的模型 ID | 客户端猜错模型名 |

第二条用[仓库的合成小票](../RECEIPT_LAB.md) A1，发送 PNG 和“请只回答小票总金额。”到 `/v1/chat/completions`。无需 API 密钥、OpenAI SDK 或真实票据。只使用 Python 标准库，直接连接 `127.0.0.1`。看到 `"answer": "58.60"`、`"finish_reason": "stop"`、`"ok": true` 且退出码为 0，才算本题通过。HTTP 200 本身不足以保证抄对金额。

输出每行是一个 JSON 对象。`first_text_s` 从发起 HTTP 请求算到收到首个非空正文片段，跳过角色、思考和空白。`elapsed_s` 算到流的 `[DONE]`。两项均不含绘图、编码请求体和服务启动时间。如果服务将答案合在一个片段里，它们可以几乎相同。无法据此恢复逐 token 间隔。

<a id="repeat-images"></a>

### 换图再换回来

先在终端 A 按 `Ctrl+C` 等服务退出，重跑第 2 步最后一行。服务就绪后，在终端 B **只运行第一条**。再重启一次服务，运行第二条。

```powershell
python docs/projects/moe_serving/check_server.py --sequence AABA
python docs/projects/moe_serving/check_server.py --sequence BBAB
```

A 是两件商品，期望 `58.60`。B 是三件，期望 `87.90`。两轮都固定问题、采样温度 0、输出上限 32 和单并发。对照终端 A 的 `image slice encoded` 和 `prompt eval time` 行，看哪些请求重做了图像编码、哪些只处理了 1 个位置。[实测记录](./RUNS.md)中两轮都复用了旧前缀。2B 是稠密模型，即便重复图快了很多，也无法用它测出 MoE 专家缓存的收益。

## 4　可选，用第五章的 OpenAI 客户端再跑一次

保持 2B 服务运行。在一个新的终端 B 安装可选依赖，直接调用虚拟环境的解释器。`EMPTY` 是本地 SDK 占位值。示例只在当前终端设置环境变量，实验后关闭该终端。根地址包含 `/v1`，模型 ID 取自刚启动的服务。

```powershell
python -m venv output/inferssd-lab/venv
$py = '.\output\inferssd-lab\venv\Scripts\python.exe'
& $py -m pip install openai==2.54.0 python-dotenv==1.2.5
& $py docs/chapter4/code/create_placeholder_images.py --output-dir output/inferssd-lab/images
$env:OPENAI_BASE_URL='http://127.0.0.1:18961/v1'
$env:OPENAI_API_KEY='EMPTY'
$env:NO_PROXY='127.0.0.1,localhost'
$env:MODEL_ID=(Invoke-RestMethod "$env:OPENAI_BASE_URL/models" -TimeoutSec 5).data[0].id
$env:STREAM='1'
$env:MAX_TOKENS='32'
$env:IMAGE_PATH='output/inferssd-lab/images/sample_receipt.png'
$env:QUESTION='请只回答小票总金额。'
& $py docs/chapter5/code/openai_compatible_client.py
```

预期看到 `58.60`。对照[第五章](../../chapter5/第五章%20动手跑通你的第一个%20VLM.md)看图片如何封装进 `image_url`。到这里已经可以停止服务。只有想观察专家调度时才需要下一步。

<a id="start-moe"></a>

## 5　进阶，在 Qwen4-35B-A3B 上确认专家调度

如果 2B 正在运行，先在终端 A 按 `Ctrl+C`。确认手头有足够的本地 SSD 空间和可用内存。`35B-A3B` 的稀疏激活并不会把下载量缩到 3B。先看 [Extra04 的内存预算](../../Extra-Chapter/Extra04-主流开源VLM单卡部署与微调配方.md#moe-budget)。设备资源紧张时可跳过下载，直接使用[离线数据](./PREFILL.md)。

### 5.1　终端 A 校验两片 GGUF 和另一份投影

第 1 步的函数仍然可用。两片来自[同一个量化目录](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-Q4_K_M)，投影来自[同一版本的仓库根目录](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda)。**两个模型的投影同名，内容不同**。请分别存入 `2b` 和 `35b`。

```powershell
$repo35 = 'https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda'
$big = Join-Path $lab '35b'
$file1 = 'Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
$file2 = 'Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf'
$model35 = Join-Path $big $file1
$proj35 = Join-Path $big 'mmproj-F16.gguf'
Get-InferLabFile "$repo35/UD-Q4_K_M/$file1" $model35 'd37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433'
Get-InferLabFile "$repo35/UD-Q4_K_M/$file2" (Join-Path $big $file2) '419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4'
Get-InferLabFile "$repo35/mmproj-F16.gguf" $proj35 '3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6'
```

只传第一片。`--ssd-model-facts` 读取 GGUF 元数据、枚举分片，然后退出。下面同时检查架构、运行层数、每层专家数和每位置选择数，不启动推理。

```powershell
$facts = & $server --ssd-model-facts $model35 | ConvertFrom-Json
if ($LASTEXITCODE -ne 0 -or $facts.architecture -ne 'qwen4exp' -or
    $facts.files.Count -ne 2 -or $facts.layers -ne 40 -or
    $facts.metadata.'qwen4exp.expert_count' -ne 256 -or
    $facts.metadata.'qwen4exp.expert_used_count' -ne 8) { throw 'Unexpected GGUF layout' }
$facts | Select-Object architecture, layers, files
```

应得到 `qwen4exp`、`40` 和两条文件路径。不要把原始 `block_count=41` 直接当作本次运行层数。这次没有启用 MTP，载入日志提示跳过了末尾的 NextN 块。

### 5.2　终端 A 把分片交给专家调度器

直接使用原生程序时，单独传 `-m` 和 `--mmproj` 可能已经能看到 `vision=true`，而 `ssd.settings` 中的 `expert.source` 仍为空。参照上游[启动器的分片选择](https://github.com/wici-ai/inferssd/blob/8d39d2187cab37b096b5cbf04e35bdde6742867f/framework/src/inferssd/launch/typed.py#L770-L786)和[配置文件格式](https://github.com/wici-ai/inferssd/blob/8d39d2187cab37b096b5cbf04e35bdde6742867f/docs/reference/configuration.md)，显式写入两个分片路径。用 JSON 序列化路径，避免 Windows 反斜杠转义错误。

```powershell
$run = Join-Path $lab ([guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $run -ErrorAction Stop | Out-Null
$settings = Join-Path $run 'settings.txt'
$events = Join-Path $run 'events.jsonl'
$paths = ConvertTo-Json -InputObject @($facts.files) -Compress
$lines = @('inferssd-settings 1', "expert.source = $paths")
[IO.File]::WriteAllLines($settings, $lines, [Text.UTF8Encoding]::new($false))
Write-Host "Events: $events"

& $server -m $model35 --mmproj $proj35 --host 127.0.0.1 --port 18961 --no-webui --no-warmup -c 4096 -np 1 -ngl 0 -t 4 --timeout 300 --no-mmproj-offload --ssd-vram-budget 0 --ssd-host-budget-mib 10240 --ssd-host-headroom-mib 4096 --ssd-prefill-lookahead 1 --defer-experts --ssd-settings $settings --ssd-telemetry $events
```

- `--defer-experts` 延迟专家权重的映射驻留。`--ssd-settings` 给出来源。`--ssd-vram-budget 0` 让路由专家在 CPU 上计算。
- `--ssd-host-budget-mib 10240` 和 `--ssd-host-headroom-mib 4096` 给引擎提供进程内存预算和系统余量。它们是本次实验的设置，无法保证机器的总占用，更不能据此宣称 10 GiB 内存即可运行。
- `--ssd-prefill-lookahead 1` 打开预填充预读。开启选项不保证实际送达或降低延迟。`--ssd-telemetry` 要求新文件，每次启动都重跑本段生成独立目录。保留终端 A 打印的 `Events` 路径。

### 5.3　终端 B 验收第一次图文请求

确保只有本次实验使用这个服务。等服务就绪后，运行第一行，在提示处粘贴终端 A 中 `Events` 后面的完整路径（不加引号），再运行第二行。先别用其他客户端热身。

```powershell
$events = Read-Host 'events.jsonl path'
python docs/projects/moe_serving/check_server.py --events "$events" --wait 180 --timeout 300
```

检查金额和结束状态，再检查 `events` 对象。脚本会在请求前读到文件末尾，核对配置、版本和连续序号，仅对新增的[原生 JSONL v1 事件](https://github.com/wici-ai/inferssd/blob/8d39d2187cab37b096b5cbf04e35bdde6742867f/docs/reference/telemetry.md)计数。此处限定单请求、单槽位、单写入者，不靠时间猜请求归属。

| 字段 | 本机一次观测 | 怎样解释 |
| --- | ---: | --- |
| `seq_start` | 160 | 发图前已出现 160 条事件，启动期间也可能执行模型 |
| `requested_tokens` | 641 | 本次 `ssd.prefill.graph` 的请求位置数 |
| `prefill_layer_events` | 196 | 新增的 `ssd.prefill.layer` 条数。同一层可以出现多次 |
| `prefill_read_bytes` | 7,795,421,184 | 仅累加以上逐层事件的 `read_bytes`，不要再叠加 `ssd.place.layer` 中的字节数 |

本次验收要求恰好新增一次预填充图事件，且至少记录一条逐层事件。即使检查通过，日志末尾仍可能缺少部分完整记录。196 条是本次实测值，不是固定的验收门槛。

这是一次[实测样本](./RUNS.md)，允许设备、缓存和版本带来差异。读字节数可以为零，不能直接等同于 SSD 物理流量。若没有新增逐层事件，检查路径和是否复用了提示前缀，重启服务后只发一张图。`--sequence` 的换序练习与 `--events` 的单请求核对分开做。

[四批预填充练习](./PREFILL.md)用的是更早版本的另一批图和人类可读日志。它能展示专家来源和预取使用次数。新版 `events.jsonl` 的字段与之不同，不能交给 `prefill.py --verify-log`。如要研究预读收益，可仅切换 `--ssd-prefill-lookahead 0` 与 `1`，分别新建目录、重启、交换顺序并多轮采样。每轮保留输出正确性、首段正文时间和生效的配置。

## 6　停服与排错

回到终端 A 按 `Ctrl+C`，等待进程退出。用 `Get-NetTCPConnection -LocalPort 18961 -State Listen -ErrorAction SilentlyContinue` 检查，正常应无输出。日志和设置里可能有完整本机路径，对外分享前只摘录必要数值，勿上传模型文件。

| 现象 | 下一步 |
| --- | --- |
| 下载中断或 SHA-256 不符 | 核对固定版本、剩余空间和文件大小。若服务器拒绝续传或校验不符，移走对应的残缺文件，重新下载后再校验 |
| 找不到 DLL 或 Vulkan 初始化失败 | 保留 ZIP 目录结构，检查显卡驱动和运行库，参照[官方 Windows 包说明](https://github.com/wici-ai/inferssd/blob/8d39d2187cab37b096b5cbf04e35bdde6742867f/docs/getting-started/windows-package.md) |
| 端口占用、健康检查一直失败 | 查看终端 A 首个加载错误。换端口时同时改 `--port`、验收脚本的 `--port` 和 SDK 根地址，勿结束其他服务 |
| 健康但没视觉能力、HTTP 404 | 检查 `--mmproj` 对应哪个模型。`/health`、`/props` 在根路径，只有模型列表和补全接口带 `/v1` |
| 请求超时、内存紧张 | 首张图可能等待数十秒。查终端 A 是否仍有进展，必要时同时调大服务与客户端的 `--timeout`。内存不足先停服，换回 2B 或离线练习 |
| 输出 `ok=false` 或流中断 | 检查是否只输出两位小数、是否 `finish_reason=stop`、是否完整收到 `[DONE]`。记录原始回答，别把错题当作接口故障 |
| 事件文件存在或缺少新事件 | 重新运行第 5.2 步，确认新文件属于当前服务、分片非空，且未设置 `--ssd-no-layer-events` |
