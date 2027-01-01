# 5060 Ti 上让模型提前读专家，能省多久？

同一台机器，同一份 Qwen4-35B-A3B，分两次只改一个开关。第一次给小票抄金额，观察送图后等多久。第二次抄整张票，观察生成每个 token 花多久。两次的输入长度和输出要求不同，各自在相同任务内比较。

**在这台机器上，换图时值得优先试预填充预读。** 客户端耗时的配对降幅中位数为 11.70%。生成阶段单独开关预读，8 对中只有 5 对变快，换模型或工作负载时需要重测。

**先离线复算**　在 Start-MLLM 根目录用 Python 3.10+ 运行下面的命令。只读取两张随附的 CSV，无需显卡、网络或第三方包。

```bash
python docs/projects/moe_serving/cuda_lab/report.py
```

- [第一张表](./prefill.csv) 每行是一张图文请求。每对运行中先后开关预填充预读，共 8 对 × 2 次启动 × 3 张图。
- [第二张表](./decode.csv) 每次启动只发一张图，单独开关解码预读。保留 8 对共 16 条完整 JSON 回答。
- 第一次接触专家路由，可先做[手算练习](../README.md)或[早期四批记录的离线回放](../PREFILL.md)。准备自己跑时再看[Linux 复现步骤](#reproduce-cuda)。

## 1　先预测哪一次能省下最多时间

按 A → B → A 或 B → A → B 发送图片，A 是两件商品，B 是三件，目标金额分别为 `58.60` 和 `87.90`。每个进程启动后第一张图称“首图”。“换回”指第三次又发送第一张。首图需要准备最多权重，你预计它获益最大吗？

服务固定 `--ssd-prefetch-depth 64`，只改变 `--ssd-prefill-lookahead 0/1`。48 次均严格抄对金额、正常结束。每次都完整处理 641 个提示位置，其中 609 个视觉位置。关闭服务的 RAM 提示缓存，三次都重新编码了图像。可以对照 [2B 的前缀复用实验](../RUNS.md)。

| 位置 | 客户端总耗时中位数，关 → 开 | 配对耗时降幅中位数 | 配对降幅范围 | 提示处理时间降幅中位数 | 提示处理变快的对数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 首图 | 4,301 → 4,095 ms | 5.13% | 1.01%～8.76% | 3.20% | 5/8 |
| 换图 | 3,176 → 2,780.5 ms | 11.70% | 3.17%～16.02% | 13.49% | 8/8 |
| 换回 | 2,988 → 2,628 ms | 11.59% | 8.65%～13.59% | 12.25% | 8/8 |

每个位置分别配对，先逐对算 `100 × (1 − 开启耗时 / 关闭耗时)`，再取 8 个百分比的中位数。两列耗时各自的中位数只用于描述典型请求。负数表示变慢。例如第 2 对首图的服务端提示处理从 3,808.00 ms 变成 3,834.07 ms，虽然客户端总耗时从 4.155 s 降到 4.113 s，不能说每个阶段都加速了。

**这张卡实际承担了哪些工作？** 服务端记录 `offloaded 41/41 layers to GPU` 和 `CLIP using CUDA0 backend`。路由专家仍会跨设备调度。预填充 48 次请求共有 9,600,000 次路由，8,283,540 次交给 GPU。按[该版本的字段定义](https://github.com/wici-ai/inferssd/blob/57813ccbcdc571afc5a6167a3a14c032330ece27/engine/src/ssd/cpu-runtime.h#L1317-L1326)，关、开两组的 GPU 路由占比分别为 84.78% 和 87.80%。这项占比不能当作显卡利用率。

| 5060 Ti 上的观测 | 关 | 开 |
| --- | ---: | ---: |
| 首图提示处理速度中位数 | 163.29 token/s | 169.06 token/s |
| 换图提示处理速度中位数 | 217.91 token/s | 249.97 token/s |
| 换回提示处理速度中位数 | 228.68 token/s | 263.47 token/s |

用每条的 `prompt_n / (prompt_ms / 1000)` 计算。提示处理包括图像编码及视觉位置的语言模型计算，不能再叠加 `encode_ms` 和 `visual_ms`。16 个进程从创建到探活并查到模型的中位数为 7.776 s，未计入请求。请求期间整卡显存采样最大值 13,946 MiB。每 200 ms 采一次，包含其他常驻显存，可能漏掉更短的峰值。

### 少等了，盘就少读了吗？

| 位置 | 引擎按需 GiB，关 → 开 | 配对降幅 | Linux 进程读取 GiB，关 → 开 | 配对降幅 |
| --- | ---: | ---: | ---: | ---: |
| 首图 | 9.634 → 7.204 | 25.45% | 10.131 → 10.484 | **−3.42%** |
| 换图 | 7.221 → 5.129 | 28.85% | 7.354 → 7.094 | 3.08% |
| 换回 | 7.105 → 4.899 | 31.13% | 7.150 → 6.682 | 6.75% |

`demand_bytes` 只累加本次 `ssd.prefill.layer.read_bytes`。`process_read_bytes` 是[服务进程 /proc/PID/io 的 read_bytes](https://man7.org/linux/man-pages/man5/proc_pid_io.5.html)在整次请求前后的差，覆盖预读、按需和生成等阶段。后者也不能替代物理设备计数。首图的 8 对里，引擎按需读取都下降，进程读取却都增加了。预读有机会把读盘移到计算期间，也可能读到后来没用上的权重。

**复核一道减法。** 在 24 张开启预填充预读的请求中，日志合计送达 28,681 份，当层用到 22,111 份，当层未用 5,457 份，为什么还差 1,113 份？

<details>
<summary>展开跨批次的计数边界</summary>

全部差额出现在新批次的第 0 层，并且 `planned=0`。该版本[先交接前一批已发出的读取](https://github.com/wici-ai/inferssd/blob/57813ccbcdc571afc5a6167a3a14c032330ece27/engine/ggml/src/ggml-cpu/ssd/cpu-sink.cpp#L4636-L4661)，[只把目标层相符的条目交给当层](https://github.com/wici-ai/inferssd/blob/57813ccbcdc571afc5a6167a3a14c032330ece27/engine/ggml/src/ggml-cpu/ssd/cpu-sink.cpp#L4567-L4594)，随后[从这些条目统计 used 和 unused](https://github.com/wici-ai/inferssd/blob/57813ccbcdc571afc5a6167a3a14c032330ece27/engine/ggml/src/ggml-cpu/ssd/cpu-sink.cpp#L5149-L5166)。保留跨批差额，不能直接把它塞进未用或命中。旧练习中逐行成立的等式仅适用于那组记录。

这次每个金额请求的前五段依次有 24、512、97、4、4 个位置，各经过层 0～38。另有层 39 的 1 个位置。逐条计算 `Σ(n_tokens × 8)` 得 200,000 次路由。直接算 `641 × 40 × 8` 就把没有发生的工作也算进去了。

</details>

## 2　生成阶段的预读也能省下同样的时间吗？

金额回答的 `eval time` 只有 6 步，难以代表持续生成。第二个实验改为抄录整张票的店名、日期、商品、数量、单价、小计、税额和总价。要求只返回 JSON。每个进程只发一张图，固定 `--ssd-prefill-lookahead 1`，将解码预读 `--ssd-prefetch-depth` 从 0 切换到 64。这里的 64 是预测候选的深度上限，调度器会跳过缓存中已有的专家，也会判断是否值得提前发起读取。

16 次均为 696 个输入位置、76 个服务端生成计时步。8 对回答逐字相同，16/16 均正常结束，解析后的八个字段和独立参考值一致。数值字段按数值比较，金额短答则要求保留两位小数。

| 指标 | 关闭中位数 | 开启中位数 | 配对时间降幅中位数 | 变快的对数 |
| --- | ---: | ---: | ---: | ---: |
| 生成速度 | 28.93 token/s | 29.09 token/s | 见下行 | — |
| 每个生成步骤耗时 | 34.569 ms | 34.372 ms | 0.97% | 5/8 |
| 首个非空正文片段 | 4.498 s | 4.463 s | 0.98% | 4/8 |
| 整次请求 | 6.666 s | 6.658 s | 1.21% | 5/8 |

**这组数据不足以证明解码时有稳定收益。** `decode_ms / decode_n` 的配对降幅从 −39.05% 到 +11.64%。最慢的是第 3 对的开启组，76 步从 2,476.55 ms 增至 3,443.54 ms。该次提示处理也从 3,939.48 ms 增至 5,223.24 ms，显存采样峰值同为 13,894 MiB，主机专家缓存下限约从 3,112 MiB 变为 3,008 MiB。保留该对，现有证据无法单独定位变慢的原因。

从服务退出时的 `ssd_cpu_sink_prefetch` 汇总复核，开启组共发出 4,825 次，`ready=4,157`，`cancelled=668`，`hits=1,787`，关闭组发出 0 次。开启组整次请求的进程读取量中位数从 12.555 GiB 增至 13.226 GiB，8 对中有 7 对增加。命中不一定省下关键路径上的等待时间。这里能把进程汇总归到一张图，是因为解码实验每次重启只处理一条请求。上一节的三图实验不做这种归属。

## 3　控制了什么，还有什么没控制？

- 每个实验 8 对。奇数对先关后开，偶数对先开后关。每 4 对的首图顺序为 A、A、B、B。每个条件都启动新服务，正式采样前的试跑不计入。重启并未清空系统文件缓存。首图也不代表 SSD 完全冷启动。
- 同一对只改一个预读开关。固定 GGUF、视觉投影、单槽、上下文 4,096、推理和批处理各 4 线程、温度 0。金额与整票的输出上限分别为 32、160。逐层事件从发送请求前文件的末尾开始算，跳过载入时的记录。
- 两组均观测到 5,120 个显存专家槽位。主机缓存按系统可用内存动态调整，金额实验约 3.054～3.172 GiB，整票实验约 2.910～3.089 GiB。两张合成图、单机低并发，结论限于这个负载。这里没有测量全驻留相对卸载的净收益，也不与 Windows CPU 跨机相除。
- 客户端在推理机上通过本机回环发请求。耗时从发送 HTTP 请求到收到 `[DONE]`，不含绘图、序列化和服务载入。首段正文时间跳过角色、思考和空白。服务可以合并流式片段，`first_s` 不等于服务器逐 token 计时。

<a id="reproduce-cuda"></a>

## 4　在 Linux 复现

**实测环境**　2027-01-01，Ubuntu 24.04.5 LTS，Linux 7.0.0-43-generic，Python 3.12.3，Intel Core 3 100U，系统可见约 7.36 GiB 内存，BIWIN NV7200 1TB NVMe，ext4。GeForce RTX 5060 Ti，`nvidia-smi` 显示 16,311 MiB，驱动 595.99.02，CUDA 运行库 12.8.90，cuBLAS 12.8.5.5。使用机器上已有的 [InferSSD 261225.846](https://github.com/wici-ai/inferssd/releases/tag/261225.846) CUDA 构建，提交 `57813ccb`，GNU 13.3.0。原生服务可执行文件 SHA-256 为 `08df66e82fa5ae96c9beb1b16bdbeb73ebea1010ecf7639b0f3cafe7e4860982`。同源码重新编译的字节摘要可以不同。

本实验基于 Start-MLLM `f44419e`。预填充采集代码为 `757d890`，解码采集为 `fd5f996`。后者保留金额模式并复用同一流式客户端。试跑曾遇到普通 SSH 会话显示 `binding=unreadable` 和 `capacity_bytes=0`。即使开关为 1，也没有可用的 RAM 专家缓存。在这台机器上，改用带明确上限的用户级 scope 后才确认有送达和使用。另一轮试启动遇到刚释放的端口仍占用，采集器改为每次选择临时回环端口。

### 4.1　准备运行环境

以下命令在仓库根目录的 Bash 中执行。需要单张可独占测试的 NVIDIA GPU、`nvidia-smi`、systemd 用户会话和可用的 cgroup v2 内存控制器。无须修改系统全局配置。`MemoryMax=4G` 只作用于每次运行的独立进程组，[MemorySwapMax=0](https://www.freedesktop.org/software/systemd/man/latest/systemd.resource-control.html) 限定该组不能使用交换空间。显存、系统总内存和进程组限额分别记账。先确认 GPU 0 空闲，环境不足时只做离线复算。

准备和[Windows 教程第 5 步](../START.md#start-moe)完全相同的两片 Qwen4-35B-A3B UD-Q4_K_M 与匹配的 F16 投影，约 33.61 GiB。服务端使用 Linux CUDA 版。已有对应二进制可跳过编译。需要编译时参照[该提交的 NVIDIA 构建说明](https://github.com/wici-ai/inferssd/blob/57813ccbcdc571afc5a6167a3a14c032330ece27/docs/getting-started/quickstart.md#linux--nvidia)，以下为单独准备源码的命令。实测复用了现有构建。

```bash
mkdir -p output
git clone https://github.com/wici-ai/inferssd.git output/inferssd-source
git -C output/inferssd-source checkout --detach 57813ccbcdc571afc5a6167a3a14c032330ece27
(
  cd output/inferssd-source &&
  cmake --preset linux-cuda &&
  cmake --build build-linux-cuda --parallel 4 --target inferssd-server
)
find output/inferssd-source/build-linux-cuda -name inferssd-server -type f
```

将以下三个路径改为自己的路径。`M` 指第一片，第二片与它同目录。已装 CUDA 但 `ldd` 提示缺库时先确认该构建需要的运行库版本，确保驱动、CUDA 运行库和同构建的依赖库可以加载。本文的启动脚本不调用 Windows 包。

```bash
export ENGINE=/path/to/inferssd-server
export M=/path/to/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
export P=/path/to/mmproj-F16.gguf
nvidia-smi -i 0
"$ENGINE" --version
sha256sum "$M" "${M/00001-of/00002-of}" "$P"
systemd-run --user --scope --quiet -p MemoryMax=4G -p MemorySwapMax=0 true
```

逐一对照[启动页的校验值](../START.md#start-moe)。本次三份文件均已核对，特别注意同名的第一分片也可能来自不同修订。`--ssd-model-facts` 只核对架构和分片，不能替代摘要校验。

### 4.2　启动、采集、复算

```bash
lab=docs/projects/moe_serving/cuda_lab
out=$(mktemp -d)
echo "$out"
python3 "$lab/capture.py" --pairs 8 --out "$out/prefill"
python3 "$lab/extract.py" "$out/prefill" "$out/prefill.csv" --pairs 8
python3 "$lab/capture.py" --decode --pairs 8 --out "$out/decode"
python3 "$lab/extract.py" "$out/decode" "$out/decode.csv" --pairs 8 --decode
python3 "$lab/report.py" --prefill "$out/prefill.csv" --decode "$out/decode.csv"
```

首次可将采集和提取两处的 `--pairs` 一同改成 1，只验证流程。正式实验重新创建目录并顺序执行，不要并发跑两种模式。每次采集自动启动和关闭本机服务，使用 `--defer-experts` 与显式的分片来源。显存专家预算为 `auto`，槽位上限 5,120，显存和主机余量各 1,536 MiB。查看[完整参数](./capture.py)和[上游设置含义](https://github.com/wici-ai/inferssd/blob/57813ccbcdc571afc5a6167a3a14c032330ece27/docs/reference/configuration.md)。

| 本地文件 | 提取时核对什么 |
| --- | --- |
| `client.json` | 图序、实际回答、结束原因、首段与总时间，保留错题 |
| `events.jsonl` | 实际生效的开关、连续序号、预填充图和层序列、生成阶段逐层事件 |
| `server.log` | CUDA 参与、来源路由、预读、缓存、图像编码与服务端计时 |
| `gpu.csv` | [nvidia-smi](https://docs.nvidia.com/deploy/nvidia-smi/index.html) 的整卡采样，只取请求期间的样本 |

[提取脚本](./extract.py)按本次固定版本和两种输入检查事件，范围比[通用启动验收](../START.md)更窄。若换了聊天模板、分片、上下文、执行路径或版本，先重新核对实际批次。若位置数、层序列或开关不符，保留日志排查，不要把缺失记录补成零。日志和设置中含有本机路径，公开分享时仅使用检查过的数值表与合成答案。
