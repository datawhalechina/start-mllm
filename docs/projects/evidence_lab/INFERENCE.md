# 文档推理的质量、延迟和显存

一张 RTX 5060 Ti 16GB 上，先让模型读清小字，再尝试缩短视觉序列、量化权重或改变解码方式。每张表固定自己的模型、题集和计时边界。表与表之间先查变化的条件，再比较数字。

| 想解决的问题 | 最小对照 | 复算脚本 |
| --- | --- | --- |
| [小字为什么读错](#forms) | 同一字段，缩略图、整页和标签裁剪 | [public_forms.py](./public_forms.py) |
| [减半后能否独立生成](#decode) | 全量、两个等距起点与随机抽取 | [decode_pruned.py](./decode_pruned.py) |
| [何时压缩、保留哪些位置](#layers) | 同一层内随机、等距、注意力与合并 | [layer_selection.py](./layer_selection.py) |
| [请求慢在哪里](#http) | 同一推理线程，1 或 4 个客户端 | [prune_service.py](./prune_service.py) |
| [量化省下多少显存](#awq) | 同一引擎、输入和 KV 预算 | [awq_compare.py](./awq_compare.py) |
| [对比解码能纠错吗](#vcd) | 原图与受扰图逐步对比 | [contrast_decode.py](./contrast_decode.py) |

在仓库根目录用标准库运行。第一条复算全部归档，装有 PyTorch 时还会运行两项张量测试。要单看某一组，把第二条脚本名换成表中的对应入口。重跑模型见[末节](#run)。

```bash
python -m unittest discover -s docs/tests -p test_evidence_inference.py -v
python docs/projects/evidence_lab/layer_selection.py docs/projects/evidence_lab/results
```

<a id="forms"></a>

## 1　把合成题换成已发布的空白表单

从 [IRS 的 2025 年版 1040 表](https://www.irs.gov/pub/irs-prior/f1040--2025.pdf)等 10 份公开 PDF 取首页，仅读印刷编号。共 10 个 `Cat. No.` 和 9 个 `Sequence No.`，答案按字符串保存，`01` 不能写成 `1`。[来源清单](./forms_2025.json)记录文档代号、SHA-256 与人工核对的编号。只用空白表，没有个人填报信息。

| Qwen3.5-2B 看到的图 | 目录编号 | 附件序号 | 严格答对 |
| --- | ---: | ---: | ---: |
| 长边不超过 1024 的缩略图 | 8/10 | 7/9 | 15/19 |
| 整页，150 DPI | 10/10 | 8/9 | 18/19 |
| 同一分辨率，按标签裁剪 | 10/10 | 9/9 | 19/19 |

[2441 表](https://www.irs.gov/pub/irs-prior/f2441--2025.pdf)最有意思。缩略图和整页都把年份 `2025` 当成附件序号，局部图才回答 `21`。对照[原始文本、位置、输入哈希与 token 数](./results/public_forms.jsonl)，这一次完整页使用 2080 个视觉位置，局部图只要 78 个。

裁剪时程序在 PDF 文字层找唯一标签，框向左扩 30 点、向右扩 100 点、上下各扩 24 点，再与页面相交。定位没有搜索答案，模型只收到像素和问题。局部组获得额外的定位信息，扫描件缺少文字层时需要另做检测。所有文档来自同一机构和年份，同页的两道题相互关联，题目也可能在预训练中见过。

<a id="decode"></a>

## 2　缩短视觉序列之后，模型能自己写对答案吗？

[上一轮](./README.md#prune)给了正确答案的前缀，这次只给标注页和问题。先不删任何位置，手写贪心循环与原生 `generate` 在 20 个缩略图条件和 16 个单页原图条件下的**输出文本和结束状态全部一致**，再比较删减策略。每题上限 24 个新 token。

[脚本](./decode_pruned.py)在视觉编码结束后切片。每张图单独计算保留量，所有文字、图像边界和剩余位置的原坐标都保留。后续生成的绝对坐标从原提示末尾继续，物理 KV 长度从缩短后的前缀继续。最后一个生成 token 尚未送回模型，所以最终缓存长度等于前缀长度加生成数量减一。

| 每张图的策略 | 缩略图答对 | 原图答对 | 原图首 token 中位数，ms | 原图生成完成中位数，ms | 原图峰值，MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全量 | 2/20 | 8/16 | 1098.0 | 1255.0 | 4866.20 |
| 从 0 起隔位取 | 2/20 | 2/16 | 904.6 | 1039.6 | 4866.19 |
| 从 1 起隔位取 | 0/20 | 4/16 | 897.8 | 1040.4 | 4866.19 |
| 固定种子 2026 随机取半 | 2/20 | 6/16 | 892.2 | 1044.6 | 4866.19 |

每档视图先预热全量和隔位取样，再轮换每题的策略次序。计时从处理器开始，到首个 token ID 回到 CPU 和末次 CUDA 同步为止，不含读文件、最终字符串解码与网络。峰值取本次调用的 PyTorch 分配量。视觉塔依然完整运行，缓存缩短并没有带来同幅度的峰值下降。两个题集分母不同，表中只做同列比较。[逐题预测与计时](./results/decode.jsonl)

<a id="layers"></a>

## 3　让模型选位置，还是合并相似位置？

[中间层实验](./layer_selection.py)仍用 16 道单页原图题，每种策略预热一次，各做 16 次贪心生成。Qwen3.5-2B 的前三层采用线性注意力，第四层首次使用全注意力。统一在第四层结束时操作，前四层保留完整输入。所有压缩组都保留一半视觉位置，后续各层沿用保留位置的原始旋转坐标。

- **注意力选择**借鉴 [FastV](https://arxiv.org/abs/2403.06764)。从第四层重建提示词最后一个位置对各位置的注意力，先按头做 softmax，再跨头平均，取分数最高的一半视觉位置，按原序送入下一层。选择时还没有生成答案。
- **二分合并**借鉴 [ToMe](https://arxiv.org/abs/2210.09461)。在第四层对旋转前的键做跨头平均与归一化。每个偶数位置找余弦相似度最高的奇数位置。将匹配到同一位置的源向量和目的向量一起取均值，保留目的位置的坐标。只做一次，直接与保留奇数位置比较。

两组都改在混合架构的语言主干内执行。原论文的架构、层位与预算各有不同，本表只检验这两种操作在当前模型上的效果。

| 第四层之后的操作 | 严格答对 | 首 token 中位数，ms | 完成中位数，ms |
| --- | ---: | ---: | ---: |
| 不改变 | 8/16 | 1098.9 | 1248.3 |
| 随机取半 | 6/16 | 929.8 | 1071.2 |
| 保留奇数位置 | 4/16 | 927.3 | 1060.6 |
| 注意力选择 | 6/16 | 931.7 | 1072.0 |
| 二分合并 | 6/16 | 933.6 | 1088.6 |

**总分相同时，看哪几题互换了。** `pdf-ext-002` 的答案是 `4.10`，随机组写成 `2.50`，注意力和合并都对。`pdf-ext-007` 恰好是注意力组把 `138.40` 读成 `13.40`。`holdout-004` 中，合并组又把 `CAL-3958-N7` 截成 `CAL-3958`。再看 `pdf-ext-005`，即使去掉多余的字段名，`TXR-9051-U8` 与正确的 `TXR-9051-V8` 仍差一个字符。

[逐层 KV 记录](./results/layers.jsonl)给出直接证据。第一题的合并组在第 4 层存了 3541 个位置，后面五个全注意力层各存 1816 个位置。生成 9 个 token 后，长度分别变成 3549 和 1824。五个策略的峰值都是 4866.8 MiB。耗时包含钩子和逐层检查，优先在同一张表内比较。

<a id="http"></a>

## 4　给同一推理线程增加客户端

[本地 HTTP 脚本](./prune_service.py)只监听 `127.0.0.1` 的临时端口，仅接受预先列出的题号和策略。每组先预热一题，再用 1 或 4 个客户端完成同一批 16 题。服务端只有一个 GPU 工作线程，按到达顺序执行，不合并请求。读取[64 次请求](./results/service.jsonl)可以分别核对计算、排队、客户端延迟以及整组墙钟时间。

| 客户端数 | 策略 | 答对 | 请求/秒 | 客户端 P50，ms | P95，ms | 排队中位数，ms |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 全量 | 8/16 | 0.699 | 1410.9 | 3627.2 | 0.2 |
| 1 | 随机取半 | 6/16 | 0.959 | 1040.6 | 1314.9 | 0.1 |
| 4 | 随机取半 | 6/16 | 0.951 | 3993.8 | 4890.9 | 3014.2 |
| 4 | 全量 | 8/16 | 0.762 | 5026.1 | 5766.8 | 3920.6 |

同策略的文本和结束状态与本地生成逐条一致。增加客户端后，随机组吞吐几乎没变，排队时间却增长到约 3 秒。客户端每次新建连接，延迟还包括读页、哈希核验、序列化与回环通信。不同指标的中位数不宜直接相减。每组只有 16 次，按向上取整的秩计算 P95 就是最大值。单轮还会受到同机其他负载影响。要研究连续批处理，请另看[原生 vLLM 服务](../docqa_flagship/results/rtx5060ti_vllm/README.md#load)。

<a id="awq"></a>

## 5　固定图片和 KV 预算，比较官方量化版

回到[第一节](#forms)的 19 个编号，这次只送 150 DPI 整页。换成同一系列的 [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/tree/66285546d2b821cf421d4f5eb2576359d3770cd3) 和[官方 AWQ](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct-AWQ/tree/e7b623934290c5a4da0ee3c6e1e57bfb6b5abbf2)。两者均用 vLLM 0.14.1、FP16 计算、FlashAttention 和 eager 模式。AWQ 版本每组 128、权重 4 位，配置中排除 `visual`，本机运行时选择了 `awq_marlin` 内核。这里没有重做校准。

| 快照 | 权重文件，GiB | 预热后进程显存增量，MiB | 完成中位数，ms | 输出 token 合计 | 严格答对 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [原版以 FP16 加载](./results/fp16.json) | 6.994 | 10208 | 960.4 | 98 | 19/19 |
| [AWQ](./results/awq.json) | 3.168 | 6182 | 927.8 | 98 | 19/19 |

[测量脚本](./awq_compare.py)分别启动进程，每组预热一题，串行跑全部 19 题。固定 6144 的上下文和批次 token 上限、512 MiB KV 缓存，两次引擎日志均显示可容纳 14560 个 KV 位置。关闭前缀缓存和多模态处理缓存。复算时逐条比对输入 PNG 哈希、模板化提示词哈希与实际输入长度。

显存来自 `nvidia-smi` 按本进程 PID 的读数，取预热后减加载前。两者相差 4026 MiB。该数包含框架分配和缓存，既不能充当峰值，也不能和 PyTorch 单次调用的峰值直接相减。计时从 `engine.generate` 调用到返回，排除读图和对话模板构建。只有一次短测，两组又都达到满分，不能据此断言量化会加速或在高难文档上无损。与第一节相比还换了模型、处理器与推理后端，不能把跨表分差归因于位宽。

**换成同一套 16 道单页原图题。** 公开编号两组都全对，再用包含小字、金额与易混字符的合成页复测，其他引擎参数保持不变。采用[原题的严格口径](./README.md#read)，金额允许等值小数，编号必须整串匹配。

| 快照 | 预热后进程显存增量，MiB | 完成中位数，ms | 输出 token 合计 | 严格答对 |
| --- | ---: | ---: | ---: | ---: |
| [FP16](./results/fp16-pages.json) | 10206 | 1452.6 | 139 | 9/16 |
| [AWQ](./results/awq-pages.json) | 6180 | 1416.4 | 139 | 11/16 |

两组仅 3 条回答不同。`pdf-ext-003` 从 `1482.00` 变成 `1402.00`，`holdout-001` 从 `1848.50` 变成 `1840.50`，两次都改对。`pdf-ext-006` 的 `PRC-2947-Z5` 则先后读成 `PRC-2947-25` 和 `PAC-2947-25`。这些差异只能描述两个官方快照在本轮输入上的表现。样本量小且有同页多问，不能据此推荐用量化来提高准确率。

<a id="vcd"></a>

## 6　加噪声做对比，能纠正读错的字符吗？

[Extra11](../../Extra-Chapter/Extra11-多模态安全幻觉机理与防注入专题.md)给出了首 token 的二选一探针。这里按 [VCD 论文](https://arxiv.org/abs/2311.16922)与[作者的实现](https://github.com/DAMO-NLP-SG/VCD)在同一批 16 道单页原图题上做完整贪心解码。测的是文档字段读取，不能用这个分数替代物体幻觉基准。

[实现](./contrast_decode.py)对归一化后的视觉输入做前向扩散，采用 1000 步 sigmoid 调度的下标 500，每题固定生成器种子 `2026 + 从零开始的单页题序号`。原图和加噪图分别维护缓存，下一步都收到刚选出的同一个 token。逐步检查两路的缓存长度。

1. 设原图和噪声图的 logits 为 `z` 和 `z'`。只保留原图概率至少为原图最高概率 10% 的候选，等价于 `zᵢ ≥ max(z) + ln(0.1)`。
2. 在候选中最大化 `zᵢ + α(zᵢ − z'ᵢ)`。当 `α=0` 时，16 题与原生贪心生成的文本和结束状态全部相同。
3. 令 `α=0.5` 后，172 个生成步骤中有 8 次选择与当前前缀下的原图最高分词不同，概率门槛实际拦下 0 次。门槛的生效条件另有[人工 logits 测试](../../tests/test_evidence_inference.py)。

| 题号 | 原图贪心 | 视觉对比 | 参考答案 |
| --- | --- | --- | --- |
| holdout-002 | MISSING | TAG-6319-B4 | TAG-6319-B4 |
| holdout-001 | 1840.50 | 8 | 1840.50 |
| pdf-ext-009 | GRT-8392-W6 | GRT-8392-H6 | GRT-8392-W6 |

[每步候选与完整输出](./results/contrast.jsonl)中，一题改对、两题改错，严格正确从 8/16 降到 7/16。后续前缀会随选择分叉，因此“8 次改变”不能解读为 8 道题翻转。这里只有一种噪声强度和每题一个噪声样本。换系数时另留未见文档，避免反复看这 16 题来挑参数。

<a id="run"></a>

## 7　从头复跑

在仓库根目录执行。复算归档不要求下载。实测用 Linux、Python 3.12.3、RTX 5060 Ti 16GB。上游数据和模型有两条准备路径，各命令默认拒绝覆盖已有的结果文件。

1. **准备合成题**。按[原实验的环境 A 与 B](./REPRODUCE.md)在 `output/evidence-run` 构建页库，完成 `retrieve.py`、`read_pages.py`、`tiles.py --measure`。需要原图、缩略图、`corpus.json`、`answers.jsonl` 和 `tiles.jsonl`。如果只跑公开表单和量化，可跳过这一步。
2. **准备公开表单**。用环境 A 的 PyMuPDF 1.27.2.3 与 Pillow 11.3.0 运行下一条命令。脚本只访问固定的 IRS 文件，并在渲染前核对 PDF 哈希。已有同版本文件可追加 `--pdf-dir 本地目录`，使用 `f1040.pdf` 等清单代号命名。由于部分 PDF 的无障碍标签树损坏，渲染时仅在内存里忽略该树。已在本轮环境对照处理前后的 39 个 PNG 哈希和 19 个裁剪框，全部一致。保留 `forms/regions.json`，换机复制整个输出目录。

```bash
python docs/projects/evidence_lab/public_forms.py output/evidence-run --prepare
```

使用环境 B 的 Transformers 5.8.1、PyTorch 2.9.1+cu128 和 Qwen3.5-2B 分别执行。默认按版本下载，离线时可各自追加 `--weights 本地目录`。逐层修改依赖该版本的 SDPA、混合缓存和无填充布局，只处理单条请求。HTTP 实验自行启动和关闭本机服务。共享卡上的占用变化会影响计时。

```bash
python docs/projects/evidence_lab/public_forms.py output/evidence-run --measure
python docs/projects/evidence_lab/decode_pruned.py output/evidence-run --measure
python docs/projects/evidence_lab/layer_selection.py output/evidence-run --measure
python docs/projects/evidence_lab/prune_service.py output/evidence-run --measure
python docs/projects/evidence_lab/contrast_decode.py output/evidence-run --measure
```

**量化单独建环境**。本轮使用 Linux 上可按进程读取显存的单卡机器，需有 `nvidia-smi` 和能编译 Triton 内核的构建工具。先准备 Python 3.12 环境，使用支持 CUDA 12.8 的 PyTorch，安装下列版本。提前下载两个完整快照，保留处理器、对话模板、配置、分片索引与 safetensors 文件。若已有快照，将两次 `--weights` 换为对应路径即可。权重校验按分片流式执行。

```bash
python -m pip install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install vllm==0.14.1 transformers==4.57.6
hf download Qwen/Qwen2.5-VL-3B-Instruct --revision 66285546d2b821cf421d4f5eb2576359d3770cd3 --local-dir output/weights/base
hf download Qwen/Qwen2.5-VL-3B-Instruct-AWQ --revision e7b623934290c5a4da0ee3c6e1e57bfb6b5abbf2 --local-dir output/weights/awq
export VLLM_USE_FLASHINFER_SAMPLER=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python docs/projects/evidence_lab/awq_compare.py output/evidence-run --variant fp16 --weights output/weights/base
python docs/projects/evidence_lab/awq_compare.py output/evidence-run --variant awq --weights output/weights/awq
python docs/projects/evidence_lab/awq_compare.py output/evidence-run

# 下面三条还需要第一步的合成页库。
python docs/projects/evidence_lab/awq_compare.py output/evidence-run --synthetic --variant fp16 --weights output/weights/base
python docs/projects/evidence_lab/awq_compare.py output/evidence-run --synthetic --variant awq --weights output/weights/awq
python docs/projects/evidence_lab/awq_compare.py output/evidence-run --synthetic
```

拿到记录后，将脚本的目录参数指向自己的输出目录，去掉测量选项和权重参数即可复算。异常中断时保留部分记录供排查，换新目录重跑。缺组、缓存长度不一致、控制组与原生结果不符时，都应先检查输入和实现。测试集很小，不能据此选择通用阈值。
