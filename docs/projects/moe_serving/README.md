# 一张小票，会用到多少个专家？

第九章选读 · 约 10 分钟 · 只用 Python 标准库，推荐 3.12

**选择起点**

- 想先看懂路由，直接从下面的 40 层离线练习开始。
- 想在本机跑模型，按 [InferSSD 启动教程](./START.md)安装、验收 2B 图文服务，再选做 35B 专家调度。对照[实测记录](./RUNS.md)看重复图片为什么变快。
- 想测独显性能，按 [RTX 5060 Ti 预读对照](./cuda_lab/README.md)分别复算预填充和解码的耗时、显存与回答质量。
- 想查预取和调度，打开[四批预填充实验](./PREFILL.md)。用 960 条历史记录核对按需读取、预取和 GPU 分工。

一张合成小票上印着 `TOTAL 16.74`。让模型抄写单号、日期和四个金额字段。模型把图像转换成 255 个视觉位置，送入语言模型。每个位置在同一层里从 256 个候选专家中选 8 个。**这 2,040 次选择一共用到了多少个不同的专家？其中多少个需要从 SSD 取权重？**

在仓库根目录运行以下命令。脚本只读取同目录下的 `layers.csv` 和 `receipt.json`，无须显卡、模型权重或网络。在线阅读时，也可以直接展开文末的记录。

```bash
python docs/projects/moe_serving/replay.py
python docs/projects/moe_serving/replay.py --layer 1
python docs/projects/moe_serving/replay.py --layer 19
```

## 1　先看第 0 层

打开逐层记录 `layers.csv`，先用 `ram_experts` 和 `ssd_experts` 核对专家数，再检查路由次数。共享专家不在这张表中。这次处理图像时，每层的 `vram_routes` 均为零，按权重来源只需统计 RAM 和 SSD。

| 第 0 层的来源 | 不同的路由专家数 | 位置选中专家的次数 |
| --- | ---: | ---: |
| 内存缓存或暂存区命中 | 125 | 1,411 |
| 需从 SSD 取权重 | 56 | 629 |

<details>
<summary>核对答案，并解释为什么两个总数不同</summary>

第 0 层合计用到 **181 个不同的路由专家**。每个位置都提交一张有 8 个编号的名单，255 张名单共写了 2,040 个编号，恰好等于 1,411 + 629。许多位置选了同一个专家，因此按编号去重后只剩 125 + 56 个。换另一张图，名单也可能变化。

用[第三章的三个位置](../../chapter3/第三章%20多模态生成架构.md#moe-activation)手算一遍，可以看到同样的区别。

</details>

## 2　路由次数少了，读的字节会跟着少吗？

比较第 0 层和第 1 层。先遮住最后一列，按 SSD 来源的选择次数预测哪一层读得多。

| 层号 | SSD 来源的不同专家数 | SSD 来源的选择次数 | 占这一层路由的比例 | 引擎记录的 `ssd_bytes` |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 56 | 629 | 30.83% | 103,448,576 |
| 1 | 56 | 544 | 26.67% | 103,448,576 |
| 19 | 12 | 34 | 1.67% | 22,953,984 |

第 1 层比第 0 层少了 85 次指向 SSD 来源专家的选择，读取字节数却相同。一个专家的权重可供多个位置使用。再用第 0、19 层的字节数分别除以各自的 SSD 来源专家数，每个专家平均对应 1,847,296 和 1,912,832 字节。估算另一层的读取量时，连每份权重的大小也要重新核对。

把这一次图像预填充的 40 层相加，SSD 来源共占 **5,951 / 81,600 ≈ 7.29%**。这里的分母只覆盖 255 个视觉位置。整条提示有 347 个位置，后续还生成了 61 个 token。路由占比、磁盘物理读取次数和等待 I/O 的时间分别需要不同的证据。可接着做 [Extra10 的剪枝假设题](../../Extra-Chapter/Extra10-推理量化与视觉Token剪枝专题.md#pruning-io)。

## 3　时间花在哪里？

从请求摘录 `receipt.json` 找出 `prompt_ms`、`generation_ms`、`http_s`。图像编码 3.240 秒，把视觉表示送进语言模型 7.340 秒。有人把这两段和提示处理、生成时间全部相加，得出约 42 秒。为什么客户端只等了 31.642 秒？

<details>
<summary>展开计时边界</summary>

图像的 10.580 秒已经包含在提示处理的 17.287 秒里。提示处理加生成约为 17.287 + 14.233 = 31.520 秒，与客户端记录相近。剩余时间不能仅凭这几项归到读盘或排队。这次请求关闭了流式输出，也无法从中读出客户端首字延迟。

</details>

**给部署报告写一句结论。** 先核对 [Extra04 的文件与内存预算](../../Extra-Chapter/Extra04-主流开源VLM单卡部署与微调配方.md#moe-budget)，再找 `cache_shrink_example`。该次请求中，引擎曾为主机腾出空间，把专家缓存从 6,590 个槽位减到 6,587 个。这条记录能解释缓存如何调整，无法确定省下了多少峰值内存或带来了多少提速。若要检验收益，按[第九章](../../chapter9/第九章%20推理部署与%20Serving.md#ssd-moe)设计同机对照。

<a id="trace-files"></a>

## 记录来源与复核

2026-12-28，Windows 11，i7-1185G7，32 GiB 内存，Iris Xe 核显，驱动 32.0.101.7026，NVMe SSD。使用 [InferSSD 261225.846](https://github.com/wici-ai/inferssd/releases/tag/261225.846) 的 Vulkan 后端、[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 的 UD-Q4_K_M 权重与 F16 视觉投影。此前服务已处理过其他请求。样本是单独的一张合成美元小票，独立于[六张人民币小票实验](../RECEIPT_LAB.md)。

<details>
<summary>layers.csv · 40 层的专家与路由计数</summary>

摘录同一次请求中图像批次开始到结束之间的 `ssd_cpu_prefill_sources` 字段。对应版本先[按专家编号分组](https://github.com/wici-ai/inferssd/blob/57813ccbcdc571afc5a6167a3a14c032330ece27/engine/ggml/src/ggml-cpu/ssd/cpu-prefill.cpp#L382-L402)，再[统计权重来源](https://github.com/wici-ai/inferssd/blob/57813ccbcdc571afc5a6167a3a14c032330ece27/engine/ggml/src/ggml-cpu/ssd/cpu-sink.cpp#L6280-L6290)。按计算设备统计的字段会与来源重叠，不能重复加总。

[layers.csv](./layers.csv ":include :type=code")

</details>

<details>
<summary>receipt.json · 请求、原始回答、运行环境和计时</summary>

图像以摘要标识。该练习复算历史记录，不重新运行模型。还可以检查原始回答中金额的 JSON 类型是否符合提示词。

[receipt.json](./receipt.json ":include :type=code")

</details>

<details>
<summary>replay.py · 离线复算脚本</summary>

逐层检查编号、专家数量和路由总数。每一层都应满足 `ram_routes + ssd_routes = 255 × 8`。换成显存也有命中的设备时，要重新检查来源分类。

[replay.py](./replay.py ":include :type=code")

</details>
