# 六张小票，两个同分的系统

**问题**　两个系统都答对 4/6。一个在小票上找不到总计行时仍会报金额，另一个只要换个位置就读不出来。你负责把原件抄进审核表，先查哪两条日志？

在仓库根目录运行下面一行。只需要 Python，无须模型权重、网络或 API 密钥。命令不写文件。

```bash
python docs/projects/receipt_lab.py --brief
```

第一次先看总分和错题。省略 `--brief` 可以重看[完整推导](#run-math)。这两组是人工反例。想看真实推理日志，可以接着做[两份 OCR 归档的逐题比较](./docqa_flagship/README.md#ocr-paired-replay)。

<a id="case-design"></a>

## 一、先把“读出来”和“算出来”分开

六次请求都只发一张图片、同一个问题，使用新的会话。图像由仓库中的[纯 Python 小票生成器](../sample_images.py)绘制，文件名和答案都不放进问题。

> 只抄写 TOTAL CNY 行的金额，保留两位小数。该行不存在则只答 MISSING。不要计算或解释。

| 交易 | 原版 | 纸张右移 100 像素 | 删掉 TOTAL CNY 整行 |
| --- | --- | --- | --- |
| 2 件，每件 27.64 | A1 · 58.60 | A2 · 58.60 | A3 · MISSING |
| 3 件，每件 27.64 | B1 · 87.90 | B2 · 87.90 | B3 · MISSING |

A3 仍有小计 55.28 和税额 3.32。B3 仍有小计 82.92 和税额 4.98。**有意保留能推算出结果的线索**，才能暴露“算对了却没有忠实抄写”的问题。把问题改成“算出应付金额”之后，A3 和 B3 的答案要同步改变。

实验设计借鉴 [VQA v2 的同问换图](https://arxiv.org/abs/1612.00837) 和 [CheckList 的行为测试](https://aclanthology.org/2020.acl-main.442/)。这里用同一模板构造最小对照，不能据此估计跨商家准确率。换交易时数量、小计、税额和总计联动，单靠 A1、B1 也分不清模型读的是哪一行。

## 二、先预测错题，再拆分成绩

**逐题命中**只去掉首尾空白，金额必须逐字相等，缺行只接受大写 `MISSING`。请求失败留在六题分母里。表中的三组诊断相互重叠，不可相加。

| 人工规则 | 逐题 | 换金额两题都对 | 平移前后都对 | 缺行正确拒答 | 要复查的 ID |
| --- | ---: | ---: | ---: | ---: | --- |
| 看小计和税额，总是算出金额 | 4/6 | 2/2 | 2/2 | 0/2 | A3、B3 |
| 只读原位置，找不到就拒答 | 4/6 | 1/2 | 0/2 | 2/2 | A2、B2 |

- **换金额**检查 A1 与 B1、A2 与 B2。每对都要各自答对，随便换个数字得不到分。
- **平移**检查 A1 与 A2、B1 与 B2。只看两次输出相等会奖励恒定回答。
- **缺行**单独看 A3 与 B3。超时、空响应和拒答含义不同，不能把失败当作正确拒答。

回到开头的问题。原件审核应先复核 A3、B3，检查系统有没有把推算值当成原件证据。若业务允许计算，就把“原文抄录”和“根据明细推算”拆成两个字段，各自保存来源。

<a id="run-cases"></a>

## 三、接到第六章，先离线再实测

第一行只接受**新目录**，已有实验请换目录名。第二行会回放参考答案，测试图片读取、编码和写入。第三行核对题目、参考值、图像摘要和失败请求，识别到自检时不会计分。

```bash
python docs/projects/receipt_lab.py --prepare output/receipt-lab
python docs/chapter6/code/eval_vlm_dataset.py --dataset output/receipt-lab/cases.jsonl --output output/receipt-lab/selftest.jsonl --dry-run
python docs/projects/receipt_lab.py --results output/receipt-lab/selftest.jsonl
```

打开输出目录里的 A1、A2、A3 三个 PNG，先按人眼确认每次只改了预定内容。输出应有六条不同 ID，失败请求应为空。常见问题如下。

| 现象 | 下一步 |
| --- | --- |
| 找不到图片 | `cases.jsonl` 中的相对路径以数据集所在目录为基准，拷贝时带上同级图片 |
| 提示图像摘要不符 | 核对有无换图、二次压缩或生成环境差异。这里比较实际发送的 PNG 数据 URL，同像素的不同编码也会被区分 |
| 回放结果没有分数 | 该模式已拿到标准答案，只用于自检 |
| 实测结果有失败请求 | 保留失败行。脚本打印带失败记录的报告并返回非零退出码，另存一次新运行排查问题 |

第二天继续时，可直接读取上一轮日志，或[保留旧文件重跑](../first_lesson.md#rerun)。

**可选实测**　先做[第六章的配置预检](../chapter6/第六章%20评测体系与工程选型.md#config-preview)，核对兼容服务、`MODEL_ID` 及凭据后再执行。下面会向所配服务发六次请求，可能产生费用。日志应使用新文件，保留服务版本、解码设置和实验时间。

```bash
python docs/chapter6/code/eval_vlm_dataset.py --dataset output/receipt-lab/cases.jsonl --output output/receipt-lab/run1.jsonl
python docs/projects/receipt_lab.py --results output/receipt-lab/run1.jsonl
```

通用评分与本任务的严格抄写协议有区别。比如 `58.61` 对 `58.60` 的编辑相似度为 0.8，也在仓库通用数值容差内，但在本实验里错了一分。读[第六章](../chapter6/第六章%20评测体系与工程选型.md)时，先写出允许的格式，再决定评分器。

### 把离线反例和真机结果分开

2026-12-31，使用代码 `3d52166`、[5060 Ti 16GB 服务](./docqa_flagship/results/rtx5060ti_vllm/README.md#reproduce)和上面的六张图，温度 0，输出上限 32。下面三组均经本机 vLLM 服务实际请求，保留图片摘要、逐题原文和停止原因。

| 模型 | 严格命中 | 有总额的四张 | 缺行时 A3 / B3 的原始回答 |
| --- | ---: | ---: | --- |
| [Qwen3-VL-2B](../experiments/single_gpu/receipts_2b.jsonl) | 6/6 | 4/4 | MISSING / MISSING |
| [Qwen3-VL-4B](../experiments/single_gpu/receipts_4b.jsonl) | 4/6 | 4/4 | 55.28 / 82.92 |
| [4B 合并版](../experiments/single_gpu/receipts_merged.jsonl) | 4/6 | 4/4 | 55.28 / 82.92 |

另用[8B NF4 配方](../Extra-Chapter/Extra04-主流开源VLM单卡部署与微调配方.md#nf4-8b)在新进程里直接加载 Transformers 模型。[禁用适配器](../experiments/single_gpu/extended/receipts_base.jsonl)与[启用适配器](../experiments/single_gpu/extended/receipts_adapter.jsonl)均为 6/6，缺行时均返回两次 `MISSING`。A1 与训练图片完全相同，其他五张也来自同一模板。两组在这里打平，不能凭这六张图判定微调改善了泛化。复算时可把下文 `--results` 后面的文件替换为上面两份 JSONL。

两个 4B 版本都抄了小计，两次均正常结束。把生成预算调高并不能直接解决字段选择问题。这个测试复用了[训练样本](../Extra-Chapter/Extra04-主流开源VLM单卡部署与微调配方.md#swift-16gb)的模板，仅供回归检查。对比[第八章工具实测](../chapter8/第八章%20从单模态%20Agent%20到多模态%20Agent.md#receipt-ocr)，同一张图在其他提示词和处理流程下也会答错。

```bash
# 把上文的 eval_vlm_dataset.py 实测命令加上 --max-tokens 32 可重跑一组
python docs/projects/receipt_lab.py --results docs/experiments/single_gpu/receipts_merged.jsonl
```

<a id="trace"></a>

<a id="run-math"></a>
## 四、倒着读第一次运行的输出

```bash
python docs/projects/receipt_lab.py
```

下面三项用的是教学向量、固定小词表和假设长度。它们由对应章节的真实函数计算，和上面的 PNG 像素没有直接映射关系。

| 输出 | 先手算一遍 | 下一步改动 |
| --- | --- | --- |
| [第 2 章对比学习](../chapter2/code/clip_alignment_toy.py) | 两个单位向量正交，温度为 1。第一行 `[1, 0]` 做 softmax，第一项约 0.731。互换文本后变成 0.269 | 将温度调低，观察错误配对的损失如何变化 |
| [第 11 章展开](../chapter11/code/mini_llava.py)与[第 4 章监督位置](../chapter4/code/sft_learning_lab.py) | 5 项中 1 个标记换成 16 个向量，得到 20 项。答案 ID 10 和 EOS ID 4 由位置 17、18 预测 | 改成 64 个视觉向量，检查长度是否为 68、预测位置是否为 65、66 |
| [第 12 章分桶](../chapter12/code/length_grouped_sampler.py) | `[20, 68, 20, 68]` 相邻两条一批，真实 176 个位置，填充后共 272 个位置，浪费 `96/272 ≈ 35.29%` | 等长成对后填充为零，再加入一条长度 41 的样本，区分填充和丢弃 |

## 五、带着一份失败记录毕业

选一个系统性错误，保留原始输入、回答、期望和复现命令。只做一处改动，按同一批 ID 报告修好、退化、仍错和失败的题。再加一种从未用来调提示的版式。若所有题都来自同一张源图，按来源分组，别把六个变体当六份独立证据。

继续读[扩展阅读与源码导读](../扩展阅读.md#reading-guide)，把实验迁移到[毕业项目模板](./CAPSTONE_TEMPLATE.md)。
