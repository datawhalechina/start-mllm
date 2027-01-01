# 第一课　票上的金额从哪里来？

**不装软件也能答第一题。** 下面是教学小票 A3 的末尾。任务是只抄 `TOTAL CNY` 行，保留两位小数。整行缺失就只答 `MISSING`。

```text
ITEM       QTY     PRICE
BOX          2     27.64
SUBTOTAL           55.28
TAX 6%              3.32
```

先把你的回答写下来。若换成“按明细算出应付金额”，还会交相同的答案吗？

<details>
<summary>核对依据</summary>

抄写交 `MISSING`，计算交 `58.60`。`55.28` 是小计。即使推算值正确，把它填进“原件抄录”栏也会让下一位审核者以为票上有这一行。

</details>

## 选一条路

会读循环吗？不确定就做下面的 00A。然后看自己能否运行模型，选一份想交的作品。前言的 A～D 安排阅读顺序，[毕业模板](./projects/CAPSTONE_TEMPLATE.md)的编号标记作品要求。准备运行代码前，先用[基础 00](./foundation/00-环境命令行与Python项目基础.md#get-tutorial-code)找到仓库根目录。

| 条件和目标 | 今天先做到这里 | 下一步 |
| --- | --- | --- |
| 刚会 Python，想系统学习 | 做下面的错题卡 | 走 A，[基础 01～09](./foundation/README.md) → 正文 1～4。没有模型也可接 1A |
| 无 GPU、无接口，想做评测 | 比较两组同分的错误 | B → 1A。补 00、正文 1、2、6 的离线部分、[小票](./projects/RECEIPT_LAB.md)和[从找页到回答](./projects/evidence_lab/README.md)，交诊断报告 |
| 能使用图文 API | 按 00 配置，用第 5 章问一张合成图 | B → 1B。第 6～8 章 → Extra01～03 → 第 10 章，交应用和 20～50 条评测 |
| 有单卡，想部署 | [离线复算 DocQA 两组记录](./projects/docqa_flagship/README.md#ocr-paired-replay) | 第 4～9 章 → Extra04 → 路线 2。[8GB](./projects/docqa_flagship/QUICKSTART_8GB.md) 从 2B 单页开始，[16GB](./experiments/single_gpu/README.md) 按需选 4B |
| 想自己训练 | 从基础 01～09、正文 2～4 走到[一次 CPU 更新](./chapter11/第十一章%20从零搭建%20ViT、CLIP%20与%20Mini-LLaVA.md#one-update) | D → 3。第 11 章保存并重载模型，第 12 章先做配置核查。多卡按需选做 |

已熟悉 PyTorch 和 Transformer 可走 C，直接从[第二章](./chapter2/第二章%20视觉编码器与跨模态对齐.md)进入。只想看专家路由可从[InferSSD 离线练习](./projects/moe_serving/START.md#before-download)开始。

<a id="zero-python"></a>
## 00A　从三行记录学会找错题

会写函数找出所有“请求成功但答错”的题号，就可以跳到下一节。否则把下面的代码保存成纯文本文件 `first_check.py`，在它所在的文件夹打开终端，运行 `python first_check.py`。这三行是简化的教学数据。

```python
rows = [
    {"id": "A1", "status": "ok", "correct": True},
    {"id": "A2", "status": "error", "correct": None},
    {"id": "A3", "status": "ok", "correct": False},
]
print(rows[0]["id"])

def failed_ids(records):
    found = []
    for row in records:
        if row["status"] == "error":
            found.append(row["id"])
    return found

print(failed_ids(rows))
```

方括号围住一组记录，第一条的下标是 0，所以先看到 `A1`。`for` 逐条取出记录，`if` 决定是否把题号加入列表。函数结束时交回 `['A2']`。缩进属于代码，注意保留。

只改 `if` 那一行，找出成功却答错的题。为什么只写 `if not row["correct"]:` 会多出一个题号？

<details>
<summary>核对变式，再打开一份真实记录</summary>

用 `if row["status"] == "ok" and row["correct"] is False:` 得到 `['A3']`。`None` 表示没有可判的回答，`False` 表示答案错误。简单取反会把两者都选中。

查看[第六章格式样例](./chapter6/code/sample_eval_results_output.jsonl)。JSONL 每行一个对象，每行都有自己的题号。找到 `status` 为 `error` 的那一行。真实文件里还要用规则比较 `prediction` 和 `reference`，不能假定已有 `correct`。

</details>

<a id="first-case"></a>
## 第一次离线实验　只解释一处错误

从仓库根目录运行。A1、B1 是两笔交易，A2、B2 只把纸张右移，A3、B3 删掉总计行。先猜“总是按明细算”和“只在原位置找”分别会错哪两题。

```bash
python docs/projects/receipt_lab.py --brief
```

两种人工规则都得 4/6。现在换成已经保存的 4B 模型回答。读日志不会启动模型。

```bash
python docs/projects/receipt_lab.py --results docs/experiments/single_gpu/receipts_4b.jsonl
```

<details>
<summary>只用一张错题卡解释结果</summary>

| 证据 | 我能判断什么 |
| --- | --- |
| 人工推算错 A3、B3，只认原位置错 A2、B2 | 同分掩盖了两类不同风险 |
| 4B 归档错 A3、B3，缺行拒答 0/2 | 模型分别抄了小计 55.28、82.92。和推算规则错在同两题，输出却不同 |
| 下一轮固定图片与模型，只改抄写提示 | 复查缺行拒答是否增加。若原先能读的金额出现新错，暂不采用改动 |

</details>

**合上答案再做一次。** 一张新票只剩小计 20.00、税额 1.20。分别写下抄写答案、推算值和接口超时该记的状态。答完就可以停下。

<details>
<summary>自测与下一步</summary>

依次是 `MISSING`、`21.20` 和请求失败。超时不算正确拒答。把这张构造票单独记为边界题。下一次去[证据实验](./projects/evidence_lab/README.md)，检查找对页却答错编号的情形，或用[逐章自测](./review.md)决定该补哪节。

</details>

<a id="rerun"></a>
## 第二次打开终端　保留第一轮结果

先回仓库根目录。只查旧结果可直接给 `--results` 或汇总脚本传旧文件。要重做时，先确认下面的新目录名没用过。全程只用标准库。每段都是一轮，不要覆盖旧目录。

```bash
python docs/projects/receipt_lab.py --prepare output/practice-01
python docs/chapter6/code/eval_vlm_dataset.py --dataset output/practice-01/cases.jsonl --output output/practice-01/check.jsonl --dry-run
python docs/projects/receipt_lab.py --results output/practice-01/check.jsonl
```

第二轮由 `--prepare` 创建新目录。如果另用自己的数据，先运行 `python -c "from pathlib import Path; Path('output/my-run').mkdir(parents=True)"` 创建未使用的输出目录，再指定目录内的新文件。

```bash
python docs/projects/receipt_lab.py --prepare output/practice-02
python docs/chapter6/code/eval_vlm_dataset.py --dataset output/practice-02/cases.jsonl --output output/practice-02/check.jsonl --dry-run
python docs/chapter6/code/summarize_eval_results.py output/practice-01/check.jsonl --compare output/practice-02/check.jsonl --label first --label second
```

两轮各 6 个 ID，核对能否读取同一组题目和图片。这里回放参考答案，不能报告为模型准确率。第三轮把目录后缀换成新的编号。

<details>
<summary>选做 · 在上面两个目录里各保存一份 DocQA 自检</summary>

```bash
python docs/projects/docqa_flagship/build_docqa_dataset.py
python docs/projects/docqa_flagship/run_docqa_benchmark.py --route full_page --dry-run --output output/practice-01/docqa.jsonl
python docs/projects/docqa_flagship/run_docqa_benchmark.py --route full_page --dry-run --output output/practice-02/docqa.jsonl
python docs/projects/docqa_flagship/run_docqa_benchmark.py --compare output/practice-01/docqa.jsonl output/practice-02/docqa.jsonl
```

两轮都应读到 16 题。实测时另取文件名，只在相同模式和相同题集内比较。

</details>

继续阅读[前言](./前言.md) · [阅读目录](./README.md) · [作品验收](./projects/CAPSTONE_TEMPLATE.md)
