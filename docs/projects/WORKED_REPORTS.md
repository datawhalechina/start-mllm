# 两份可以复算的作业

写报告时先给判断，再给别人核查判断所需的记录。下文的命令从仓库根目录执行。两份报告都没有做线上压测，服务 P95 填“未测”。

<a id="offline-report"></a>
## 1A　推算出金额就算成功吗？

**采用标准。** 只抄总计，缺行必须拒答。只要新方案在缺行题上比原方案多报一次金额，就不替换。用随书的六张合成票和已有回答做离线诊断，题目已公开，没有未见留出集。其余条件见[小票实验](./RECEIPT_LAB.md)和[单卡归档说明](../experiments/single_gpu/README.md)。模型配置不同，只作行为对照。

```bash
python docs/projects/receipt_lab.py --results docs/experiments/single_gpu/receipts_2b.jsonl
python docs/projects/receipt_lab.py --results docs/experiments/single_gpu/receipts_4b.jsonl
```

**结论。** 保留 2B 作为这个检查集的基线。两组各 6 条请求，均无失败。严格抄写从 6/6 变成 4/6，缺行拒答从 2/2 变成 0/2，新增错误 A3、B3。没有新增命中。这不足以推断谁在其他票据上更强。

**复查错误。** 再从[文档实验](./evidence_lab/README.md)抽三条失败，检验“只收最终字段”能解决哪些问题。后面三题属于另一组任务，不能并入六张小票的分母。

```bash
python docs/projects/evidence_lab/score.py docs/projects/evidence_lab/results --case pdf-ext-011
python docs/projects/evidence_lab/score.py docs/projects/evidence_lab/results --case holdout-002
python docs/projects/evidence_lab/score.py docs/projects/evidence_lab/results --case pdf-ext-010
```

| 题目与条件 | 观察 | 下一次只改什么 |
| --- | --- | --- |
| A3，4B | 交了小计 55.28，总计行不存在 | 要求附上字段标签，查缺行拒答 |
| B3，4B | 同样抄了小计 82.92 | 换一张不同版式的缺行票复查 |
| pdf-ext-011，both | 编号正确却多了字段名 | 只约束输出格式，保留原始评分规则 |
| holdout-002，ocr | 同样的检索页，抄成 TAG-1304-A1，目标是 TAG-6319-B4 | 另找开发样本检查串行读取，不能拿这条留出题调参 |
| pdf-ext-010，oracle | 两页都给了，只报 214.5，题目要求合计 400.0 | 固定证据页，比较直接作答与先列两页数值 |

**新增边界测试。** 下面是独立构造的四条单测，保留金额末尾的零。保存为 `check_amount.py`，执行 `python check_amount.py`。这四个预期不能计入模型成绩。

```python
def accepted(status, answer, reference):
    return status == "ok" and answer.strip() == reference

assert accepted("ok", " 58.60 ", "58.60")
assert not accepted("ok", "58.6", "58.60")
assert not accepted("ok", "21.20", "MISSING")
assert not accepted("error", "MISSING", "MISSING")
print("4 条边界检查通过")
```

<a id="train-report"></a>
## 3　重载成功之后，怎样验证模型用了图像？

**问题。** 保持问题和原标签不动，只改留出集的图像。若换图或全零图的损失没有高于原图，暂不采用“模型依赖图像”的解释。

**环境与数据。** 2027-01-01 在 Windows CPU、Python 3.12.16、PyTorch 2.6.0+cpu 上复跑。代码基线 `69b8561`，使用[第十一章训练脚本](../chapter11/code/mini_llava.py)，随机种子 42。四类合成图形，训练 160 张，留出 40 张。固定问题，批大小 128，不另设开发集。训练轮数预先给定。以下目录必须未被上次实验占用。

```bash
python docs/chapter11/code/mini_llava.py --stage1-epochs 6 --stage2-epochs 12 --save-dir output/learner-mini
python docs/chapter11/code/infer_minillava.py --ckpt output/learner-mini --num-samples 40
```

**复跑记录。** 训练损失按阶段分开读。第一阶段从 2.971557 降到 2.142637，第二阶段从 1.983816 降到 0.016292。逐轮数值在本次生成的 `train_metrics.jsonl`。固定留出样本的类别答案命中 40/40。损失还包含结束符，不能从命中率反推损失。

| 40 条留出题的视觉输入 | 保持不变 | 本次损失 |
| --- | --- | ---: |
| 原图 | 问题、参数与原标签 | 0.0165 |
| 循环换图，40/40 张类别改变 | 同上 | 3.2559 |
| 全零图 | 同上 | 2.4416 |

原图损失较低，支持模型在这组图形上使用了视觉信息。留出样本仍来自同一合成程序，不能外推到自然图像。脚本检查前 4 条重载前后的 logits，本次最大绝对差为 0，小于 `1e-6`。另启推理进程也得到 40/40。

**提交物。** 随报告附数据生成参数、逐轮日志、对照表和重载命令。将 `output/learner-mini` 中的 `config.json`、`model.pt` 和模型说明打包放到自己的发布页，给出可下载地址和校验值，权重不提交到教材仓库。这里是本地复算示例，未单独发布模型。复现包的核对方法见[本地验收清单](./OFFLINE_LAB_MANUAL.md)。

返回[毕业模板](./CAPSTONE_TEMPLATE.md) · [第一课](../first_lesson.md)
