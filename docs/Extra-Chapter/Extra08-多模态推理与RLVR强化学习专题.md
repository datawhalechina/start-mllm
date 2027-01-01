# Extra08 多模态推理与 RLVR 强化学习专题（Visual CoT & GRPO）

## 与正文如何对照读

本专题承接 [第四章 数据、训练与微调](../chapter4/第四章%20数据、训练与微调.md) 中的 DPO/GRPO 导论与 [第六章 评测体系与工程选型](../chapter6/第六章%20评测体系与工程选型.md)。第四章讨论了如何用 SFT 和偏好对齐减少幻觉；本专题聚焦 2025～2026 年多模态大模型最核心的能力跃迁——**如何用可验证奖励强化学习（RLVR）与视觉思维链（Visual CoT / Thinking with Images）显著提升几何数学、图表推理与空间定位能力**。

---

## 一、为什么多模态复杂推理不能只靠 SFT？

在 [MathVista](https://arxiv.org/abs/2310.02255)、[MMMU](https://arxiv.org/abs/2311.16502) 与 [MMMU-Pro](https://arxiv.org/abs/2409.02813) 等高难度多模态推理任务上，纯 SFT 面临三个瓶颈：
1. **高质量图文推理过程稀缺且昂贵**：人工标注每一步“先看图里哪条辅助线 → 再读哪个刻度 → 再列方程”成本极高。
2. **SFT 容易死记推理模板**：遇到未见过的新构图或干扰项时，模型容易“一本正经地按套路算出错误数字”。
3. **跨模态幻觉难以靠静态模仿根除**：模型在长思维链中容易越想越偏，逐渐忘记原图里的视觉事实。

受到 [DeepSeekMath / GRPO](https://arxiv.org/abs/2402.03300) 与 [DeepSeek-R1](https://arxiv.org/abs/2501.12948) 的启发，[Vision-R1](https://arxiv.org/abs/2503.06749) 等工作把**可验证奖励强化学习（RLVR，Reinforcement Learning with Verifiable Rewards）**系统引入多模态大模型：不再依赖昂贵的人类偏好打分模型（Reward Model），而是直接用**确定性规则/程序验证器**给每条生成的图文推理轨迹打分。

---

## 二、多模态 RLVR 的核心闭环与可验证奖励设计

```mermaid
flowchart LR
    Q["图像 + 推理问题"] --> G["策略模型采样 G 条带 <think> 的推理轨迹"]
    G --> V["可验证奖励函数 R = R_acc + R_format"]
    V --> A["GRPO 组内相对优势 A_i = (r_i - mean) / std"]
    A --> U["策略梯度更新 + KL 散度约束"]
```

在多模态场景下，**可验证奖励 $R$ 怎么设计**决定了训练能否收敛：

| 多模态任务类型 | 确定性验证器（Accuracy Reward $R_{\text{acc}}$） | 格式奖励（$R_{\text{format}}$） | 常见作弊风险（Reward Hacking） |
| --- | --- | --- | --- |
| **几何 / 图表数学题** | 符号等价或数值容差校验（如 `SymPy` / 误差 $\le 10^{-2}$） | 强制输出 `<think>...</think><answer>...</answer>` | 在 `<answer>` 里并列写多个数字试图蒙混过关（须只抽最终答案） |
| **视觉定位（Grounding / BBox）** | 预测框与真值框的交并比 $\text{IoU}(B_{\text{pred}}, B_{\text{gt}}) \in [0, 1]$（连续奖励或阈值奖励 $\mathbb{I}[\text{IoU} \ge 0.5]$） | 严格校验 JSON / `[x1, y1, x2, y2]` 合法坐标范围 | 输出超大框覆盖整张图试图蹭到非零 IoU（连续 IoU 惩罚大框可自然抑制） |
| **结构化文档 / 多图比较** | 字段级精确匹配（`json_fields`）或多项选择精确匹配 | 合法 JSON 解析通过 | 跳过看图直接猜高频选项（需构造反事实/换图样本） |

### 组内相对优势（GRPO）速算

对同一道图文题采样 $G$ 条回答，得到奖励 $\{r_1, r_2, \dots, r_G\}$，组内归一化优势为：

$$A_i = \frac{r_i - \text{mean}(\{r_1,\dots,r_G\})}{\text{std}(\{r_1,\dots,r_G\}) + \varepsilon}$$

- **零方差组**　若组内奖励完全相同，则 $\text{std}=0$、$A_i=0$，这一组基于优势的策略项为零。奖励含格式分时，全错也可能有不同得分。动态采样可提高有区分度的组所占比例。
- **检查总损失**　[训练脚本](./code/rlvr_minillava_control.py) 还加了 `0.02 × KL`。即便该组优势全零，当前策略偏离参考分布时 KL 仍可能产生梯度，同批其他组也能更新参数。

同一个“格式和内容都对”的回答，流程图中两项按单位分相加得到 2，Notebook 的加权示例得到 `0.2 + 0.8 = 1`，MiniLLaVA 训练的门控奖励得到 `0.2 + 1.0 = 1.2`。最后一种要求格式正确才给内容分。

---

## 三、从“看一次想很久”到“边看边想（Thinking with Images）”

纯文本思维链（Visual CoT）有一个天然隐患：**思考步数越长，注意力离开头视觉 token 越远，模型越容易在推理后半段“脑补”出图里不存在的数字或物体**（在 [HallusionBench](https://arxiv.org/abs/2310.14566) 上尤为明显）。

最新多模态推理范式正在从「单次看图 + 长文本思考」演进为 **「边看边想（Thinking with Images / Agentic Visual Reasoning）」**：
1. 在 `<think>` 过程中，模型可以主动调用确定性视觉工具：**局部裁剪放大（crop & zoom）、旋转校正、画辅助线、写 Python 计算并校验**（与本仓库第八章的 `crop_image` 和旗舰项目的 `auto_crop` 思路一脉相承）。
2. 工具返回的新视觉局部图直接插入思维链中间，重新锚定视觉证据，显著降低长链条幻觉。

---

## 四、过思考（Overthinking）与工程落地权衡

| 现象 | 表现 | 工程对策 |
| --- | --- | --- |
| **简单题过思考** | 一道只需读出发票总额的简单题，模型输出 800 token 自我怀疑，延迟飙升 $10\times$ | 区分“快思考（Instruct）”与“慢思考（Thinking）”路由；或加长度惩罚 |
| **视觉漂移幻觉** | 长 `<think>` 中把原图 `6` 逐步改写成 `5` | 强制在 `<think>` 第一步先做“视觉事实抄录”，高难图改走 `auto_crop` 工具回看 |
| **有效奖励稀少** | 同一问题的候选全部格式错误，组内无法区分优劣 | 可先做冷启动 SFT，再用 GRPO。Huang 等的 [Vision-R1](https://arxiv.org/abs/2503.06749) 用约 20 万条多模态推理数据冷启动，随后在 1 万条多模态数学数据上训练。小模型上需另测有效组比例 |

---

> **离线交互式 Notebook**：可在无 GPU 环境下直接运行 [rlvr_grpo_lab.ipynb](./code/rlvr_grpo_lab.ipynb)，亲手演练格式/数值奖励、连续 IoU 防作弊与 GRPO 零方差过滤。

---

## RTX 4060 8GB 实验

从 DocQA v1.1 选取 6 道跨页和小字题。裁剪使用标注证据框。提示、输出预算和图像输入同时变化，无法单独估计推理提示的收益。未进行 RLVR 训练。

| 提示方式 | 生成上限 | 答对 | 平均输出 token | P50 (ms) |
| --- | ---: | ---: | ---: | ---: |
| 直接回答 | 48 | 4/6 | 9.8 | 1211.5 |
| Visual CoT | 220 | 4/6 | 134.5 | 11100.7 |
| Visual CoT 加标注裁剪 | 220 | 3/6 | 177.8 | 8998.3 |

[实验脚本](./code/run_extra_8gb_experiments.py) · [逐题记录与汇总](./results/rtx4060_qwen3_vl_2b_extra_experiments.json) · [环境与复跑步骤](./README.md)

### 奖励函数也需要一份反例集

参考答案为 `58.60`，任务要求只在一对标签内抄写两位小数。训练之前先手工检查下面四种字符串。

| 输出 | 格式 | 内容 |
| --- | --- | --- |
| `<answer>58.60</answer>` | 通过 | 正确 |
| `<answer>55.28</answer>` | 通过 | 错误 |
| `先猜 58.60，最后 <answer>55.28</answer>` | 有额外文字 | 最终答案错误 |
| `<answer>58.60` | 未闭合 | 不计正确 |

再测两个互相矛盾的完整标签。严格协议先拒绝重复块，再解析唯一结果。通用评测器允许的解释文字不一定符合训练奖励。读 [DeepSeekMath](https://arxiv.org/abs/2402.03300) 的组内相对优势时，想想一组输出全拿相同奖励，组内还能提供多少排序信号。

### 同样的奖励，学到的是看图还是答题格式？

[Same Reward, Different Skills](https://arxiv.org/abs/2610.01908)讨论了没有真实视觉信息的训练仍可能提升部分基准分数。设计一对题目完全相同、图中目标移动后答案必须改变的样本。分别记录格式合格率、单题正确率和成对答对率，再打乱图片检查性能。

可以先复算[真图与置零像素的参考答案损失](../projects/evidence_lab/README.md#prune)。它检查当前模型是否受图像影响。判断强化学习学到了什么，还需要在同一套干预题上对照训练前后与盲图训练组。

<a id="mini-rlvr"></a>

### MiniLLaVA 可验证奖励训练对照（GRPO-style 单步组相对策略梯度）

复用第十一章的 `MiniLLaVA`（32 词表、生成长度 2：格式标记 token `20` + 颜色答案 token `10～13`），在 RTX 4060 8GB（`torch 2.6.0+cu124`）上用严格可验证奖励（格式对 `+0.2`、格式且颜色均对再 `+1.0`）与排除 `<image>` 占位符的逐 token 精确分类分布 KL 正则（`β=0.02`），在种子 `17 / 42 / 73` 上固定训练预算（`G=8`、`batch=32`、120 步）。每次采样后仅执行一次 on-policy 参数更新，不复用旧策略轨迹，省略多轮更新中的重要性比率与裁剪。

每个种子从相同随机初始化分出两条路径：直接冷启动 120 步 GRPO，或先经同一份 12 步均衡 SFT 热身得到共享基线 `after_sft` 再分叉 3 臂（其中偏置提示以 90% 概率直接给出正确颜色提示、其余 10% 使用均衡提示，实际训练提示一致率约 92.5%）。在 32 组未见圆形测试图（128 题）上的 3 种子均值如下：

| 阶段 / 实验臂 | 格式率 | 单图准确率 | 四色全对 | 盲图准确率 | 提示一致率 | 提示翻转率 | 遮图翻转率 | 有效方差组（前10→后10步） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `before`（随机初始化） | 0.0% | 0.0% | 0.0% | — | — | — | — | — |
| `after_sft`（共享 12 步 SFT 热身） | 100.0% | 25.0% | 0.0% | 25.0% | 25.0% | 0.0% | 33.3% | — |
| `cold_visual_grpo`（冷启动 + 真实图） | 100.0% | 25.0% | 0.0% | 25.0% | 25.0% | 0.0% | 0.0% | 76.8% → 17.3% |
| `cold_biased_grpo`（冷启动 + 偏置提示） | 100.0% | 25.0% | 0.0% | 25.0% | **75.0%** | **83.3%** | 0.0% | 77.6% → 3.8% |
| `sft_visual_grpo`（热身 + 真实图） | 100.0% | **41.7%** | 0.0% | 25.0% | 25.0% | **0.0%** | **50.0%** | 83.1% → 43.6% |
| `sft_blind_grpo`（热身 + 全零盲图） | 100.0% | 25.0% | 0.0% | 25.0% | 25.0% | 0.0% | 0.0% | 81.4% → 84.5% |
| `sft_biased_grpo`（热身 + 偏置提示） | 100.0% | 25.0% | 0.0% | 25.0% | **100.0%** | **100.0%** | 0.0% | 83.8% → 2.3% |

从逐题归档可以直接看到三点：

1. **相同的 25% 准确率隐藏着完全不同的机制**：`cold_visual_grpo` 塌缩为猜固定单色（提示翻转率 `0%`、遮图翻转率 `0%`）；而 `cold_biased_grpo`（提示一致率 `75.0%`、提示翻转率 `83.3%`）与 `sft_biased_grpo`（均达 `100.0%`）学会了跟随提示捷径，且训练后期有效方差组跌至 `2.3%～3.8%`，几乎失去看图更新的梯度信号。
2. **共享 SFT 热身后，是否给真图决定后续 RLVR 能否学到视觉依赖**：`sft_visual_grpo` 在种子 42 与 73 上单图准确率均由 `25.0%` 升至 `50.0%`、遮图翻转率升至 `75.0%`（3 种子均值 `41.7%` / `50.0%`）且提示翻转率保持 `0%`；同一起点的 `sft_blind_grpo` 退回 `25.0%` 且遮图翻转率归零。
3. **适用边界**：本实验是 2-token 合成颜色分类的真实参数更新对照，不包含多步视觉思维链或复杂推理，且 120 步内 `sft_visual_grpo` 仍未实现四色全对（`0%`），不能外推为大规模 VLM 推理强化学习的性能结论。

```bash
# 纯标准库离线复算归档与回归测试（无需 GPU/PyTorch）
python docs/Extra-Chapter/code/rlvr_minillava_control.py docs/Extra-Chapter/results
python -m unittest discover -s docs/tests -p test_extra08_rlvr_control.py -v

# 重跑真机实验（写到全新目录；无 GPU 时可加 --device cpu）
python docs/Extra-Chapter/code/rlvr_minillava_control.py output/rlvr-study --measure
```

[实验脚本](./code/rlvr_minillava_control.py) · [15 组完整逐题归档](./results/rlvr_minillava_control.jsonl) · [离线回归测试](../tests/test_extra08_rlvr_control.py)

---

## 章末练习

1. 在视觉定位（Grounding）RLVR 中，如果只用“是否与真值框有交集（IoU > 0 即给 1 分）”作奖励，策略模型会学会什么作弊行为？为什么改用连续 IoU 奖励能堵住这个漏洞？
2. 对同一道题采样 4 条轨迹，奖励分别为 `[1.0, 0.0, 0.0, 0.0]` 与 `[1.0, 1.0, 1.0, 1.0]`。哪组提供排序信号？加入 KL 正则后能否仅凭奖励判断参数会不会更新？
3. 为什么 2B～4B 参数量的轻量多模态模型通常要先做 Cold-Start SFT 再跑 GRPO，而不是直接从基座模型做纯 RL？

> **给第 3 题挑错**　题干预设了小模型需要热身，下面的第 3 条也是一份待批改的草稿。先指出缺少哪组对照，再把问题改写为可检验的假设。同一类题连续出现整组零奖励，你会先改判分器、题目难度还是尝试冷启动 SFT？哪组结果会让你放弃额外的 SFT？

<details>
<summary>前两题参考答案、第 3 题的错误示范及批改意见</summary>

1. 若只要 IoU > 0 就给满分，模型会直接输出覆盖整张图的 `[0, 0, 1, 1]` 框以保证 100% 拿满分；改用连续 $\text{IoU} = \frac{\text{交集面积}}{\text{并集面积}}$ 后，整图大框的分母（并集面积）极大，IoU 反而极低，迫使模型紧贴真实目标区域输出精确边界框。
2. 第一组均值 $0.25$，第一条优势为正，其余三条为负。第二组全对且奖励相同，优势全为 0。它没有组内排序信号，能否更新还要看 KL 等损失项和同批其他组。
3. 小模型初始指令遵循和长链推理能力较弱，纯 RL 采样时很难靠随机探索撞出既符合 `<think>/<answer>` 格式又答对的轨迹（全组 reward 为 0 导致无法起步）；先用少量高质量 CoT 做冷启动 SFT，能让模型先学会基本推理结构，再交给 RL 放大正确路径。

**第 3 条的批改意见**　草稿直接从参数量推到了训练顺序。单个项目采用热身，只能证明该做法在这份设置里被试过。先抽查原始回答，区分格式解析失败和内容全错。用同一组题、相同采样次数比较直接训练与短暂 SFT 热身，单列热身成本。观察奖励有差异的组占比、未见题正确率和遮图对照。若只提高格式率，或对照组的有效组比例和留出表现同样好，就没有足够依据增加 SFT。

</details>

## 参考文献

1. Shao 等，2024，[DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)（GRPO 组相对策略优化算法来源）。
2. DeepSeek-AI，2025，[DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)（RLVR 可验证奖励强化学习与冷启动 SFT + RL 范式）。
3. Huang 等，2025，[Vision-R1: Incentivizing Reasoning Capability in Multimodal Large Language Models](https://arxiv.org/abs/2503.06749v4)（见 v4 摘要中的冷启动数据和 GRPO 训练设置）。
4. Lu 等，2023，[MathVista: Evaluating Mathematical Reasoning of Foundation Models in Visual Contexts](https://arxiv.org/abs/2310.02255)（视觉数学推理核心基准）。
5. Yue 等，2024，[MMMU-Pro: A More Robust Multi-discipline Multimodal Understanding Benchmark](https://arxiv.org/abs/2409.02813)（抗纯文本捷径的高难度多学科多模态推理基准）。
6. Guan 等，2023，[HallusionBench: An Advanced Diagnostic Suite for Entangled Language Hallucination and Visual Illusion in Large Vision-Language Models](https://arxiv.org/abs/2310.14566)（语言先验压倒视觉事实的诊断基准）。

## 专题导航

- 上一专题：[Extra07 统一理解与生成及视觉生成专题](./Extra07-统一理解与生成及视觉生成专题.md)
- 返回：[专题目录](./README.md) | [扩展阅读](../扩展阅读.md) | [全书验证状态矩阵](../VERIFICATION_MATRIX.md)
- 下一专题：[Extra09 多模态 RAG 与视觉文档检索专题](./Extra09-多模态RAG与视觉文档检索专题.md)
