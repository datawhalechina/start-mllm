# Extra08 多模态推理与 RLVR 强化学习专题（Visual CoT & GRPO）

## 与正文如何对照读

本专题承接 [第四章 数据、训练与微调](../chapter4/第四章%20数据、训练与微调.md) 中的 DPO/GRPO 导论与 [第六章 评测体系与工程选型](../chapter6/第六章%20评测体系与工程选型.md)。第四章讨论了如何用 SFT 和偏好对齐减少幻觉；本专题聚焦 2025～2026 年多模态大模型最核心的能力跃迁——**如何用可验证奖励强化学习（RLVR）与视觉思维链（Visual CoT / Thinking with Images）显著提升几何数学、图表推理与空间定位能力**。

---

## 一、为什么多模态复杂推理不能只靠 SFT？

在 [MathVista](https://arxiv.org/abs/2310.02255)、[MMMU](https://arxiv.org/abs/2311.16502) 与 [MMMU-Pro](https://arxiv.org/abs/2409.02813) 等高难度多模态推理任务上，纯 SFT 面临三个瓶颈：
1. **高质量图文推理过程稀缺且昂贵**：人工标注每一步“先看图里哪条辅助线 → 再读哪个刻度 → 再列方程”成本极高。
2. **SFT 容易死记推理模板**：遇到未见过的新构图或干扰项时，模型容易“一本正经地按套路算出错误数字”。
3. **跨模态幻觉难以靠静态模仿根除**：模型在长思维链中容易越想越偏，逐渐忘记原图里的视觉事实。

受到 [DeepSeekMath / GRPO](https://arxiv.org/abs/2402.03300) 与 [DeepSeek-R1](https://arxiv.org/abs/2501.12948) 的启发，[Vision-R1](https://arxiv.org/abs/2503.18013) 等工作把**可验证奖励强化学习（RLVR，Reinforcement Learning with Verifiable Rewards）**系统引入多模态大模型：不再依赖昂贵的人类偏好打分模型（Reward Model），而是直接用**确定性规则/程序验证器**给每条生成的图文推理轨迹打分。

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

- **零方差样本问题**：若某道题太简单（$G$ 条全对，全为 1）或太难（$G$ 条全错，全为 0），则 $\text{std}=0$、$A_i=0$，该题不产生有效梯度——因此多模态 RLVR 训练前通常需要做**难度筛选（过滤全对/全错题）**或采用动态采样。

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
| **小模型冷启动塌缩** | 2B～4B 小模型直接上纯 RL 往往格式混乱、探索不出正确轨迹 | 先用少量高质量图文 CoT 做 **Cold-Start SFT**（参考 [Vision-R1](https://arxiv.org/abs/2503.18013)），再进 GRPO |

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

---

## 章末练习

1. 在视觉定位（Grounding）RLVR 中，如果只用“是否与真值框有交集（IoU > 0 即给 1 分）”作奖励，策略模型会学会什么作弊行为？为什么改用连续 IoU 奖励能堵住这个漏洞？
2. 某道几何题采样 $G=4$ 条轨迹，奖励分别为 `[1.0, 0.0, 0.0, 0.0]` 与 `[1.0, 1.0, 1.0, 1.0]`，分别说明哪一组能产生有效 GRPO 梯度，以及为什么训练前要过滤后一种样本。
3. 为什么 2B～4B 参数量的轻量多模态模型通常要先做 Cold-Start SFT 再跑 GRPO，而不是直接从基座模型做纯 RL？

<details>
<summary>参考答案与排查提示</summary>

1. 若只要 IoU > 0 就给满分，模型会直接输出覆盖整张图的 `[0, 0, 1, 1]` 框以保证 100% 拿满分；改用连续 $\text{IoU} = \frac{\text{交集面积}}{\text{并集面积}}$ 后，整图大框的分母（并集面积）极大，IoU 反而极低，迫使模型紧贴真实目标区域输出精确边界框。
2. 第一组均值 $0.25$、标准差 $>0$，答对的那条获得正优势、其余 3 条获得负优势，产生清晰梯度；第二组全对导致方差为 0、所有 $A_i=0$，空耗采样算力却不更新策略，因此需要按难度动态过滤。
3. 小模型初始指令遵循和长链推理能力较弱，纯 RL 采样时很难靠随机探索撞出既符合 `<think>/<answer>` 格式又答对的轨迹（全组 reward 为 0 导致无法起步）；先用少量高质量 CoT 做冷启动 SFT，能让模型先学会基本推理结构，再交给 RL 放大正确路径。

</details>

## 参考文献

1. Shao 等，2024，[DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)（GRPO 组相对策略优化算法来源）。
2. DeepSeek-AI，2025，[DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)（RLVR 可验证奖励强化学习与冷启动 SFT + RL 范式）。
3. Huang 等，2025，[Vision-R1: Incentivizing Reasoning Capability in Multimodal Large Language Models](https://arxiv.org/abs/2503.18013)（面向多模态大模型的冷启动与 GRPO 推理强化学习）。
4. Lu 等，2023，[MathVista: Evaluating Mathematical Reasoning of Foundation Models in Visual Contexts](https://arxiv.org/abs/2310.02255)（视觉数学推理核心基准）。
5. Yue 等，2024，[MMMU-Pro: A More Robust Multi-discipline Multimodal Understanding Benchmark](https://arxiv.org/abs/2409.02813)（抗纯文本捷径的高难度多学科多模态推理基准）。
6. Guan 等，2023，[HallusionBench: An Advanced Diagnostic Suite for Entangled Language Hallucination and Visual Illusion in Large Vision-Language Models](https://arxiv.org/abs/2310.14566)（语言先验压倒视觉事实的诊断基准）。

## 专题导航

- 上一专题：[Extra07 统一理解与生成及视觉生成专题](./Extra07-统一理解与生成及视觉生成专题.md)
- 返回：[专题目录](./README.md) | [扩展阅读](../扩展阅读.md) | [全书验证状态矩阵](../VERIFICATION_MATRIX.md)
