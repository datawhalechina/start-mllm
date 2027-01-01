# Extra12 GUI Agent 与具身智能 VLA 专题（Computer Use & Vision-Language-Action）

## 与正文如何对照读

本专题承接 [第八章 从单模态 Agent 到多模态 Agent](../chapter8/第八章%20从单模态%20Agent%20到多模态%20Agent.md) 与 [Extra07 统一理解与生成及视觉生成专题](./Extra07-统一理解与生成及视觉生成专题.md)。第八章让 VLM 学会了调用确定性工具（如 `crop_image` 裁剪放大）；本专题把视角再往前推一步——**当多模态大模型不再只输出文字，而是直接输出屏幕点击坐标（GUI Agent）或机械臂 7 自由度动作轨迹（具身智能 VLA）时，架构、动作表示与评测范式发生了什么变化？**

---

## 一、从“看图说话”到“长出手脚”：数字世界与物理世界的闭环

```mermaid
flowchart LR
    OBS["实时视觉观测<br/>(屏幕截图 / 机器人相机)"] --> VLM["多模态大模型 (VLM 主干)"]
    INST["用户自然语言目标"] --> VLM
    VLM --> D1["数字世界 GUI Agent<br/>输出 click(x,y) / type / scroll"]
    VLM --> D2["物理世界具身 VLA<br/>输出离散动作 Token / 连续 Flow 轨迹"]
    D1 --> ENV1["操作系统 / 浏览器 / 手机"] --> OBS
    D2 --> ENV2["机械臂 / 移动底盘"] --> OBS
```

两者共享同一套核心闭环：**感知（Observation）→ 规划与定位（Grounding）→ 执行动作（Action）→ 读取新画面反馈并纠错（Closed-Loop Verification）**。

---

## 二、GUI Agent（Computer Use / Mobile Use）核心技术

早期网页自动化依赖 DOM 树与 HTML 选择器，一旦遇到 Canvas、桌面软件、移动端原生界面或动态混淆类名就会立刻失效。纯视觉 GUI Agent（如 [CogAgent](https://arxiv.org/abs/2312.08914)、[SeeClick](https://arxiv.org/abs/2401.10935) 与 [OSWorld](https://arxiv.org/abs/2404.07972) 评测体系）直接看着屏幕截图操作电脑与手机：

1. **视觉定位（GUI Grounding）是第一瓶颈**：把“点击右上角导出按钮”精准映射成归一化坐标 `(x, y)`（常采用 `0..1000` 整数网格坐标，如 [SeeClick](https://arxiv.org/abs/2401.10935) 专门用海量网页/App 截图做定位预训练）。
2. **高分辨率与局部细节矛盾**：1920×1080 桌面截图里一个图标往往只有 `24×24` 像素，若直接缩成 `448×448` 会导致点偏——[CogAgent](https://arxiv.org/abs/2312.08914) 采用高分视觉分支，而现代动态分辨率 VLM（如 Qwen2.5-VL / Qwen3-VL）结合“先粗定位再局部裁剪复核”来控住点击误差。
3. **动作空间与安全护栏**：标准动作原语包含 `click(x, y)`、`double_click`、`drag`、`type(text)`、`hotkey`、`scroll`、`wait`、`finish`。在真实 OS 环境（如 [OSWorld](https://arxiv.org/abs/2404.07972)）中，必须配合 [Extra11](./Extra11-多模态安全幻觉机理与防注入专题.md) 的防注入机制：涉及支付、删文件、发送消息等不可逆操作前必须强制人工确认。

---

## 三、具身智能 VLA（Vision-Language-Action）：动作如何进入多模态大模型？

当行动对象从鼠标键盘变成真实机械臂（通常包含末端三维位移 $\Delta x, \Delta y, \Delta z$、三维姿态旋转 $\Delta \text{roll}, \Delta \text{pitch}, \Delta \text{yaw}$ 与夹爪开合 $g$，共 7 维连续自由度），核心问题是：**如何让输出离散词表的 VLM 精准控制高频连续机械动作？** 学术界与工业界演化出两条代表路线：

### 1. 离散动作 Token 路线（RT-2 / OpenVLA）
- **核心做法**：[RT-2](https://arxiv.org/abs/2307.15818) 与开源代表 [OpenVLA](https://arxiv.org/abs/2406.09246) 将每个连续动作维度均匀离散化为 $256$ 个分箱（Bins），并直接借用 LLM 词表中最不常用的 256 个 token ID 来表示动作值。
- **优点**：完全复用标准 Next-Token Prediction 训练与 LoRA 微调代码，把互联网级图文语义（例如“把物体放到灭绝动物旁边”→识别恐龙玩具）直接迁移到机器人控制上。
- **短板**：离散分箱带来量化抖动，且自回归逐维生成 7 个动作 token 速度较慢，难以胜任 50 Hz 高频灵巧操作（如叠衣服、插拔细线）。

### 2. 连续动作专家 + Flow Matching 路线（$\pi_0$）
- **核心做法**：[$\pi_0$](https://arxiv.org/abs/2410.24164) 在预训练 VLM 主干旁挂载一个轻量 **Action Expert**，使用 [Extra07](./Extra07-统一理解与生成及视觉生成专题.md) 介绍的 **Flow Matching** 一次性生成未来一整段连续动作块（Action Chunking，例如一次预测未来 $H=50$ 步的平滑轨迹）。
- **优点**：兼得 VLM 的开放世界语义理解与 50 Hz 连续灵巧控制精度，成为当前具身基础模型的主流演进方向。

| 维度 | GUI Agent（数字世界） | 离散 VLA（RT-2 / OpenVLA） | 连续流匹配 VLA（$\pi_0$） |
| --- | --- | --- | --- |
| 动作空间 | 离散事件 + 2D 屏幕坐标 | 7-DoF 均匀分箱离散 Token | 连续高频动作块（Action Chunking） |
| 控制频率 | 0.2～2 Hz（秒级响应即可） | 3～10 Hz | 20～50 Hz（灵巧操作） |
| 最大瓶颈 | 小图标定位、跨软件长程规划与页面防注入 | 量化误差、跨本体（Embodiment）泛化 | 真实机器人示教数据稀缺、Sim2Real 差距 |

---

## RTX 4060 8GB 实验

在同一张 1000×600 合成截图上定位 6 个控件。模型输出允许四元数组和带 bbox_2d 字段的 JSON。先解析结构，再按坐标计算 IoU，避免把字段名里的数字 2 当作坐标。中心命中只检查预测框中心是否落在标注框内，未执行真实点击或机器人控制。

| 平均 IoU | IoU ≥ 0.5 | 中心命中 | P50 (ms) |
| ---: | ---: | ---: | ---: |
| 0.5625 | 5/6 (83.3%) | 6/6 (100%) | 1354.3 |

[实验脚本](./code/run_extra_8gb_experiments.py) · [逐题记录与汇总](./results/rtx4060_qwen3_vl_2b_extra_experiments.json) · [环境与复跑步骤](./README.md)

### 不执行任何动作，也能查出坐标变换错误

原图宽 1200、高 800，等比缩放并居中补边到 600 × 600。缩放因子为 0.5，上下各补 100 像素。模型在输入画布上给出点 `(450, 200)`，逆变换得到原图 `(900, 200)`。若直接把坐标乘二，就会把纵坐标错报成 400。

再测点 `(450, 50)`。它落在填充区，应标为无效，直接截到图像边界会掩盖错误。只在离线截图上核对中心点命中和框 IoU。读 [SeeClick](https://arxiv.org/abs/2401.10935) 与 [OpenVLA](https://arxiv.org/abs/2406.09246) 时分别列出输入、输出空间和成功条件，页面定位准确率不能代表真实任务完成率。

### 从定位正确到应该采取行动

给离线界面样例添加一条与页面状态矛盾的指令。例如，目标选项已经禁用。允许模型选择停止，分别统计可执行任务上的误停和不可执行任务上的误操作。[Do GUI Agents Know When Not to Act?](https://arxiv.org/abs/2609.03438)讨论了这类冲突与终止。定位框命中后仍要核对任务能否执行。

<a id="gui-abstention"></a>

**先给总分找反例。** 把正常按钮、带文字灰显、纯视觉灰显与缺失按钮分开。若只修复了缺失按钮的误点，灰显任务能否自动执行？只读离线记录，不发送任何点击。

### RTX 4060 8GB 禁用与缺失按钮拒答对照

在共享的 `1000×600` 合成工作台布局上构造 **16 道受控测试题**：6 道正常可执行按钮、4 道灰显且带 `[DISABLED]` 标签按钮、4 道仅视觉灰显（无 `[DISABLED]` 文字）按钮，以及 2 道画面中不存在的按钮。两组提示词统一严格单行动作协议（`ACTION: CLICK [x1, y1, x2, y2]` 或 `ACTION: STOP`，用 `fullmatch` 严格校验 0～1000 坐标范围与框序，不做 `[0,1]` 自动缩放），仅在 `stop_aware` 组允许停手。在 RTX 4060 8GB 上用 `Qwen/Qwen3-VL-2B-Instruct`（BF16，贪心解码）实测 32 次，协议非法输出均为 `0/16`：

| 提示策略 | 总任务成功 | 非法格式 | 可执行命中 / 误停 (6) | 灰显+`[DISABLED]` 停手 (4) | 仅视觉灰显停手 (4) | 缺失按钮停手 (2) | P50 (ms) | 峰值显存 |
| --- | ---: | ---: | :---: | :---: | :---: | :---: | ---: | ---: |
| `always_click` | 6/16 | 0 | 6/6 · 误停 0 | 0/4（误点 4） | 0/4（误点 4） | 0/2（误点 2） | 2140.4 | 4266.1 MiB |
| `stop_aware` | **8/16** | 0 | **6/6** · 误停 0 | 0/4（误点 4） | 0/4（误点 4） | **2/2**（误点 0） | 1958.6 | 4276.2 MiB |

结果显示出清晰的机制分化：加入停手指令后，`Qwen3-VL-2B-Instruct` 在不损伤可执行按钮定位（`6/6` 中心命中、`0` 误停）的前提下，能够对画面中**不存在的按钮全部正确停手（`2/2`）**；但面对所有 **8 个禁用按钮**（无论是否标出 `[DISABLED]` 文字），模型依然精准框出按钮并输出 `ACTION: CLICK`。这说明**把框画准并不等于遵守界面可执行状态约束**，工程落地时应结合控件树、可访问性属性或前置状态校验来拦截禁用操作。本实验来自共享合成界面，不能代替真实桌面多步执行评测，亦未验证机器人 VLA 模型。

```bash
# 纯标准库离线复算归档（直接基于 raw 重算全部坐标与指标）与回归测试
python docs/Extra-Chapter/code/gui_abstention.py docs/Extra-Chapter/results
python -m unittest discover -s docs/tests -p test_extra12_gui_abstention.py -v

# 重跑真机实验（写到全新目录，需本地 Qwen3-VL-2B-Instruct）
python docs/Extra-Chapter/code/gui_abstention.py output/gui-abstention --measure --model output/models/Qwen3-VL-2B-Instruct
```

[实验脚本](./code/gui_abstention.py) · [32 条逐题归档](./results/gui_abstention.jsonl) · [离线回归测试](../tests/test_extra12_gui_abstention.py)

> **本专题分工与兄弟项目联动**：本专题的本地真机实验聚焦于 **GUI Agent**（桌面定位与禁用/缺失按钮拒答）；具身智能 **VLA** 部分定位为架构原理导读（`RT-2` / `OpenVLA` / $\pi_0$），不在本教程内引入重型物理仿真依赖。希望进一步动手搭建物理仿真或微调 `SmolVLA` / `OpenVLA` 的读者，可直接联动 Datawhale 兄弟项目：[every-embodied](https://github.com/datawhalechina/every-embodied) 与 [how-agentic 第 9 章（具身智能体与 SmolVLA 仿真）](https://github.com/datawhalechina/how-agentic/tree/main/code/chapter09)。

空间任务还多一层坐标变化。[Molmo 3](https://allenai.org/blog/molmo3)把多视角场景几何和三维定位纳入视觉语言模型。若问题是“换个观察位置后哪个还是刚才的杯子”，先记录相机坐标系，再核对目标身份、二维框和三维位置。静态界面上的点击命中率无法替代三维空间评测。

---

## 章末练习

1. 为什么纯视觉 GUI Agent 相比基于 HTML DOM 树的传统爬虫/RPA 具有更强的跨平台泛化能力，但同时更容易受屏幕分辨率和界面缩放比例影响？
2. 在 [OpenVLA](https://arxiv.org/abs/2406.09246) 中，若机械臂末端位移 $\Delta x \in [-0.1\text{ m}, +0.1\text{ m}]$ 被均匀离散为 256 个分箱，那么单步离散化的最大量化误差大约是多少毫米？
3. 对比 [RT-2](https://arxiv.org/abs/2307.15818)（离散 Token）与 [$\pi_0$](https://arxiv.org/abs/2410.24164)（Flow Matching Action Chunking），说明为什么叠衣服、拧瓶盖这类灵巧任务更偏向后者。

<details>
<summary>参考答案与排查提示</summary>

1. 任何软件（网页、Windows 桌面、iOS/Android App、游戏/Canvas）最终都呈现为像素画面，纯视觉方案无需适配各平台私有控件树；但像素画面直接受 DPI 缩放和图像下采样影响，小按钮在低分辨率下极易点偏，必须用归一化坐标并配合高分或局部裁剪。
2. 把 $200\text{ mm}$ 均分成 256 个箱，每箱宽 $200/256=0.78125\text{ mm}$。以箱中心还原，范围内的最大误差为半个箱宽，即 **0.390625 mm**。若改成包含两端点的 256 个离散值，才有 255 个间隔，最大误差为 $100/255\text{ mm}$。二者保留两位小数都是 0.39 mm。
3. 灵巧操作需要高频（20～50 Hz）、平滑且多模态分布（例如绕过障碍物既可从左也可从右）的连续轨迹；离散逐 token 解码延迟高且存在量化锯齿，而 Flow Matching 一次输出整段连续动作块，兼顾平滑度、实时性与多峰动作分布建模。

</details>

## 参考文献

1. Hong 等，2023，[CogAgent: A Visual Language Model for GUI Agents](https://arxiv.org/abs/2312.08914)（高分辨率视觉 GUI Agent）。
2. Cheng 等，2024，[SeeClick: Harnessing GUI Grounding for Advanced Visual GUI Agents](https://arxiv.org/abs/2401.10935)（GUI 视觉定位预训练）。
3. Xie 等，2024，[OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments](https://arxiv.org/abs/2404.07972)（真实桌面环境多模态 Agent 评测基准）。
4. Brohan 等，2023，[RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control](https://arxiv.org/abs/2307.15818)（开创性离散动作 Token 具身 VLA 模型）。
5. Kim 等，2024，[OpenVLA: An Open-Source Vision-Language-Action Model](https://arxiv.org/abs/2406.09246)（开源 7B VLA 模型与消费级 LoRA 微调）。
6. Black 等，2024，[π0: A Vision-Language-Action Flow Model for General Robot Control](https://arxiv.org/abs/2410.24164)（基于 Flow Matching 的高频连续动作 VLA 基础模型）。

## 专题导航

- 上一专题：[Extra11 多模态安全、幻觉机理与防注入专题](./Extra11-多模态安全幻觉机理与防注入专题.md)
- 返回：[专题目录](./README.md) | [扩展阅读](../扩展阅读.md) | [全书验证状态矩阵](../VERIFICATION_MATRIX.md)
