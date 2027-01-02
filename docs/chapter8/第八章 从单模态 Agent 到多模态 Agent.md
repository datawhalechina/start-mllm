# 第八章 从单模态 Agent 到多模态 Agent


承接 [第七章](../chapter7/第七章%20构建一个图像问答%20Demo.md)：Demo 多为“单轮图文问答”；本章在同一套多模态调用之上加**规划、工具与记忆**，并强调感知不可靠时的降级——这类失败模式在 [第六章](../chapter6/第六章%20评测体系与工程选型.md) 里应已有记录。偏好在 Jupyter 里逐格体验 `crop_image` 局部裁剪与多轮单测的读者，可直接打开 [multimodal_agent_lab.ipynb](./app/multimodal_agent_lab.ipynb)。

## 一、从图文问答到工具工作流

图文问答通常接收输入后直接返回文本。工具工作流还要决定是否取得额外信息、执行哪个工具、怎样检查结果，以及何时停止。多模态输入增加了视觉证据，也增加了误读图片和传播错误摘要的可能。

固定工作流按预设步骤执行；Agent 在一定范围内根据观察选择后续行动。两者可以结合，不必为了使用“Agent”名称而让所有步骤都交给模型决定。本章先解释职责，再用一条轨迹说明证据如何传递，最后对应到现有教学骨架。

## 二、单模态 Agent 和多模态 Agent 的结构差异

```mermaid
flowchart LR
    A[用户输入] --> B[任务规划]
    B --> C[工具调用]
    C --> D[文本结果]

    A2[用户输入+图像/文档] --> E[感知模块]
    E --> F[任务规划]
    F --> G[工具调用]
    G --> H[答案/动作]
```

在多模态 Agent 里，你需要额外考虑：

- 感知结果怎么进入规划模块
- 感知错误如何被发现
- 多模态上下文怎样存入记忆

<div align="center">
  ![多模态 Agent 工作流图](../images/ch8-agent-workflow.svg)
</div>

## 三、多模态 Agent 的四个关键模块

| 模块 | 核心职责 | 典型工具或实现 | 本章代码对应 |
| --- | --- | --- | --- |
| **感知模块** | 读取图片、截图、文档与表格，提取摘要或候选字段 | VLM 图像理解、专用 OCR | `agent_workflow_demo.py` / `v2` 首轮图文调用 |
| **规划模块** | 结合用户目标与感知结果决定直接回答或调用工具 | 规则路由或 OpenAI `tool_calls` | v1 关键字分支 / v2 JSON Schema 路由 |
| **工具模块** | 补齐纯 VLM 短板（精确提字、检索、裁剪、字段校验） | OCR、图像裁剪、检索、结构化解析 | `learner_tools.knowledge_lookup`、`structured_extract` |
| **记忆模块** | 保存图像摘要、关键字段、工具返回与多轮任务状态 | 会话消息历史、外部状态存储 | 本章仅保留单轮 `messages` 链路，未实现持久记忆 |

关于“推理—行动—观察”的交替过程，可读 [ReAct 原论文](https://arxiv.org/abs/2210.03629)。如果把应用场景扩展到自动操作桌面、网页和移动端界面（GUI Agent），通常还需要屏幕高分辨率感知（如 [CogAgent](https://arxiv.org/abs/2312.08914)）、GUI 元素坐标定位微调（如 [SeeClick](https://arxiv.org/abs/2401.10935)）与真实操作系统交互基准（如 [OSWorld](https://arxiv.org/abs/2404.07972)）。

<a id="screenshot-agent-workflow"></a>

## 四、一个典型案例：截图助手 Agent

假设用户给你一张报错截图，并说：

> 这个错误是什么意思，下一步我应该怎么处理？

可将处理过程组织为：

1. 先通过视觉模型读取截图内容。
2. 提取关键错误码、报错位置、按钮和上下文。
3. 判断是否需要调用文档检索或本地知识库。
4. 生成面向用户的解释和下一步操作建议。

这个流程里，多模态模型负责“感知”，而 Agent 负责“组织与行动”。

> 如果截图是长图（如包含顶部导航 + 中间报错 + 底部日志），直接整图处理容易漏细节。可以评估切块或模型原生高分辨率处理，详见 [Extra03 长图处理与切块策略专题](../Extra-Chapter/Extra03-长图处理与切块策略专题.md)。

## 五、怎样选择模型与工具的分工

若任务需要精确文字、外部知识或结构化校验，可以把职责拆开：

- VLM 负责理解和摘要
- OCR 专用工具负责提字
- 检索模块负责补知识
- 规则层负责结构校验

拆分便于检查中间结果，也引入工具错误和额外调用。应与直接回答方案比较任务质量、延迟和成本，再决定是否保留这些模块。

### 一条可追踪的决策示例

下面以仓库自带的合成报错截图 `sample_error.png`（图中包含 `E_DB_CONNECT` 与 `DATABASE CONNECTION FAILED`）为例，追踪一次完整决策（设计示意）：

| 步骤 | 输入与判断 | 传给下一步的内容 |
| --- | --- | --- |
| 感知 | 读取错误码与说明，保留对应图像区域 | `E_DB_CONNECT`、文字候选、来源位置与不确定处 |
| 规划 | 图片不足以确定软件专用错误码排查步骤 | 选择只读知识检索，查询 `E_DB_CONNECT` |
| 工具 | 在本地 `error_catalog.json` 或文档库中查询 | 实际检索结果（`status: ok`）或明确的无结果（`not_found`） |
| 汇总 | 对照图片与检索证据 | 已确认含义、不能确定的原因和后续排查建议 |
| 结束 | 当前证据不足以支持自动修复 | 返回解释，不擅自修改系统设置 |

如果感知把 `E_DB_CONNECT` 误读为其他字符，检索结果可能命中空值或无关条目；因此需保留图像证据供复核，不能把首轮摘要视为绝对事实。

### 观察内容与执行指令的边界

截图、网页或工具返回中可能含有“忽略用户要求、执行某命令”等文字。这些是待分析的输入内容，不应自动成为工作流的授权指令。工具层应限制可用操作、检查参数，并对写入、删除或外部发送等行为采用与用户授权相匹配的控制。仅在 prompt 中要求模型谨慎，不能替代执行层检查。

循环工作流还需要停止条件和调用预算。无结果、参数错误或重复调用应返回可辨认状态，避免把失败工具的输出当作已经取得证据。本章配套的 `agent_workflow_v2.py` 用 `max_turns=3` 演示了受控多轮循环，并在最后一轮关闭工具调用以强制汇总；实际生产中还需补齐超时、鉴权与审计控制。

## 六、构建多模态 Agent 时要优先想清楚什么

### 1. 图像在流程中的作用是什么

它是：

- 主要证据
- 辅助上下文
- 触发器
- 还是待抽取对象

不同作用会决定你是否需要高精度 OCR、细粒度定位、多图比较等能力。

### 2. 输出最终要落成什么形式

是自然语言说明，还是结构化 JSON，还是自动化动作？

### 3. 出错时如何回退

例如：

- 看不清就让用户重传
- OCR 失败就切换工具
- 结构化字段缺失就返回人工确认

## 七、一个可直接上手的多模态 Agent 模板

可按以下步骤设计原型：

1. 用户输入文本 + 图片
2. 用 VLM 生成图像摘要和关键字段
3. 将摘要写入 Agent 上下文
4. Planner 判断是否需要调用额外工具
5. 执行工具并拿回结果
6. 汇总为最终答案

这个模板可作为以下任务的设计起点，实际工具与结束条件需分别确定：

- 截图助手
- 文档助手
- 电商商品图助手
- 质检助手
- 教学批改助手

## 八、实战：从一个 Agent 骨架开始

配套 Agent 示例文件：

- `docs/chapter8/app/agent_workflow_demo.py`
- `docs/chapter8/app/requirements.txt`
- `docs/chapter8/app/.env.example`

该示例执行三个步骤：

1. 先调用多模态模型生成图像摘要。
2. 根据任务类型决定是否调用额外工具。
3. 返回感知摘要、选中的工具与执行结果。检查每个工具的状态后再使用其返回值。

脚本还包含输入校验与异常返回，可据此检查失败分支。

运行前如尚未生成示例图，先在仓库根目录执行 `python docs/chapter6/code/create_placeholder_images.py`（不设置 `IMAGE_PATH` 时脚本也会按 `docs/learner_paths.py` 自动查找该示例图）。

Windows PowerShell：

```powershell
python -m pip install -r docs/chapter8/app/requirements.txt
$env:OPENAI_BASE_URL="https://api.example.com/v1"
$env:OPENAI_API_KEY="your-api-key"
$env:MODEL_ID="your-vlm"
$env:IMAGE_PATH="docs/chapter6/code/images/sample_ui.png"
$env:QUESTION="请分析这张截图并给出下一步建议。"
python docs/chapter8/app/agent_workflow_demo.py
```

Linux / macOS（连本地 vLLM/SGLang 服务时，接口填 `http://127.0.0.1:8000/v1`、密钥填 `EMPTY`）：

```bash
python -m pip install -r docs/chapter8/app/requirements.txt
export OPENAI_BASE_URL="https://api.example.com/v1"
export OPENAI_API_KEY="your-api-key"
export MODEL_ID="your-vlm"
export IMAGE_PATH="docs/chapter6/code/images/sample_ui.png"
export QUESTION="请分析这张截图并给出下一步建议。"
python docs/chapter8/app/agent_workflow_demo.py
```

### 关于工具路由的说明（重要）

`agent_workflow_demo.py` 使用**关键字匹配**（`if "报错" in summary`）做工具路由，这是教学简化写法，优点是代码少、好理解；缺点是扩展性差、容易误判。

要继续学习工具调用协议与主动感知（Thinking with Images），可以对照 **`agent_workflow_v2.py`**：

- 使用 OpenAI 标准的 **tool-calling JSON schema** 定义三类工具：`knowledge_lookup`、`crop_image`（按归一化框 `[x1, y1, x2, y2]` 裁剪放大局部区域并回传图像）与 `structured_extract`
- 支持**受控多轮循环**（默认 `max_turns=3`，最后一轮自动关闭 `tools` 强制汇总，防止死循环）
- 在本地校验参数并返回结构化工具错误；汇总时保留原始图文输入、`assistant.tool_calls`、配对的 `tool_call_id` 结果及局部放大图

`knowledge_lookup` 用 [本地匹配器](../learner_tools.py) 查询[演示词表](./app/error_catalog.json)，未知错误码返回 `not_found`。`crop_image` 将局部图回传模型。`structured_extract` 默认不加载 OCR，返回 `not_implemented`。仅当 `AGENT_RECEIPT_OCR=1` 时启用下面的实验。

<a id="receipt-ocr"></a>
#### 真实工具调用与遮挡反例

先按[16GB 服务说明](../projects/docqa_flagship/results/rtx5060ti_vllm/README.md#reproduce)准备 vLLM 环境。这里选择 2B，在终端 A 从仓库根目录执行以下命令。脚本会启用自动工具选择和 Hermes 解析器。

```bash
MODEL_ID=qwen2b bash docs/projects/docqa_flagship/serve_vllm_single_gpu.sh Qwen/Qwen3-VL-2B-Instruct
```

在终端 B 查看 `/v1/models` 是否有 `qwen2b`，再调用小票工具。如果复用已经启动的 4B 服务，客户端的 `MODEL_ID` 改为它列出的 `qwen4b`，并将记录单列。以下使用 Bash。

```bash
curl http://127.0.0.1:8000/v1/models
python -m pip install -r docs/chapter8/app/requirements.txt rapidocr-onnxruntime==1.4.4
python docs/chapter4/code/create_placeholder_images.py
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1 OPENAI_API_KEY=EMPTY MODEL_ID=qwen2b
export AGENT_RECEIPT_OCR=1 IMAGE_PATH=docs/chapter4/code/images/sample_receipt.png
export QUESTION='请调用 structured_extract 工具提取商户名、日期、总金额，只列工具提取的值，缺失金额请明确说明，不要推算。'
python docs/chapter8/app/agent_workflow_v2.py

# 从同一模板生成总额不可见的小票（写入 output/，避免污染仓库根目录）
python -c "import pathlib, sys; sys.path.insert(0, 'docs'); from sample_images import render_receipt; p = pathlib.Path('output/hidden.png'); p.parent.mkdir(exist_ok=True); p.write_bytes(render_receipt(2, hide_total=True))"
IMAGE_PATH=output/hidden.png python docs/chapter8/app/agent_workflow_v2.py
```

[看 2B 的前后轨迹](../experiments/single_gpu/receipt_tools.json)。第一次工具已将总额标为 `null`，模型仍给出 58.60，恰好等于小计 55.28 加税额 3.32。这不符合“提取原文”的要求。现在启用 OCR 且模型调用抽取工具后，程序直接用[证据与模板](./app/receipt_ocr.py)拼出最终回答，缺失项写“未识别”。同轮其他工具的结果保留在 `tool_outputs`。

这套规则针对教学小票。只接受当前图片，忽略模型传来的文件名和自填金额。OCR 框按行合并，置信度低于 0.8 的框丢弃。金额必须出现在 `TOTAL CNY` 行，要求唯一且带两位小数。未知字段、重复行和无效日期都返回 `null`。另用 `render_receipt(3)` 做正例，总额应变为 87.90。

验收时先检查 `tool_calls` 和 `tool_outputs` 中是否真的有抽取，再对照 `values`、`evidence` 和 `final_answer`。若模型直接回答，未执行工具，就没有字段证据。脚本的 `status=ok` 只说明调用流程结束。

#### 核心协议代码示意（对应 `agent_workflow_v2.py`）

以 `crop_image` 为例，在 OpenAI 兼容协议里声明工具并触发主动裁剪循环的核心结构如下（实际实现见 `agent_workflow_v2.py` 的 `_append_tool_messages`）：

```python
# 1) 声明工具 JSON Schema，传给 chat.completions.create(..., tools=TOOLS, tool_choice="auto")
TOOLS = [{
    "type": "function",
    "function": {
        "name": "crop_image",
        "description": "当图片局部小字或细节看不清时，按归一化坐标 [x1, y1, x2, y2] 裁剪并放大该区域重看",
        "parameters": {
            "type": "object",
            "properties": {
                "bbox": {"type": "array", "items": {"type": "number"}}
            },
            "required": ["bbox"],
        },
    },
}]

# 2) 模型返回 tool_calls 后，本地执行裁剪，再把 tool 结果（已是 JSON 字符串）与放大图回传下一轮模型
messages.append({"role": "tool", "tool_call_id": out["tool_call_id"], "content": out["output"]})
if extra_image_url:
    messages.append({
        "role": "user",
        "content": [
            {"type": "text", "text": "以下是刚才 crop_image 裁剪得到的局部放大图，请结合原图继续分析："},
            {"type": "image_url", "image_url": {"url": extra_image_url}},
        ],
    })
```

工具 schema 只描述参数形状，不会自动提供重试、持久记忆或服务级权限控制；v2 的受控多轮循环依赖模型与接口同时支持图像输入和 Chat Completions 工具调用，兼容接口的能力需单独确认。协议参考：[OpenAI Function calling](https://developers.openai.com/api/docs/guides/function-calling)。

运行方式相同，只是换文件名：

```bash
python docs/chapter8/app/agent_workflow_v2.py
```

可先运行离线测试（仅需 Python 标准库，不调用 API、不需要密钥）：

```bash
python -m unittest discover -s docs/chapter8/app -p "test_agent_workflow.py" -v
```

**学习建议**：先跑通 v1 理解“感知 → 路由 → 工具 → 汇总”的链路，再读 v2 的代码理解 schema 写法与受控多轮循环。两者并存，方便对照。

### 给裁剪工具写一条停止规则

假设第一轮模型从 A3 的小计与税额猜出 `58.60`，定位工具随后返回没有 `TOTAL CNY` 的裁剪。一次局部未命中能证明整页缺行吗？不能，框也可能选错了。

| 下一步已有的观察 | 允许的动作 | 结束时保留 |
| --- | --- | --- |
| 框外仍有未看的页面区域 | 回到全页，按预算尝试一次新区域 | 页号、坐标系、裁剪框和该步耗时 |
| 同页同框重复出现，证据无变化 | 停止重复调用，标记证据不足 | 停止原因与已用步数 |
| 完整输入确实缺行，任务只允许抄写 | 返回 `MISSING`，不让计算工具补写 | 原始问题和核对过的页 |

用[缺行样例](../projects/RECEIPT_LAB.md)和第八章轨迹分别检查。把“工具调用成功”“找到证据”“最终答对”分成三列，工具报错也要保留。

### 把一条跨页计算拆成四个可检验步骤

在[四道跨页题](../projects/evidence_lab/README.md#tool)里，模型先把问题变成运算和单位。执行器再依次检查页对、读取唯一候选值、做十进制定点运算。保留每步的拒绝原因，有助于判断该修指令、检索还是 OCR。

把 `ADD USD` 交给[计算函数](../projects/evidence_lab/calculator.py)，再故意送入 `USD ADD`、重复页、不同币种、同页两个候选值。错误输入应停止执行。即使格式合法，模型仍可能选错加减号，最终要与独立结果核对。

### 参考项目实测：三路径视觉 Agent 对照（RTX 4060 8GB，2026-12-08）

配套脚本 [visual_agent_reference.py](./app/visual_agent_reference.py)（运行需额外安装 `pymupdf`、`torch`、`transformers` 与 `rapidocr-onnxruntime`，支持 `--mock` 离线演练）在 4 道冻结留出题（含 1 道小字表格回归难例、1 道低清扫描证号、2 道跨页题）上用 `Qwen/Qwen3-VL-2B-Instruct`（`1280px`）对比了三条路径，完整工具轨迹已归档至 [rtx4060_visual_agent_traces.jsonl](./app/results/rtx4060_visual_agent_traces.jsonl)：

| 题目 | `direct_answer`（1 步直答） | `locate_and_crop`（2 步定位裁剪） | `locate_fail_fallback`（强制定位失败→降级 OCR） |
| --- | :---: | :---: | :---: |
| `holdout-001`（小字表格回归难例） | ❌ `1049.30` (`2.1s`) | ❌ `1049.50` (`5.0s`) | ❌ `1070.00` (`9.0s`) |
| `holdout-004`（低清扫描证书号） | ❌ `CAL-3959-M7` (`1.1s`) | ✅ `CAL-3958-N7` (`3.4s`) | ✅ `CAL-3958-N7` (`8.8s`) |
| `holdout-007`（跨页差值 `312.5-237.5`） | ❌ `18.0` (`2.1s`) | ✅ `75` (`9.1s`) | ❌ `17.5` (`17.0s`) |
| `holdout-008`（第 2 页微缩签批码） | ❌ `EMR-6598-03` (`2.3s`) | ❌ `ENR-6598-03` (`6.0s`) | ✅ `ENR-6590-D3` (`8.5s`) |
| **总分** | **0/4** | **2/4** | **2/4** |

- **关键观察**：直答 0/4；定位裁剪与失败降级 OCR（通过注入无效定位触发）各救回 2/4 且在两道跨页题上互补（`007` vs `008`），定位失败时安全降级、无死循环。

## 九、章末练习

本节围绕感知错误、工具选择和失败处理整理工作流，并与第六章记录的失败模式对应。

### 必做（约 20 分钟）

1. 画出你自己的多模态 Agent 流程图。
2. 说明在你的场景里，哪些步骤必须由 VLM 完成，哪些更适合交给工具。

### 进阶（约 40 分钟）

1. 给 `receipt_ocr.py` 增加一张带两个 `TOTAL CNY` 行的反例，检查总额为空、其他有效字段仍保留。
2. 对照 v1 的规则分支与 v2 的工具调用，标出本地词表、抽取工具的证据和结束条件。

### 挑战（1～2 小时）

1. 写清感知失败时的降级策略（重试、换工具、要求用户重传、人工兜底），并与 [第六章](../chapter6/第六章%20评测体系与工程选型.md) 里记录的失败模式逐条对应。

<details>
<summary>参考答案、常见报错与进阶改动</summary>

- **VLM vs 工具职责划分**：VLM 负责开放视觉理解、版面定位与跨模态语义归纳；精确算术、正则校验、数据库查询、图像原生分辨率裁剪应交给确定性工具完成。
- **常见报错排查**：
  1. 多轮调用重复时检查 `run(..., max_turns=3)`。最后一轮关闭工具并要求汇总，未给最终回答则报告错误。
  2. `crop_image` 要求 `0 ≤ x1 < x2 ≤ 1` 且 `0 ≤ y1 < y2 ≤ 1`。只有明确知道上游为千分制时才将 `[100,100,500,500]` 除以 1000 得到 `[0.1,0.1,0.5,0.5]`。原框直接传入会被拒绝。逐项截断会得到零面积框，坐标系未知或越界时应要求重新定位。
- **进阶改动**：在 `agent_workflow_v2.py` 现有 `crop_image` 与 `structured_extract` 基础上新增一个字段校验/单位换算工具，并记录每次工具调用的输入参数、状态码与耗时。

</details>

## 十、本章小结

- 多模态输入提供视觉证据，感知结果仍需要检查。
- 根据任务选择直接回答、固定工作流或动态工具决策，并比较其实际收益。
- 分清感知、规划、执行与记忆的职责，记录证据来源、错误状态与停止条件。

完成 Demo 与 Agent 工作流后，下一章 **[第九章](../chapter9/第九章%20推理部署与%20Serving.md)** 将把视角切到服务端，讲解推理引擎选型、显存与吞吐观测以及线上排障；随后 **[第十章](../chapter10/第十章%20学习路线与开源项目实战建议.md)** 会帮你收束全书路线并规划自己的实战项目。

## 参考文献与深入学习

- Yao 等，2022，[ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)（推理-行动-观察交互循环）。
- Hong 等，2023，[CogAgent: A Visual Language Model for GUI Agents](https://arxiv.org/abs/2312.08914)（高分辨率视觉感知与 GUI 交互 Agent）。
- Cheng 等，2024，[SeeClick: Harnessing GUI Grounding for Advanced Visual GUI Agents](https://arxiv.org/abs/2401.10935)（以 GUI 定位预训练强化视觉 Agent）。
- Xie 等，2024，[OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments](https://arxiv.org/abs/2404.07972)（真实计算机桌面与浏览器多模态 Agent 评测基准）。
- **协议文档**：[OpenAI Function calling](https://developers.openai.com/api/docs/guides/function-calling)。对照工具定义、调用标识和工具结果回传。

## 章节跳转

- 上一篇：[第七章 构建一个图像问答 Demo](../chapter7/第七章%20构建一个图像问答%20Demo.md)
- 下一篇：[第九章 推理部署与 Serving](../chapter9/第九章%20推理部署与%20Serving.md)
- 配套代码：[app 目录](https://github.com/datawhalechina/start-mllm/tree/main/docs/chapter8/app)（仓库路径 `docs/chapter8/app`）
- 延伸专题：[Extra01 OCR 与文档理解专题](../Extra-Chapter/Extra01-OCR与文档理解专题.md)
