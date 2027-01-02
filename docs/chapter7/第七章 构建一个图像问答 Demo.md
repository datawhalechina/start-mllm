# 第七章 构建一个图像问答 Demo


本章用 Gradio 为第五章的图文请求增加交互界面，完成图片上传、问题输入和结果展示。视觉对话接口形态延续 [LLaVA](https://arxiv.org/abs/2304.08485) 的多轮图文消息设计，高分辨率截图和票据理解则依赖现代模型（如 [Qwen2.5-VL](https://arxiv.org/abs/2502.13923)）的细粒度视觉表征。

**衔接**：请求体字段尽量与 [第六章](../chapter6/第六章%20评测体系与工程选型.md) 的 `eval_vlm_dataset.py` 习惯一致（同模型、同 `messages` 结构），这样 Demo 里复现的 bug 能直接回到评测集对照。复杂 OCR / 长图可在 Demo 稳定后翻 [扩展阅读](../扩展阅读.md)。

## 一、检查输入与输出

通过 Demo，可以观察以下四项：

1. 模型接口是否稳定
2. 图像输入链路是否正确
3. 用户问题与输出格式是否合理
4. 输出是否满足所选任务的要求

若出现答错或响应缓慢，先记录输入、配置和返回结果，再按第五、六章的方法定位问题。

本章实现上传、调用和展示。请求失败时会显示异常；第九章讨论的服务级超时、重试和日志系统尚需在应用层实现。

## 二、本章代码说明

配套代码位于：

- `docs/chapter7/code/app.py`
- `docs/chapter7/code/requirements.txt`
- `docs/chapter7/code/.env.example`
- [vlm_demo_lab.ipynb](./code/vlm_demo_lab.ipynb)（离线交互式 Notebook：无 GPU/无 Gradio 即可测试 4 种任务 Prompt、Data URL 编码与端口校验）

这个 Demo 的思路是：

- 前端用 `Gradio`
- 后端通过 OpenAI 兼容接口请求多模态模型
- 用户上传图片并输入问题
- 返回模型答案
- 支持切换多种基础任务模式

## 三、安装依赖

```bash
python -m pip install -r docs/chapter7/code/requirements.txt
```

## 四、配置环境变量

配置可以参考 `.env.example`（`KEY=value` 行格式各系统相同；下方默认为本地服务地址，连云端兼容 API 时替换为 `https://api.example.com/v1` 与 `your-api-key`）。若你**不用 `.env`**、而在终端里临时注入变量：Windows PowerShell 用 `$env:KEY="value"`（cmd 用 `set KEY=value`），Linux / macOS 用 `export KEY=value`，详见[基础篇 00](../foundation/00-环境命令行与Python项目基础.md)。

```bash
OPENAI_BASE_URL=http://127.0.0.1:8000/v1
OPENAI_API_KEY=EMPTY
MODEL_ID=your-vlm
MAX_TOKENS=256
STREAM=0
GRADIO_SERVER_NAME=127.0.0.1
GRADIO_SERVER_PORT=7860
DEFAULT_MODE=自由问答
```

`GRADIO_SERVER_PORT` 未设置或空白时使用 7860，其他值必须在 1～65535；`DEFAULT_MODE` 未设置或空白时使用“自由问答”，其他值必须是四种已有模式之一。非法配置会在启动页面前报错。

## 五、运行 Demo

```bash
python docs/chapter7/code/app.py
```

运行后会启动本地页面。页眉和终端会显示当前 `MODEL_ID`，修改 `.env` 后请重启进程。上传图片后可以试试下面几个问题。

- 请描述这张图的主要内容
- 这张截图里报了什么错误
- 请提取图片中的关键信息
- 请用三点总结这张图的核心内容

这一版 Demo 额外支持四种基础模式：

- 自由问答
- 截图报错分析
- 关键信息提取
- 商品图卖点总结

状态栏会区分未上传图片、正常完成、输出达到长度上限和接口调用失败。

### 从 Gradio 客户端复查整条链路

若使用仓库的本机服务，请先按[复现步骤](../experiments/single_gpu/README.md#local-http) 启动后端，再启动 `app.py`。在安装 Gradio 的环境中另开一个终端。

```bash
python docs/chapter7/code/check_demo.py --port 7860
```

[检查脚本](./code/check_demo.py) 先空提交，再经 `/ask_vlm` 上传一张图表和一张报错图（用临时目录生成输入，后两次会实际调用当前后端）。脚本严格核对原始文本去掉首尾空白后的值，额外解释也会导致失败。

[初次联调](../experiments/single_gpu/gradio_before.json) 中，两张图都被 HTTP 400 拒绝。原来的 `max_tokens=512` 超过自带服务的 256 上限。修正后 [Qwen3-VL-2B 的实测记录](../experiments/single_gpu/gradio_after.json) 分别返回 `40` 和 `E_DB_CONNECT`，空提交未触发模型。若提示 `unknown model`，核对服务的 `--model` 和 Demo 的 `MODEL_ID` 是否完全相同，包括本地目录前缀。这一检查覆盖文件上传、事件回调、模型和状态返回，页面排版仍需单独查看。

## 六、请求处理流程（对应 `app.py` 代码）

| 步骤 | 对应实现（`docs/chapter7/code/app.py`） | 输入与输出 |
| --- | --- | --- |
| 1. 上传图片与选择模式 | Gradio `gr.Image(type="filepath")` + `TASK_PROMPTS` | 拿到本地临时文件路径与对应任务提示词 |
| 2. 图片编码为 data URL | `to_data_url()`（复用 `docs/learner_io.py`） | 校验文件可读并编码为带 MIME 前缀的 base64 `data:` URL |
| 3. 发送图文请求 | `_answers()` 内调用 `client.chat.completions.create()` | 构造含 `text` 与 `image_url` 的 `messages` 并记录起止耗时 |
| 4. 校验并展示结果 | `first_message()` 或 `stream_text()` 与状态栏 | 检查非空文本及停止原因，保留截断回答并提示可能不完整 |

### 检查流式回答到达了哪一步

默认的 `STREAM=0` 适用于只支持一次性回答的服务。如果后端是[第五章的 vLLM](../chapter5/第五章%20动手跑通你的第一个%20VLM.md#context-8192)，在第七章的 `.env` 中设好接口地址、模型名和 `STREAM=1`，再重启 Demo 并执行流式检查（发送 4 次请求）：

```bash
python docs/chapter7/code/check_demo.py --port 7860 --stream
```

[实测记录](../experiments/single_gpu/extended/gradio.json)来自 Windows 上的 Gradio 5.50.0 与 gradio-client 1.14.0，后端是另一台 Linux 主机上的 Qwen3-VL-4B-Instruct。客户端上传合成图片并订阅 `/ask_vlm`。每次更新都应保留上一次的前缀，最后应收到完成状态，且答案必须包含指定证据。

| 模式 | 要找的证据 | 本次文本更新次数 |
| --- | --- | ---: |
| 自由问答 | 柱状图的 `40` | 2 |
| 截图报错分析 | `E_DB_CONNECT` | 48 |
| 关键信息提取 | 含税总额 `58.60` | 145 |
| 商品图卖点总结 | 商品名 `DESK ORGANIZER` | 77 |

更新次数受分词和传输缓冲影响，无需与上表相同。命中商品名也不能证明所有卖点都能从图片推出（例如回答中“适合教学”的推断仍需人工核实）。

### 从增量到完整回答

[app.py](./code/app.py) 把一次性回答与流式回答共用的部分放在 `_answers` 中。以下片段突出状态转换，省略请求构造和异常处理。

```python
answer = ""
for text, reason in stream_text(response):
    if text:
        answer += text
        yield answer, "生成中"
yield answer, "回答可能不完整" if reason == "length" else "已完成"
```

[`stream_text`](../learner_runtime.py) 忽略只有角色或用量的块，要求流包含非空文本和明确的停止原因。网络中断时界面保留已收到的回答并标记失败。把 `MAX_TOKENS` 改成 1 再问错误码，可以观察截断与正常结束的区别。

读懂这三步（`gr.Image(type="filepath")` 拿路径 → `to_data_url()` 编码发请求 → `submit_btn.click()` 绑定回调），你就能照着这套骨架自由加下拉框、多图上传或历史记录。

<a id="demo-structured-extraction"></a>

## 七、从现有模板到结构化字段抽取

第五节的四种模式共用同一条请求链路，区别在于 `TASK_PROMPTS` 中的提示词。当前版本已经显示请求状态和耗时，尚未实现多图输入、多轮历史、结果持久化或 JSON 校验；扩展前先确定任务真正需要哪一项。

以票据字段抽取为例（可直接用 `docs/chapter4/code/create_placeholder_images.py` 生成的合成票据 `sample_receipt.png`，图中包含 `SUBTOTAL 55.28 / TAX 6% 3.32 / TOTAL CNY 58.60`）：现有“关键信息提取”返回条目文本，若下游程序需要直接读取金额，应先约定 JSON schema，再增加解析与校验。

### 1. 明确字段与缺失值

约定输出 `date`、`total` 和 `currency`：日期与金额保留图片中可读的字符串，无法辨认或未出现时返回 `null`（格式示例）：

```json
{"date": "2025-03-01", "total": "58.60", "currency": "CNY"}
```

提示词应说明字段含义和缺失时的返回方式。不要为了填满字段而要求模型猜测；本例也不把图中日期字符串直接转换成已验证的标准日期。

### 2. 在回答之后校验（可复用的解析函数模板）

本例把合同限定为合成票据的三项字段，日期为有效的 `YYYY-MM-DD`，金额是非负、两位小数的字符串，币种为三个大写字母。看不清的值允许 `null`，记录为待复核。请保留原始回答，按实际票据调整规则。可在 `ask_vlm()` 获得正常且未截断的回答后使用下面的函数：

```python
import json
import re
from datetime import date

def parse_and_validate_receipt(raw_text: str) -> tuple[dict | None, str]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip())
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return None, "JSON 解析失败"
    if not isinstance(data, dict):
        return None, "需要 JSON 对象"
    formats = {
        "date": r"[0-9]{4}-[0-9]{2}-[0-9]{2}",
        "total": r"[0-9]+\.[0-9]{2}",
        "currency": r"[A-Z]{3}",
    }
    missing = formats.keys() - data.keys()
    if missing:
        return None, f"缺少字段 {sorted(missing)}"
    unreadable = []
    for field, pattern in formats.items():
        value = data[field]
        if value is None:
            unreadable.append(field)
        elif not isinstance(value, str) or not re.fullmatch(pattern, value):
            return None, f"{field} 类型或格式错误"
    if data["date"] is not None:
        try:
            date.fromisoformat(data["date"])
        except ValueError:
            return None, "日期不存在"
    return data, f"待复核 {unreadable}" if unreadable else "ok"
```

**试着只改一处。** 把 `58.60` 最末的数字改成字母 O，预期返回金额格式错误；换成 `"0.00"` 应通过，换成 `null` 应保留空值并提示复核，删掉整个 `total` 键才是缺少字段。

格式通过之后，还要对照原图检查值是否正确；`total` 是字符串且可解析，并不能证明它对应票据的总金额。需要 OCR、位置或金额规则时，再参考 [Extra01 OCR 与文档理解专题](../Extra-Chapter/Extra01-OCR与文档理解专题.md)。以上校验属于本章进阶练习的参考实现。

### 3. 留下能复查的结果

比较修改前后的模板时，使用相同的图片和问题，并记录模板版本、模型与生成参数、原始回答、解析结果和失败原因。现有页面显示的耗时和状态可供观察，但不会自动形成这些持久记录。

这样，第六章的失败样本能用于检查这次扩展是否改善了字段抽取；第九章的服务记录则帮助区分模型回答错误与请求链路故障。

### 复现一个很像模型幻觉的界面错误

把[小票 A1 和 B1](../projects/RECEIPT_LAB.md)交给两个连续请求。让第一个请求慢、第二个请求快，最终界面停留在 B1。写下三项应该同时成立的条件，再检查回调。

1. 界面上的缩略图、回答和耗时来自同一个请求 ID。较早请求晚到时，不覆盖当前结果。
2. 若实现缓存，用同名但内容不同的图片重试。键至少要区分图像内容、模型、提示、会话上下文和生成参数。
3. 清空图片后再触发一次失败。错误状态不应继续显示上一次成功答案。

可以用固定返回值和延时模拟回调，无需调用真实模型。先在单会话复现，再开两个独立会话检查状态是否互相污染。

### 在界面上区分拒答、截断和正常返回

离线回放[回答记录](../projects/evidence_lab/results/answers.jsonl)中 `pdf-ext-003` 的空输入。模型给出一长串数字却未生成结束标记。假如应用只检查答案能否转换成数字，就会把截断的内容交给下一步。

为 Demo 设计三个状态。先判断服务是否正常结束，再判断模型是否明确报告缺少证据，最后才校验业务字段。用 `python docs/projects/evidence_lab/score.py docs/projects/evidence_lab/results --case pdf-ext-003` 核对 `empty` 一行。实际接入流式接口时还需单独显示网络中断或客户端取消。

## 八、章末练习

本节练习任务模板与结构化输出，并检查界面请求和第六章评测脚本是否使用相同配置。

### 必做（约 20 分钟）

1. 为 Demo 新增一种任务模式，并设计对应提示词模板。

### 进阶（约 40 分钟）

1. 阅读 `ask_vlm()`，说明已有耗时显示统计了哪段过程，以及未上传图片、成功返回、调用异常分别走哪条分支。
2. 按第七节的字段约定，让 Demo 返回 JSON，并增加解析和字段类型检查。
3. 在界面与第六章脚本中提交同一张图、同一问题，记录预处理和返回差异，并对照原图核查答案。

### 挑战（1～2 小时）

1. 选择一个场景，把 Demo 改成更像产品的原型（含最少一条用户可见的“失败时该怎么做”提示）。

<details>
<summary>参考答案、常见报错与进阶改动</summary>

- **`ask_vlm()` 分支梳理**：① 未上传图片直接返回前端提示（不发请求）；② 成功返回后展示模型文本与端到端耗时（含图片编码与网络往返）；③ 接口超时或空 `choices` 走异常捕获分支，保留错误信息方便排障。
- **常见报错排查**：
  1. 高分辨率 PNG 上传超时时先缩小长边，再核对关键小字。PDF 可先转换为单页图片，或使用[旗舰 PDF Demo](../projects/docqa_flagship/README.md#pdf-demo)。
  2. 若普通问答能完成而流式中断，检查后端是否支持 `stream=True`，保留已收到的文本和结束原因。
- **进阶改动**：在界面增加“整页 vs 自动裁剪”路线单选框，把耗时与裁剪框坐标同步显示在元信息栏里。

</details>

## 九、本章小结

本章把上传、编码、图文请求和结果展示连接起来，并区分了现有模板与结构化校验扩展。界面能够返回答案后，仍需用评测样本检查内容，并保留失败信息供排查。

需要把问答拆成多个步骤时，继续阅读**第八章**的感知摘要与工具工作流；先核对第五章接口配置，再观察每一步的输入、输出与失败分支。

## 参考文献与工程文档

- Liu 等，2023，[Visual Instruction Tuning](https://arxiv.org/abs/2304.08485)（LLaVA 视觉对话交互形式与消息结构来源）。
- Bai 等，2025，[Qwen2.5-VL Technical Report](https://arxiv.org/abs/2502.13923)（面向界面截图与文档理解的高分辨率视觉语言基座）。
- **Gradio 官方文档**：[Image 组件](https://gradio.app/docs/gradio/image)。
- **模型接口官方文档**：[图像输入指南](https://developers.openai.com/api/docs/guides/images-vision)。

## 章节跳转

- 上一篇：[第六章 评测体系与工程选型](../chapter6/第六章%20评测体系与工程选型.md)
- 下一篇：[第八章 从单模态 Agent 到多模态 Agent](../chapter8/第八章%20从单模态%20Agent%20到多模态%20Agent.md)
- 配套代码：[code 目录](https://github.com/datawhalechina/start-mllm/tree/main/docs/chapter7/code)（仓库路径 `docs/chapter7/code`）
- 延伸专题：[Extra01 OCR 与文档理解专题](../Extra-Chapter/Extra01-OCR与文档理解专题.md)
