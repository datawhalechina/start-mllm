# DocQA：多模态文档问答、路线对照与服务压测

进阶实验可以沿用本项目的 PDF，在[共享页库](../evidence_lab/README.md)里加入其他文档作为干扰项，区分找错页、没读清和计算失败。新实验对跨页题要求找齐两页，另用严格答案匹配，原五路线结果保持不变。

本项目把 [第五章（推理）](../../chapter5/第五章%20动手跑通你的第一个%20VLM.md)、[第六章（评测）](../../chapter6/第六章%20评测体系与工程选型.md)、[第七章（Demo）](../../chapter7/第七章%20构建一个图像问答%20Demo.md)、[第九章（Serving）](../../chapter9/第九章%20推理部署与%20Serving.md) 与 [Extra01（OCR 与文档理解）](../../Extra-Chapter/Extra01-OCR与文档理解专题.md) 串成一条端到端可复现路线，围绕同一个核心工程问题给出可验证的答案：

> **同一个模型读普通文本、密集表格、模拟扫描件、跨页文档和微缩文字时，整页输入、OCR 辅助和裁剪放大各能解决哪些错题？分别要付出多少延迟？**

PNG 评测把 OCR 分为模拟文本和真实识别，把裁剪分为标注框和自主定位，共五条路线。PDF 扩展集和留出集比较整页、真实 OCR、自主裁剪三条路线。先从[不需要显卡的归档对比](#ocr-paired-replay)看一遍结果，再决定要复跑哪一条。

> **按你的单卡硬件选择直达入口**：
> - **Windows + 8GB NVIDIA 显卡（如 RTX 4060）**：一页式安装、PDF Demo 与干净目录复跑见 [QUICKSTART_8GB.md](./QUICKSTART_8GB.md)。
> - **Linux + 16GB NVIDIA 显卡（如 RTX 5060 Ti）**：`2B/4B` vLLM 部署、双模型五路线与并发压测见 [RTX 5060 Ti 16GB 实测记录](./results/rtx5060ti_vllm/README.md)。

---

## 一、固定版本评测集（`DocQA-Flagship v1.1.0`）

为确保可自由再分发且无版权纠纷，仓库提供纯标准库生成器 `build_docqa_dataset.py`（CC-BY-NC-SA 4.0），一键生成 **10 张确定性文档页 + 16 道标注题**（4 类基础题 × 3 + 4 道高分极小字难例）：

| 题型类别 | 题数 | 代表难点 | 匹配规则 |
| --- | ---: | --- | --- |
| `plain_text` | 3 | 通知与条款中的编号/数值定位 | `substring` / `numeric` |
| `dense_table` | 3 | 多列对齐、区分小计/税额/总额、结构化 JSON 输出 | `numeric` / `json_fields` |
| `scanned_doc` | 3 | 灰底噪点扫描件、底部小字授权码/质检章识别 | `numeric` / `substring` |
| `cross_page` | 3 | 跨 2 页汇总计算、跨页数值差值、页码+字段联合定位 | `numeric` / `json_fields` |
| `fine_print_hard` | 4 | `1800×2400` 高分密集账表/合同附录中的 `7px` 低对比度微缩编号与脚注 | `substring` / `numeric` |

### 第 1 步：生成固定评测集并跑离线冒烟（无需 GPU/API）

> **交互式体验**：习惯在 Jupyter / Colab / AutoDL 里边看图边跑评测的读者，可直接打开 [docqa_flagship.ipynb](./docqa_flagship.ipynb) 逐格完成数据集生成、样例预览、离线 dry-run 与结果汇总。

```bash
python docs/projects/docqa_flagship/build_docqa_dataset.py
python docs/projects/docqa_flagship/run_docqa_benchmark.py --route full_page --dry-run
python -m unittest discover -s docs/projects/docqa_flagship/tests -v
```

`--dry-run` 用参考答案检查消息构造和判分流程，不调用模型。默认写入 `results_dry_run_<路线>.jsonl`，正式评测仍写入 `results_<路线>.jsonl`。如需显式指定 `--output`，请为两种模式选择不同的文件。

`--compare` 只比较同一模式的结果。自检表按题型展示通过数，不报告模型准确率或延迟。旧日志没有 `dry_run` 字段，仍按原有评测格式读取。若旧文件的来源不确定，请先核实再引用。

---

## 二、选择运行环境

完成上面的数据生成后，按后端选一个入口。**A、C、D 的请求客户端**共用第五章 [API 依赖](../../chapter5/code/requirements-api.txt)。在发请求的终端先执行一次，启动服务的终端可以使用另一个环境。

```bash
python -m pip install -r docs/chapter5/code/requirements-api.txt
```

以下环境变量使用 Bash 写法。PowerShell 中用 `$env:MODEL_ID="模型名"` 等价设置各项。

### 入口 A：无本地 GPU（云端 OpenAI 兼容 API）

```bash
export OPENAI_BASE_URL="你的真实接口"
export OPENAI_API_KEY="你的真实密钥"
export MODEL_ID="Qwen/Qwen3-VL-4B-Instruct"
```

### 入口 B：本地单卡 8GB～24GB GPU（`Transformers` 直跑，无需 `vLLM`，Windows / Linux 通用）

先按 [8GB 安装步骤](./QUICKSTART_8GB.md)准备匹配驱动的 PyTorch，再检查本地依赖。以下三条路线使用数据集自带的标注或整页图，均无需启动 HTTP 服务。

v1.1.0 包含高分辨率页面，整页路线的历史峰值记录为 `7541.7 MiB`，仅供选择起始配置。显存紧张时可加 `--max-image-side 1280`，并在报告中记录分辨率变化。

```bash
python -m pip install -r docs/chapter5/code/requirements.txt
python -c "import torch, transformers, PIL; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
python docs/projects/docqa_flagship/run_docqa_benchmark.py --backend transformers --model Qwen/Qwen3-VL-2B-Instruct --route full_page  --output output/docqa_full.jsonl
python docs/projects/docqa_flagship/run_docqa_benchmark.py --backend transformers --model Qwen/Qwen3-VL-2B-Instruct --route ocr_assist --output output/docqa_ocr.jsonl
python docs/projects/docqa_flagship/run_docqa_benchmark.py --backend transformers --model Qwen/Qwen3-VL-2B-Instruct --route crop_zoom  --output output/docqa_crop.jsonl
python docs/projects/docqa_flagship/run_docqa_benchmark.py --compare output/docqa_full.jsonl output/docqa_ocr.jsonl output/docqa_crop.jsonl
```

### 入口 C：Linux 16GB，先验证一次端到端请求

[RTX 5060 Ti 实测与完整命令](./results/rtx5060ti_vllm/README.md#reproduce)使用 vLLM 0.14.1 和 BF16。启动脚本默认绑定回环地址。另开终端使用相同的 `MODEL_ID`，再运行下文的评测命令。

```bash
MODEL_ID=qwen4b bash docs/projects/docqa_flagship/serve_vllm_single_gpu.sh Qwen/Qwen3-VL-4B-Instruct
# 第二个终端
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1 OPENAI_API_KEY=EMPTY MODEL_ID=qwen4b
```

### 入口 D：Linux 24GB，保留原始 vLLM 配方待验

```bash
vllm serve Qwen/Qwen3-VL-4B-Instruct \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.85 \
  --limit-mm-per-prompt '{"image": 3}' \
  --port 8000

# 在第二个终端使用已安装 API 依赖的客户端
export OPENAI_BASE_URL="http://127.0.0.1:8000/v1"
export OPENAI_API_KEY="EMPTY"
export MODEL_ID="Qwen/Qwen3-VL-4B-Instruct"
```

---

## 三、同一评测集上的路线对比

<a id="ocr-paired-replay"></a>

### 先看一次总分相同的实测

在仓库根目录执行下面一行，直接读取随书归档。只需 Python 标准库，不会重新推理或修改日志。

```bash
python docs/projects/docqa_flagship/run_docqa_benchmark.py --compare docs/projects/docqa_flagship/results/rtx4060_qwen3_vl_2b_v1.1/results_real_ocr.jsonl docs/projects/docqa_flagship/results/rtx4060_qwen3_vl_2b_v1.1/results_real_ocr_budgeted.jsonl
```

两份日志的路线都叫 `real_ocr`。用第一个文件作基线，第二个是预算版。两版端到端准确率都是 **12/16**，其中 11 题均答对，3 题均未答对，另有 2 题的得分改变。对照[原版](./results/rtx4060_qwen3_vl_2b_v1.1/results_real_ocr.jsonl)与[预算版](./results/rtx4060_qwen3_vl_2b_v1.1/results_real_ocr_budgeted.jsonl)，还可以看到请求状态的变化。

| 题号 | 原版 | 预算版 | 复核时看什么 |
| --- | --- | --- | --- |
| `docqa-013` | 请求失败 | 答对 | `NODE-024` 所在行的校验码 `CHK-7391` |
| `docqa-014` | 请求失败 | 答错 | 预测 `AUD9482X7` 漏掉了参考编号 `AUD-9482-X7` 的连字符 |
| `docqa-007` | 答对 | 答错 | 实付金额为 `70.00`，需回看票据和 OCR 文本。仅凭保留的块数无法判定错因 |

这里有两次请求恢复，只有一次变成新增命中。若只算请求成功的题，分母又会从 14 变成 16。两版同时改动了 OCR 预算和图像尺寸等条件，不能把观察到的差异归给某一项改动。下一轮可先固定图像尺寸，只变更 `--max-ocr-chars`。

`--compare` 按唯一 `id` 对齐各文件，核对参考答案及双方均有的题面、题型、版本等信息。它读取日志保存的布尔值 `correct`，不会用今天的规则改写历史分数。不同版本的判分结果应先用同一套规则复核。请分别比较 PNG、PDF 扩展集和 PDF 留出集。更多指标解释见[第六章](../../chapter6/第六章%20评测体系与工程选型.md#paired-eval)。

### 入口 A、C、D 通过 API 跑三条基础路线

下面使用默认的 `--backend openai`，固定 `temperature=0.0`、`max_tokens=256`。入口 B 已直接比较自己的三个输出文件，可跳过此段。

```bash
python docs/projects/docqa_flagship/run_docqa_benchmark.py --route full_page  --output docs/projects/docqa_flagship/results_full.jsonl
python docs/projects/docqa_flagship/run_docqa_benchmark.py --route ocr_assist --output docs/projects/docqa_flagship/results_ocr.jsonl
python docs/projects/docqa_flagship/run_docqa_benchmark.py --route crop_zoom  --output docs/projects/docqa_flagship/results_crop.jsonl

python docs/projects/docqa_flagship/run_docqa_benchmark.py --compare \
  docs/projects/docqa_flagship/results_full.jsonl \
  docs/projects/docqa_flagship/results_ocr.jsonl \
  docs/projects/docqa_flagship/results_crop.jsonl
```

### 实测结果记录表

#### 1）8GB 单卡实测基线（`Qwen/Qwen3-VL-2B-Instruct`，`Transformers` BF16，`do_sample=False`，2026-12-08）

- **实测环境**：`NVIDIA GeForce RTX 4060 Laptop GPU (8 GB)` · Driver `560.94` · CUDA `12.6` · Python `3.10.20` · `torch 2.6.0+cu124` · `transformers 4.57.6`
- **评测集与原始结果**：`DocQA-Flagship v1.1.0`（16 题 × 5 条路线，真实 OCR 另有一轮预算对照）；逐题原始 JSONL 已全部归档供公开复核：[results_full_page.jsonl](./results/rtx4060_qwen3_vl_2b_v1.1/results_full_page.jsonl) · [results_auto_crop.jsonl](./results/rtx4060_qwen3_vl_2b_v1.1/results_auto_crop.jsonl) · [results_real_ocr.jsonl](./results/rtx4060_qwen3_vl_2b_v1.1/results_real_ocr.jsonl) · [results_crop_zoom.jsonl](./results/rtx4060_qwen3_vl_2b_v1.1/results_crop_zoom.jsonl) · [results_ocr_assist.jsonl](./results/rtx4060_qwen3_vl_2b_v1.1/results_ocr_assist.jsonl)
- **实验边界说明**：
  1. `auto_crop` 先预测页码和框，再从原图裁剪作答。`crop_zoom` 则给定证据页和标注框。给定位置以后，缩放和上下文仍会影响读字效果。
  2. `real_ocr` 使用 RapidOCR。下表列出无预算和有预算两次运行。`ocr_assist` 直接给定标注的精简文本块，不包含识别错误。历史 `ocr_assist` 提示称此文本为“模拟 OCR 上界”，当前改为“标注文本”。新日志以 `prompt_version=annotated-text-v1` 标记此次提示变更。
  3. 总准确率按全部 16 题计算，失败计未命中。计时只用耗时有效的成功请求，最近秩 P95 在本表中取第 14 或第 16 个值。用上面的 `--compare` 可复算。
  4. 表末列为历史记录，缺少原始计数器与采样范围，尤其 `12067.1 MiB` 超出标称 8GB，无法独立复核。当前 [Transformers 脚本](./run_docqa_benchmark.py)在模型加载前重置设备峰值，成功后将 `torch.cuda.max_memory_allocated(device) / 2**20` 写到 `peak_vram_mb`。这是截至该题的累计分配峰值，单位 MiB。

| 路线 | 总准确率 | 总数 / 成功 / 有效计时 | `plain_text` | `dense_table` | `scanned_doc` | `cross_page` | `fine_print_hard` | P50 (ms) | P95 (ms) | 历史峰值（未复核） |
| --- | --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: |
| `full_page`（整页图像） | **87.5%** (14/16) | 16 / 16 / 16 | 3/3 | 3/3 | 3/3 | 3/3 | **2/4** | `8521.9` | `34939.5` | `7541.7 MiB` |
| `auto_crop`（模型自主定位裁剪） | **93.8%** (15/16) | 16 / 16 / 16 | 3/3 | 3/3 | 3/3 | 3/3 | **3/4** | `12521.7` | `85154.8` | `7885.0 MiB` |
| `real_ocr`（未加预算：整页 RapidOCR 直塞） | **75.0%** (12/16) | 16 / 14 / 14 | 3/3 | 3/3 | **2/3** | 3/3 | **1/4** | `16639.2` | `94807.5` | `12067.1 MiB` |
| `real_ocr`（**8GB 预算版**：`900` 字符筛选 + `1280px` 上限） | **75.0%** (12/16) | 16 / 16 / 16 | 3/3 | 3/3 | **1/3** | 3/3 | **2/4** | `12414.0` | `35982.3` | `5056.0 MiB` |
| `crop_zoom`（给定标注框） | **93.8%** (15/16) | 16 / 16 / 16 | 3/3 | 3/3 | 3/3 | 3/3 | **3/4** | `7409.4` | `25125.8` | `7652.8 MiB` |
| `ocr_assist`（给定精简文本） | **100.0%** (16/16) | 16 / 16 / 16 | 3/3 | 3/3 | 3/3 | 3/3 | **4/4** | `3086.1` | `49906.8` | `8245.0 MiB` |

> **8GB 显存预算改造前后对照（[results_real_ocr.jsonl](./results/rtx4060_qwen3_vl_2b_v1.1/results_real_ocr.jsonl) vs [results_real_ocr_budgeted.jsonl](./results/rtx4060_qwen3_vl_2b_v1.1/results_real_ocr_budgeted.jsonl)）**：
> - 同时启用逐页 900 字符筛选、图像长边 1280 像素上限与逐题 `empty_cache()` 后，OOM 从 2 次变为 0 次，成功样本的 P95 从 94.8 s（14 条）变为 36.0 s（16 条）。两次都答对 12/16。
> - 筛选统计口径说明：归档 JSONL 的 `ocr_stats` 记录了每题筛选前后的块数与字符数（可确认 `docqa-013` 从 221 块筛至 28 块后正确答出 `CHK-7391`，且 `docqa-007`/`009` 保留了全部 OCR 块，无法仅凭块数确定错因）；由于未把筛选后的整段 OCR 原文落盘，若需逐字审计每一题的筛选保留率，可单独打印 `filter_ocr_blocks_for_question` 输出核对。

<a id="pdf-4b"></a>
### 在 16GB 单卡服务上回放两套 PDF

这 7 份 PDF 共 10 页，每页只有一张图，没有可提取的文本层。页面按 150 DPI 渲染，在原尺寸上定位、裁剪或执行 RapidOCR，送给模型前再把每张输入图的长边限制为 1280 像素。OCR 按问题筛选，每页至多 900 个字符。定位与回答分别保留停止原因。

| 数据集 | 整页 | 自主裁剪 | 真实 OCR | 相对整页，真实 OCR 新增 / 丢失命中 |
| --- | ---: | ---: | ---: | ---: |
| [扩展集](./results/rtx5060ti_vllm/4b/pdf/ext/) | 3/12 | 3/12 | 5/12 | +3 / −1 |
| [冻结留出集](./results/rtx5060ti_vllm/4b/pdf/holdout/) | 2/8 | 4/8 | 6/8 | +4 / 0 |

**先追查退步的题。** `pdf-ext-001` 的目标值是 `461.50`，整页回答正确，加上 OCR 后输出 `461.58`。参考值没出现在原始 OCR 文本中。这个线索能帮助排查识别环节，不能证明模型一定照抄了 OCR。扩展集的 12 个定位框中有 11 个通过解析，两阶段的命中题却和整页完全相同。框的格式合法，仍可能没有圈中关键数字。

**不用显卡即可核对。** 在仓库根目录运行下列命令，再把 `holdout` 改成 `ext` 查看另一组。

```bash
P=docs/projects/docqa_flagship
D="$P/results/rtx5060ti_vllm/4b/pdf/holdout"
python "$P/run_docqa_benchmark.py" --compare "$D/results_full_page.jsonl" \
  "$D/results_auto_crop.jsonl" "$D/results_real_ocr.jsonl"
```

**复跑实测。** 服务端采用[第五章的 8192 配置](../../chapter5/第五章%20动手跑通你的第一个%20VLM.md#context-8192)。客户端在独立环境中运行，默认地址为 `http://127.0.0.1:8000/v1`，可用 `OPENAI_BASE_URL` 指向转发端口。开始前核对服务地址，两套 PDF 测完共需 80 次模型请求，其中自主裁剪每题两次。

```bash
python -m pip install openai==2.54.0 Pillow==11.3.0 PyMuPDF==1.27.2.3 rapidocr-onnxruntime==1.4.4
python docs/projects/docqa_flagship/run_pdf_benchmark.py --backend openai --model qwen4b \
  --max-image-side 1280 --timeout 120 --output-dir output/pdf_4b
```

60 条最终答案均收到正常结束信号，定位另有 20 条。记录中的 `peak_vram_mb=null` 表示 HTTP 客户端拿不到服务端显存。耗时含跨机传输，期间还有其他请求，适合排查异常，不适合做独占性能比较。两套题规模都很小，特别是留出集每题就占 12.5 个百分点。

#### 保留渲染尺寸，小字就一定更清楚吗？

在前述 2048 调度预算下，首条未缩图请求超过两分钟仍未完成，已取消。接下来单独启动一组服务，把调度预算改为 4096，同时明确图像像素上下限。为隔离这两处变化，在同一个新服务上重跑全部 20 题的两种尺寸。服务端还会按像素预算缩放，`--max-image-side 0` 只关闭客户端缩图。

```bash
MODEL_ID=qwen4b MAX_MODEL_LEN=8192 MAX_BATCHED_TOKENS=4096 GPU_MEMORY_UTILIZATION=0.72 \
  bash docs/projects/docqa_flagship/serve_vllm_single_gpu.sh Qwen/Qwen3-VL-4B-Instruct \
  --enable-chunked-prefill --mm-processor-kwargs '{"min_pixels":65536,"max_pixels":1638400}'
```

```bash
# 另一个终端
for side in 0 1280; do
  python docs/projects/docqa_flagship/run_pdf_benchmark.py --backend openai --model qwen4b \
    --routes full_page --max-image-side "$side" --timeout 25 --output-dir "output/pdf_4096_$side"
done
```

- [扩展集](./results/rtx5060ti_vllm/4b/pdf/resolution/ext/)的两组都是 3/12。保留渲染尺寸后，`pdf-ext-007` 从错变对，`pdf-ext-001` 从对变错。首题单独检查时，提示从 1238 增至 1642 个 token，金额从正确的 `461.50` 变成了 `881.50`。
- [留出集](./results/rtx5060ti_vllm/4b/pdf/resolution/holdout/)从 2/8 增至 3/8，多答对了 `holdout-004`。40 条请求全部正常结束。两组都只跑整页路线，不能推断其他路线也会有相同变化。

### 启动端到端 PDF 拆页与路线对比 Web Demo（12 题 PDF 扩展集 + OCR 证据追踪实测）

从根目录运行 `python docs/projects/docqa_flagship/run_pdf_benchmark.py` 可复跑两套 PDF 三路线，默认写入 `output/pdf_replay`。计时从拆页完成后开始，包含 OCR 和定位。

加上 `--dry-run` 可先用 PyMuPDF 拆页并检查三条路线的消息构造、裁剪和 OCR 筛选。此时用固定定位框、模拟 OCR 块和参考答案代替模型及 OCR 引擎，结果单独写入 `output/pdf_replay_dry_run`，不能用来衡量模型准确率。

仓库自带 **4 份可再分发样例 PDF（6 页 / 12 题，4 类 × 3 题）**（由 [build_pdf_ext_dataset.py](./build_pdf_ext_dataset.py) 确定性生成，保留原 16 题 PNG 为回归集）：
- 单页密集账单：[sample_single_table.pdf](./samples/sample_single_table.pdf)（1 页，微缩行与双尾注码）
- 两页扫描审计：[sample_multipage_audit.pdf](./samples/sample_multipage_audit.pdf)（2 页，跨页汇总与第 2 页低对比度审计员码）
- 单页低清扫描：[sample_low_contrast_scan.pdf](./samples/sample_low_contrast_scan.pdf)（1 页，灰底噪点关税与微缩徽章/令牌）
- 两页硬件采购：[sample_procurement_2p.pdf](./samples/sample_procurement_2p.pdf)（2 页，微缩行、跨页合计与第 2 页归档码）

<a id="pdf-demo"></a>

启动命令（界面清晰标明最多 4 页、150 DPI、`1280px` 图像上限与逐页 `900` 字符 OCR 预算）：

```bash
python -m pip install -r docs/chapter5/code/requirements.txt gradio pymupdf rapidocr-onnxruntime
python docs/projects/docqa_flagship/app_docqa_demo.py --backend transformers --model Qwen/Qwen3-VL-2B-Instruct --max-pages 4 --max-image-side 1280 --max-ocr-chars 900
```

**RTX 4060 8GB 端到端 PDF 拆页（PyMuPDF 150 DPI）+ 12 题三路线实测结果**（0 报错；原始逐题日志不含显存，表中显存来自当次运行汇总。逐题答案与 OCR 筛选证据块 `kept_block_ids / kept_texts / ocr_attribution` 已全部归档：[results_full_page.jsonl](./results/rtx4060_qwen3_vl_2b_pdf_ext/results_full_page.jsonl) · [results_auto_crop.jsonl](./results/rtx4060_qwen3_vl_2b_pdf_ext/results_auto_crop.jsonl) · [results_real_ocr.jsonl](./results/rtx4060_qwen3_vl_2b_pdf_ext/results_real_ocr.jsonl)）：

| 路线 | 总准确率 | 错误数 | `pdf_tiny_table` | `pdf_fine_footer` | `pdf_low_contrast_scan` | `pdf_cross_page` | P50 (ms) | P95 (ms) | 峰值显存 (CUDA) |
| --- | --- | ---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| `full_page`（`1280px`） | **25.0%** (3/12) | 0 | 2/3 | 0/3 | 0/3 | 1/3 | `1320.5` | `2799.2` | `5459.5 MiB` |
| `auto_crop`（两阶段自主裁剪） | **33.3%** (4/12) | 0 | 2/3 | 0/3 | **1/3** | 1/3 | `8004.9` | `13052.6` | `6665.5 MiB` |
| `real_ocr`（逐页 900 字符筛选） | **58.3%** (7/12) | 0 | 2/3 | **1/3** | **1/3** | **3/3** | `14563.4` | `33648.7` | `6791.9 MiB` |

> **OCR 证据自动归因与按题型选路线建议**：
> - **跨页汇总与跨页微缩定位（`pdf_cross_page`）**：预算 `real_ocr` 将准确率从 `1/3` 提升至 **`3/3`**（成功救回 `pdf-ext-011` `AUD-7104-Q9` 与 `pdf-ext-012` `5266.00+734.00=6000.00`），该观察仅覆盖 3 题。
> - **低清扫描与极小尾注（`pdf_low_contrast_scan` / `pdf_fine_footer`）**：`auto_crop` 与 `real_ocr` 互补——`auto_crop` 救回了 `pdf-ext-008`（`QCB-5271-R4`，RapidOCR 误识为 `OCD-5271-84`），`real_ocr` 救回了 `pdf-ext-006`（`PRC-2947-Z5`）与 `pdf-ext-007`（`138.40`）。
> - **5 例 `real_ocr` 错题启发式归因**：`ocr_engine_error` 3 例（`004/005/008`，原始 OCR 未匹配参考串）、`filter_dropped_evidence` 1 例（`002`，逐页 900 字符预算裁掉了 `SKU-026` 行）、`model_reasoning_error` 1 例（`009`，OCR 已保留 `GRT-8392-W6` 但模型答成 `GRT-8392-46`）。

> **复跑说明**：上表和下方留出集均为历史实测。当前筛选器在问题含 `SKU-026` 这类完整编号时，优先保留编号及同页、同一行的 OCR 块，再按原关键词规则填充剩余预算。参考答案仅用于事后核对。保留单元格不保证模型答对，原表分数未重新测量。

#### 冻结新留出集独立验证（`DocQA-PDF-Holdout v1.0.0`，3 份全新 PDF / 4 页 / 8 题，2026-12-08）

为避免在既有样例上过拟合，仓库通过 [build_pdf_holdout.py](./build_pdf_holdout.py) 冻结了 3 份全新未见过 PDF（[holdout_inventory_1p.pdf](./holdout/holdout_inventory_1p.pdf)、[holdout_calibration_scan_1p.pdf](./holdout/holdout_calibration_scan_1p.pdf)、[holdout_energy_audit_2p.pdf](./holdout/holdout_energy_audit_2p.pdf)）及先定规则的 8 道题（[dataset_pdf_holdout_v1.jsonl](./holdout/dataset_pdf_holdout_v1.jsonl)），同配 `Qwen/Qwen3-VL-2B-Instruct`（`do_sample=False`，`1280px` + 逐页 `900` 字符）实测并人工复核全部 14 条错题（原始归档：[results_full_page.jsonl](./results/rtx4060_qwen3_vl_2b_pdf_holdout/results_full_page.jsonl) · [results_auto_crop.jsonl](./results/rtx4060_qwen3_vl_2b_pdf_holdout/results_auto_crop.jsonl) · [results_real_ocr.jsonl](./results/rtx4060_qwen3_vl_2b_pdf_holdout/results_real_ocr.jsonl)）：

| 路线 | 总准确率 | 错误数 | `holdout_tiny_table` | `holdout_low_contrast_scan` | `holdout_cross_page` | P50 (ms) | P95 (ms) | 峰值显存 (CUDA) |
| --- | --- | ---: | :---: | :---: | :---: | ---: | ---: | ---: |
| `full_page`（`1280px`） | **25.0%** (2/8) | 0 | 0/2 | 1/3 | 1/3 | `1965.9` | `2709.9` | `5312.2 MiB` |
| `auto_crop`（两阶段裁剪） | **50.0%** (4/8) | 0 | 0/2 | **2/3** | **2/3** | `5055.4` | `10157.0` | `6863.9 MiB` |
| `real_ocr`（逐页 900 字符筛选） | **50.0%** (4/8) | 0 | 0/2 | **2/3** | **2/3** | `9646.9` | `18096.1` | `6645.9 MiB` |

> **人工错题与评分/归因复核结论**：
> - 24 条输出已人工核对。OCR 归因仅按字符串命中和计算题标记生成，不能证明因果。示例中 `holdout-006`（`550` 匹配 `550.0`）与 `holdout-007`（`75` 匹配 `75.0`）均正确判分；跨页计算错题 `holdout-007`（`real_ocr` 误算为 `17.5`）按规则标为 `computed_reasoning_error` 而非误怪 OCR 引擎。
> - `real_ocr` 其余 3 错题归因：`holdout-001/002` 为 `filter_dropped_evidence`（逐页 900 字符预算裁掉 `AST-018` 行），`holdout-005` 为 `ocr_engine_error`（RapidOCR 误识 `SVT→SUT`）；同时 `auto_crop` 救回了跨页差值 `holdout-007`，`real_ocr` 救回了第 2 页微缩签批码 `holdout-008`（`ENR-6590-D3`），再次验证两者在 8GB 显卡上形成互补。

#### 2）RTX 5060 Ti 16GB，Qwen3-VL-2B 与 4B

[五路线全量记录](./results/rtx5060ti_vllm/README.md#docqa)各有 16 条。4B 的整页和自动裁剪分别通过 14 和 16 题，P95 从 2502 增至 3490 ms。2B 则从 12 题降到 11 题。自动裁剪要先定位再回答，即便解析出了合法框，也要看框是否截全证据。

标注框也可能输给自主定位。4B 在 `docqa-016` 用[给定框](./results/rtx5060ti_vllm/4b/crop_zoom.jsonl)读成 `SLA-5193-K2`，而[自主裁剪](./results/rtx5060ti_vllm/4b/auto_crop.jsonl)读对了 `SLA-6193-K2`。两种方式分别通过 15/16 和 16/16。这里比较的是提供不同定位信息后的整条路径。

实测给每次生成 128 个 token。用 `--max-tokens` 显式设定预算，定位和回答分别计数。比较 `finish_reason` 与 `locate_finish_reason` 后再检查错题。重复实验用新输出名，需要替换旧结果时传入 `--overwrite`。

---

<a id="http-load"></a>

## 四、固定负载 HTTP / vLLM 压测脚本

> 首次运行请先按第一节执行 `build_docqa_dataset.py` 生成 DocQA 样例图片，并确认 `docs/projects/docqa_flagship/images/invoice_table_p1.png` 已存在；8GB 路线还需先按 [QUICKSTART_8GB.md](./QUICKSTART_8GB.md) 准备本地模型权重。

服务启动后，在固定图片与固定并发度下采集 QPS、错误率与 P50/P95 延迟（先用 `--mock` 离线自检，再连真实服务）：

```bash
# 离线自检
python docs/projects/docqa_flagship/benchmark_vllm_load.py --mock --num-requests 8 --concurrency 4

# 1）8GB 本机 Transformers HTTP 服务与压测（单行命令兼容 PowerShell；先起服务，再另开终端压测）
python docs/projects/docqa_flagship/serve_transformers_http.py --model output/models/Qwen3-VL-2B-Instruct --max-image-side 1280 --port 8000
python docs/projects/docqa_flagship/benchmark_vllm_load.py --image docs/projects/docqa_flagship/images/invoice_table_p1.png --question "这张发票的应付总金额（TOTAL DUE USD）是多少？只回答数字。" --base-url http://127.0.0.1:8000/v1 --model output/models/Qwen3-VL-2B-Instruct --max-tokens 32 --warmup 2 --num-requests 20 --concurrency 1 --output output/load_c1.jsonl
python docs/projects/docqa_flagship/benchmark_vllm_load.py --image docs/projects/docqa_flagship/images/invoice_table_p1.png --question "这张发票的应付总金额（TOTAL DUE USD）是多少？只回答数字。" --base-url http://127.0.0.1:8000/v1 --model output/models/Qwen3-VL-2B-Instruct --max-tokens 32 --warmup 2 --num-requests 20 --concurrency 2 --output output/load_c2.jsonl

# 2）16GB/24GB vLLM 真实单卡压测（需先按第二节入口 C/D 启动 vLLM 并导出 OPENAI_BASE_URL/MODEL_ID）
python docs/projects/docqa_flagship/benchmark_vllm_load.py --image docs/projects/docqa_flagship/images/invoice_table_p1.png --warmup 2 --num-requests 20 --max-tokens 32 --concurrency 4 --output docs/projects/docqa_flagship/vllm_load_c4.jsonl
```

| 硬件 / 驱动 / CUDA / 后端版本 | 并发数 | 请求数 | 错误率 | QPS | 排队 P50 / P95 (ms) | 推理 P50 / P95 (ms) | 端到端 P50 / P95 (ms) | 峰值显存 |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | ---: |
| RTX 4060 8GB · `serve_transformers_http.py` (`Qwen3-VL-2B`, `1280px`, `warmup=2`) | 1（串行） | 20 | `0.0%` | `1.17` | `0.0 / 0.0` | `828.7 / 928.2` | `834.7 / 932.8` | `4154.7 MiB` |
| RTX 4060 8GB · `serve_transformers_http.py` (`Qwen3-VL-2B`, `1280px`, `warmup=2`) | 2（并发 2） | 20 | `0.0%` | `1.18` | `839.3 / 916.6` | `844.5 / 924.5` | `1659.9 / 1816.9` | `4154.7 MiB` |
| [RTX 5060 Ti 16GB · vLLM 0.14.1](./results/rtx5060ti_vllm/README.md#load)（Qwen3-VL-4B） | 4 | 20 | 0.0% | 17.84 | 无 | 无 | 199.2 / 272.0 | 未采集 |

24GB 复测请按[验证矩阵](../../VERIFICATION_MATRIX.md)提交服务配置、五条路线（含 4 道 `fine_print_hard`）、P50/P95 和显存采集方式。并发 1、4、8 各测 20 个正式请求。

> 每组预热 2 次，生成上限 32。表中 4060 的教学 HTTP 服务仅支持同名模型、1～256 个新 token、温度 0 和非流式请求。显存为进程累计峰值。vLLM 另记录输出 token 数、吞吐和长度截断。
>
> 本机 HTTP 压测逐请求日志与整轮汇总 JSON（含 `wall_seconds`、`warmup_requests` 与配置，可直接复算 QPS）已完整归档：[load_c1.jsonl](./results/rtx4060_http_load/load_c1.jsonl) · [load_c1.summary.json](./results/rtx4060_http_load/load_c1.summary.json) · [load_c2.jsonl](./results/rtx4060_http_load/load_c2.jsonl) · [load_c2.summary.json](./results/rtx4060_http_load/load_c2.summary.json)；全链路验收清单见 [本地实验验收清单](../OFFLINE_LAB_MANUAL.md)。

---

## 五、如何提交你的独立复现报告

欢迎走通 API 路线或本地单卡 GPU 路线的同学，在 GitHub 提交 **「复现报告」Issue**（使用仓库内置模板），附上你的环境版本、多路线对比表与原始 JSONL 摘要，我们会把验证通过的记录同步进 [全书验证状态与兼容矩阵](../../VERIFICATION_MATRIX.md)。

## 导航

- 返回：[前言](../../前言.md) | [毕业项目模板](../CAPSTONE_TEMPLATE.md) | [验证状态矩阵](../../VERIFICATION_MATRIX.md)
