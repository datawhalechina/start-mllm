# 一张 16GB 卡上的文档问答、并发与错题回放

2026-12-31 在 RTX 5060 Ti 上运行，先看同一题如何答错，再比较吞吐（全程使用仓库生成的合成图与本地权重）。

<a id="docqa"></a>
## 同一批 16 题，换处理路线

使用 [DocQA v1.1.0](../../build_docqa_dataset.py)，包含跨页汇总与小字辨认。每格依次是**规则通过数 / 16、回答截断数、端到端 P95 毫秒**。每组独立运行一次，接口错误均为 0。定位另给 128 个输出 token，两组定位均能解析 16 个框且未触顶，框的位置仍可能不准。

| 路线 | Qwen3-VL-2B | Qwen3-VL-4B | 每题提供的额外信息 |
| --- | --- | --- | --- |
| 整页 | [12/16 · 2 · 1473](./2b/full_page.jsonl) | [14/16 · 0 · 2502](./4b/full_page.jsonl) | 无 |
| 人工 OCR | [14/16 · 2 · 1264](./2b/ocr_assist.jsonl) | [15/16 · 0 · 2262](./4b/ocr_assist.jsonl) | 标注好的文本块 |
| 标注裁剪 | [13/16 · 2 · 1257](./2b/crop_zoom.jsonl) | [15/16 · 0 · 2356](./4b/crop_zoom.jsonl) | 标注的证据页与框 |
| 自动裁剪 | [11/16 · 3 · 1654](./2b/auto_crop.jsonl) | [16/16 · 0 · 3490](./4b/auto_crop.jsonl) | 先请求模型定位，再把局部连同原页一起发送 |
| 实际 OCR | [7/16 · 7 · 8418](./2b/real_ocr.jsonl) | [14/16 · 1 · 7601](./4b/real_ocr.jsonl) | RapidOCR 在 CPU 上运行，每页筛选后最多 900 字符 |

**手工核对三道题**

1. `docqa-004` 的 4B 整页回答写出了 388.80，接着列出小计 360.00 和税额 28.80。没有显式结论标记时，[数值评分](../../../../learner_scoring.py)从尾部查找，最终判错。`docqa-006` 的人工 OCR 回答也写对了 980，但解释中又出现并发数 16。报告保留原判分，重跑时可另设“只返回一个数字”的提示词对照组。
2. `docqa-016` 的 4B 整页与标注裁剪都把 `SLA-6193-K2` 读成了 `SLA-5193-K2`。自动裁剪答对。一个字符就足以让编号失效。
3. 2B 的 `docqa-006` 和 `docqa-011` 在整页路线均触及 128 token 上限。仅把回答上限改到 384 后，[复测](./2b/extended.jsonl)两题都通过，总计 14/16，截断 0。小字两题仍错。先看 `finish_reason`，再判断是否值得切图。

原评分按收到的文本执行，即使 `finish_reason=length` 也可能判对。若业务要求完整回答，需另计“通过且未截断”。2B 自动裁剪为 10/16，2B 实际 OCR 为 6/16，4B 实际 OCR 为 13/16。其余各格通过数不变。实际 OCR 同时改变了输入文本与耗时，无法单凭分差判断引擎好坏。

<a id="load"></a>
## 服务压测

同一张发票、同一条问题，前缀缓存开启。每档先预热 2 次，再发 20 次。120 个正式请求的 `answer_preview` 都是 `388.80`，没有请求失败或截断。应用并发 8 时引擎最多调度 4 条序列，客户端等待也进入延迟。

| 模型 | 并发 | 请求/秒 | P50 毫秒 | P95 毫秒 | 输出 token/秒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2B | [1](./2b/load_c1.summary.json) | 11.92 | 82.0 | 88.6 | 83.47 |
| 2B | [4](./2b/load_c4.summary.json) | 32.68 | 113.2 | 144.4 | 228.77 |
| 2B | [8](./2b/load_c8.summary.json) | 38.52 | 185.5 | 255.2 | 269.64 |
| 4B | [1](./4b/load_c1.summary.json) | 5.84 | 171.1 | 171.4 | 40.90 |
| 4B | [4](./4b/load_c4.summary.json) | 17.84 | 199.2 | 272.0 | 124.88 |
| 4B | [8](./4b/load_c8.summary.json) | 19.87 | 378.1 | 409.8 | 139.10 |

以 4B 为例，若 P95 预算是 300 ms，并发 4 在本轮满足要求，并发 8 已超限。每档只有 20 条记录，短答案每次计 7 个生成 token。输出吞吐是正式请求 `usage.completion_tokens` 之和除以整组墙钟时间。需要不同图片、长答案、冷启动或流式首字延迟时应单独设计负载。服务没有返回逐请求排队时间或显存峰值，对应字段保留 `null`。

<a id="native"></a>
## 原生推理与服务占用分开看

[原生推理记录](./native.json)使用第五章脚本和第四章同一张小票，三次均返回 DEMO STORE、2025-03-01、58.60。显存是单进程 `torch.cuda.max_memory_allocated`。输入长度包括各自的对话模板和视觉输入。单次生成包含初次运行成本，不适合用于速度排名。

| 模型与权重快照 | 输入 token | 输出 token | 峰值 MiB |
| --- | ---: | ---: | ---: |
| [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203) | 636 | 21 | 4195.9 |
| [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/ebb281ec70b05090aa6165b016eac8ec08e71b17) | 636 | 31 | 8656.9 |
| [InternVL3_5-4B-HF](https://huggingface.co/OpenGVLab/InternVL3_5-4B-HF/tree/6bd4487402110ef9889ba50eb7aefeb302526fed) | 3356 | 31 | 9814.0 |

vLLM 日志中，[2B](./2b/serving.json)加载占用 4.28 GiB，KV 缓存 51,568 token。[4B](./4b/serving.json)加载占用 8.65 GiB，KV 缓存 7,984 token。单条上下文仍限 6,144 token。`device_used_mib_after_start` 是服务就绪后的整卡瞬时读数，包含其他进程。测试机有常驻服务，缓存命中、可用显存和主机负载会影响复现。

<a id="reproduce"></a>
## 复现实验

基于代码 `12d2ce9`，选项轮换基于 `d778a2d`。Ubuntu 24.04、Python 3.12.3、驱动 595.99.02、PyTorch 2.9.1+cu128、Transformers 4.57.6、Accelerate 1.12.0、Pillow 11.3.0、vLLM 0.14.1、OpenAI Python 2.15.0。先确认 Linux 环境可用 GCC 和匹配的 Python 开发头文件。实测首轮 Triton 编译曾因缺少编译器中断。

在仓库根目录操作。将下列本地路径指向上表快照。先跑原生脚本退出释放显存，再启动服务。换模型时同步更改两个终端中的 `MODEL_ID` 并使用新输出目录。

```bash
D=docs/projects/docqa_flagship
python docs/chapter4/code/create_placeholder_images.py
python "$D/build_docqa_dataset.py"
export IMAGE_PATH=docs/chapter4/code/images/sample_receipt.png
export QUESTION='请只输出小票上的商户名称、日期、总金额，不要解释。'
export WEIGHTS=output/models  # 历史归档中曾使用 output/maintenance/weights，可按本地目录调整
MODEL_ID="$WEIGHTS/Qwen3-VL-4B-Instruct" SHOW_RUNTIME=1 MAX_NEW_TOKENS=64 \
  python docs/chapter5/code/transformers_chat.py
MODEL_ID=qwen4b bash "$D/serve_vllm_single_gpu.sh" "$WEIGHTS/Qwen3-VL-4B-Instruct"
```

另开终端。实测使用回环地址，下面沿用启动脚本的默认端口。`/health` 成功后需要实际发图，冷启动的首个请求可能仍需等待编译。

```bash
set -e
D=docs/projects/docqa_flagship
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1 OPENAI_API_KEY=EMPTY MODEL_ID=qwen4b
out="output/serving/$MODEL_ID"
mkdir -p "$out"
IMAGE_PATH=docs/chapter4/code/images/sample_receipt.png MAX_TOKENS=64 \
  QUESTION='请只输出小票上的商户名称、日期、总金额，不要解释。' \
  python docs/chapter5/code/openai_compatible_client.py
for c in 1 4 8; do
  python "$D/benchmark_vllm_load.py" --image "$D/images/invoice_table_p1.png" \
    --concurrency "$c" --warmup 2 --num-requests 20 --max-tokens 32 \
    --output "$out/load_c$c.jsonl" --fail-on-error
done
for route in full_page ocr_assist crop_zoom auto_crop real_ocr; do
  python "$D/run_docqa_benchmark.py" --backend openai --route "$route" \
    --max-tokens 128 --output "$out/$route.jsonl" --fail-on-error
done
```

`real_ocr` 客户端使用 RapidOCR ONNXRuntime 1.4.4、ONNX Runtime 1.23.2 和 OpenCV headless 4.13.0.92。此处使用 vLLM 环境提供的 `cv2`，能执行识别，但 RapidOCR 的发行包依赖检查仍会提示缺少 `opencv-python`。建议在独立客户端环境中按 [RapidOCR](https://github.com/RapidAI/RapidOCR) 依赖安装，避免同一环境混装两种 `cv2`。

在 2B 服务上把 `--route full_page --max-tokens 384` 与新文件名 `--output "$out/extended.jsonl"` 传给同一评测脚本，即可复查生成预算。再次运行默认保护已有文件，显式指定 `--overwrite` 才会替换结果。

无需显卡也可核对存档。下例按题号查看 4B 的得失分，再检查两款模型的并发汇总和轮换结果。

```bash
D=docs/projects/docqa_flagship
R="$D/results/rtx5060ti_vllm/4b"
python "$D/run_docqa_benchmark.py" --compare "$R/full_page.jsonl" "$R/auto_crop.jsonl"
python -m unittest discover -s docs/tests -p test_serving_evidence.py
```

[返回文档问答项目](../../README.md) · [选项轮换与解析器](../../../../chapter6/第六章%20评测体系与工程选型.md#rotated-mcq) · [小票与报错工具](../../../../chapter8/第八章%20从单模态%20Agent%20到多模态%20Agent.md#receipt-ocr)
