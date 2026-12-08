# 毕业项目参考交付样例：8GB 单卡多模态文档问答三路线对照实验

> 本文件按 [毕业项目提交模板](./CAPSTONE_TEMPLATE.md) 完整填写，作为 `Start-MLLM` **单卡工程路线** 的官方参考交付样例；所有数字均可由归档的原始 JSONL 逐题复算。

---

## 1. 项目信息

- **项目名称**：`DocQA-Flagship v1.1.0` 三输入路线准确率、延迟与显存对照评测
- **对应路线**：单卡工程路线（RTX 4060 Laptop 8GB + `Transformers` BF16）
- **实测日期**：2026-12-08
- **模型与环境**：`Qwen/Qwen3-VL-2B-Instruct`（BF16，`do_sample=False`，`max_new_tokens=256`） · `NVIDIA GeForce RTX 4060 Laptop GPU (8 GB)` · Driver `560.94` · CUDA `12.6` · Python `3.10.20` · `torch 2.6.0+cu124` · `transformers 4.57.6`

## 2. 数据与任务说明

- **评测集**：`DocQA-Flagship v1.1.0`（由 `build_docqa_dataset.py` 确定性生成，CC-BY-NC-SA 4.0，共 10 张 PNG、16 道题）：
  - 基础 4 类（12 题）：`plain_text`（3）、`dense_table`（3）、`scanned_doc`（3）、`cross_page`（3），分辨率 `640×420`～`720×460`。
  - 难例 1 类（4 题）：`fine_print_hard`（4），分辨率 `1800×2400`，包含 `7px` 低对比度微缩账表行与合同脚注。
- **评分规则**：使用收紧后的 `score_prediction`（提取最终结论片段、屏蔽显式否定数值/字符串，避免 `"不是 42，答案是 999"` 被误判为正确）。

## 3. 一键复现命令

```bash
python docs/projects/docqa_flagship/build_docqa_dataset.py
python docs/projects/docqa_flagship/run_docqa_benchmark.py --backend transformers --model Qwen/Qwen3-VL-2B-Instruct --route full_page  --output docs/projects/docqa_flagship/results/rtx4060_qwen3_vl_2b_v1.1/results_full_page.jsonl
python docs/projects/docqa_flagship/run_docqa_benchmark.py --backend transformers --model Qwen/Qwen3-VL-2B-Instruct --route ocr_assist --output docs/projects/docqa_flagship/results/rtx4060_qwen3_vl_2b_v1.1/results_ocr_assist.jsonl
python docs/projects/docqa_flagship/run_docqa_benchmark.py --backend transformers --model Qwen/Qwen3-VL-2B-Instruct --route crop_zoom  --output docs/projects/docqa_flagship/results/rtx4060_qwen3_vl_2b_v1.1/results_crop_zoom.jsonl
python docs/projects/docqa_flagship/run_docqa_benchmark.py --compare \
  docs/projects/docqa_flagship/results/rtx4060_qwen3_vl_2b_v1.1/results_full_page.jsonl \
  docs/projects/docqa_flagship/results/rtx4060_qwen3_vl_2b_v1.1/results_ocr_assist.jsonl \
  docs/projects/docqa_flagship/results/rtx4060_qwen3_vl_2b_v1.1/results_crop_zoom.jsonl
```

## 4. 量化对照结果（附原始 JSONL 归档）

原始输出文件：
- [results_full_page.jsonl](./docqa_flagship/results/rtx4060_qwen3_vl_2b_v1.1/results_full_page.jsonl)
- [results_auto_crop.jsonl](./docqa_flagship/results/rtx4060_qwen3_vl_2b_v1.1/results_auto_crop.jsonl)
- [results_real_ocr.jsonl](./docqa_flagship/results/rtx4060_qwen3_vl_2b_v1.1/results_real_ocr.jsonl)
- [results_ocr_assist.jsonl](./docqa_flagship/results/rtx4060_qwen3_vl_2b_v1.1/results_ocr_assist.jsonl)
- [results_crop_zoom.jsonl](./docqa_flagship/results/rtx4060_qwen3_vl_2b_v1.1/results_crop_zoom.jsonl)

| 路线 | 总准确率 | 错误数 | `plain_text` | `dense_table` | `scanned_doc` | `cross_page` | `fine_print_hard` | P50 (ms) | P95 (ms) | 峰值显存 |
| --- | --- | ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: |
| `full_page`（整页图像） | 87.5% (14/16) | 0 | 3/3 | 3/3 | 3/3 | 3/3 | 2/4 | 8521.9 | 34939.5 | 7541.7 MiB |
| `auto_crop`（模型自主定位裁剪） | 93.8% (15/16) | 0 | 3/3 | 3/3 | 3/3 | 3/3 | 3/4 | 12521.7 | 85154.8 | 7885.0 MiB |
| `real_ocr`（真实 RapidOCR 整页注入） | 75.0% (12/16) | 2 | 3/3 | 3/3 | 2/3 | 3/3 | 1/4 | 16639.2 | 94807.5 | 12067.1 MiB |
| `crop_zoom`（标注框裁剪上界） | 93.8% (15/16) | 0 | 3/3 | 3/3 | 3/3 | 3/3 | 3/4 | 7409.4 | 25125.8 | 7652.8 MiB |
| `ocr_assist`（模拟 OCR 上界） | 100.0% (16/16) | 0 | 3/3 | 3/3 | 3/3 | 3/3 | 4/4 | 3086.1 | 49906.8 | 8245.0 MiB |

## 5. 典型失败案例分析（不少于 3 条）

| 题号 | 路线 | 标准答案 | 模型实际输出 | 根因分析与改进方向 |
| --- | --- | --- | --- | --- |
| `docqa-014` | `full_page` | `AUD-9482-X7` | `AUD-9482-K7` | `1800×2400` 整页下采样后 `7px` 灰字 `X` 与 `K` 笔画粘连；加 `crop_zoom` 后立刻恢复正确 |
| `docqa-016` | `full_page` | `SLA-6193-K2` | `SLA-5193-K2` | 低对比度噪点扫描背景导致数字 `6` 误读为 `5` |
| `docqa-016` | `crop_zoom` | `SLA-6193-K2` | `A2` | 局部放大后虽看清文字，但 2B 模型把 `FOOTNOTE A2` 的段落标签当成了令牌本体；需在 Prompt 中明确令牌格式（如 `SLA-XXXX-XX`） |

## 6. 局限性与下一步

- 本次 `ocr_assist` 与 `crop_zoom` 测的是**上界能力**（使用标注 OCR 文本与标注裁剪框），尚未计入真实 OCR 引擎误识率与模型自主定位裁剪框的失败率。
- 在 8GB 显卡上，高分图叠加长 OCR 上下文会导致显存略微溢出（`8245 MiB`）或 OOM（未限预算的 `real_ocr` 达 `12067 MiB`）；开启 `--max-image-side 1280` 与逐页 `--max-ocr-chars 900` 后可稳定控制在 `5.0～6.9 GiB` 内且 0 报错（完整 8GB 复现步骤与最新 12 题 PDF 扩展集、8 题冻结留出集对照见 [QUICKSTART_8GB.md](./docqa_flagship/QUICKSTART_8GB.md) 与 [旗舰项目 README](./docqa_flagship/README.md)）。

## 导航

- [返回毕业项目模板](./CAPSTONE_TEMPLATE.md) | [旗舰文档问答项目](./docqa_flagship/README.md) | [验证状态矩阵](../VERIFICATION_MATRIX.md)
