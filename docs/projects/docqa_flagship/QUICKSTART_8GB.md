# DocQA 8GB 单卡可复现启动指南（Windows + RTX 4060 8GB）

本页将 `Qwen/Qwen3-VL-2B-Instruct`、本地 `Transformers`、`RapidOCR`、`PyMuPDF` PDF 拆页与 Gradio Web Demo 的安装、预算配置、单页/多页 PDF 验收和批量评测收口为一页，供 8GB 显存读者从零一步跑通。

> 使用 Linux + 16GB NVIDIA GPU，或希望复现 `2B/4B` vLLM 部署与并发压测，请直接查看 [16GB 单卡实测与复跑记录](./results/rtx5060ti_vllm/README.md)。

---

## 一、本机实测环境与默认 8GB 输入预算

| 项目 | 本机实测基线（2026-12-08） |
| --- | --- |
| 操作系统 / 显卡 | Windows 11 · `NVIDIA GeForce RTX 4060 Laptop GPU (8 GB)` · Driver `560.94` · CUDA `12.6` |
| Python / 核心库 | Python `3.10.20` · `torch 2.6.0+cu124` · `transformers 4.57.6` · `Pillow 12.2.0` |
| PDF 与 OCR 依赖 | `PyMuPDF 1.27.2.3` (`fitz`) · `rapidocr-onnxruntime` · `gradio` |
| 默认模型与精度 | `Qwen/Qwen3-VL-2B-Instruct`（BF16，`do_sample=False`，`max_new_tokens=256`） |
| **8GB 默认输入预算** | PDF 最多拆前 `4` 页 · 渲染 `150 DPI` · 图像最长边 `--max-image-side 1280` · 逐页 OCR `--max-ocr-chars 900` |

> **为什么必须加预算？** 未加预算时，1800×2400 密集页 + 全量 RapidOCR 文本会把峰值显存推到 `12067 MiB`（在 8GB 卡上触发 2 例 OOM）；开启 `1280px` + 逐页 `900` 字符筛选后，峰值显存降至 **`5056～6792 MiB`**，OOM 归零。

---

## 二、一键安装与权重准备（避免 Windows 软链报错）

```bash
# 1. 安装推理、PDF 拆页、本地 OCR 与 Web UI 依赖（需先安装 CUDA 版 PyTorch）
pip install "transformers>=4.57.0" pillow pymupdf rapidocr-onnxruntime gradio huggingface_hub

# 2. 将模型权重直接落盘到本地目录（避免 Windows 无开发者模式时的 WinError 1314 软链错误）
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-VL-2B-Instruct', local_dir='output/models/Qwen3-VL-2B-Instruct')"

# 3. 环境自检（确认 CUDA 可用）
python -c "import torch, transformers, fitz; from rapidocr_onnxruntime import RapidOCR; print('cuda:', torch.cuda.is_available(), 'gpu:', torch.cuda.get_device_name(0), 'tf:', transformers.__version__)"
```

---

## 三、启动 Web Demo 或命令行端到端验收

### 方式 A：启动交互式 Gradio Web Demo（支持 PDF 上传与三路线切换）

```powershell
python docs/projects/docqa_flagship/app_docqa_demo.py --backend transformers --model output/models/Qwen3-VL-2B-Instruct --max-pages 4 --max-image-side 1280 --max-ocr-chars 900
```

### 方式 B：命令行直接验收单页 PDF 与多页 PDF（无需开浏览器）

```bash
# 1. 生成仓库自带的可再分发样例 PDF（若尚未生成）
python docs/projects/docqa_flagship/build_pdf_ext_dataset.py

# 2. 单页 PDF 验收（预期答案：461.50）
python -c "import sys, tempfile; from pathlib import Path; sys.path.insert(0, 'docs/projects/docqa_flagship'); import app_docqa_demo as d, run_docqa_benchmark as b; fn, _ = b._build_transformers_caller('output/models/Qwen3-VL-2B-Instruct', max_image_side=1280); tmp = Path(tempfile.mkdtemp()); pages = d.prepare_document_pages(Path('docs/projects/docqa_flagship/samples/sample_single_table.pdf'), tmp, max_pages=4); print(d.answer_document_question(pages, '在单页账单 PDF 中，SKU-020 这一行的小计（SUBTOTAL）是多少美元？只回答数字。', 'full_page', fn))"

# 3. 两页 PDF 跨页验收（预期答案：AUD-7104-Q9）
python -c "import sys, tempfile; from pathlib import Path; sys.path.insert(0, 'docs/projects/docqa_flagship'); import app_docqa_demo as d, run_docqa_benchmark as b; fn, _ = b._build_transformers_caller('output/models/Qwen3-VL-2B-Instruct', max_image_side=1280); tmp = Path(tempfile.mkdtemp()); pages = d.prepare_document_pages(Path('docs/projects/docqa_flagship/samples/sample_multipage_audit.pdf'), tmp, max_pages=4); print(d.answer_document_question(pages, '两页审计扫描 PDF 中，第 2 页底部的最终审计员编号（FINAL AUDITOR CODE）是什么？请直接给出精确编号。', 'real_ocr', fn, max_ocr_chars=900))"
```

---

## 四、干净目录复跑验收记录（2026-12-08 实测）

在全新空目录 `output/clean_repro_run`（不依赖仓库当前工作目录）复用本地缓存 `output/models/Qwen3-VL-2B-Instruct` 实测结果：

| 验收样例 | 页数 | 路线 | 输入预算 | 预期输出 | 实际输出 | 耗时 | 结果 |
| --- | ---: | --- | --- | --- | --- | ---: | :---: |
| `samples/sample_single_table.pdf` | 1 | `full_page` | `1280px` | `461.50` | `461.50` | `2547.4 ms` | ✅ PASS |
| `samples/sample_multipage_audit.pdf` | 2 | `real_ocr` | `1280px` + 逐页 `900` 字符 | `AUD-7104-Q9` | `AUD-7104-Q9` | `16774.8 ms` | ✅ PASS |

---

## 五、常见错误与排查

| 现象 / 报错 | 根因 | 解决方法 |
| --- | --- | --- |
| `OSError: [WinError 1314] 客户端没有所需的特权` | Windows 未开开发者模式，`huggingface_hub` 缓存建软链失败 | 使用 `snapshot_download(..., local_dir='output/models/...')` 落盘后再指向本地路径 |
| `CUDA out of memory`（8GB 卡） | 高分图未缩放或整页 OCR 文本未筛选 | 强制开启 `--max-image-side 1280 --max-ocr-chars 900` |
| `ModuleNotFoundError: No module named 'fitz'` | 未安装 `PyMuPDF` | 执行 `pip install pymupdf` |
| `real_ocr` 把 `O` 读成 `0` 或漏连字符 | 低清噪点图导致 OCR 引擎误识 | 查看归档中的 `ocr_attribution`；若为 `ocr_engine_error`，可切换 `auto_crop` 局部放大复核 |

## 导航

- [返回旗舰项目 README](./README.md) | [本地实验验收清单](../OFFLINE_LAB_MANUAL.md) | [全书验证状态矩阵](../../VERIFICATION_MATRIX.md) | [毕业项目参考示例](../CAPSTONE_TEMPLATE.md#docqa-example)
