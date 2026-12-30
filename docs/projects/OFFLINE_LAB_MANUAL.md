# Start-MLLM 可离线本地实验讲义（8GB 单卡双路线）

本讲义面向无外网 API 或仅有一张 8GB NVIDIA 显卡（如 RTX 4060）的读者，覆盖全书两条已在 Windows + RTX 4060 上完整闭环的本地路线：**路线 A（DocQA 8GB 端到端文档问答与压测）** 与 **路线 B（MiniLLaVA 本地复现包解包与单图推理）**。

---

## 开始之前 · 用 CPU 检查输入和评分

没有显卡或尚未下载模型，可以先运行 `python docs/projects/receipt_lab.py`，再按[六张小票的离线步骤](./RECEIPT_LAB.md#run-cases)生成数据、回放响应。检查六个样本 ID 都在且没有失败请求。要练习分析实测输出，可复查[旗舰项目归档](./docqa_flagship/README.md#ocr-paired-replay)。这两步都无需访问模型服务。

## 路线 A：DocQA 8GB 端到端文档问答、本地 HTTP 压测与视觉 Agent

### 1. 前置条件
- **硬件**：NVIDIA 8GB+ GPU（实测 `RTX 4060 Laptop 8GB`），可用磁盘 >= 6 GB。
- **软件**：Python `3.10` · `torch 2.6.0+cu124` · `transformers 4.57.6` · `Pillow` · `PyMuPDF` · `rapidocr-onnxruntime` · `gradio`。
- **本地权重**：已落盘到 `output/models/Qwen3-VL-2B-Instruct`（下载命令见 [QUICKSTART_8GB.md](./docqa_flagship/QUICKSTART_8GB.md)）。

### 2. 执行步骤

```bash
# 步骤 1：离线自检（不依赖 GPU 与网络）
python scripts/release_preflight.py --docqa-smoke

# 步骤 2：启动本机 OpenAI 兼容 HTTP 服务（内置 1280px 预算）
python docs/projects/docqa_flagship/serve_transformers_http.py \
  --model output/models/Qwen3-VL-2B-Instruct --max-image-side 1280 --port 8000

# 步骤 3（新开终端）：压测串行（c=1）与并发 2（c=2）
python docs/projects/docqa_flagship/benchmark_vllm_load.py \
  --image docs/projects/docqa_flagship/images/invoice_table_p1.png \
  --question "这张发票的应付总金额（TOTAL DUE USD）是多少？只回答数字。" \
  --base-url http://127.0.0.1:8000/v1 --model output/models/Qwen3-VL-2B-Instruct \
  --max-tokens 32 --warmup 2 --num-requests 20 --concurrency 1 --output output/load_c1.jsonl
python docs/projects/docqa_flagship/benchmark_vllm_load.py \
  --image docs/projects/docqa_flagship/images/invoice_table_p1.png \
  --question "这张发票的应付总金额（TOTAL DUE USD）是多少？只回答数字。" \
  --base-url http://127.0.0.1:8000/v1 --model output/models/Qwen3-VL-2B-Instruct \
  --max-tokens 32 --warmup 2 --num-requests 20 --concurrency 2 --output output/load_c2.jsonl

# 先在服务端终端按 Ctrl+C 释放模型显存。
# 步骤 4：运行第八章视觉 Agent 三路径对照（直接回答 / 定位裁剪 / 失败回退）
python docs/chapter8/app/visual_agent_reference.py \
  --model output/models/Qwen3-VL-2B-Instruct --max-image-side 1280
```

### 3. 预期输出与验收表

| 验收项 | 实测参考基线（RTX 4060 8GB） | 你的验收结果 |
| --- | --- | :---: |
| 离线五路线冒烟 | 9/9 PASS（CPU） | ⬜ |
| HTTP 串行压测 (`c=1`, `warmup=2`, 20 req) | `errors=0`，`QPS≈1.17`，`queue_p50=0.0 ms`，`infer_p50≈829 ms`，显存 `4154.7 MiB` | ⬜ |
| HTTP 并发 2 压测 (`c=2`, `warmup=2`, 20 req) | `errors=0`，`QPS≈1.18`，`queue_p50≈839 ms`，`infer_p50≈845 ms`，显存 `4154.7 MiB` | ⬜ |
| 视觉 Agent 三路径对照 | 归档 `rtx4060_visual_agent_traces.jsonl`，清晰区分直接回答、裁剪救回与降级回退 | ⬜ |

---

## 路线 B：MiniLLaVA CIFAR-10 本地复现包解包与单图推理

### 1. 前置条件
- **硬件**：仅 CPU 即可加载推理；有 CUDA GPU 自动加速。
- **产物**：带版本号的本地复现包 `output/releases/minillava-cifar10-v1.0.0.zip`（含 `ckpt/`、`hf_export/`、`samples/`、`manifest.json`、`SHA256SUMS.txt`）。

打包需先准备 CIFAR-10 数据、训练检查点和同一模型的 Hugging Face 导出目录，依赖 torch、Pillow、numpy、safetensors 及数据读取依赖。训练与导出见[第十一章](../chapter11/第十一章%20从零搭建%20ViT、CLIP%20与%20Mini-LLaVA.md)。解包后从仓库根目录运行推理脚本，三张样图用于核对预测一致性，只有飞机样图分类正确。

### 2. 执行步骤

```bash
# 步骤 1（打包，若尚未生成）：
python docs/chapter11/code/package_minillava_release.py \
  --ckpt output/minillava_cifar10_ckpt \
  --hf-dir output/minillava_cifar10_hf_export \
  --cifar10-dir output/cifar10_data \
  --version 1.0.0 \
  --out-zip output/releases/minillava-cifar10-v1.0.0.zip

# 步骤 2：解压到全新干净目录并校验全部 10 个文件的 SHA-256
# PowerShell: Expand-Archive output/releases/minillava-cifar10-v1.0.0.zip -DestinationPath output/unpack_verify_v1 -Force
python -c "import sys; from pathlib import Path; sys.path.insert(0, 'docs/chapter11/code'); import package_minillava_release as p; print(p.verify_sha256_manifest(Path('output/unpack_verify_v1')))"

# 步骤 3：使用随包固定样图完成单图推理
python docs/chapter11/code/infer_minillava.py \
  --ckpt output/unpack_verify_v1/ckpt \
  --image output/unpack_verify_v1/samples/sample_3_airplane.png
```

### 3. 预期输出与验收表

| 验收项 | 预期输出 | 你的验收结果 |
| --- | --- | :---: |
| SHA-256 完整性校验 | `(10, [])`（10 个文件全部匹配，0 错） | ⬜ |
| 单图推理（`sample_3_airplane.png`） | `pred_token=10 (airplane)`（与 `manifest.json` 完全一致） | ⬜ |
| HF 导出权重一致性 | `hf_export_minillava.py` 复验 `max_diff=0.00e+00` | ⬜ |

> **训练复现说明**：本包权重由 CIFAR-10（`uoft-cs/cifar10`）前 5,000 张训练图与前 1,000 张留出测试图训练得到，完整训练命令已记录在包内 `manifest.json` 与 [第十一章](../chapter11/第十一章%20从零搭建%20ViT、CLIP%20与%20Mini-LLaVA.md)。

## 导航

- [DocQA 8GB 启动指南](./docqa_flagship/QUICKSTART_8GB.md) | [旗舰项目 README](./docqa_flagship/README.md) | [全书验证矩阵](../VERIFICATION_MATRIX.md)
