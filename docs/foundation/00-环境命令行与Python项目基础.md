# 00 环境准备、命令行与 Python 项目基础

本节是全书唯一的环境准备入口，涵盖三件事：获取代码与创建 Python 环境、理解终端/路径/环境变量排查方法、以及准备 GPU 显存预算或无卡 API 接口。

- **只做概念学习与纯标准库手算（基础篇 01～09、第 1～4 章离线实验）**：完成 `0.1～0.4` 和 `0.9` 自测即可，不需要 GPU 或 API 密钥。
- **准备动手调模型（第 5～9 章与第 4 章 LoRA 微调）**：继续看 `0.5～0.8` 配置本地 GPU、显存估算、OpenAI 兼容 API 接口并核对依赖总表。

<a id="get-tutorial-code"></a>

## 0.1 获取教程代码与创建独立环境

```bash
git clone https://github.com/datawhalechina/start-mllm.git
cd start-mllm
```

不会用 `git` 时，可在 GitHub 页面点 `Code` → `Download ZIP`。解压目录可能带分支名，进入能同时看到 `README.md` 和 `docs` 的那一层；已有可用的 Python 时可先运行下面一行验证根目录（看到 `True` 再执行全书命令）：

```bash
python -c "from pathlib import Path; print(Path('docs/projects/receipt_lab.py').is_file())"
```

推荐用 [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/main) 创建 Python 3.12 环境。Python 3.10 [已结束维护](https://devguide.python.org/versions/)，旧实验仍保留当时的版本。3.12 可安装[16GB 实验](../experiments/single_gpu/README.md)使用的 NumPy 2.5.5 和 Pillow 13.0.0。

```bash
conda create -n start-mllm python=3.12 -y
conda activate start-mllm
python --version
python -c "import sys; print(sys.executable)"
```

用 `python -m pip install` 把包装进当前解释器。标准库练习可直接开始。API 客户端按章节装依赖，本地训练和推理服务建议分别建环境，避免安装引擎时改动训练用的 PyTorch。

## 0.2 终端、当前目录与相对路径

终端（Windows 常用 PowerShell，macOS/Linux 常用 bash/zsh）中存在**当前工作目录（Current Working Directory）**概念：

- **绝对路径**：从盘符或根目录出发的完整路径（如 `C:\Users\data\start-mllm` 或 `/home/user/start-mllm`）。
- **相对路径**：相对于当前所在目录出发的路径（如 `./docs`）。若不在仓库根目录运行脚本，相对路径找不到文件就会报 `FileNotFoundError`。

常用目录检查命令：PowerShell 用 `pwd` / `dir` / `cd start-mllm`；Linux/macOS 用 `pwd` / `ls` / `cd start-mllm`。

## 0.3 requirements.txt、.env 与环境变量

- **`requirements.txt`**：按章节拆分的依赖清单，用 `python -m pip install -r <路径>` 按需安装，不必一次性安装所有章节依赖。
- **`.env` 与环境变量**：API 密钥、接口地址和模型名应与代码分离。将对应章节的 `.env.example` 复制为同目录 `.env` 后改值，脚本调用 `python-dotenv` 的 `load_dotenv()` 读取（终端已有同名变量默认不被 `.env` 覆盖，详见 [python-dotenv 文档](https://bbc2.github.io/python-dotenv/)）。仓库 `.gitignore` 已忽略 `.env`，切勿将真实密钥写入 `.env.example`、截图或提交记录。

终端临时设置环境变量语法：
- Windows PowerShell：`$env:MODEL_ID="your-vlm"`（cmd 为 `set MODEL_ID=your-vlm`）
- Linux / macOS：`export MODEL_ID=your-vlm`

## 0.4 最小 Python 路径练习与高频报错排查

从仓库根目录运行 [00_path_check.py](https://github.com/datawhalechina/start-mllm/blob/main/docs/foundation/code/00_path_check.py)：

```bash
python docs/foundation/code/00_path_check.py
```

正常情况下输出列表应包含 `README.md` 与 `docs`。若先执行 `cd docs`，则需改为 `python foundation/code/00_path_check.py`。

高频两类报错排查：
- **`ModuleNotFoundError`**：依次运行 `python -c "import sys; print(sys.executable)"` 与 `python -m pip show <包名>`，核对安装与运行是否在同一环境，并检查本地是否存在与包同名的 `.py` 文件。
- **`FileNotFoundError`**：运行 `pwd` 与 `dir`/`ls` 确认当前目录，再核对目标文件是否已生成（如示例图脚本是否已运行）。

## 0.5 GPU 环境自检（本地推理与微调需要）

若本机有 NVIDIA 显卡并准备跑本地模型，先按 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/) 安装与本机驱动匹配的 CUDA wheel（`torch>=2.5.0`），再执行自检：

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

仅当上一条输出 `True` 时继续查看显存：

```bash
python -c "import torch; print(torch.cuda.get_device_name(0)); print(torch.cuda.get_device_properties(0).total_memory / 1024**3, 'GiB')"
```

<a id="hardware-memory-budget"></a>

## 0.6 多模态硬件与显存估算

多模态模型在纯文本 LLM 之上额外增加**视觉编码器权重**与**视觉 token 序列带来的预填充和 KV Cache 开销**。粗略估算公式如下：

```text
总显存 ≈ 全模型权重显存 + KV Cache 显存 + 运行时开销
  全模型权重显存 ≈ 总参数量 × 每元素字节数（FP16/BF16=2 字节）
  KV Cache 显存 ≈ 2 × 层数 × KV头数 × 每头维度 × 总序列长度 × batch_size × 每元素字节数
```

以 `Qwen2.5-VL-3B-Instruct` 为例：
- [官方配置](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/37eefda6797047d24d5d08184aea3e097f3f8a50/config.json) 为 36 层、16 个 Query 头、2 个 KV 头、每头 128 维；`batch_size=1`、总长 1000、FP16 缓存时 KV 张量约 **35.2 MiB**。
- [官方权重索引](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/main/model.safetensors.index.json) BF16 全模型权重约 **7.51 GB（6.99 GiB）**（已含视觉塔）。实际峰值显存还需计入激活与碎片，以固定环境实测为准。
- 全书默认本地实验选用 Apache 2.0 许可的 `Qwen/Qwen3-VL-2B-Instruct`（8GB 单卡 BF16 实测约 4.3 GiB）与 `Qwen/Qwen3-VL-4B-Instruct`（16GB 单卡部署与微调）。

| 硬件 | 多模态适用情况 | 建议 |
| --- | --- | --- |
| **NVIDIA GPU** | 生态完善，支持 Transformers / vLLM / 微调 | 首选 |
| **Mac M 系列（MPS）** | 可运行小模型（如 2B～4B），速度较慢 | 仅体验可用，高频推理建议走 API |
| **纯 CPU** | 推理极慢 | 仅运行标准库/合成实验，真实模型走 API |

## 0.7 无 GPU 方案：OpenAI 兼容 API 配置

| 想做的事 | 最小检查 | 通过条件 |
| --- | --- | --- |
| 发送图文请求 | 用[第五章客户端](../chapter5/第五章%20动手跑通你的第一个%20VLM.md)同问换图 | 结果随图中证据变化 |
| 流式输出 | 在同一客户端设 `STREAM=1` 再发请求 | 收到增量文本和结束标记 |
| 自动选择工具 | 运行[第八章 v2](../chapter8/第八章%20从单模态%20Agent%20到多模态%20Agent.md#receipt-ocr)，检查 `tool_calls` | 服务能解析 `tool_choice=auto`，模型返回调用，客户端回传工具结果 |
| 真实小票识别 | 客户端装 RapidOCR，开启 `AGENT_RECEIPT_OCR=1`，复跑缺行样例 | 工具轨迹保留证据，缺失金额未被补算 |

已有支持图像输入的 Chat Completions 接口时，可在 CPU 端完成第五章问答、第六章评测、第七章基础 Demo 和第八章关键词路由。先装客户端依赖。

```bash
python -m pip install -r docs/chapter5/code/requirements-api.txt
```

在 `.env` 中填入支持图像输入的 OpenAI 兼容接口地址、密钥与模型名即可（连接本地 vLLM / SGLang / LMDeploy 服务时，地址填 `http://127.0.0.1:8000/v1`、密钥填 `EMPTY`）：

```bash
OPENAI_BASE_URL=https://api.example.com/v1
OPENAI_API_KEY=your-api-key
MODEL_ID=your-vlm
```

## 0.8 全书代码依赖总览

| 章节 | 核心依赖 | 说明 |
| --- | --- | --- |
| 基础篇 `00～09` | 仅标准库 | 零第三方依赖即可运行全部 11 个自测脚本 |
| 第二章 CLIP 选做 | `transformers, pillow, torch` | 见 `docs/chapter2/code/requirements.txt` |
| 第四章数据校验与 DPO/GRPO 实验 | 仅标准库 | 无需 PyTorch |
| 第四章 LoRA 微调 | `torch, transformers, accelerate, peft, pillow`（`--nf4` 选装 `bitsandbytes`） | 见 `docs/chapter4/code/requirements.txt`，需原生 BF16 GPU |
| 第五章本地推理 | `torch, transformers, accelerate, pillow, python-dotenv`（挂载 LoRA 选装 `peft`） | 见 `docs/chapter5/code/requirements.txt`（通用 `AutoModelForImageTextToText`） |
| 第五章 API 推理 | `openai, python-dotenv` | 见 `docs/chapter5/code/requirements-api.txt`，无需本地 GPU |
| 第六章评测 | `openai, python-dotenv`（OCRBench 选装 `pyarrow, pillow`；榜单选装 `vlmeval`/`lmms-eval`） | 见 `docs/chapter6/code/requirements.txt` |
| 第七章 Demo | `gradio, openai, python-dotenv` | 见 `docs/chapter7/code/requirements.txt`，无需本地 GPU |
| 第八章 Agent | `openai, python-dotenv, pillow`（小票 OCR 选装 `rapidocr-onnxruntime`） | 见 `docs/chapter8/app/requirements.txt`，无需本地 GPU |
| 第九章部署 | 服务端按需选 `vllm` / `sglang` / `lmdeploy`；客户端同第五章 API 依赖 | 实测环境组合见 `docs/experiments/single_gpu/README.md` |
| 第十一章训练与完整交付 | `torch, torchvision, numpy, pillow`，本地 Parquet 另装 `pyarrow` | 训练见 `docs/chapter11/code/requirements.txt`，含导出与打包用 [requirements-export.txt](../chapter11/code/requirements-export.txt) |
| 第十二章分布式 | Windows CPU DDP 记录用 PyTorch 2.6.0，双进程 CPU FSDP2 记录用 Linux 2.9.1 | [按平台选入口](../chapter12/第十二章%20经典模型复现与多卡分布式训练.md#fsdp-parity) |

### 同一个命令，为什么在两台电脑上结果不同

先在仓库根目录运行下面两行。第一行记录实际执行脚本的解释器和进程所在目录，第二行只用标准库就能完成。如果环境里已有 PyTorch，模型模块还会尝试导入它。

```bash
python -c "import sys, pathlib; print(sys.executable); print(pathlib.Path.cwd()); print(pathlib.Path('docs/projects/receipt_lab.py').is_file())"
python docs/projects/receipt_lab.py
```

最后一个布尔值应为 `True`。如果是 `False`，先定位仓库目录。若脚本打印两份 `4/6` 且错题不同，说明已跑通[小票实验](../projects/RECEIPT_LAB.md)的手算部分。接下来可以把环境记录贴在实验结果旁，方便同学复查。

## 0.9 本章自测与延伸文档

**直接运行 · 纯标准库**　在同一个终端逐行运行，观察切进 `docs` 再用 `cd ..` 回到根目录时路径判断的变化：

```bash
python docs/foundation/code/00_path_check.py
cd docs
python foundation/code/00_path_check.py
cd ..
python docs/foundation/code/00_path_check.py
python docs/foundation/code/01_tensor_shapes.py
```

三次根目录检查应依次显示 `True`、`False`、`True`；看到 `Y shape: (2, 2, 2)` 即可继续下一节。

官方工具文档：[Python venv](https://docs.python.org/3/library/venv.html)、[pip 用户指南](https://pip.pypa.io/en/stable/user_guide/)、[Python pathlib](https://docs.python.org/3/library/pathlib.html)。

<details>
<summary>参考预期与排查提示</summary>

1. 在仓库根目录执行时，`cwd` 指向仓库根目录，且能同时检测到 `README.md` 与 `docs/`；切入 `docs/` 后，`Path("docs/...")` 会找不到文件，这就是全书统一要求“在仓库根目录运行命令”的原因。
2. 若 `python` 指向系统旧版解释器或安装后仍报 `ModuleNotFoundError`，请优先用 `python -m pip install` 确保安装包进入当前激活环境。

</details>

下一节：[01 向量、矩阵与张量基础](./01-向量矩阵与张量基础.md) · 返回：[基础篇总览](./README.md) · [前言](../前言.md)。
