# 基础篇总览：从 Python 基础到多模态入口

> 只有 Python 基础请按 `00～09` 顺序完成；已熟悉 PyTorch 与 Transformer 可直接进入[正文第二章](../chapter2/第二章%20视觉编码器与跨模态对齐.md)；只想先跑通 API 请看[快速体验路线](../前言.md#quick-api-route)。

**只会一点 Python**　先看[第一课的循环练习](../first_lesson.md#zero-python)。每学完一节，合上书做[一道自测](../review.md#review-f)。命令标为“直接运行”时从仓库根目录执行。“选做”会列额外依赖，“示意”只读变换，省略的变量需要另行定义。

## 一、分阶段目录与配套脚本

**随学随查**　00～03 用文件、像素和梯度检查中间结果，04～06 检查数据划分与因果性，07～09 把图块、对齐与生成连起来。学完后，试着独立解释[小票实验中的四个数字](../projects/RECEIPT_LAB.md#trace)为何是 20、17、18 和 35.29%。

`00～09` 各配一份纯 CPU 自测脚本（另含 `llm_causal_walkthrough.py`），并提供一份覆盖基础篇核心知识点的共享交互式 Notebook，全程无需 GPU：

### 阶段 I：工程、数学与神经网络地基（00～04）

| 章节 | 核心目标 | 配套自测脚本（仓库根运行） |
| --- | --- | --- |
| [00 环境、命令行与 Python 项目基础](./00-环境命令行与Python项目基础.md) | 工作目录、相对路径、虚拟环境与常见报错排查 | `python docs/foundation/code/00_path_check.py` |
| [01 向量、矩阵与张量基础](./01-向量矩阵与张量基础.md) | 形状 `[B,N,D]`、点积、矩阵乘法、秩与批量投影 | `python docs/foundation/code/01_tensor_shapes.py` |
| [02 NumPy 基础](./02-NumPy基础.md) | 轴归约、广播陷阱、`[H,W,C]->[C,H,W]` 换轴与 SVD 低秩近似 | `python docs/foundation/code/02_array_broadcast_svd.py` |
| [03 PyTorch 张量与自动求导](./03-PyTorch张量与自动求导.md) | 矩阵链式法则、混合精度、变长梯度累积与冻结 vs `no_grad` | `python docs/foundation/code/03_autograd_chain_rule.py` |
| [04 神经网络与学习过程](./04-神经网络与学习过程.md) | MLE/KL/Softmax 梯度推导、手写 2 层 MLP 反向传播与 AdamW | `python docs/foundation/code/04_mlp_backprop_from_scratch.py` |

### 阶段 II：语言模型底座（05～06）

| 章节 | 核心目标 | 配套自测脚本（仓库根运行） |
| --- | --- | --- |
| [05 Embedding 与 Tokenizer](./05-Embedding与Tokenizer.md) | BPE 合并编解码、查表嵌入与 `<image>` 占位展开对齐 | `python docs/foundation/code/05_bpe_and_template.py` |
| [06 Transformer 与自回归 LLM 基础](./06-Transformer基础.md) | QKV 手算、因果掩码反例、采样解码、KV Cache、移位损失与 RMSNorm/RoPE/GQA/SwiGLU | `llm_causal_walkthrough.py` 与 `06_modern_transformer_blocks.py` |

### 阶段 III：视觉表示与多模态入口（07～09）

| 章节 | 核心目标 | 配套自测脚本（仓库根运行） |
| --- | --- | --- |
| [07 CV 基础与 ViT](./07-CV基础与ViT.md) | 像素预处理、patch 切块、MAE/DINOv2/NaViT 与 2D 网格坐标 | `python docs/foundation/code/07_patchify_and_2d_rope.py` |
| [08 CLIP 与图文对齐](./08-CLIP与图文对齐.md) | 双塔余弦相似度、InfoNCE 与 SigLIP 逐对 Sigmoid 损失 | `python docs/foundation/code/08_infonce_vs_siglip.py` |
| [09 多模态大模型入口](./09-多模态大模型入口.md) | 串联 Vision Encoder、MLP/Pixel-Shuffle/Query 连接器与 LLM | `python docs/foundation/code/09_connector_and_compression.py` |

## 二、交互式 Notebook、一键自检与下一步出口

如果你习惯在 JupyterLab / VS Code / Colab / AutoDL 里逐格交互运行，可以直接打开基础篇配套 Notebook：[foundation_labs.ipynb](./notebooks/foundation_labs.ipynb)（内置 `00～09` 核心张量、BPE、Attention、Patchify、InfoNCE vs SigLIP 与连接器实验，无需 GPU 即可运行）。

学完后也可在仓库根目录用命令行一次性验证基础篇全部 11 个自测脚本（`00～09` 含 `llm_causal_walkthrough.py`）：

```bash
python -m unittest discover -s docs/tests -p "test_foundation_labs.py" -v
```

通过自检后，按目标进入下一阶段：
- **系统理论学习** → [第一章 多模态大模型概览](../chapter1/第一章%20多模态大模型概览.md)
- **立即动手实战** → [第五章 动手跑通你的第一个 VLM](../chapter5/第五章%20动手跑通你的第一个%20VLM.md) 或 [DocQA 旗舰项目](../projects/docqa_flagship/README.md)（[8GB 启动](../projects/docqa_flagship/QUICKSTART_8GB.md) · [16GB 实测](../projects/docqa_flagship/results/rtx5060ti_vllm/README.md)）
- **手写模型与前沿专题** → [第十一章 手写 Mini-LLaVA](../chapter11/第十一章%20从零搭建%20ViT、CLIP%20与%20Mini-LLaVA.md) · [扩展阅读（Extra01～12）](../扩展阅读.md)
