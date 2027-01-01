# 复算归档与重新推理

所有命令都从仓库根目录执行。先读[实验设计与结果](./README.md)。仓库只保存文字、分数、输入哈希和张量规格。重新渲染用到的 PDF 已在[旗舰项目](../docqa_flagship/README.md)中。

## 路线一　只用 Python 核对结果

```bash
python -m unittest discover -s docs/tests -p test_evidence_lab.py
python docs/projects/evidence_lab/score.py docs/projects/evidence_lab/results
python docs/projects/evidence_lab/score.py docs/projects/evidence_lab/results --case holdout-002
```

测试从原始题库比对题号、问题、答案与证据，重算两种问法的排名和生成分数。它检查了归档内部一致性，不能单靠现有分数重新得到图像嵌入。`score.py` 需要 `corpus.json`、`ranking.json`、`answers.jsonl` 与 `pruning.jsonl`。另四个复算入口见[讲义开头](./README.md)。

## 路线二　从 PDF 开始

**环境 A** 在独立的 Python 3.12 环境安装渲染和 OCR 依赖。归档使用 Windows CPU、Python 3.12.16。显存要求只涉及后面的推理阶段。

```bash
python -m pip install pymupdf==1.27.2.3 pillow==11.3.0 rapidocr-onnxruntime==1.4.4 onnxruntime==1.32.0 numpy==2.2.6 opencv-python==5.1.0.95
python docs/projects/evidence_lab/prepare_pages.py --output-dir output/evidence-run
```

[构建脚本](./prepare_pages.py)要求新目录。预期得到 `corpus.json`、10 张 `*.full.png`、10 张缩略图。用 150 DPI 渲染后在完整页面运行 RapidOCR，再把 RGB 页图缩至最长边不超过 1024 像素。不同平台的渲染哈希与 OCR 可能变化。换机时复制整个目录，后续使用这次构建的页库，勿把新页图和旧归档拼在一起。

**环境 B** 归档采用 Linux、Python 3.12.3、RTX 5060 Ti 16GB、PyTorch 2.9.1+cu128 和 cuDNN 9.10.2。使用 Transformers 的 PyTorch 回退实现，未安装可选的 Gated DeltaNet 加速内核。示例在已安装相应驱动、支持 BF16 的独立环境中执行。

```bash
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install transformers==5.8.1 accelerate==1.12.0 pillow==11.3.0 numpy==2.2.6
python docs/projects/evidence_lab/retrieve.py output/evidence-run
python docs/projects/evidence_lab/read_pages.py output/evidence-run
python docs/projects/evidence_lab/prune.py output/evidence-run
python docs/projects/evidence_lab/score.py output/evidence-run
```

模型串行加载。默认只取以下固定版本。离线运行时，给每条推理命令追加 `--weights 本地模型目录`，提供含配置、模板、处理器与完整权重的对应快照。脚本会核对本地权重文件 SHA-256。不要把不同版本的处理器和权重混搭。

| 脚本 | 版本 | 本轮进程内峰值分配 |
| --- | --- | ---: |
| retrieve | [Qwen3-VL-Embedding-2B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B/tree/9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda) | 4217.82 MiB |
| read_pages | [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) | 4688.77 MiB |
| prune | 同上 | 4568.40 MiB |

峰值取自 `torch.cuda.max_memory_allocated()`，不代表整卡占用或最低显存要求。单页切块、视频与缓存实验另跑。这里使用了 Transformers 5.8.1 的[模型内部接口](https://github.com/huggingface/transformers/blob/v5.8.1/src/transformers/models/qwen3_5/modeling_qwen3_5.py)，升级前先核对位置布局、缓存字段和全量重放。贪心解码关闭思考，问答与计划上限 24 个新 token，视频上限 8 个。更换库、算子或硬件后，分数可能变化。

### 可独立选择的实验

仍在环境 B 中，以下实验均使用 Qwen3.5-2B。`tiles` 需要新生成的 `answers.jsonl` 和原图，`calculator` 需要检索结果。`patch_probe` 读取缩略图。`cache_probe` 和 `time_order` 只需存在的输出目录。

```bash
python docs/projects/evidence_lab/tiles.py output/evidence-run --measure
python docs/projects/evidence_lab/calculator.py output/evidence-run --measure
python docs/projects/evidence_lab/cache_probe.py output/evidence-run --measure
python docs/projects/evidence_lab/time_order.py output/evidence-run --measure
python docs/projects/evidence_lab/patch_probe.py output/evidence-run
```

带 `--measure` 的脚本去掉该参数即可读回本轮结果。`patch_probe.py` 每次做真实计时，直接查看其 `patch.json` 可读出三次独立测量。不同实验文件不会互相覆盖。同名结果已存在时，脚本会停下。若中断，保留原目录排查，将上游产物复制到新目录后重跑失败阶段。

### 怎样判断复现成功

- **输入**　7 份文档、10 页、20 个互异题号，4 道双页题。查阅 `ranking.json` 中的原问和改问。相同页序列和输入模态只计一次生成，换检索器后实际调用数可能变化。
- **生成**　缺题、重复题或页序与排名不一致都会让复算失败。结果里空键表示无证据，`ocr:` 和 `both:` 标出文字组与图文组，其他键按逗号保留页序。
- **干预**　剪枝前的全量重放必须通过，文本与答案位置不删。视频正倒两组的网格和视觉预算必须相同。缓存按层核算，不能只记录显卡监控值。
- **解释**　按题号列出改对、改错和依旧错误的样本，至少保留一个反例。重新训练或调参时另外留出未见文档，原留出集的结果已经公开。
