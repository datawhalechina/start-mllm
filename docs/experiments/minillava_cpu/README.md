# 用公开检查点复核 MiniLLaVA 的 1,000 条预测

`minillava-cifar10-cpu-20270101` 是一次独立训练。2027-01-01 在 Windows 11、Intel i7-1185G7、Python 3.12.16 上用[第十一章原脚本](https://github.com/datawhalechina/start-mllm/tree/69b856163cac12701dec3c80db80480efbb93505/docs/chapter11/code)跑完两阶段训练。训练用 CIFAR-10 训练集第 0～4999 行，评测用测试集第 0～999 行，行号从 0 开始，保留文件顺序。

| 检查项 | 实测结果 |
| --- | --- |
| 固定问题，答案 token 命中 | 训练前 0/1000，训练后 258/1000（25.8%），无跳过 |
| 按原标签计算的留出损失（含 EOS） | 原图 0.9414，循环换图 1.4324，全零图 1.7926 |
| 导出后重载 | `max_diff=0`，测试集前四条预测依次为 `15, 19, 18, 18` |

换图后 902 条样本的图片类别发生变化。对照说明图像影响了输出，但模型依然经常读错类别。例如第 0 张猫被预测为狗（13 → 15）。这里只考察固定问句下的十分类，不能据此评价开放式问答。

## 只复核已有权重

[下载教学包（约 4 MiB，托管在贡献者的 fork）](https://github.com/Micheal024/start-mllm/releases/download/minillava-cifar10-cpu-20270101/minillava-cifar10-cpu-20270101.zip)。从仓库根目录新建 `output` 目录，把下载文件保存为 `output/cpu-download.zip`。下面先核对整个压缩包的 SHA-256，匹配后再解压到空目录。只用 Python 标准库就能复算表格里的命中数。

```bash
python -c "import hashlib, pathlib, sys; s=hashlib.sha256(pathlib.Path('output/cpu-download.zip').read_bytes()).hexdigest(); print(s); sys.exit(s != '13d5e9a5ea4b1e6828c31e5f23868be1d28f51fe6068f3944bdbd69a0120f8e8')"
python -m zipfile -e output/cpu-download.zip output/ch11-reference
python -c "import csv; rows=list(csv.DictReader(open('output/ch11-reference/heldout.csv', encoding='utf-8'))); print(sum(r['target_token']==r['predicted_token'] for r in rows), len(rows))"
```

在新的 Python 3.12 环境中安装以下依赖，然后用随包测试图确认权重能加载。脚本会输出 `pred_token=10`。这张图由第六章脚本合成，模型只能从固定类别中选择，输出的类别没有评测意义。

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.6.0 pillow==13.0.0
python docs/chapter11/code/infer_minillava.py --ckpt output/ch11-reference --image output/ch11-reference/sample_chart.png
```

## 用数据集重新推理或训练

从 [CIFAR-10 固定版本](https://huggingface.co/datasets/uoft-cs/cifar10/tree/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text) 下载 train 和 test 两个 Parquet 文件，保留原文件名，直接放在 `output/hf-cifar/`。按[运行记录](./run.json)里的 `files_sha256` 核对数据，再执行下列命令。

```bash
python -m pip install pyarrow==27.0.0
python docs/chapter11/code/infer_minillava.py --ckpt output/ch11-reference --cifar10-dir output/hf-cifar --num-samples 1000
```

末行应为 `fixed_samples_correct=258/1000`。把每行的样本索引、标签和预测与包内 `heldout.csv` 对照，可以检查同分时错题是否一致。

要独立训练，先把环境变量 `OMP_NUM_THREADS` 和 `MKL_NUM_THREADS` 都设为 `3`。脚本使用种子 42，批大小为 128。以下命令写到新目录，保留下载的权重供对照。

```bash
python -m pip install -r docs/chapter11/code/requirements-export.txt safetensors==0.8.0
python docs/chapter11/code/mini_llava.py --cifar10-dir output/hf-cifar --max-train 5000 --max-test 1000 --stage1-epochs 3 --stage2-epochs 18 --unfreeze-vision-stage2 --save-dir output/minillava_cifar10_ckpt
```

对照[完整 21 轮训练日志](./train_metrics.jsonl)，关注两阶段损失和留出集上的换图效应。不同设备重新训练的结果可能变化。公开教学包仅供推理与核分，不含 CIFAR-10 原图、优化器和 HF 导出物。要制作自己的[完整复现包](../../chapter11/第十一章%20从零搭建%20ViT、CLIP%20与%20Mini-LLaVA.md#cifar-delivery)，从该节第 2 步继续，统一将 `--cifar10-dir` 改为 `output/hf-cifar`。
