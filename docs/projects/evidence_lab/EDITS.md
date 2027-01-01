# 图像编辑能只改指定的位置吗？

<a id="edits"></a>

先看[三组图的完整对照](./results/edits/README.md)，再看数字。用 [InstructPix2Pix](https://huggingface.co/timbrooks/instruct-pix2pix/tree/31519b5cb02a7fd89b906d88731cd4d6a7bbf88d) 编辑收纳格、柱状图和按钮。每种源图各用种子 17、42、73，每个种子都重设生成器，分别跑空指令、只改第一个、只改最后一个。共 27 张，含 9 张空指令对照。

[评分窗口](./edit_seeds.py)固定在源图各对象的内部。解码实际保存的 WebP，在 Pillow 的 0～255 HSV 标度下，统计 `11 ≤ H ≤ 32、S ≥ 115、V ≥ 102` 的像素占比。减去同种子空指令图的占比，目标区域至少增加 25 个百分点，其他每个监测区域最多增加 5 个百分点，才通过局部改色检查。

18 次指定位置的编辑中，5 次达到目标增幅，**0 次同时满足其他区域的限制**。例如种子 42 的收纳格，目标和其他格都增加 100 个百分点。只看目标框会误判成功。固定窗口会受对象移动、颜色范围和压缩影响，也无法判定框外文字是否保留。保留[每张图的指令、哈希和窗口值](./results/edits/edits.jsonl)，方便更换阈值重算。逐图复核由本轮实验完成，尚无独立盲评。

## 复算与重跑

在仓库根目录执行前两条命令，用标准库核对全部图片的 SHA-256、指令与配对条件。第三条用 Pillow 11.3.0 重新解码、生成源图，并核对所有窗口的像素统计。

```bash
python docs/projects/evidence_lab/edit_seeds.py docs/projects/evidence_lab/results
python -m unittest discover -s docs/tests -p test_evidence_edits.py -v
python docs/projects/evidence_lab/edit_seeds.py docs/projects/evidence_lab/results --pixels
```

实测使用 Linux、Python 3.12.3、RTX 5060 Ti 16GB 和 PyTorch 2.9.1+cu128。在独立环境中执行以下命令，使用 [Extra07 现有探针](../../Extra-Chapter/code/edit_condition_probe.py)的同一模型版本。默认按固定版本下载，已有对应快照可追加 `--weights 本地目录`。

```bash
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install diffusers==0.36.0 transformers==4.57.6 accelerate==1.12.0 scipy==1.15.3 numpy==2.2.6 pillow==11.3.0
python docs/projects/evidence_lab/edit_seeds.py output/edit-study --measure --pixels
```

[测量脚本](./edit_seeds.py)用 FP16、Euler Ancestral 调度器、20 步、文本引导 7.5、图像引导 1.5。每次从种子重建随机数生成器。管线安全检查必须通过才能保存。WebP 质量设为 95，输出到新建的 `edits` 子目录。不同硬件、Pillow 或 WebP 编码库的结果可能不同。新跑的图用自己的记录核对，别拿归档哈希当作跨设备复现标准。
