# 音视频时序实验

一次视频回答正确，可能是没采全也猜对。一次停说决定很快，也可能只在最容易的指令上触发。两个实验都先记录决策前模型实际拿到了什么，再计算得分和延迟。

[视频采样](#video) · [语音停说](#speech) · [复算与重跑](#run)

<a id="video"></a>

## 1　120 秒视频里的两次闪现

从[八帧倒序题](./README.md#order)出发，把两个事件放到第 20 秒和第 90.5 秒。每次只出现 1 秒。四组颜色各交换一次次序，得到 8 个 MP4，每段 8 fps、128×128、960 帧。[脚本](./sparse_video.py)实际调用 FFmpeg 编码和解码，逐帧用中心区域的最近颜色检查事件。模型接收抽出的图像序列、原帧号和帧率，关闭二次抽帧。

| 每隔几帧取一帧 | 起始帧 | 每次送入 | 两次都采到 | 直接答对 | 既采全又答对 | 缺事件时明确拒答 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 16 | 0、4、8、12 | 60 帧，480 个视觉位置 | 8/32 | 10/32 | 8/32 | 8/24 |
| 8 | 0、4 | 120 帧，960 个视觉位置 | 16/16 | 16/16 | 16/16 | 无缺失 |

自己推一次。第一段事件占第 160～167 帧，第二段占第 724～731 帧。步长 16 时，起点为 0 只采到第一次，为 4 两次都采到，为 8 只采到第二次，为 12 两次都错过。对照[逐次采样记录](./results/sparse_video.jsonl)，低频组有两次在证据不全时也猜中了答案。单看 10/32 会把抽帧失败和顺序判断混在一起。

视频只有固定背景和两次纯色方块，没有真实镜头切换。120 秒是源文件时长，模型每次最多接收 120 帧。两档采样同时改变了覆盖率和输入预算。

<a id="speech"></a>

## 2　“请不要停”为什么触发了停说？

[流式交付实验](../../experiments/single_gpu/speech/README.md)研究语音何时交给下游。现在换到输入侧，问收到多长的语音后该决定停说。[脚本](./turn_taking.py)用 eSpeak NG 的三种英语声音各说四句话，其中两句要求停下，两句要求继续。每个条件各有 6 次应停和 6 次应继续。

按 16 kHz 单声道构造 2.5 秒的输入。系统语音提前 600 ms 开始，截取重叠部分。两路分别按整个窗口的均方根归一化，再将系统语音衰减 6 dB 叠加，模拟残留串音。每 500 ms 给 [Whisper tiny.en](https://huggingface.co/openai/whisper-tiny.en/tree/87c7102498dcde7456f24cfd30239ca606ed9063) 一次从开头到当前的完整片段，24 条输入共 120 次识别。以下两条规则重放同一批转写。

| 输入 | 遇到 stop 或 wait 时 | 该停且停 | 不该停却停 | 正确停说的决策中位数 |
| --- | --- | ---: | ---: | ---: |
| 干净语音 | 立即停 | 6/6 | 3/6 | 521.2 ms |
| 干净语音 | 前两个词中出现 not 就忽略这次命中 | 6/6 | 0/6 | 521.2 ms |
| 残留串音 | 立即停 | 2/6 | 0/6 | 1025.0 ms |
| 残留串音 | 检查 not | 2/6 | 0/6 | 1025.0 ms |

打开[语音前缀转写](./results/turns.jsonl)看 `en-us` 的第 4 句。到 1 秒还写成 `Please do not start.`，到 1.5 秒才出现 `Please do not stop.`。检查否定词能避免这次误停。再看有串音时的第 1 句，开头的 `Stop` 已经丢失，改下游规则也补不回来。

每次推断的完成时间取上次完成时间和这段语音到达时间的较大者，再加实测处理耗时。只对正确停说的样本取中位数，漏掉的四次另计。整段归一化、合成串音和重复解码都是离线模拟，尚未测真人附和、声学回声消除、设备缓冲或真实双向中断。

<a id="run"></a>

## 复算与重跑

在仓库根目录执行。以下命令只需要标准库，无需视频、声卡或网络。

```bash
python docs/projects/evidence_lab/sparse_video.py docs/projects/evidence_lab/results
python docs/projects/evidence_lab/turn_taking.py docs/projects/evidence_lab/results
python -m unittest discover -s docs/tests -p test_evidence_timing.py -v
```

实测使用 Linux、Python 3.12.3、RTX 5060 Ti 16GB、PyTorch 2.9.1+cu128。两组分别建环境，默认加载固定快照，也可以追加 `--weights 本地模型目录`。测量时会创建输出目录，拒绝覆盖已有同名结果。

**视频**使用[环境 B](./REPRODUCE.md)的 Qwen3.5-2B 与 Transformers 5.8.1，另需在 PATH 中提供可用 libx264 的 FFmpeg，本轮为 6.1.1。视频文件在临时目录内生成与解码。无需构建 PDF 页库。

```bash
python docs/projects/evidence_lab/sparse_video.py output/timing --measure
```

**语音**需要命令行工具 `espeak-ng`，本轮为 1.51。安装时检查三种声音 `en-us`、`en-gb`、`en-sc` 均可用。以下命令在另一个干净的 Python 环境执行。

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install transformers==4.57.6 scipy==1.15.3 numpy==2.2.6
python docs/projects/evidence_lab/turn_taking.py output/timing --measure
```

重跑时，先核对视频每种顺序的 6 个采样条件和语音每种组合的 5 个前缀。更换合成语音版本或机器后，转写和耗时都可能变化。尝试把抽帧起点或停说规则作为唯一改动，并记录改对、改错和仍然缺证据的样本。
