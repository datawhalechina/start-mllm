# Extra06 音频、语音与全模态大模型专题（Audio-LLM & Omni-MLLM）

## 与正文如何对照读

前文（第 1～12 章与 Extra01～05）聚焦视觉与文本；本专题补齐多模态大模型的另一条核心主线——**声音如何进入语言模型，以及端到端全模态（Omni）模型如何做到边听、边看、边说**。阅读前建议先熟悉 [第二章 视觉编码器与跨模态对齐](../chapter2/第二章%20视觉编码器与跨模态对齐.md) 的编码器+连接器范式。

> **阅读建议（分层按需）**
> - **核心必学**：第一～四节（音频表征、Whisper、离散音频 Token 与 Thinker-Talker 架构）。
> - **推荐对照**：第五节前半段（级联 ASR 与端到端 Omni 的带噪对照，观察转写错误如何影响最终回答）。
> - **进阶选读**：第五节后半段的流式语音生成、首包延迟与分包参数消融；首次学习可跳过，不影响后续章节。

---

## 一、从级联语音助手到原生全模态（Omni）

传统语音交互常用三段级联，先由 ASR 转文字，再交给 LLM 回答，最后用 TTS 合成语音。设计接口时先问两个问题。

1. **下游能看到什么？** 若只传文字，两个重音不同的问句可能变成相同输入。也可以额外传时间戳、说话人标签或声学特征。ASR 若把次数听错，还会改变推理依据。
2. **哪些阶段必须串行？** 整句识别需要等待语音结束，流式系统可以重叠识别、解码与合成。测量时应分开记录从用户说完到首个文本 token、到首个可播放音频块的时间。能否打断还取决于端点检测、播放取消和回声处理。

[Phi-4-multimodal](https://arxiv.org/abs/2503.01743) 支持直接读音频并输出文字。[Qwen2.5-Omni](https://arxiv.org/abs/2503.20215) 还可以合成语音。下图对照两种带语音输出的设计。

```mermaid
flowchart LR
    subgraph C["级联示例：模块之间传文字"]
        A1["音频波形"] --> ASR["ASR 转文字"] --> LLM1["纯文本 LLM"] --> TTS["TTS 合成"] --> O1["输出语音"]
    end
    subgraph O["Qwen2.5-Omni 的 Thinker 与 Talker"]
        A2["音频 + 视频流"] --> ENC["Audio/Vision Encoder"] --> TH["Thinker (理解与文本生成)"]
        TH --> TK["Talker (流式音频 Token 解码)"] --> VOC["神经声码器 Vocoder"] --> O2["流式输出语音"]
    end
```

---

## 二、声音如何变成 Token？两条主流表征路线

### 1. 连续声学特征路线（Mel 频谱 + Whisper 类编码器）
以 [Whisper](https://arxiv.org/abs/2212.04356) 为例，16 kHz 采样，每窗移动 160 个采样点，对应每秒 100 帧 Log-Mel 特征。查看 [audio.py](https://github.com/openai/whisper/blob/main/whisper/audio.py) 的 `HOP_LENGTH`，再看 [AudioEncoder](https://github.com/openai/whisper/blob/main/whisper/model.py) 的两层卷积。第一层步幅为 1，第二层步幅为 2，所以 30 秒窗口从 3,000 帧降到 1,500 个位置，即每秒 50 个位置。接入语言模型时，连接器还可继续压缩序列。

### 2. 离散音频 Token 路线（神经音频编解码器 RVQ）
- **流程**：以 [EnCodec](https://arxiv.org/abs/2210.13438) 为例，编码器先得到低帧率隐向量。残差向量量化（RVQ）用第一个码本近似原向量，后面的码本依次逼近剩余误差。每帧有 $K$ 个整数 ID。各层保留哪些语义或音色线索，取决于训练目标与数据。
- **码率速算**。若帧率为 $f$ Hz、每帧 $K$ 层、码本大小 $V$ 为 2 的整数次幂，不计封装开销和熵编码，定长码率为

$$\text{Bitrate} = f \times K \times \log_2 V\ \text{bps}$$

例如 $f=50\text{ Hz},\ K=4,\ V=1024$（10 bit）对应 $2000\text{ bps} = 2\text{ kbps}$，同时每秒产生 $50\times 4 = 200$ 个离散音频 token。
- **特点**：让 LLM 可以像预测文字一样**直接自回归生成音频**，是端到端语音对话的核心基础。

---

## 三、全模态核心架构：Thinker-Talker 与音画时间同步

以开源代表 [Qwen2.5-Omni](https://arxiv.org/abs/2503.20215) 为例，全模态架构解决了两个关键难题：
1. **Thinker-Talker 双轨解耦**：
   - **Thinker** 是主干大语言模型，负责接收文本、图像、视频、音频，完成深度推理并输出隐藏状态与文本 token；
   - **Talker** 是轻量双轨语音解码器，实时接收 Thinker 的高层隐藏表征与文本 token，流式自回归生成离散语音码，再由流式声码器还原波形。
   - 论文中的双轨设计允许流水执行。[Transformers 4.57.6 的实现](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/qwen2_5_omni/modeling_qwen2_5_omni.py#L3884-L4006)先生成整段文字，再生成语音码，最后一次性解码波形。下面在 Talker 生成期间[分包解码](#streaming-pcm)，仍然等待 Thinker 完成。
2. **音画同步位置编码（TMRoPE）**：
   - 模型按时间组织音视频 token，给相近时刻的声画线索提供可比较的位置。可以用音画错位版本作对照，检查模型是否真正用到了同步关系。

---

## 四、选型对照：何时用级联，何时用原生 Omni？

| 维度 | 级联（ASR + VLM + TTS） | 原生 Audio-LLM / Omni |
| --- | --- | --- |
| 首包出声 | 分段策略决定各段等待与重叠时间 | 先确认模型支持语音输出，再测首包 |
| 情绪、停顿与环境音 | 取决于传给下游的信息 | 可访问声学线索，需用成对样本验证 |
| 错误定位 | 可替换转写稿，单测后续模块 | 可做静音、换音和错位对照 |
| 显存 | 可分别加载或分机部署 | 仅做理解时，有的模型可单独加载理解模块 |

---

## 五、同一段语音，哪一步出了错？

[三条英文样本](./code/lamp_cases.json) 都问“哪种颜色的灯闪得更多”。前两条只交换 once 和 twice，第三条有反问开头。合成语音只用于计数，不为反讽、情绪或真人口音打分。

在 Windows PowerShell 5.1 中用已安装的 Microsoft Zira Desktop 合成 WAV。也可以在其他系统按参考稿朗读，把 16 kHz 单声道、16 位 PCM 波形保存为 `blue.wav`、`red.wav`、`question.wav`，每段不超过 30 秒。请使用自己有权处理的语音。

```powershell
.\docs\Extra-Chapter\code\make_lamp_audio.ps1 -OutputDir output/lamps
```

按[实测环境](../experiments/single_gpu/README.md) 安装依赖后，在仓库根目录运行。级联使用 [Whisper Tiny English](https://huggingface.co/openai/whisper-tiny.en) 和 [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)。首次需下载模型，使用本地副本可指定 `--weights 权重父目录`。

```bash
python docs/Extra-Chapter/code/lamp_audio.py output/lamps --device cpu --output output/cascade.json
```

[脚本](./code/lamp_audio.py) 每条语音复用同一份随机噪声，按全段均方根调到 0 dB 和 −10 dB，另留一份原声。转写统一小写、忽略句末标点并保留英文词内撇号。词错率 WER 用整组替换、删除、插入的最小总次数除以整组参考词数。回答只接受一个正确颜色词，另跑一遍给定参考稿的对照。

| 语音条件 | 编辑次数 / 参考词数 | WER | 读参考稿答对 | 读转写稿答对 |
| --- | ---: | ---: | ---: | ---: |
| 原声 | 0 / 36 | 0% | 2/3 | 2/3 |
| 0 dB | 7 / 36 | 19.44% | 2/3 | 3/3 |
| −10 dB | 35 / 36 | 97.22% | 2/3 | 2/3 |

打开 [CPU 逐条记录](../experiments/single_gpu/cascade_cpu.json)，比较 `blue` 的三行。原声转写完全正确，文本模型读两份稿子都答 red。加到 0 dB，次数词被转成 White，模型却碰巧答对了 blue。这里每档只有三题，不能据此说加噪提高了能力。读 [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/) 的语音识别部分时，试着为这段转写标出具体的编辑操作。

### 让音频模型直接回答

同样九段波形也可以交给 [Qwen2.5-Omni-3B](https://huggingface.co/Qwen/Qwen2.5-Omni-3B)。这里只加载 Thinker 进行音频输入、文字输出，贪心解码上限 16 个新 token。传入的内容只有音频和同一条英文问题。由于直接回答没有独立转写，不能为它填写 WER。

```bash
python docs/Extra-Chapter/code/lamp_audio.py output/lamps --weights output/models --route omni --device cuda --output output/omni.json
```

| RTX 5060 Ti，单词答案 | 原声 | 0 dB | −10 dB | 峰值分配 |
| --- | ---: | ---: | ---: | ---: |
| [Whisper 与 Qwen3 级联](../experiments/single_gpu/cascade_gpu.json) | 2/3 | 3/3 | 2/3 | 1,153.67 MiB |
| [Omni Thinker 直接回答](../experiments/single_gpu/omni_gpu.json) | 3/3 | 3/3 | 0/3 | 9,177.45 MiB |

再看 −10 dB 下的逐题记录：Whisper 的三条转写均已丢失判断颜色所需的关键信息，但后续文本模型三次都回答了 `blue`。由于三道题中有两道的标准答案是 `blue`，固定回答 `blue` 同样能得到 2/3。这说明仅看端到端准确率容易掩盖中间证据的丢失，分析级联系统时应同时核查转写与回答。

**先检查模型何时停止。** [首次运行](../experiments/single_gpu/omni_before_eos.json) 的九条回答均未通过单词判分。查看首条原始 token，`Blue` 后已经出现轮次结束符 `<|im_end|>`（ID 151645），但单独加载的 Thinker 没有配置生成停止 ID，又续写了一轮 `Human:`。`skip_special_tokens=True` 只能在解码时隐藏标记。显式把 tokenizer 的 `eos_token_id` 传给 `generate` 后重跑，保留相同输入和判分规则。

两个方案的模型规模、提示模板和计算量不同。这里能观察同一条录音的失败模式，不能给两种架构排名。测语气还需要重音对照。

<a id="speech-output"></a>
### 进阶选读：把“说一个词”变成可以复查的测试

继续用三条无噪声输入，开启 [Qwen2.5-Omni-3B](https://huggingface.co/Qwen/Qwen2.5-Omni-3B) 的 Talker 和波形合成模块。先看 Thinker 的原文，再用独立的 Whisper Tiny English 对**实际输出**做转写。两边都按小写英文单词分词，恰好一个词且等于参考颜色才通过。听写错误也可能来自 Whisper，判断音质仍需人听。

| 停止条件 | 文字通过 | 回听转写通过 | 完整 WAV 就绪时间，按 blue / red / question 顺序 | PyTorch 峰值 |
| --- | ---: | ---: | --- | ---: |
| 只看模型的 EOS | [0/3](../experiments/single_gpu/omni_speech.json) | [0/3](../experiments/single_gpu/omni_speech_asr.json) | 3.819 / 2.513 / 2.535 秒 | 11552.13 MiB |
| EOS 或英文句号 | [3/3](../experiments/single_gpu/omni_period.json) | [3/3](../experiments/single_gpu/omni_period_asr.json) | 2.404 / 1.094 / 1.064 秒 | 11549.55 MiB |

第一组都以正确颜色开头，随后又追问用户，三条文字都顶到了 16 token，得到的 2.54 秒波形也可能截断。第二组只增加一个结束符，未把颜色设成候选白名单。三段声音分别长 0.80、0.82、0.80 秒。只适合这道英文单词题，遇到小数或缩写时句号会过早终止。

本组计时从预处理开始，到非流式接口返回、拷回 CPU 并编码为 24 kHz 单声道 PCM WAV 结束。排除权重加载、写盘和回听时间。每个进程首条含预热开销。下面单独测量流式首包。

```bash
# output/lamps 沿用上面的三段输入，权重目录还需包含同一快照的 spk_dict.pt
python docs/Extra-Chapter/code/omni_reply.py output/lamps --weights output/models \
  --device cuda --wav-dir output/audio-long --output output/long.json
python docs/Extra-Chapter/code/omni_reply.py output/lamps --weights output/models \
  --device cuda --stop-at-period --wav-dir output/audio-short --output output/short.json
# 另在 CPU 环境安装 scipy，降采样到 16 kHz 后回听
python docs/Extra-Chapter/code/check_omni_speech.py output/audio-long --weights output/models \
  --device cpu --output output/long-asr.json
python docs/Extra-Chapter/code/check_omni_speech.py output/audio-short --weights output/models \
  --device cpu --output output/short-asr.json
```

代码 `37bd996`，RTX 5060 Ti、Torch 2.9.1+cu128、Transformers 4.57.6、NumPy 2.2.6。采用默认音色 Chelsie，种子 42，Talker 上限 128 token。回听用 Windows CPU、Torch 2.6.0+cpu、SciPy 1.17.1。核对 `reply_pcm_sha256` 与回听行的 `pcm_sha256` 可以排除误把输入音频拿去转写。

<a id="streaming-pcm"></a>
**试着先选。** 首包早 0.320 秒，后续却可能多一次停顿。若目标是听完整句，先在[记录表](./README.md#compare-media)写出你还缺哪两个时间，再看逐包结果。

### 进阶选读：第一包到得早，后面就能接上吗？

一段 4.52 秒的回答，第一包在 1.886 秒交付。立刻播放，整句预计会停顿 1.744 秒。把每包从 24 枚语音码增到 48 枚，第一包改在 2.206 秒交付，预计停顿降为 0。两次都包含首条预热开销。可以从[逐包时间表和复算方法](../experiments/single_gpu/speech/README.md)检查这个取舍。

[示例](./code/omni_stream.py)利用 [Transformers 的生成回调](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/generation/utils.py#L2842)，跳过提示和结束符。每次收到足够的语音码，就解码当前前缀，留出末尾 12 码作右侧上下文，只交付尚未发送的区间。结束后用整段解码补齐尾部。每码 480 个采样点，对应 20 ms。收满 36 码发第一包 24 码，收到 60 码再发第二包。过短回答可能只有尾包。

```bash
# 使用同一批 16 kHz 输入。单词题把 --sentence free 去掉，--block-codes 改为 24。
python docs/Extra-Chapter/code/omni_reply.py output/lamps --weights output/models \
  --device cuda --stop-at-period --sentence free --block-codes 48 --wave-steps 4 \
  --stream-dir output/live --wav-dir output/joined --output output/sentence.json
# 回听逐包拼接的声音，并确认 PCM 与生成记录一致
python docs/Extra-Chapter/code/check_omni_speech.py output/joined --device cpu \
  --weights output/models --compare-text output/sentence.json --output output/heard.json
```

`--stream-dir` 下的原始 PCM 为 24 kHz、单声道、有符号 16 位小端序。程序每包写入并刷新一次，最后另存拼接 WAV。若 Talker 达到长度上限仍未遇到结束符，程序报错，已写前缀不能当作完整回答。计时覆盖输入预处理到本地文件刷新，没有经过网络、扬声器和麦克风。这里只测**输出流式交付**，没有做边听边说或中途打断。

同样的三条录音改问“哪个灯闪得更多，闪了几次”。自由回答中三次颜色都对，只有一次给对了次数。改用 `--sentence template` 给出两个空位，颜色与次数都答对的变为两次，第一题却漏了次数。自由回答的回听稿与输出文字逐词一致，仍然缺失信息。分别核对[文字、实际发音和题目要求](../experiments/single_gpu/speech/README.md#meaning)，才能分清错误出在哪一步。

<a id="word-levels"></a>
### 同一句话，只交换音量

把单独合成的 Blue 和 Red 放进两个等长时间窗。先归一化每个窗的均方根幅度，再制造 6 dB 或 18 dB 的差值。每组交换两词的增益，词序、原始读音和问题保持不变。再颠倒词序重复一次，共四对。给模型的输入只有波形和“哪个词说得更响”这个问题。

```powershell
.\docs\Extra-Chapter\code\make_lamp_audio.ps1 -OutputDir output/words -WordPairs
```

```bash
python docs/Extra-Chapter/code/word_levels.py output/words --device cuda \
  --weights output/models --output output/levels.json
```

[实测](../experiments/single_gpu/speech/levels.json)中，Whisper 去掉大小写与标点后，四对各自的转写都相同。Omni 逐条答对 5/8，要求交换前后都答对时只剩 1/4。它有 7/8 次选择了先出现的词。若固定猜第一项就能答对 4/8，因此要连同成对结果一起看。这里只改变电平，没有测试情绪、反讽或自然语言重音。

### 先把听错和推错拆开

固定一段自录或授权音频，人工转写为“蓝灯响了两次，红灯响了一次”。提问“哪盏灯的提示音更多”。给同一文本模型分别输入人工转写和 ASR 转写，再把音频交给端到端模型。三次都保存原始答案。

若人工稿答对、ASR 把“两”听成“一”，先记数字识别错误。若两份转写一致但答案都错，优先查问法和推理。要测音色、重叠或先后关系，另造**转写相同、声音线索不同**的成对样本。读 [Whisper 的 transcribe](https://github.com/openai/whisper/blob/main/whisper/transcribe.py) 时找到分段时间戳，并区分模型估计和人工对齐。

### 什么时候应该停说？

把“嗯，我在听”和“等等，我要改地址”插在同一时刻。前者通常允许系统继续，后者要求系统让出话轮。记录用户插话开始、模型发出停止决定、最后一帧声音播放完毕三个时刻。模型反应时间与播放缓冲拖尾分开统计，再比较应停未停与误停比例。现有流式交付记录还无法回答这两个问题。

[双路合成语音实验](../projects/evidence_lab/TIMING.md#speech)先测前两个时刻。用同一批 120 次前缀识别对比两种停说规则，再叠加系统语音。检查否定词能修复干净组的 3 次误停，却救不回串音下漏掉的 4 次指令。设备什么时候真正静音还需要另测。

[MiniCPM-o 4.5 技术报告](https://arxiv.org/abs/2604.27393)介绍全双工交互，[Known in Latent, Lost in Decoding](https://arxiv.org/abs/2612.07578)研究内部状态与实际话轮行为的差距。[MiniCPM-o 5.5 模型卡](https://huggingface.co/openbmb/MiniCPM-o-5_5)进一步描述工具调用与音视频流的时分复用。增加工具后还需检查旧请求在用户改口后是否继续执行。这些属于待测设计。

---

## 六、章末练习

1. 为什么传统 `ASR + LLM + TTS` 级联架构很难识别用户说“行吧，那可真是太棒了”时的反讽语气？
2. 若一个 RVQ 音频分词器的帧率是 $25\text{ Hz}$、$K=8$ 层码本、每层词表 $V=1024$，那么 10 秒音频一共产生多少个离散 token？对应多少 kbps 码率？
3. 在 [Qwen2.5-Omni](https://arxiv.org/abs/2503.20215) 中，为什么不让单个 Transformer 直接同时预测文本和音频，而是拆成 Thinker 与 Talker？

<details>
<summary>参考答案与排查提示</summary>

1. 当系统只交付一条纯文本转写，语气不同的两次发言可能产生同样的字串。可以给模型补充音高、时长或原始音频，并用相同文字、不同重音的录音检验。
2. 总 token 数 $= 10 \times 25 \times 8 = 2{,}000$ tokens；码率 $= 25 \times 8 \times \log_2(1024) = 200 \times 10 = 2000\text{ bps} = 2.0\text{ kbps}$。
3. 分工后，Thinker 可以处理跨模态理解与文本生成，Talker 可利用其中间表示流式生成声学码。两者可部分并行，实际开销还取决于调度和声码器。

</details>

## 参考文献

1. Radford 等，2022，[Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356)（Whisper 大规模弱监督语音编码器）。
2. Défossez 等，2022，[High Fidelity Neural Audio Compression](https://arxiv.org/abs/2210.13438)（EnCodec 与残差向量量化 RVQ 离散音频表征）。
3. Gemini Team，2023，[Gemini: A Family of Highly Capable Multimodal Models](https://arxiv.org/abs/2312.11805)（原生多模态文本/图像/音频/视频联合建模）。
4. Abouelenin 等，2025，[Phi-4-Mini Technical Report: Compact yet Powerful Multimodal Language Models via Mixture-of-LoRAs](https://arxiv.org/abs/2503.01743)（轻量级图文语音统一多模态架构）。
5. Xu 等，2025，[Qwen2.5-Omni Technical Report](https://arxiv.org/abs/2503.20215)（Thinker-Talker 双轨架构与 TMRoPE 音画同步）。

## 专题导航

- 上一专题：[Extra05 视频理解大模型专题](./Extra05-视频理解大模型专题.md)
- 下一专题：[Extra07 统一理解与生成及视觉生成专题](./Extra07-统一理解与生成及视觉生成专题.md)
- 返回：[专题目录](./README.md) | [全书验证状态矩阵](../VERIFICATION_MATRIX.md)
