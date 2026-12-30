# Extra06 音频、语音与全模态大模型专题（Audio-LLM & Omni-MLLM）

## 与正文如何对照读

前文（第 1～12 章与 Extra01～05）聚焦视觉与文本；本专题补齐多模态大模型的另一条核心主线——**声音如何进入语言模型，以及端到端全模态（Omni）模型如何做到边听、边看、边说**。阅读前建议先熟悉 [第二章 视觉编码器与跨模态对齐](../chapter2/第二章%20视觉编码器与跨模态对齐.md) 的编码器+连接器范式。

---

## 一、从级联语音助手到原生全模态（Omni）

传统语音交互采用三段级联：**ASR（语音转文字） → LLM（文本对话） → TTS（文字转语音）**。这种架构有两个致命局限：
1. **信息丢损**：ASR 一旦把声音转成纯文字，说话人的**情绪、停顿、重音、背景环境音（警报/笑声/音乐）**全部丢失。
2. **首字延迟叠加**：必须等整句说完、ASR 出字、LLM 首包生成、TTS 合成音频，端到端响应往往超过 1.5～3 秒，且难以支持自然打断（Full-Duplex）。

现代全模态模型（如 [Gemini 1.0](https://arxiv.org/abs/2312.11805)、[Phi-4-multimodal](https://arxiv.org/abs/2503.01743) 与 [Qwen2.5-Omni](https://arxiv.org/abs/2503.20215)）将音频直接映射到语言模型表征空间，甚至直接自回归输出语音 token：

```mermaid
flowchart LR
    subgraph C["传统级联方案 (1.5~3s 延迟, 丢情绪)"]
        A1["音频波形"] --> ASR["ASR 转文字"] --> LLM1["纯文本 LLM"] --> TTS["TTS 合成"] --> O1["输出语音"]
    end
    subgraph O["端到端 Omni Thinker-Talker (~300~500ms 延迟)"]
        A2["音频 + 视频流"] --> ENC["Audio/Vision Encoder"] --> TH["Thinker (理解与文本生成)"]
        TH --> TK["Talker (流式音频 Token 解码)"] --> VOC["神经声码器 Vocoder"] --> O2["流式输出语音"]
    end
```

---

## 二、声音如何变成 Token？两条主流表征路线

### 1. 连续声学特征路线（Mel 频谱 + Whisper 类编码器）
- **流程**：原始 16 kHz 音频波形 → 短时傅里叶变换（STFT）得到 80/128 维 **Log-Mel 频谱图**（通常每 10 ms 一帧，即 100 Hz）→ 经 2 层步幅为 2 的卷积下采样至 50 Hz → 送入类似 [Whisper](https://arxiv.org/abs/2212.04356) 的 Transformer Audio Encoder → 再经步幅下采样/MLP Connector（如压缩至 12.5 Hz 或 25 Hz）对齐到 LLM 维度。
- **特点**：**语义理解与多语种 ASR 极强**，最适合“听懂音频并输出文字”的 Audio-LLM（如 Qwen-Audio、[Phi-4-multimodal](https://arxiv.org/abs/2503.01743)）。

### 2. 离散音频 Token 路线（神经音频编解码器 RVQ）
- **流程**：以 [EnCodec](https://arxiv.org/abs/2210.13438) 为代表的神经音频编解码器，通过编码器把波形压缩为低帧率隐向量（如 12.5 Hz～75 Hz），再用**残差向量量化（RVQ，Residual Vector Quantization）**将每一帧离散化为 $K$ 层码本整数 ID（第 1 层保留粗粒度语义，第 $2\sim K$ 层逐级补充音色与高频细节）。
- **码率速算**：若帧率为 $f$ Hz、每帧 $K$ 层 RVQ、每层码本大小为 $V$（对应 $\log_2 V$ bit），则音频码率为：

$$\text{Bitrate} = f \times K \times \log_2 V\ \text{bps}$$

例如 $f=50\text{ Hz},\ K=4,\ V=1024$（10 bit）对应 $2000\text{ bps} = 2\text{ kbps}$，同时每秒产生 $50\times 4 = 200$ 个离散音频 token。
- **特点**：让 LLM 可以像预测文字一样**直接自回归生成音频**，是端到端语音对话的核心基础。

---

## 三、全模态核心架构：Thinker-Talker 与音画时间同步

以开源代表 [Qwen2.5-Omni](https://arxiv.org/abs/2503.20215) 为例，全模态架构解决了两个关键难题：
1. **Thinker-Talker 双轨解耦**：
   - **Thinker** 是主干大语言模型，负责接收文本、图像、视频、音频，完成深度推理并输出隐藏状态与文本 token；
   - **Talker** 是轻量双轨语音解码器，实时接收 Thinker 的高层隐藏表征与文本 token，流式自回归生成离散语音码，再由流式声码器还原波形。
   - **好处**：避免让语音合成的声学细节“挤占”主干 LLM 的推理能力，同时实现**边思考边发声**的极低首包延迟。
2. **音画同步位置编码（TMRoPE）**：
   - 在视频+音频联合流中，按固定时间块（如每 2 秒一个音画切片）把同步的视频帧 token 与音频 token 交错排布，并在时间维度共享物理时间戳，确保模型能准确对齐“画面里谁在什么时候说了哪句话”。

---

## 四、选型对照：何时用级联，何时用原生 Omni？

| 维度 | 级联（ASR + VLM + TTS） | 原生 Audio-LLM / Omni |
| --- | --- | --- |
| 延迟（首包出声） | 较高（需等待前序模块分句） | 极低（流式边听边说） |
| 情绪 / 语气 / 环境音感知 | 几乎完全丢失 | 原生保留 |
| 工程可控性与合规审计 | 极高（可单独替换热词词库、合规过滤、指定音色） | 端到端黑盒，热词与内容安全更难精控 |
| 显存与部署复杂度 | 模块可拆分部署，单模块轻量 | 需同时常驻视觉+音频编码器+Thinker+Talker |

---

## 五、参考实验设计（🚧 待实测）

> 以下实验协议已固定，欢迎在配备对应音频/全模态权重与显存的环境中复跑并通过「复现报告」提交结果。

- **实验目标**：对比「Whisper 本地转写 + 文本 LLM」级联方案与端到端 Audio/Omni 模型（如 `Qwen2.5-Omni-3B` 或 `Phi-4-multimodal`）在 3 类固定短音频（清晰指令、带背景噪声语音、带语气反问句）上的首包延迟、字错率与语义/情绪判断准确率。

| 方案 | 清晰指令准确率 | 噪声/环境音识别 | 语气/情绪判断 | 首包延迟 (ms) | 峰值显存 (MiB) |
| --- | --- | --- | --- | ---: | ---: |
| 级联（Whisper + LLM） | _待实测_ | _待实测_ | _待实测_ | _待实测_ | _待实测_ |
| 端到端 Audio/Omni 模型 | _待实测_ | _待实测_ | _待实测_ | _待实测_ | _待实测_ |

### 先把听错和推错拆开

固定一段自录或授权音频，人工转写为“蓝灯响了两次，红灯响了一次”。提问“哪盏灯的提示音更多”。给同一文本模型分别输入人工转写和 ASR 转写，再把音频交给端到端模型。三次都保存原始答案。

若人工稿答对、ASR 把“两”听成“一”，先记数字识别错误。若两份转写一致但答案都错，优先查问法和推理。要测音色、重叠或先后关系，另造**转写相同、声音线索不同**的成对样本。读 [Whisper 的 transcribe](https://github.com/openai/whisper/blob/main/whisper/transcribe.py) 时找到分段时间戳，并区分模型估计和人工对齐。

---

## 六、章末练习

1. 为什么传统 `ASR + LLM + TTS` 级联架构很难识别用户说“行吧，那可真是太棒了”时的反讽语气？
2. 若一个 RVQ 音频分词器的帧率是 $25\text{ Hz}$、$K=8$ 层码本、每层词表 $V=1024$，那么 10 秒音频一共产生多少个离散 token？对应多少 kbps 码率？
3. 在 [Qwen2.5-Omni](https://arxiv.org/abs/2503.20215) 中，为什么不让单个 Transformer 直接同时预测文本和音频，而是拆成 Thinker 与 Talker？

<details>
<summary>参考答案与排查提示</summary>

1. ASR 把波形压缩成纯文字后，声调起伏、拖长音、语速变化等韵律特征全部丢失，LLM 只看到字面褒义词“太棒了”，无法感知反讽。
2. 总 token 数 $= 10 \times 25 \times 8 = 2{,}000$ tokens；码率 $= 25 \times 8 \times \log_2(1024) = 200 \times 10 = 2000\text{ bps} = 2.0\text{ kbps}$。
3. 文本推理与声学波形细节的分布差异极大，强行共享输出头会导致语音细节损耗文本推理能力；Thinker-Talker 解耦后，Thinker 专注跨模态推理，Talker 专注流式声学解码，兼顾智力与低延迟语音合成。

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
