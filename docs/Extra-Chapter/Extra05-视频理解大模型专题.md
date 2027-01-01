# Extra05 视频理解大模型专题（Video-MLLM）

## 与正文如何对照读

本专题承接 [第二章 视觉编码器与跨模态对齐](../chapter2/第二章%20视觉编码器与跨模态对齐.md)、[第三章 多模态生成架构](../chapter3/第三章%20多模态生成架构.md) 与 [Extra02 多图输入与比较专题](./Extra02-多图输入与比较专题.md)。多图理解只关心“几张静态图之间的对比”，而视频理解把时间维度 $T$ 正式引入视觉序列，核心矛盾变成：**如何在有限的显存和上下文长度内，同时保住画面细节与时间先后关系**。

---

## 一、为什么不能直接把视频当成“很多张图片”？

如果直接把一段 1 分钟、30 FPS 的 1080p 视频按单图 VLM 的方式逐帧编码，总帧数是 $60 \times 30 = 1800$ 帧；即便每帧压缩后仍占 $256$ 个视觉 token，序列总长也会冲到 $460{,}800$ tokens——远远超出常规 32K/128K 上下文窗口，且自注意力计算量按 $O(L^2)$ 爆炸。

视频大模型（如 [LLaVA-OneVision](https://arxiv.org/abs/2408.03326)、[Qwen2-VL](https://arxiv.org/abs/2409.12191)、[Qwen2.5-VL](https://arxiv.org/abs/2502.13923) 与 [Qwen3-VL](https://arxiv.org/abs/2511.21631)）围绕四个核心工程问题展开：

```mermaid
flowchart LR
    V["原始视频流 (T 帧, H×W)"] --> S["1. 抽帧策略 (均匀 / 动态 FPS / 关键帧)"]
    S --> E["2. 视觉编码 (2D ViT / 3D Conv Patch)"]
    E --> P["3. 时空位置编码 (3D-RoPE / M-RoPE)"]
    P --> C["4. 时空 Token 压缩 (Pooling / SlowFast / FastV)"]
    C --> L["5. 自回归 LLM 解码与时间定位输出"]
```

---

## 二、抽帧策略：信息密度与上下文预算的第一次取舍

| 抽帧策略 | 做法 | 优点 | 典型短板 | 适用任务 |
| --- | --- | --- | --- | --- |
| **固定帧数均匀采样** | 不论时长统一抽 $N$ 帧（如 16/32/64 帧） | 显存与延迟完全可控 | 1 小时视频抽 32 帧会漏掉 99% 瞬时动作 | 短视频摘要、常规分类 |
| **固定/动态 FPS 采样** | 如每秒抽 1～2 帧，并配总像素预算上限（`total_pixels`） | 保留物理时间密度，适配时间定位（Temporal Grounding） | 长视频仍需配合低分辨率或压缩 | 动作计数、事件起止时间戳定位（[Qwen2.5-VL](https://arxiv.org/abs/2502.13923)） |
| **镜头切分 / 关键帧采样** | 基于帧间直方图/特征余弦差异剔除静止冗余帧 | 极大幅度压缩静态画面（如 PPT 录屏、监控） | 慢速连续变化易漏采样 | 会议录屏、监控告警、教学视频 |

---

## 三、时空位置编码：从 1D RoPE 到 M-RoPE / 绝对时间编码

传统文本 LLM 的 [RoPE](https://arxiv.org/abs/2104.09864) 只给每个 token 一个一维位置序号 $m$。如果把视频按行展平塞进一维序列，相邻帧同一空间坐标 $(x, y)$ 的像素在一维序号上相隔几百个 token，模型很难感知“这是同一物体在下一秒移动了”。

- **多模态旋转位置编码（M-RoPE，[Qwen2-VL](https://arxiv.org/abs/2409.12191)）**：把注意力头的旋转维度拆成三段，分别编码**时间 $t$、高度 $h$、宽度 $w$**；文本 token 三段填相同一维序号以退化回标准 1D RoPE，视频 patch 则填真实 $(t, h, w)$ 三维坐标。
- [Qwen2.5-VL](https://arxiv.org/abs/2502.13923) 将时间位置与实际时间对齐。[Qwen3-VL](https://arxiv.org/abs/2511.21631) 使用交错 M-RoPE，并用文本时间戳标记视频片段。定位精度还取决于采样密度和训练数据。

---

## 四、时空 Token 压缩与显存账本

### 1. 常见时空压缩手段
1. **时间维 3D Patch 合并**：例如连续 2 帧用 `Conv3d(kernel=(2, 14, 14), stride=(2, 14, 14))` 直接把视觉 token 数量减半（[Qwen2-VL](https://arxiv.org/abs/2409.12191)）。
2. **空间 $2\times 2$ Pixel-Shuffle / Patch Merger**：单帧视觉 token 再压缩 $4\times$，使 1 帧 448×448 图像从 $1024$ patch 降到 $256$ token。
3. **SlowFast 双路压缩**：少数“慢帧”保留高分辨率（看清字幕/小物体），多数“快帧”做重度空间池化（只保留动作轨迹）。
4. **推理期 Token 剪枝**：如 [FastV](https://arxiv.org/abs/2403.06764) 在 LLM 浅层（如第 2 层）后按注意力分数丢弃冗余背景视觉 token，显著削减长视频 prefill 与 KV Cache 显存。

### 2. 视频视觉 Token 预算速算公式

设采样总帧数为 $T$，单帧缩放后分辨率为 $H \times W$，patch 大小为 $P$，时间合并步幅为 $s_t$，空间合并步幅为 $s_s$，则送入 LLM 的视觉 token 总数为：

$$N_{\text{vis}} = \left\lceil \frac{T}{s_t} \right\rceil \times \left\lfloor \frac{H}{P \cdot s_s} \right\rfloor \times \left\lfloor \frac{W}{P \cdot s_s} \right\rfloor$$

以 $P=14,\ s_t=2,\ s_s=2$（单次合并对应 $28\times 28$ 像素）为例：

| 视频设置 | 抽帧数 $T$ | 单帧分辨率 | 视觉 Token 总数 $N_{\text{vis}}$ | 8GB 单卡可行性 |
| --- | ---: | --- | ---: | --- |
| 短视频精读（10s @ 2 FPS） | 20 | `448×448` | $10 \times 16 \times 16 = 2{,}560$ | 轻松可跑（2B/4B 4-bit） |
| 中视频常规（60s @ 1 FPS） | 60 | `336×336` | $30 \times 12 \times 12 = 4{,}320$ | 8GB 预算内可跑 |
| 长视频高分（300s @ 1 FPS） | 300 | `448×448` | $150 \times 16 \times 16 = 38{,}400$ | 需 24GB+ 或动态降分辨率/剪枝 |

---

## 五、主流评测基准与典型失败模式

- **综合长短视频基准**：[Video-MME](https://arxiv.org/abs/2405.21075)（覆盖短/中/长三档时长，并专门区分“仅画面”与“画面+字幕/音频”两类输入）。
- **高频失败模式**：
  1. **单帧捷径偏差**：模型仅靠 1 张静态画面猜出答案，并未真正理解时间因果（可用“倒放帧序”反事实测试检验）。
  2. **时间漂移（Temporal Drift）**：抽帧间隔过大导致动作起止点报错十几秒。
  3. **跨镜头人物/物体指代混淆**：长视频中切镜后丢失主语追踪。

---

**先记预测。** 如果一秒内只闪了一次灯，模型答错时，你怎样判断这次有机会看见它？先填[跨模态记录表](./README.md#compare-media)的视频行，再看下面的采样数据。

## RTX 4060 8GB 实验

用多张图片输入模拟抽帧。12 张合成图按时间排列，中段红色方块带有 ERR-404。第 3 题要求同时命中颜色和形状。这个实验只检验是否采到关键画面，未调用原生视频接口，也没有评估时序推理。

| 帧索引 | 答对 | P50 (ms) | 峰值 (MiB) |
| --- | ---: | ---: | ---: |
| 0, 11 | 2/4 | 1410.7 | 4196.8 |
| 0, 4, 7, 11 | 4/4 | 939.8 | 4374.1 |
| 0, 2, 4, 5, 7, 8, 10, 11 | 4/4 | 2282.6 | 4897.7 |

[实验脚本](./code/run_extra_8gb_experiments.py) · [逐题记录与汇总](./results/rtx4060_qwen3_vl_2b_extra_experiments.json) · [环境与复跑步骤](./README.md)

### 抽帧上限可以先用纸笔测出来

设一个提示灯只在 `[1.1, 1.4)` 秒点亮。每秒取一帧，时间戳为 0、1、2、3 秒。即使逐帧识别完全准确，采样结果也没有亮灯的证据。若保持频率、把起点移到 0.2 秒，1.2 秒的那一帧就能看见。

在 [Video-MME](https://arxiv.org/abs/2405.21075) 一类视频评测之外，给自己的小样本增加“抽到证据帧”的标记。分别报告证据覆盖率和已覆盖样本的答对率。再固定同一组帧，打乱顺序，只对先后关系问题观察退化。字幕、语音和时间戳也可能泄露顺序，需要分别控制。

### 从多图采样走到原生视频的正倒序

上面的事件题还可以从单帧文字或时间戳中得到线索。[原生视频对照](../projects/evidence_lab/README.md#order)删除画面中的文字与编号，用相同首尾和相同颜色集合构造 6 对 8 帧视频。Qwen3.5-2B 通过视频处理器读入数组，正倒序同时答对 6/6。单独确认输入含 4 个时间块，可避免在进入模型前就采掉关键事件。

[120 秒 MP4 实验](../projects/evidence_lab/TIMING.md#video)把事件缩到各 1 秒，遍历采样起点。每两秒取一帧的 32 次推理中，只有 8 次采全两个事件，却有 10 次答对。先从原帧号判断哪些答案有证据支持，再查看模型是否应该拒答。

参考 [TimeBlind](https://arxiv.org/abs/2602.00288) 的时空组合问题，下一步把两个颜色换成两个动作，再交换执行动作的主体，区分记住对象、识别动作与绑定时序。

---

## 章末练习

1. 用上面的公式计算：当 $T=64$ 帧、分辨率 $280\times 280$、$P=14$、$s_t=2$、$s_s=2$ 时，总视觉 token 数是多少？
2. 为什么检验视频模型是否真正理解“动作先后顺序”时，必须做**帧序反转（Reverse-Order Counterfactual）**测试？
3. 在监控告警（95% 画面静止）和体育进球慢放分析两个场景下，分别该选哪种抽帧策略？

<details>
<summary>参考答案与排查提示</summary>

1. $\lceil 64/2 \rceil \times (280/28) \times (280/28) = 32 \times 10 \times 10 = 3{,}200$ 个视觉 token。
2. 很多视频问答（如“视频里有什么动物”）仅凭单帧静态图就能答对；只有把帧序倒放后，模型对“先打开门还是先关灯”这类时序问题的回答发生合理反转，才能证明模型真正利用了时间信息而非单帧捷径。
3. 监控告警适合**帧差/关键帧采样**（跳过静止帧省算力）；体育动作慢放适合**高 FPS 动态采样 + 局部高分辨率**（保住毫秒级动作连续性）。

</details>

## 参考文献

1. Wang 等，2024，[Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution](https://arxiv.org/abs/2409.12191)（M-RoPE 与 3D 时空 patch 合并）。
2. Bai 等，2025，[Qwen2.5-VL Technical Report](https://arxiv.org/abs/2502.13923)（动态 FPS 采样与绝对时间编码）。
3. Qwen Team，2025，[Qwen3-VL Technical Report](https://arxiv.org/abs/2511.21631)（Interleaved-MRoPE 与长视频理解）。
4. Li 等，2024，[LLaVA-OneVision: Easy Visual Task Transfer](https://arxiv.org/abs/2408.03326)（单图、多图、视频统一训练范式）。
5. Fu 等，2024，[Video-MME: The First-Ever Comprehensive Evaluation Benchmark of Multi-modal LLMs in Video Analysis](https://arxiv.org/abs/2405.21075)（综合视频理解评测基准）。
6. Chen 等，2024，[An Image is Worth 1/2 Tokens After Layer 2: Plug-and-Play Inference Acceleration for Large Vision-Language Models](https://arxiv.org/abs/2403.06764)（FastV 推理期视觉 token 剪枝）。

## 专题导航

- 上一专题：[Extra04 主流开源 VLM 单卡部署与微调配方](./Extra04-主流开源VLM单卡部署与微调配方.md)
- 返回：[专题目录](./README.md) | [扩展阅读](../扩展阅读.md) | [全书验证状态矩阵](../VERIFICATION_MATRIX.md)
- 下一专题：[Extra06 音频语音与全模态大模型专题](./Extra06-音频语音与全模态大模型专题.md)
