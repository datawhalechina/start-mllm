# 专题目录

本页提供专题文件入口。按场景选择专题、查看与正文的搭配关系，见[扩展阅读](../扩展阅读.md)；全书阅读路线见[前言](../前言.md)。

想检查是否学会，可做[每篇一道变式题](../review.md#review-x)。视频、流式语音和图像编辑还可共用下面的记录表。

- [Extra01 OCR 与文档理解专题](./Extra01-OCR与文档理解专题.md)
- [Extra02 多图输入与比较专题](./Extra02-多图输入与比较专题.md)
- [Extra03 长图处理与切块策略专题](./Extra03-长图处理与切块策略专题.md)
- [Extra04 主流开源 VLM 单卡部署与微调配方](./Extra04-主流开源VLM单卡部署与微调配方.md)
- [Extra05 视频理解大模型专题](./Extra05-视频理解大模型专题.md)
- [Extra06 音频语音与全模态大模型专题](./Extra06-音频语音与全模态大模型专题.md)
- [Extra07 统一理解与生成及视觉生成专题](./Extra07-统一理解与生成及视觉生成专题.md)
- [Extra08 多模态推理与 RLVR 强化学习专题](./Extra08-多模态推理与RLVR强化学习专题.md)
- [Extra09 多模态 RAG 与视觉文档检索专题](./Extra09-多模态RAG与视觉文档检索专题.md)
- [Extra10 推理量化与视觉 Token 剪枝专题](./Extra10-推理量化与视觉Token剪枝专题.md)
- [Extra11 多模态安全、幻觉机理与防注入专题](./Extra11-多模态安全幻觉机理与防注入专题.md)
- [Extra12 GUI Agent 与具身智能 VLA 专题](./Extra12-GUI-Agent与具身智能VLA专题.md)

## 在 8GB 单卡复跑六组实验

下文保留 RTX 4060 的原实验。需要继续验证改问检索、原生视频倒序和实际删除视觉 token 时，另见 [RTX 5060 Ti 对照与离线复算](../projects/evidence_lab/README.md)。两批实验的样本、模型和计分口径不同。

想比较相同输入下的质量、耗时与显存，见[文档推理对照](../projects/evidence_lab/INFERENCE.md)。从公开空白表单和 16 道合成题出发，逐题核对 AWQ、视觉序列压缩、并发排队和对比解码。

使用 [DocQA 环境](../projects/docqa_flagship/QUICKSTART_8GB.md)，准备本地 Qwen3-VL-2B-Instruct 权重。在仓库根目录执行以下命令。

```bash
python docs/projects/docqa_flagship/build_docqa_dataset.py
python docs/Extra-Chapter/code/run_extra_8gb_experiments.py --output output/extra_8gb.json
```

脚本一次加载模型并顺序执行六组实验，已有输出时请另选文件名。完整结果写入新文件，避免混合历史运行。示例使用 Windows、RTX 4060 Laptop 8GB、torch 2.6.0+cu124、Transformers 4.57.6 与 BF16。字体和驱动可能影响结果。生成类 P50 统计 generate 调用耗时的中位数，包含首次调用。显存为各组 CUDA 已分配内存峰值。小样本仅用于演示，不能外推到其他任务。

用 `python docs/tests/test_extra_evidence.py` 离线复核仓库归档。

<a id="compare-media"></a>
## 先判证据，再看结果

复制下表，每行只换一个条件。先填预测和推翻预测的条件，再看记录。把观察和估算分别写清楚。

| 任务 | 证据条件 | 先预测什么 | 还须保持什么 | 哪种结果会推翻预测 |
| --- | --- | --- | --- | --- |
| 视频短事件 | 抽帧时间戳 | 事件是否落入采样 | 同一视频、同一频率 | ____ |
| 连续播放 | 逐包到达时间与可播放时长 | 首包更早是否更流畅 | 同一问题和播放策略 | ____ |
| 局部改色 | 原图、空指令和目标指令 | 指定格能否变橙 | 其余区域、文字和布局 | ____ |

<details>
<summary>核对三种不同的失败</summary>

- [视频](./Extra05-视频理解大模型专题.md)的灯只在 `[1.1,1.4)` 秒亮。从 0 秒按 1 Hz 取帧会漏掉，起点改为 0.2 秒后能采到。未采到时不能归咎于识别。
- [语音](./Extra06-音频语音与全模态大模型专题.md)的首包分别为 1.886 秒和 2.206 秒。立刻播放时，前者预计停顿 1.744 秒，后者预计为零。这是单句推算，包含首条预热。
- [单图目视复核](../experiments/single_gpu/visual/README.md)每档步数有 1/5 条指令同时满足变化与保留条件。[多种子区域实验](../projects/evidence_lab/EDITS.md)有 5/18 次达到目标增幅，0/18 同时满足其他区域限制。任务、样本和判据不同，不能直接相减。

</details>
