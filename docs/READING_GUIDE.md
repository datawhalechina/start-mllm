# 从一个疑问追到论文、源码和实验

不用从头读完几十篇论文。先做[六张小票实验](./projects/RECEIPT_LAB.md)，遇到解释不了的输出，再选下面一条路线。每次只交三样东西，一条可复查的主张、一小段验证代码、一条能让主张失效的反例。

## 基础不牢时，按卡点选书

| 你卡在哪里 | 翻到哪里 | 合上书后试着完成 |
| --- | --- | --- |
| 变形后每个轴在存什么 | Zhang 等《动手学深度学习》的[注意力掩码](https://d2l.ai/chapter_attention/attention-scoring.html)和[视觉 Transformer](https://d2l.ai/chapter_transformers/vision-transformer.html) | 把 32×32 图切成 8×8 的块，画出 CLS 的位置，解释交给连接器的序列为何只有 16 项 |
| 分词错和 OCR 错怎样区分 | Jurafsky 与 Martin 的 [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/)，找 Words and Tokens、Edit Distance、Automatic Speech Recognition | 分别按字符和数值核对 `58.60` 与 `58.6`，再说明删掉一个字符对语音转写和金额抄录的影响 |
| 注意力为什么不能看未来 | Raschka 的 [Build a Large Language Model (From Scratch) 第 3 章](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch03/01_main-chapter-code/ch03.ipynb) | 遮住未来列再归一化，验证修改末尾 token 不改变前面的 logits |
| 训练跑通后，先调参还是先查数据 | Goodfellow、Bengio 与 Courville 的 [Deep Learning 第 11 章 Practical Methodology](https://www.deeplearningbook.org/contents/guidelines.html)与[《动手学深度学习》泛化章节](https://zh.d2l.ai/chapter_linear-regression/generalization.html) | 先定一个简单基线和一条失败标准，再看错误样本，写下下一次只改哪个变量 |

## 第一站 · 先学会读一个小模型

**基础篇 05～09 → 正文第 2～4 章 → 第 11 章**

1. 在 [Happy-LLM](https://github.com/datawhalechina/happy-llm) 里复习解码器和训练目标。画出文本 ID 到 logits 的路径，在图上标明视觉向量在哪里插入。
2. 在 [Hugging Face 视觉课程的多模态单元](https://huggingface.co/learn/computer-vision-course/en/unit4/multimodal-models/tasks-models-part1) 区分图文检索和条件生成。用 [CLIP 论文](https://arxiv.org/abs/2103.00020) 与[原版实现](https://github.com/openai/CLIP/blob/main/clip/model.py) 核对两个方向的 logits。读 [SigLIP](https://arxiv.org/abs/2303.15343) 时，单独记下正负样本定义和损失分母，比较同一个 batch 的梯度尺度。
3. 对照 [LLaVA](https://arxiv.org/abs/2304.08485) 和 [LLaVA-1.5](https://arxiv.org/abs/2310.03744)。在[原实现](https://github.com/haotian-liu/LLaVA/blob/main/llava/model/llava_arch.py)里找 `cur_new_labels`，再到 [nanoVLM](https://github.com/huggingface/nanoVLM/blob/main/models/vision_language_model.py) 找 `_replace_img_tokens_with_embd`。记录两者在哪里分配视觉位置，哪里决定哪些 token 算损失。
4. 借鉴 [Stanford CS336](https://cs336.stanford.edu/) 的[作业适配函数](https://github.com/stanford-cs336/assignment1-basics/blob/main/tests/adapters.py)，先固定输入输出约定，再替换实现。回到本仓库的[批量展开测试](./chapter11/code/tests/test_minillava_repro.py)，比较图像标记位于开头、中间和末尾时的输出、标签与梯度。

**读论文时留一个问题**　[What matters when building vision-language models?](https://arxiv.org/abs/2405.02246) 对架构、数据和训练方案进行了实验。挑一张消融表，写清比较双方同时改变了哪些条件。若迁移到 32×32、固定四类、随机初始化的小模型，哪些结论需要重测？

## 第二站 · 总分能支持什么结论

**第 5～8 章 → Extra01～03、08、09、11**

| 想排除的捷径 | 读论文时找什么 | 在仓库里怎样复查 |
| --- | --- | --- |
| 只凭问题猜答案 | [VQA v2](https://arxiv.org/abs/1612.00837) 的互补图片，[MMStar](https://arxiv.org/abs/2403.20330) 的视觉依赖问题 | 维持同问，换交易再去掉总计行。记录仅凭文字时答案如何变化 |
| 词都认对了，关系配反了 | [Winoground](https://arxiv.org/abs/2204.03162) 的双图双文，[SugarCrepe](https://arxiv.org/abs/2306.14610) 对负例偏差的分析 | 一次交换图片顺序，一次只调换关系词。加一条不看图的基线，检查负例是否有明显文风差异 |
| 小字漏读却归因于推理 | [OCRBench](https://arxiv.org/abs/2305.07895) 的能力划分与 [Vision language models are blind](https://arxiv.org/abs/2407.06581) 的细粒度视觉任务 | 给同一道题做全页、人工框和原文输入，区分定位、读字、推理与格式化 |
| 提升只来自评分脚本 | [lmms-eval 的 DocVQA](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/main/lmms_eval/tasks/docvqa/utils.py) 和 [VLMEvalKit 的 image_vqa](https://github.com/open-compass/VLMEvalKit/blob/main/vlmeval/dataset/image_vqa.py) | 手造大小写、空格、多参考、编辑相似度恰好 0.5 的输入。逐条对照归一化、阈值等号和分母 |
| 检索漏页却归因于生成 | [ColPali](https://arxiv.org/abs/2407.01449) 与[多向量打分函数](https://github.com/illuin-tech/colpali/blob/main/colpali_engine/utils/processing_utils.py) | 分别用检索页和真值页跑一次，缺证据却答对的样本单列 |

**交一张可审查的表**　复算[两份真实 OCR 日志](./projects/docqa_flagship/README.md#ocr-paired-replay)。如果只报 12/16 对 12/16，你会漏掉哪些题？再读[配对比较的统计检验指南](https://aclanthology.org/P18-1128/)，说明样本是否独立，何时只能做描述性比较。

## 第三站 · 把验证过程带到部署和毕业项目

**第 9～12 章 → Extra04～07、10、12**

- **部署**　按 [self-llm](https://github.com/datawhalechina/self-llm) 的思路拆开安装、推理和微调。逐项核对 [Transformers 多模态模板](https://huggingface.co/docs/transformers/main/en/chat_templating_multimodal) 与 [TRL 的 SFT 说明](https://huggingface.co/docs/trl/en/sft_trainer)，在真实输入上检查视觉 token 和答案有没有被截断。
- **服务**　把 [PagedAttention](https://arxiv.org/abs/2309.06180) 讨论的 KV 管理与 [vLLM 压测指标](https://docs.vllm.ai/en/stable/cli/bench/serve/) 分开记录。给出固定负载下的成功吞吐、延迟分位数和失败数。不要把一次客户端请求耗时写成首 token 延迟。
- **训练**　对照 [PyTorch 性能指南](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html) 中的梯度累积。看[分布式训练脚本](./chapter12/code/ddp_minillava_train.py)里哪一步才同步，给 5 个微批画出各 rank 的时间线，并标出被丢弃的样本。
- **跨模态迁移**　[Video-MME](https://arxiv.org/abs/2405.21075)、[Whisper](https://arxiv.org/abs/2212.04356)、[DiT](https://arxiv.org/abs/2212.09748) 与 [OpenVLA](https://arxiv.org/abs/2406.09246) 分别涉及视频评测、语音识别、视觉生成与动作建模。任选一个，写出证据单位、采样时刻、输出单位和失败条件，再决定哪些图文评测办法仍然适用。

最后按 [Datasheets for Datasets](https://arxiv.org/abs/1803.09010) 和 [Model Cards](https://arxiv.org/abs/1810.03993) 整理来源、切分、已验证范围和已知限制。代码链接指向上游维护分支，复现时请记录实际 commit、依赖版本和运行命令。带着记录进入[毕业项目](./projects/CAPSTONE_TEMPLATE.md)或[专题目录](./扩展阅读.md)。
