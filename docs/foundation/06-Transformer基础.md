# 06 Transformer 与自回归 LLM 基础：从注意力到一次完整预测

前置：[05 Embedding 与 Tokenizer](./05-Embedding与Tokenizer.md)。文本已经变成 `[B, T, D]` 的连续向量序列。本章沿着一条完整的手算主线——**Q/K/V 因果注意力 → 现代 LLM 积木 → Logits 与采样解码 → Prefill/Decode 与 KV Cache → Shifted Labels 训练损失**——把自回归大语言模型（LLM）的核心计算一次讲透。

原始 [Transformer 论文](https://arxiv.org/abs/1706.03762) 研究的是 encoder-decoder 架构，现代主流 LLM 多采用其中的 decoder-only 因果自注意力结构。下面先用单头、3 个 token 的小数值把每一步算清楚，再过渡到现代大模型的真实组件。

---

## 6.1 为什么逐 token 的线性层还不够

如果对每个 token 都独立执行同一个 `xW + b`，当前位置无法读取其他位置，也就无法靠前文判断代词指向或词语含义。注意力机制让每个位置根据输入内容，给允许读取的位置分配权重，再按权重汇总它们的信息。

这不是把整句话压成一个句向量：每个查询位置都会得到自己的汇总结果，因此输出仍保留序列轴 `[B, T, D]`，多层 Transformer 可以在更新后的表示上反复交互。

---

## 6.2 Q、K、V 投影与因果注意力手算

沿用上一章的 4 词玩具词表（`我→0`、`爱→1`、`猫→2`、`<eos>→3`），句子 `"我 爱 猫"` 查嵌入表得到输入矩阵 `X`（形状 `[T, D] = [3, 2]`）：

```text
X = [[1, 0],    # 位置 1：我
     [0, 1],    # 位置 2：爱
     [1, 1]]    # 位置 3：猫
```

对同一个输入 `X`，用三组可学习的线性投影得到：

- **Query（Q）**：`Q = X @ Wq`，形状 `[T, d_k]`，当前位置用来“提问/找信息”的向量。
- **Key（K）**：`K = X @ Wk`，形状 `[T, d_k]`，每个位置用来“被匹配”的向量。
- **Value（V）**：`V = X @ Wv`，形状 `[T, d_v]`，被选中后实际汇总的内容向量。

点积只要求 `Q` 和 `K` 的最后一维 `d_k` 一致。为了方便手算，取单头 `d_k = 1`、`d_v = 2`，设一组示例权重：

```text
Wq = [[0], [ln(3)]]       # [2, 1]
Wk = [[0], [1]]           # [2, 1]
Wv = [[1, 0], [0, 1]]     # [2, 2]（单位矩阵）

Q = X @ Wq = [[0], [ln(3)], [ln(3)]]   # [3, 1]
K = X @ Wk = [[0], [1],     [1]]       # [3, 1]
V = X @ Wv = [[1, 0], [0, 1], [1, 1]]  # [3, 2]
```

### 第 2 个位置“爱”如何计算注意力权重与输出

1. **算缩放点积分数**：第 2 个位置的 query 是 `[ln(3)]`，与三个 key 做点积并除以 $\sqrt{d_k}$（本例 $\sqrt{1}=1$）：
   ```text
   未屏蔽分数 = [ln(3)*0, ln(3)*1, ln(3)*1] = [0, ln(3), ln(3)]
   ```
2. **加因果掩码（Causal Mask）**：第 2 个位置要预测第 3 个词“猫”，不能提前偷看第 3 个位置。因果可见性表如下（`1` 可见、`0` 屏蔽；加性 mask 对屏蔽位加 $-\infty$）：
   ```text
                   被关注的位置
                   1  2  3
   当前位置 1      1  0  0
   当前位置 2      1  1  0
   当前位置 3      1  1  1

   第 2 行分数 + mask = [0, ln(3), -∞]
   ```
3. **沿“被关注位置”做 softmax**：$\text{softmax}(s)_j = \frac{e^{s_j}}{\sum_k e^{s_k}}$（实现时先减去行最大值防溢出）：
   ```text
   exp([0, ln(3), -∞]) = [1, 3, 0]，总和为 4
   注意力权重 A[1] = [1/4, 3/4, 0]
   ```
   注意：**先 softmax 再把未来位置置 0 不等价于加 `-∞` 掩码**，因为那样会把被屏蔽位置留在分母里，破坏行和为 1。
4. **对 Value 加权求和**：
   ```text
   h₂ = (1/4)*[1, 0] + (3/4)*[0, 1] + 0*[1, 1] = [1/4, 3/4]
   ```

### 整段并行计算为什么仍然不会偷看未来

把三行合起来用矩阵一次性算完：

```text
S = (Q @ Kᵀ) / sqrt(d_k)          # [3, 1] @ [1, 3] -> [3, 3]
A = softmax(S + causal_mask)       # 按行归一化 -> [3, 3]
H = A @ V                          # [3, 3] @ [3, 2] -> [3, 2]

A = [[1,   0,   0  ],
     [1/4, 3/4, 0  ],
     [1/7, 3/7, 3/7]]
H = [[1,   0  ],
     [1/4, 3/4],
     [4/7, 6/7]]
```

训练时所有位置可以并行前向，但只要因果 mask 正确，修改第 3 个位置的输入向量，前两个位置的输出 `H[0]`、`H[1]` 绝对不会改变。而视觉编码器（如 ViT）常允许所有 patch 之间双向读取，不加因果 mask；padding mask 则用于屏蔽凑批补齐的无效位置，两者职责不同，可以叠加使用。

---

## 6.3 多头注意力与现代 LLM 四大核心积木

把上面的单头注意力扩展到真实开源 LLM（如 Llama、Qwen、Gemma），最核心的四个升级组件是：

1. **多头与分组查询注意力（GQA，[Ainslie 等，2023](https://arxiv.org/abs/2305.13245)）**：多头注意力把隐藏维拆成多个头并行捕捉不同依赖；现代 LLM 普遍用 GQA 让多个 Query 头共享同一组 K/V 头（$H_q$ 可被 $H_{kv}$ 整除），直接把推理时的 KV cache 显存缩减为原来的 $H_{kv}/H_q$。
2. **旋转位置编码（RoPE，[Su 等，2021](https://arxiv.org/abs/2104.09864)）**：注意力点积本身没有顺序感。RoPE 把 Q/K 向量按成对维度 `(2i, 2i+1)` 旋转与位置相关的角度 $\theta_i(m)$，让点积 $\langle \mathrm{RoPE}(q, m), \mathrm{RoPE}(k, n) \rangle$ 自然携带相对距离 $m - n$。
3. **RMSNorm（[Zhang & Sennrich，2019](https://arxiv.org/abs/1910.07467)）**：传统 LayerNorm 先减均值再除以标准差；RMSNorm 省略减均值步骤，直接除以均方根 $\sqrt{\frac{1}{d}\sum x_i^2 + \epsilon}$，减少归约开销。
4. **SwiGLU 门控前馈（[Shazeer，2020](https://arxiv.org/abs/2002.05202)）**：用三张权重矩阵替代传统两层 MLP：$\mathrm{SwiGLU}(x) = (\mathrm{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})) W_{\text{down}}$（其中 $\mathrm{SiLU}(z)=z\cdot\sigma(z)$，$\odot$ 为逐元素相乘）。

一个标准的 Pre-Norm Transformer Block 写成代码结构就是：

```text
H = X + Attention(RMSNorm(X))
Y = H + SwiGLU(RMSNorm(H))
```

此外，标准注意力矩阵显存随 $T^2$ 增长，系统层面普遍采用 **FlashAttention（[Dao 等，2022](https://arxiv.org/abs/2205.14135)）** 在片上 SRAM 分块计算在线 softmax，不改变精确数值却把显存访问从 $O(T^2)$ 降到线性级别。

> **Encoder vs Decoder vs Cross-Attention**：Encoder 用双向自注意力编码完整输入；Decoder-only LLM 只用因果自注意力；原始 Encoder-Decoder 或 Flamingo/BLIP-2 中的 **Cross-Attention** 则是 Q 来自目标序列（长 `T`）、K/V 来自另一路记忆/视觉特征（长 `N`），分数矩阵形状为 `[T, N]`。

---

## 6.4 从 Logits 到生成：贪心、温度与 Top-p 手算

注意力里的 `[3, 3]` 权重是在**输入位置之间**分配权重；要预测下一个词，还需要用 **LM 词表预测头** `W_vocab`（形状 `[D, Vocab]`）把隐藏表示映射成词表上每个候选 token 的分数（logits），再沿词表维做**第二次 softmax**。

承接 6.2 算出的 `H`，直接接下面这个示例预测头（特意带 `ln` 是为了让后面的 `exp` 刚好消成整数 `[1, 2, 3, 4]` 方便手算）：

```text
W_vocab = [[0, 0,         0,         0        ],
           [0, 4*ln(2)/3, 4*ln(3)/3, 4*ln(4)/3]]   # [2, 4]
logits = H @ W_vocab                                # [3, 4]
```

看第 2 个位置 `h₂ = [1/4, 3/4]` 的预测分布：

```text
logits₂      = [0, ln(2), ln(3), ln(4)]
exp(logits₂) = [1, 2, 3, 4]
p₂           = [0.1, 0.2, 0.3, 0.4]
对应候选词：    我    爱    猫   <eos>
```

拿到词表概率分布 `p₂` 后，常见解码策略有三种：

- **贪心解码（Greedy）**：每步直接选概率最大的词（本例选 `<eos>`）。它只看当前一步最优，不保证整句最优。本地 `Transformers` 对应 `do_sample=False, num_beams=1`。
- **温度缩放（Temperature `T`）**：softmax 前先把 logits 除以正数 `T`。`T < 1` 让分布更尖锐、`T > 1` 更平缓。例如取 `T = 0.5`（等价于 logits 乘 2）：
  ```text
  exp(logits₂ / 0.5) = [1², 2², 3², 4²] = [1, 4, 9, 16]
  新概率 = [1/30, 4/30, 9/30, 16/30]   （<eos> 升至 53.33%）
  ```
- **核采样（Top-p，[Holtzman 等，2019](https://arxiv.org/abs/1904.09751)）**：把候选按概率从高到低排序，保留累计概率刚达到阈值 `p` 的最小集合再重新归一化。例如在原分布 `p₂` 上设 `top-p = 0.65`：
  ```text
  排序：<eos>(0.4) → 猫(0.3) → 爱(0.2) → 我(0.1)
  0.4 < 0.65；0.4 + 0.3 = 0.70 ≥ 0.65 → 保留 {<eos>, 猫}
  重归一化：[0.4/0.7, 0.3/0.7] = [4/7, 3/7]
  ```

<a id="kv-cache-generation"></a>

### 自回归生成：Prefill、Decode 与 KV Cache

生成时没有标准答案，模型把刚选出的 token 拼回输入末尾继续预测，直到遇到 `<eos>` 或达到 `max_new_tokens`。为了不每步重算历史前缀，推理引擎把生成分成两阶段：

1. **Prefill（预填充）**：把整个输入提示（包括所有视觉 token 和用户问题）一次性并行前向，把每一层的历史 Key、Value 存入 **KV Cache**，并用最后一个位置的 logits 选出第 1 个生成 token。
2. **Decode（逐词解码）**：后续每步只输入刚刚生成的 1 个新 token，计算它自己的 Q/K/V，将新 K/V 追加进缓存，再用新 Q 与**全部历史 K/V** 做注意力。

KV Cache 省去了重复投影历史 token 的算力，但每一步仍要读取全部历史 K/V，且缓存显存随上下文长度线性增长（估算公式见 [基础篇 00](./00-环境命令行与Python项目基础.md#hardware-memory-budget)）。多模态模型里，高清图片展开的数百上千视觉 token 都会直接吃掉 Prefill 算力和 KV Cache 预算。

---

## 6.5 训练目标：为什么输入和标签要错开一位（Shifted Labels）

给训练序列加上结束符 `[我, 爱, 猫, <eos>]`（ID `[0, 1, 2, 3]`），自回归训练要求每个位置用“截至当前的前缀”去预测下一个词，因此输入与目标标签天生错开一位：

| 位置 | 当前输入 | 可见前缀 | 目标标签 |
| --- | --- | --- | --- |
| 1 | 我 (0) | 我 | 爱 (1) |
| 2 | 爱 (1) | 我 爱 | 猫 (2) |
| 3 | 猫 (2) | 我 爱 猫 | `<eos>` (3) |

```text
full_ids  = [0, 1, 2, 3]
input_ids = full_ids[:-1] = [0, 1, 2]
labels    = full_ids[1:]  = [1, 2, 3]
```

> **读框架代码避坑**：手写损失函数时要自己错开一位；但 Hugging Face `Transformers` 的 `AutoModelForCausalLM` 通常直接传 `labels=input_ids`，由模型内部自动完成 shift，切忌在外面再手动移位一次。

每个位置的交叉熵损失就是目标词预测概率的负对数：$\text{loss} = -\ln p[y]$。上面第 2 个位置目标是“猫”（ID 2），模型给出的概率是 `0.3`，于是：

```text
loss₂ = -ln(0.3) ≈ 1.203973
三个位置损失 = [1.386294, 1.203973, 0.866154]，平均 = 1.152140
```

在监督微调（SFT）中，通常把用户问题和视觉位置的 `labels` 设为 `-100`，只对助手回答位置求平均损失；**因果 mask 决定谁能看谁，loss mask（`-100`）决定哪些位置参与计分**，二者不要混淆。

### 顺带分清：Base Model 与 Instruct Model

- **Base Model**：经大规模语料下一 token 预训练得到的底座，擅长续写，也能通过提示词做少样本问答（[Brown 等，2020](https://arxiv.org/abs/2005.14165)）。
- **Instruct / Chat Model**：在 Base 之上经指令微调（SFT）和偏好对齐得到的对话模型，遵循 `system/user/assistant` 模板和用户指令。微调语境中说“冻结基座”，指保持加载的底座权重不变，底座既可以是 Base 也可以是 Instruct 版本。

### 改掉答案，检查问题位置有没有偷看到未来

设展开后的序列为 `[BOS, V1, V2, Q, A, EOS]`，下标从 0 开始。在因果注意力里，位置 3 的 Q 可以看见前四项。若掩码前六个分数全为 0，正确的注意力权重应是 `[0.25, 0.25, 0.25, 0.25, 0, 0]`。先对六项做 softmax 再把后两项直接清零，会让总和变成 `2/3`。

再做一次可执行检查。关闭 dropout，仅改第 4 位 A 的输入 ID，比较两次 `logits[:, 3]`。它们应在数值误差内相同，`logits[:, 4]` 则允许变化。第 11 章用这个问题位置预测答案。可对照 [Raschka 第 3 章的因果注意力实现](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch03/01_main-chapter-code/ch03.ipynb)。

---

## 6.6 运行与自测（因果反例 + 现代积木双重验证）

从仓库根目录运行两份纯标准库脚本，亲手验证本章的全部手算结果和现代组件性质：

```bash
# 1. 复核本章 QKV、softmax、top-p 与移位损失手算，并用 --no-mask 验证信息泄漏反例
python docs/foundation/code/llm_causal_walkthrough.py
python docs/foundation/code/llm_causal_walkthrough.py --no-mask

# 2. 验证 LayerNorm vs RMSNorm、RoPE 相对距离不变性、GQA 缓存压缩比与 SwiGLU 参数量
python docs/foundation/code/06_modern_transformer_blocks.py
```

观察 `--no-mask` 反例输出：去掉因果掩码后，修改第 3 个 token 的向量会立刻污染前两个位置的输出（`future change leaves first 2 positions unchanged: False`）。

### 自测题（先独立作答，再展开核对）

**第一次读**　先做前两题，并用上面的 `--no-mask` 解释为什么看到了未来。缓存与架构变体留到第九章再复查。

1. 第 2 个位置为何能读“爱”本身，却不能读“猫”？把 softmax 后的未来权重直接置 0 是否等价于加 `-∞` 掩码？
2. 注意力权重 `[1/4, 3/4, 0]` 是否表示下一个词是“爱”的概率为 `3/4`？
3. 对概率分布 `[0.60, 0.25, 0.15]` 设置 `top-p = 0.90`，会保留几个候选？
4. 有了 KV Cache 后，历史 token 就不参与后续注意力计算了吗？
5. 一个解码器有 $H_q = 16$ 个查询头、$H_{kv} = 2$ 个键值头、每头维度 $d_h = 128$，对比传统 MHA，单层 KV Cache 节省了多少比例显存？
6. 对输入向量所有元素同时加上常数 `10.0`，LayerNorm 与 RMSNorm 的输出分别如何变化？在相同隐藏宽度下，普通两层 MLP 与 SwiGLU 分别有几张权重矩阵？

<details>
<summary>参考答案</summary>

1. 第 2 个位置以“我 爱”为前缀预测“猫”，所以允许对角线（看自己）、屏蔽未来。softmax 后直接置 0 不等价，因为未来位置已进入分母，置 0 后行和不再为 1（本例未屏蔽行是 `[1/7, 3/7, 3/7]`，置 0 后前两项和只有 `4/7`）。
2. 不是。注意力权重对应 3 个输入位置的信息汇总比例；词表概率是经过 `W_vocab` 投影并沿词表维做第二次 softmax 得到的另一个向量。
3. 保留全部 3 项，因为前两项累计 `0.60 + 0.25 = 0.85 < 0.90`，必须再纳入第 3 项才达到阈值。
4. 仍参与。KV Cache 只省去了重复计算历史 token 的 K/V 投影，每一步新生成的 Q 仍要与所有历史 K/V 做注意力点积。
5. 压缩比为 $H_{kv}/H_q = 2/16 = 1/8$，节省 **87.5%** 显存。
6. LayerNorm 输出不变（减均值抵消平移）；RMSNorm 不减均值，输出会改变。普通 MLP 有 2 张矩阵，SwiGLU 有 3 张矩阵（`W_gate`、`W_up`、`W_down`）。

</details>

下一节：[07 CV 基础与 ViT](./07-CV基础与ViT.md)。返回[基础篇总览](./README.md)。

## 参考文献

1. Vaswani 等，2017，[Attention Is All You Need](https://arxiv.org/abs/1706.03762)（Transformer 与因果自注意力）。
2. Holtzman 等，2019，[The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751)（Top-p 核采样）。
3. Zhang & Sennrich，2019，[Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)（RMSNorm）。
4. Brown 等，2020，[Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)（GPT-3 预训练基座）。
5. Shazeer，2020，[GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)（SwiGLU 门控前馈网络）。
6. Su 等，2021，[RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)（RoPE 旋转位置编码）。
7. Dao 等，2022，[FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)（IO 感知分块精确注意力）。
8. Ainslie 等，2023，[GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)（分组查询注意力）。
