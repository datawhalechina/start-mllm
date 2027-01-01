# 03 PyTorch 张量与自动求导

**第一次读**　只用标准库即可运行 `python docs/foundation/code/03_autograd_chain_rule.py`。下面导入 PyTorch 的 Python 片段是装库后的选做练习，没装时先在纸上预测结果。

前置：[02 NumPy 基础](./02-NumPy基础.md)。本章解释张量的设备与精度，以及自动求导怎样把损失的变化传回参数。

NumPy 能完成数组计算，但训练模型还需要知道：“为了让误差变小，每个参数应往哪个方向改变？”PyTorch 的张量负责承载数据，自动求导负责沿计算关系求出变化率，优化器再根据这些变化率更新参数。计算、求导、更新是三个不同步骤。

## 3.1 同样是张量，多了设备和梯度属性

PyTorch 的 `Tensor` 也有形状、类型和索引规则。读一个张量时，除了 `[B,N,D]`，还应关注它位于 CPU 还是 GPU，以及是否参与梯度计算。

| 属性或概念 | 含义 | 多模态中的例子 |
| --- | --- | --- |
| `shape` | 各轴的长度 | 图像批次 `[B,C,H,W]` |
| `dtype` | 数值表示方式 | 图像特征用浮点数，token ID 用整数 |
| `device` | 数据所在计算设备 | CPU 或某张 CUDA GPU |
| `requires_grad` | 是否需要对该张量求梯度 | 待学习的浮点权重通常需要 |
| `grad` | 反向传播累积的梯度 | 告诉优化器损失如何随参数变化 |

不同设备上的张量一般不能直接一起运算。`.to(...)` 返回转换后的张量，要接住返回值；它可能涉及数据复制和传输。更低精度能减少某些存储与计算成本，也会改变数值范围或精度，不等于模型在所有硬件上都更快、更稳定。

token ID 是离散索引，不对“第 42 个词改成 42.1”求导；embedding 表中的浮点参数可以学习。这也是为什么数据类型不只影响显存，还直接决定能不能参与计算和求导。

如果本机已安装 PyTorch，可以跑一下这几行最小代码，直观核对张量的 `shape`、`dtype`、`device` 与设备迁移：

```python
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)
w = torch.ones((3, 2), dtype=torch.float32)
y = (x @ w).to(device)      # 接住返回值，把计算结果放到目标设备
print(y.shape, y.dtype, y.device)
```

### 精度、存储与量化

浮点数用有限位数近似表示实数。FP32 通常每个元素占 4 字节，FP16 和 BF16 各占 2 字节，但 FP16 指数位仅 5 位、动态范围较小，训练时往往需要搭配动态损失缩放防止梯度下溢（[Micikevicius 等，2017](https://arxiv.org/abs/1710.03740)）；BF16 保留与 FP32 相同的 8 位指数位，动态范围一致、精度略粗，因此多模态大模型训练更偏好原生 BF16。

量化进一步用较少的离散编码表示一组权重，并借助比例等信息近似还原。4-bit 权重存储不意味着激活、梯度和所有运算都使用 4 bit。大网络训练时还可通过重计算中间激活（Gradient Checkpointing，[Chen 等，2016](https://arxiv.org/abs/1604.06174)）用时间换显存；比较资源需求时，需同时说明权重精度、优化器状态和激活开销。

## 3.2 导数：输入轻微变化时，输出怎样变化

对函数 `y=w²`，当 `w=3` 时，`w` 稍微增加，`y` 约以每单位 6 的速度增加；导数写成 `dy/dw=2w=6`。这是 `w=3` 处的局部变化率；当 w 改变时，导数 `2w` 也随之改变。

若损失依赖许多参数，把每个参数对应的偏导数放在一起，就是梯度。偏导数的意思是：暂时固定其他参数，只看某一个参数的微小变化。梯度的形状与被求导的参数一致；参数是矩阵，梯度也是同形状矩阵。

梯度为正意味着在当前位置稍微增大该参数，损失通常会增大；梯度为负则相反。因此最简单的梯度下降沿负梯度方向走。梯度为零也不代表找到了理想模型：可能是平坦区域、局部极值，或计算路径已被断开。

## 3.3 链式法则：把局部变化率接起来

设单条样本输入 `x=2`、目标 `t=5`，模型为 `y=wx+b`，损失为 `L=(y-t)²`。取 `w=1,b=0`，得到 `y=2,L=9`。

先看最后一步：`dL/dy=2(y-t)=-6`。再看预测怎样依赖参数：`dy/dw=x=2`、`dy/db=1`。沿路径相乘，得到：

```text
dL/dw = dL/dy × dy/dw = -6 × 2 = -12
dL/db = dL/dy × dy/db = -6 × 1 = -6
```

这就是链式法则：最终误差通过中间计算一步步传回参数。若同一参数通过多条路径影响损失，各路径贡献要相加。真实网络只是把这种关系扩大到许多层和许多张量，不需要为每个参数反复尝试“加一点再跑一次”。

把上面的 `y = w * x + b` 翻译成 PyTorch 自动求导，只需要 8 行就能亲眼看到 `w.grad = -12`、`b.grad = -6`：

```python
import torch

x, t = torch.tensor(2.0), torch.tensor(5.0)
w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

y = w * x + b               # y = 2.0
loss = (y - t) ** 2         # loss = 9.0
loss.backward()             # 反向传播，结果写入 .grad
print("dL/dw =", w.grad.item(), "dL/db =", b.grad.item())  # -12.0, -6.0
```

## 3.4 计算图与 backward 的边界

当需要梯度的浮点张量参加可求导运算时，PyTorch 会记录相应关系构建动态计算图（[Paszke 等，2019](https://arxiv.org/abs/1912.01703)）。前向计算得到输出和损失；对标量损失调用 `backward()`，按链式法则反向计算并累积梯度，不直接修改参数值。[官方自动求导教程](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html)可用于对应这些术语。

### 矩阵形式的反向传播法则

从单个标量 `y = w * x + b` 推广到一整层线性变换 $Y = X W + b$（其中 $X \in \mathbb{R}^{B \times d_{\text{in}}}$、$W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$、偏置 $b \in \mathbb{R}^{d_{\text{out}}}$），记忆梯度公式最稳的办法就是**看形状**：每个参数的梯度形状一定和参数本身一模一样。若已求得上游梯度 $G_Y = \frac{\partial L}{\partial Y} \in \mathbb{R}^{B \times d_{\text{out}}}$，则三组梯度只需用形状对齐便可唯一写出：

```text
dL/dX = (dL/dY) @ W.T      [B, d_out] @ [d_out, d_in] -> [B, d_in]
dL/dW = X.T @ (dL/dY)      [d_in, B]  @ [B, d_out]    -> [d_in, d_out]
dL/db = sum_axis0(dL/dY)   沿批维 B 求和                -> [d_out]
```

手写反向传播调试时，常用中心有限差分 $\frac{L(w+\epsilon)-L(w-\epsilon)}{2\epsilon}$（$\epsilon=10^{-6}$）对照解析梯度，误差通常应小于 $10^{-6}$。

参数通常是计算图的叶子张量，默认会保存其 `.grad`；中间结果通常不保留可直接查看的 `.grad`，不代表梯度没有经过它。对非标量输出求导，还需要明确各输出如何组合；训练时常先把逐样本损失归约为标量。

一般一次反向传播后，供该次反向使用的中间缓存会释放。下一步通常重新前向计算，而不是拿同一个损失反复 backward。动态计算图也意味着 Python 条件分支可以影响本次记录的路径。

## 3.5 梯度累积与参数更新不是一回事

`.grad` 默认累加，而不是每次 backward 自动替换。通常一个优化步骤对应“清理旧梯度 → 前向 → 计算损失 → backward → optimizer.step”。这里的清理防止上一步梯度意外混入下一步；更新则改变权重。

梯度累积是有意把多个小批次的贡献合并，最后更新一次，以降低单次前向需要的内存。若两个小批次大小相同、各自损失取平均，想得到它们合并后的平均梯度，应把两份平均损失各按二分之一缩放后再累积。大小不同或有效 token 数不同，权重也应随分母调整，不能机械除以固定次数。

即使分母处理正确，随机层、批次相关层和数值精度也可能使它与直接大批次运行不完全一致。梯度累积并不减少保存模型权重所需的内存，也不意味着参数每个小批次都会更新。

## 3.6 冻结、detach、no_grad 与 eval

这些词经常一起出现，但作用不同：

| 操作 | 主要作用 | 常见误解（不要这样理解） |
| --- | --- | --- |
| 参数 `requires_grad=False` | 不为该参数计算待更新梯度 | ❌ 误以为“该模块不再参与前向计算” |
| `detach()` | 得到与原计算图断开的张量 | ❌ 误以为“一定复制了一份独立内存数据” |
| `no_grad()` 上下文 | 暂时不记录求导计算图 | ❌ 误以为“已把 Dropout/BN 切换为推理模式” |
| `model.eval()` | 切换 Dropout、BatchNorm 等层的推理行为 | ❌ 误以为“已经自动关闭了梯度计算” |
| `model.train()` | 切回训练模式 | ❌ 误以为“调用一次就会执行训练或更新权重” |

冻结一个模块的参数，不一定能把它的整个前向放进 `no_grad()`：若还要把梯度穿过它传到更前面的可训练模块，切断计算图会改变学习过程。LoRA 冻结基座权重时，基座仍参与前向计算；后续层对可训练适配器的梯度路径仍需保留。

同样，把张量变成 Python 数字或交给 NumPy 再计算，后续运算不会再自动接回原来的 PyTorch 计算图。原地修改反向所需的中间值也可能触发错误。阅读损失代码时，要沿参数到损失检查路径是否连续。

## 3.7 从局部梯度走向模型学习

本章的小模型中，梯度告诉我们当前样本希望 `w` 和 `b` 增大。它没有回答该走多远、是否对其他样本也有效、是否只记住训练数据。这些由学习率、数据和评估方式共同决定。

对 MLLM，同一套规则仍成立：图像和文字进入模型，输出与目标形成损失，梯度沿未被冻结或截断的路径传回视觉模块、连接器或语言模块。冻结哪些参数、在哪些位置计算损失，决定究竟在教模型什么。下一阶段需要理解网络层如何组合，以及为什么训练误差下降不等于泛化能力提高。

### 冻结解码器，连接器还能学吗

用一个标量模拟连接器权重 `w`。固定解码器把输入乘 3，目标值为 5。先按链式法则算出 `w=2` 时的梯度，再运行代码。

```python
import torch
w = torch.tensor(2., requires_grad=True)
decoder = torch.tensor(3., requires_grad=False)
loss = (decoder * w - 5).square()
loss.backward()
assert w.grad.item() == 6 and decoder.grad is None
```

如果只把 `decoder * w` 放进 `torch.no_grad()`，这个例子的损失就没有反向路径了。第 11 章第一阶段可以冻结解码器参数，仍要通过它把梯度传给连接器。可以用同一个测试检查实际代码中的 `.detach()` 放在了哪一侧。

## 3.8 运行与自测

从仓库根目录运行配套脚本（检验矩阵梯度公式与中心有限差分对照、变长 token 精确梯度累积归一化、下游冻结 vs `no_grad` 对上游连接器梯度的影响）：

```bash
python docs/foundation/code/03_autograd_chain_rule.py
```

1. 已知 $X$ 形状为 `[4, 16]`、$W$ 形状为 `[16, 32]`，写出 $\frac{\partial L}{\partial X}$ 与 $\frac{\partial L}{\partial W}$ 的计算表达式与形状。
2. 两个微批次分别含 2 个和 6 个有效训练 token，平均损失分别为 `l1` 和 `l2`。如何缩放才能使梯度累积结果严格等价于合并 8 个 token 一次反向传播？
3. 在训练 Connector + 冻结 LLM 时，直接把 LLM 前向包裹在 `with torch.no_grad():` 里会发生什么？

<details>
<summary>参考答案</summary>

1. $\frac{\partial L}{\partial X} = \frac{\partial L}{\partial Y} W^\top$（`[4, 16]`），$\frac{\partial L}{\partial W} = X^\top \frac{\partial L}{\partial Y}$（`[16, 32]`）。
2. 总和除以总有效 token 数：分别乘 `2/8 = 0.25` 与 `6/8 = 0.75`（而非机械乘 `0.5`）。
3. 会切断计算图，`loss` 对 `connector` 输出不再可导，`connector.weight.grad` 变为 `None`（等价于 0 梯度）。

</details>

下一节：[神经网络与学习过程](./04-神经网络与学习过程.md)。返回[基础篇总览](./README.md)。

## 参考文献

1. Paszke 等，2019，[PyTorch: An Imperative Style, High-Performance Deep Learning Library](https://arxiv.org/abs/1912.01703)（动态计算图与命令式自动求导机制）。
2. Micikevicius 等，2017，[Mixed Precision Training](https://arxiv.org/abs/1710.03740)（半精度表示与损失缩放）。
3. Chen 等，2016，[Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/abs/1604.06174)（梯度检查点重计算原理）。
