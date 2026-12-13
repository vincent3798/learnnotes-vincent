# SFT 训练

**SFT（监督微调）训练流程通常包括数据准备、格式化、损失掩码构造、前向计算、交叉熵损失、反向传播与参数更新，最终得到能按指令回答的 SFT 模型。** 典型流程从预训练模型开始，依次经历数据收集、预处理、模板化、训练配置、训练执行与评估等步骤。

一句话概括：**预训练让模型"会说话"，SFT 让模型"听得懂指令、按格式说话"**。二者的损失函数是同一个交叉熵，区别只在两处——数据形态变了，以及**哪些 token 参与算 loss** 变了。

本章的代码与配置统一以 **Qwen2.5-Instruct** 为例（ChatML 模板）。Qwen 系列的特殊 token、Base / Instruct 的差异、以及 Qwen3 的 thinking 模式，集中放在第四节。

先给一张全局地图，后面三节分别展开：

| 阶段 | 输入 | 输出 | 关键动作 |
| --- | --- | --- | --- |
| 数据准备 | 人工写的「指令-回答」对 | jsonl / parquet | 清洗、去重、配比 |
| 模板化 | 结构化对话 | 一串 token id | 套 chat template |
| 掩码构造 | token 序列 | labels（prompt 位置填 -100） | 只让 response 参与 loss |
| 前向 | input_ids | logits | 预测下一个 token |
| 损失 | logits + labels | 一个标量 | 交叉熵 |
| 反向 | 标量 | 梯度 | AdamW 更新 |

---

## 一、训练原理

### 1.1 从预训练到 SFT：到底变了什么

| | 预训练（Pretrain） | 监督微调（SFT） |
| --- | --- | --- |
| 数据 | 万亿级 token 的无标注文本 | 万~百万条「指令-回答」对，几亿 token |
| 学习目标 | 语言规律、世界知识、推理能力 | 「看到这类指令该怎样答」的行为模式 |
| 损失函数 | 交叉熵 | **同一个**交叉熵 |
| loss 覆盖范围 | 全部 token | **只有 response 部分的 token** |
| 训练结果 | 会续写 | 会听指令、会按格式输出 |
| 后续用途 | SFT 的起点 | RLHF / PPO 的起点（Actor 初始化 + Reference 模型） |

**最重要的一句话：SFT 不引入任何新算法。** 它和预训练在数学上没有区别，都是最大似然。SFT 之所以有效，是因为它把模型的行为**收窄**到了「按人的期望格式回答」这个子空间上。

也因此，SFT 有个众所周知的局限：**它只会模仿，不会判断好坏**。数据里写错了，模型就学会写错；数据里没覆盖的场景，模型就退化到预训练时的随机续写。这两点正是后面 RLHF 要解决的问题。

### 1.2 一次前向：数据在张量里长什么样

设一个 batch 有 $B$ 条样本，序列长度 $L$，词表大小 $V$：

$$
\mathrm{input\_ids}_{[B, L]} \rightarrow \text{Embedding}_{[B, L, d]} \rightarrow \text{Transformer} \times N \rightarrow \text{logits}_{[B, L, V]}
$$

logits 的含义是：**位置 $t$ 的向量，是模型对「$t+1$ 位置该是哪个 token」的打分**。经过 softmax 后就是概率分布：

$$
p_\theta(y_t \mid y_{\lt t}) = \mathrm{softmax}(\text{logits}_t)[y_t]
$$

注意下标：模型在位置 $t$ 的输出，用来预测位置 $t+1$ 的真实 token。这个「错开一位」是因果语言模型的全部秘密，也是后面 shift-by-one 的根源。

### 1.3 损失函数：只在 response 上算交叉熵

对一条样本，先构造一个与序列等长的 0/1 掩码 $M\_t$：

- **Prompt 部分**（ $M\_t = 0$ ）：用户/system 写的，模型不需要学怎么说这句话；
- **Response 部分**（ $M\_t = 1$ ，含结尾 EOS）：模型自己要说的话，这才是学习目标；
- **Padding 部分**（ $M\_t = 0$ ）：为对齐 batch 长度补的，纯占位。

损失就是掩码加权后的交叉熵：

$$
\mathcal{L} = -\frac{1}{N}\sum_{t=1}^{L} M_t \log p_\theta(y_t \mid y_{\lt t}), \quad N = \sum_{t=1}^{L} M_t
$$

工程上不显式构造 $M\_t$，而是把不参与的位置的 label 设成 `-100`，然后交给 `CrossEntropyLoss(ignore_index=-100)`。**-100 这个魔法数就是 mask 的实现**。

分母是 $N$ 而不是 $L$，这一点很关键：如果按 $L$ 归一化，prompt 越长的样本 loss 被稀释得越厉害，不同 batch 之间的 loss 就失去了可比性。

### 1.4 为什么必须 mask

三条理由，从弱到强：

1. **算力浪费**：prompt 通常占序列一半以上，对它求导等于一半的梯度在学「复述用户的问题」。
2. **会学坏**：模型如果被训练去预测用户提问，它会倾向于生成更像问题的文本，回答质量反而下降。
3. **loss 不可比**：不同样本 prompt/response 长度比例差别很大，不归一化就看不出真实的学习进度。

一个常见误解是「prompt 参与前向、不参与反向」。准确说法是：**prompt 的 token 必须参与前向**（因果注意力下，response 的每个位置都要 attend 到 prompt），只是它们**不产生 loss**。如果连前向都截掉，模型就看不到上下文了。

### 1.5 shift-by-one：标签从哪来，为什么容易错

对于序列 `[A, B, C, D]`，要算的是：

$$
\log p(B \mid A) + \log p(C \mid A, B) + \log p(D \mid A, B, C)
$$

即**用位置 $t$ 的 logits 去对位置 $t+1$ 的 label**。实现上有两种写法：

- **手动 shift**：`shift_logits = logits[..., :-1, :]`，`shift_labels = labels[..., 1:]`；
- **框架内部 shift**：HuggingFace 的 `*ForCausalLM` 在传入 `labels` 时**已经在内部做了这一步**（`logits[:, :-1]` 对 `labels[:, 1:]`）。

**常见 bug**：既手动右移了 labels，又交给 HF 的前向，结果错位两次，模型学到的是「用自己的输出预测自己的输入」。表现是 loss 能降，但生成的文本胡言乱语。判断方法：对一条样本打印被训练部分的解码文本（见 3.1.3）。

### 1.6 反向传播与参数更新

前向得到标量 loss 后，标准的 PyTorch 三步：

```python
loss.backward()                                  # 反向传播，累积梯度
torch.nn.utils.clip_grad_norm_(params, 1.0)      # 梯度裁剪，防止炸飞
optimizer.step(); optimizer.zero_grad()          # 更新并清零
```

`loss.backward()` 做的事，是沿着计算图把「每个参数该往哪调、调多少」算出来。要理解它算的是什么，得先看链式法则的起点：损失对 logits 的梯度。

后面的推导反复用同一套记号，先看这张表：

| 符号 | 含义 | 形状 / 取值 |
| --- | --- | --- |
| $t$ | 序列中的某个位置 | 整数 |
| $y\_t$ | 位置 $t$ 的真实 token，也就是 label | 词表下标 |
| $y\_{\lt t}$ | 位置 $t$ 之前的全部 token，即上文 | 序列 |
| $V$ | 词表大小 | Qwen2.5 约 15 万 |
| $z\_t$ | 位置 $t$ 的 logits 向量 | $V$ 维 |
| $z\_{t,j}$ | 该向量第 $j$ 个分量，即模型给第 $j$ 个词的原始分数 | 实数 |
| $p\_t$ | 位置 $t$ 的完整概率分布，softmax 之后 | $V$ 维，和为 1 |
| $p\_{t,j}$ | 其中第 $j$ 个词的概率 | 0 ~ 1 |
| $e\_{y\_t}$ | one-hot 向量：正确 token 处为 1，其余为 0 | $V$ 维 |
| $\mathbf{1}[j = y\_t]$ | 示性函数，和 one-hot 同义，只是写成标量形式 | 0 或 1 |
| $\mathcal{L}\_t$ | 单个位置的损失 | 标量 |
| $\mathcal{L}$ | 整个 batch 的平均损失 | 标量 |
| $h\_t$ | 最后一层 Transformer 输出的隐状态 | $d$ 维 |
| $d$ | 隐层维度 | Qwen2.5-7B 为 3584 |
| $W$ | lm_head 权重矩阵，把 $h$ 映射成 $z$ | $V \times d$ |
| $\top$ | 转置 | — |
| $M\_t$ | 掩码：response 为 1，prompt 和 padding 为 0 | 0 或 1 |
| $N$ | 一条序列里参与 loss 的 token 数 | 整数 |
| $B$ | batch 大小 | 整数 |
| $L$ | 序列长度 | 整数 |
| $\epsilon$ | label smoothing 系数 | 0 ~ 1，常用 0.1 |
| $u$ | 均匀分布 | 每个词 $1/V$ |

#### 1.6.1 梯度的起点

单看一个位置 $t$，logits $z\_t \in \mathbb{R}^{V}$ 经 softmax 得到分布，损失是正确 token 的负对数概率：

$$
\mathcal{L}_t = -\log p_\theta(y_t \mid y_{\lt t}) = -z_{t,y_t} + \log \sum_{k} \exp(z_{t,k})
$$

其中 $\mathcal{L}\_t$ 是位置 $t$ 的损失； $z\_{t,y\_t}$ 是模型给正确 token 打的那个分数； $\sum\_{k} \exp(z\_{t,k})$ 是 softmax 的配分函数，把所有分数归一化成概率。外面套负对数，意思就是「让正确 token 的概率越大越好」。

对每个 logits 分量求导，只有两步：

$$
\frac{\partial \mathcal{L}_t}{\partial z_{t,j}} = p_\theta(j \mid y_{\lt t}) - \mathbf{1}[j = y_t]
$$

其中 $p\_\theta(j \mid y\_{\lt t})$ 是模型给第 $j$ 个词的概率； $\mathbf{1}[j = y\_t]$ 是示性函数， $j$ 正好是正确 token 时取 1，其余取 0。求导时， $-z\_{t,y\_t}$ 这一项只对正确 token 贡献 $-1$，而 $\log\sum\exp$ 这一项求导正好得到 softmax 概率本身。

即**梯度向量 = 预测分布 − one-hot 目标**。为简洁，后面把正确 token 的概率 $p\_{t,y\_t}$ 简记作 $p\_y$，把第 $j$ 个词的概率简记作 $p\_j$。这个形式有三层含义：

- 正确 token 上 $p\_y - 1 \lt 0$，梯度为负，更新把它的 logit 抬高；
- 错误 token 上 $p\_j \gt 0$，梯度为正，更新把它压低；
- 所有分量加起来恒为 0，因为 $\sum p = 1$——softmax 只做相对重分配，不改变总量。

梯度大小天然正比于「错得有多离谱」：答对且自信时接近 0，完全答错时接近 $-1$。这是交叉熵比 MSE 更适合分类任务的根本原因。

#### 1.6.2 手算一个位置

设词表只有 3 个词，logits $z = [2.0,\ 0.5,\ -1.0]$，正确 token 是第 3 个。这一步只看单个位置，所以省略下标 $t$；表中 $p$ 是 softmax 后的概率向量， $e^{z}$ 表示对每个 logit 逐元素取指数：

| 项 | 计算 | 值 |
| --- | --- | --- |
| $e^{z}$ | — | $[7.389,\ 1.649,\ 0.368]$ |
| 概率 $p$ | 各自除以和 9.406 | $[0.785,\ 0.175,\ 0.040]$ |
| 损失 $\mathcal{L}$ | $-\log 0.040$ | $3.22$ |
| 梯度 $\partial \mathcal{L}/\partial z$ | $p - [0,\ 0,\ 1]$ | $[0.785,\ 0.175,\ -0.960]$ |

最后一行就是反向传播真正往下传的东西：第 3 个分量是负的（往上推），前两个是正的（往下压），三者相加约为 0。

#### 1.6.3 从 logits 到权重

设最后一层 hidden 是 $h\_t \in \mathbb{R}^{d}$，lm_head 权重 $W \in \mathbb{R}^{V \times d}$，则 $z\_t = W h\_t$。链式法则给出：

$$
\frac{\partial \mathcal{L}_t}{\partial W} = (p_t - e_{y_t}) h_t^\top, \qquad
\frac{\partial \mathcal{L}_t}{\partial h_t} = W^\top (p_t - e_{y_t})
$$

其中 $p\_t - e\_{y\_t}$ 就是 1.6.1 算出的梯度向量，长度 $V$； $h\_t^\top$ 是把隐状态转置成行向量，长度 $d$。两者做外积得到的矩阵与 $W$ 形状完全相同，每个元素等于「某个词的梯度分量 × 某个隐层维度」。第二个式子给出的 $\partial \mathcal{L}/\partial h\_t$ 是 $d$ 维向量，继续往前穿过 Transformer 各层。**梯度永远与参数同形状**，这就是 `param.grad` 的含义。

| 量 | 形状 |
| --- | --- |
| logits $z$ | $B \times L \times V$ |
| $\partial \mathcal{L}/\partial z$ | $B \times L \times V$ |
| lm_head 权重 $W$ | $V \times d$ |
| $\partial \mathcal{L}/\partial W$ | $V \times d$ |

#### 1.6.4 mask 与 batch 怎么进来

一条序列有 $L$ 个位置，每个位置各自 softmax、各自算一个交叉熵。因为**总损失是各位置之和，不是连乘**，梯度也直接线性相加：

$$
\frac{\partial \mathcal{L}}{\partial z_t} = \frac{M_t}{N}\left(p_t - e_{y_t}\right), \qquad N = \sum_t M_t
$$

其中 $M\_t$ 是位置 $t$ 的掩码， $N$ 是这条序列里参与 loss 的 token 数； $p\_t - e\_{y\_t}$ 仍是 1.6.1 的梯度向量，只是整体乘了系数 $M\_t / N$。

- $M\_t = 0$ 的位置（prompt、padding）梯度严格为 0——mask 在反向里的真实含义不是「不计算」，而是「算出来乘 0」；
- 除以 $N$ 让有效学习率与样本长度无关，不同 batch 的 loss 才可比；
- batch 维度再对 $B$ 条样本平均；梯度累积则相反，是把多个 micro-batch 的梯度**相加**后除以累积步数，数学上等价于一次大 batch。

#### 1.6.5 工程落地的三个要点

1. **用 `log_softmax` 而不是先 `softmax` 再取 `log`**：概率很小时后者会下溢成 `log(0) = -inf`；`F.cross_entropy` 内部就是把 `log_softmax` 和 `nll_loss` 融合在一起；
2. **`ignore_index=-100` 就是 $M\_t = 0$**：反向时这些位置的梯度直接被置 0，与手写掩码完全等价；
3. **梯度裁剪作用于整条参数梯度的范数**，不是逐元素截断。 $\partial \mathcal{L}/\partial W$ 可能因为个别难样本而异常大，裁剪防止一步把权重冲坏。

#### 1.6.6 三个常见误区

- **「整句概率做一次 softmax」是错的**。因果 LM 是每个位置一个独立的 $V$ 维 softmax，整句概率是各位置概率的**乘积**，取 log 后才变成**求和**——这才是长序列梯度不会指数爆炸的原因。
- **传回去的不是标量误差**。反向传播传的是 $p - e\_y$ 这个向量，每个 token、每个词表位置都有自己的分量。
- **mask 不等于截断**。prompt 位置仍要参与前向（为 response 提供上下文），只是不产生梯度；连前向都去掉，模型就看不到问题了。

如果用了 label smoothing（ $\epsilon$ 一般取 0.1 ），梯度会变成 $(1-\epsilon)(p - e\_y) + \epsilon(p - u)$。这里的 $u$ 是均匀分布，每个词都是 $1/V$；直观上相当于给「错误 token 也不要压到 0」留了余地。

#### 1.6.7 参数更新与超参

几个和预训练不同、值得单独记住的点：

| 项 | 典型取值 | 说明 |
| --- | --- | --- |
| 优化器 | AdamW | `weight_decay` 只作用于权重矩阵，不作用于 bias/LayerNorm |
| 学习率（全参） | $1\times10^{-5}$ ~ $2\times10^{-5}$ | 比预训练小一个量级，因为只想「微调」不想「重学」 |
| 学习率（LoRA） | $1\times10^{-4}$ ~ $2\times10^{-4}$ | 只训低秩旁路，可以大步走 |
| 调度器 | warmup + cosine | warmup 占 3%~5%，避免初期把预训练权重冲坏 |
| 精度 | bf16 | 不用 fp16，SFT 阶段更容易出 NaN |
| epoch | 2 ~ 3 | **超过 3 轮通常开始过拟合、复读** |
| 全局 batch | 32 ~ 128 | 受显存限制，常用梯度累积凑 |
| 梯度裁剪 | 1.0 | 标准配置 |

**关于 epoch 的一句话**：SFT 数据量小，很容易在同一批数据上过拟合。判断信号是 **验证集 loss 先降后升**，以及生成结果开始「复读训练集里的句子」。

### 1.7 手算示例：3 个 response token 的 loss

假设一条样本的 response 有 3 个 token，模型给出的概率分别是：

| token | 模型给的概率 $p$ | $\log p$ |
| --- | --- | --- |
| 「北京」 | 0.8 | -0.223 |
| 「是」 | 0.5 | -0.693 |
| 「首都」 | 0.2 | -1.609 |

则

$$
\mathcal{L} = -\frac{(-0.223) + (-0.693) + (-1.609)}{3} = \frac{2.525}{3} \approx 0.842
$$

对照一下换归一化方式会差多少：如果错用序列总长 $L=10$（prompt 7 个 token）做分母， $\mathcal{L} = 2.525 / 10 = 0.252$。同一个模型、同一批数据，loss 差了 3 倍多——这就是为什么分母必须是 $N$。

再注意一点：**三个 token 的梯度是「各自独立贡献、然后相加」的**，不存在谁权重更高。模型对「首都」给的概率最低（0.2），它的 $\log p$ 最大（-1.609），贡献了超过 60% 的 loss——**loss 天然把注意力放在模型当前最不会的地方**。

### 1.8 工程实现清单

| 细节 | 做法 | 踩坑点 |
| --- | --- | --- |
| mask 实现 | labels 非 response 位置填 -100 | 别自己算 mask 张量，两边容易不一致 |
| padding | 训练用右 padding + attention_mask | 生成时要用左 padding，别混用 |
| 截断 | 从尾部截，保留开头 | prompt 超长会把 response 全截掉，导致 loss=NaN |
| 空样本 | `sum(M) == 0` 时跳过该样本 | 否则除以 0 |
| packing | 多条短样本拼成一条长序列 | **必须做 attention 隔离**，否则样本间互相串味 |
| 归一化 | 按 token 数加权 | 梯度累积时按 micro-batch 平均会引入偏差 |
| 分布式 | FSDP / ZeRO | 别用 DDP，显存扛不住 |

packing 值得单独说：把多条短样本首尾相连塞满 `max_len` 能显著提高吞吐，但如果不做隔离，第 3 条样本的 token 会 attend 到第 2 条样本的内容，等于喂了噪声。正确做法是用 `cu_seqlens` 走 flash-attn 的 varlen 模式，或者构造块对角 attention mask。

### 1.9 四种典型失败模式

| 现象 | 最可能的原因 | 怎么查 |
| --- | --- | --- |
| loss 不降，一直在 2.3 附近 | 学习率太小 / 模板套错 / 标签错位 | 打印一条样本的训练部分 |
| loss 降了但答非所问 | 数据质量差或模板与推理不一致 | 对比训练和推理的 prompt 字符串 |
| 输出复读、重复同一句 | epoch 太多 / 数据有重复 / mask 缺失 | 查数据去重、降 epoch |
| 原有能力明显退化 | SFT 数据太窄、太单一 | 混入部分预训练数据（replay） |

---

## 二、数据

### 2.1 数据格式

#### 2.1.1 两种主流 JSON 结构

**Alpaca 式**（单轮，指令 + 可选输入 + 输出）：

```json
{
  "instruction": "把下面这句话翻译成英文",
  "input": "今天天气很好",
  "output": "The weather is nice today."
}
```

**ShareGPT 式**（多轮，角色 + 轮次）：

```json
{
  "messages": [
    {"role": "system", "content": "你是一个简洁的助手。"},
    {"role": "user", "content": "TCP 和 UDP 的区别？"},
    {"role": "assistant", "content": "TCP 可靠有连接，UDP 不可靠无连接。"},
    {"role": "user", "content": "各自举一个应用例子。"},
    {"role": "assistant", "content": "TCP：HTTP；UDP：DNS、视频流。"}
  ]
}
```

现在的开源 SFT 数据基本都收敛到第二种，因为它能表达多轮、工具调用、多模态等更复杂结构。**Alpaca 式可以无损转成 ShareGPT 式，反之不行。**

#### 2.1.2 从 JSON 到 token：chat template

JSON 是给人看的，模型只认 token。中间这一步叫 **chat template**：把结构化对话渲染成一段纯文本，再分词。

```python
ids = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,   # 训练时截取 prompt 长度用
)
```

对 Qwen 系列，渲染结果长这样：

```text
<|im_start|>system
你是一个简洁的助手。<|im_end|>
<|im_start|>user
TCP 和 UDP 的区别？<|im_end|>
<|im_start|>assistant
```

`<|im_start|>` / `<|im_end|>` 是**特殊 token**，它们在词表里是单个 id，不是若干个普通字符拼起来的。模型正是靠它们学会「轮到谁说话了」。

#### 2.1.3 三种常见模板对照

| 模型家族 | 模板风格 | 特殊标记 |
| --- | --- | --- |
| Qwen / ChatML | XML 风格标签 | `<\|im_start\|>` `<\|im_end\|>` |
| Llama 3 | 头标记 + 角色 | `<\|begin_of_text\|>` `<\|start_header_id\|>` |
| Mistral | 指令标记 | `[INST]` `[/INST]` |

**不要自己手拼字符串**。同一份 JSON 用不同模板渲染，得到的 token 序列完全不同；手拼还容易漏掉 EOS，导致模型学不会「说完就停」。

Qwen 系列的 token id、Base 与 Instruct 的模板差异、以及三个高频踩坑点，见 4.2。

#### 2.1.4 训练和推理必须用同一个模板

这是 SFT 最隐蔽、最高频的坑。训练时用模板 A 渲染，推理时用模板 B（或框架默认模板），模型看到的是**它从没见过的输入格式**，表现会莫名其妙地差，而且 loss 曲线看起来完全正常。

检查方法：在训练脚本里打印一条样本的 `tokenizer.decode(input_ids)`，在推理服务里打印实际喂进去的 prompt 字符串，**逐字符比对**。两者必须一致，包括空格和换行。

另一个相关点：`add_generation_prompt` 在训练时通常设为 `False`（生成完整对话），但计算 prompt 长度时要设为 `True`，两者差的就是 assistant 开头那几个 token。

#### 2.1.5 多轮对话怎么 mask

多轮样本里，每一轮 assistant 的回答都应该参与 loss，每一轮 user 的提问都不应该。所以 mask 是**交替的**：

```text
[system] 0 0 0 | [user₁] 0 0 0 | [assistant₁] 1 1 1 | [user₂] 0 0 0 | [assistant₂] 1 1 1
```

实现上有两种思路：

1. **按轮切分**：逐轮 `apply_chat_template` 累加长度，记录每个 assistant 段的起止；
2. **让模板自己标记**：新版 Jinja 模板支持 `{% generation %}` 块，配合 `return_assistant_tokens_mask=True` 直接拿到掩码。

第二种更稳（不依赖长度推算），但要求模板支持；第一种通用，但要注意 tokenizer 的「前缀一致性」假设——大多数 BPE tokenizer 满足，个别不满足的会在边界处差 1~2 个 token。

#### 2.1.6 数据检查清单

在开训前，逐条过一遍：

| 检查项 | 不合格的表现 |
| --- | --- |
| 每条样本有非空 assistant 内容 | 空回答导致 loss 恒为 0 |
| 模板渲染后 token 数在 `max_len` 内 | 超长被截断，只剩 prompt |
| 特殊 token 在词表里 | 被拆成普通字符，模型学不到边界 |
| 结尾有 EOS | 模型不会停，生成到长度上限 |
| 无完全重复样本 | 模型开始背句子 |
| 无敏感/错误内容 | 模型直接学会复述 |

### 2.2 数据比例

#### 2.2.1 质量优先于数量

LIMA 那篇工作给过一个很有说服力的结论：**1000 条高质量、多样化的样本，效果可以接近几万条低质量数据**。SFT 阶段模型已经具备能力，你给的是「行为示范」，示范错了比示范少更糟。

判断一条数据值不值得留，可以问三个问题：

1. 这个回答，一个领域专家会认可吗？
2. 这个任务，是模型现在做不好的吗？（能轻松做对的样本信息量很低）
3. 这条样本和其他样本重复吗？

#### 2.2.2 任务配比

一个实用的分法是把数据分成四类，并大致按下面的比例配：

| 类别 | 作用 | 建议占比 |
| --- | --- | --- |
| 通用对话 / 闲聊 | 保持自然度，防止回答变得机械 | 20%~30% |
| 目标任务（你的业务场景） | 真正要提升的能力 | 40%~50% |
| 推理 / 数学 / 代码 | 保持和提升逻辑能力 | 10%~20% |
| 安全 / 拒答 / 格式约束 | 行为边界 | 5%~10% |

比例不是教条，但**「目标任务占一半」**这条建议值得遵守：SFT 数据是稀缺资源，投在业务场景上的边际收益最高。

#### 2.2.3 数量经验值

| 阶段 | 规模 | 说明 |
| --- | --- | --- |
| 验证流程跑通 | 100 ~ 1,000 条 | 先确认 loss、mask、模板都对 |
| 领域适配（LoRA） | 1k ~ 5 万条 | 单一任务，LoRA 足够 |
| 通用能力对齐 | 10 万 ~ 100 万条 | 全参微调，需要多任务混合 |
| 大模型官方 SFT | 百万级以上 | 有严格的数据清洗流水线 |

超过这个量级还在涨，通常说明**数据分布有问题**，而不是数据不够。

#### 2.2.4 防遗忘：混入 replay 数据

SFT 数据越窄，灾难性遗忘越严重。典型表现是：目标任务变强了，但通用问答、代码、数学明显退步。

标准解法是在 SFT 数据里**混入 5%~15% 的预训练语料或通用指令数据**作为 replay。另一种解法是控制学习率、只训 1~2 个 epoch，本质是「别走太远」。

#### 2.2.5 一个可直接用的配比模板

```text
业务场景数据        45%    ← 核心目标
开源通用指令数据     25%    ← 保自然度（如 OpenHermes / Tulu 子集）
推理 / 代码数据      15%    ← 保逻辑能力
多轮对话数据         10%    ← 学长上下文交互
安全 / 格式约束       5%    ← 行为边界
预训练语料 replay     5%    ← 防遗忘
```

实操建议：**先只用业务数据训一版，评估 baseline；再逐步加其他类别，每加一类看一次评估分数**。一次性全混进去，出了问题没法归因。

---

## 三、代码演示

### 3.1、python实现

下面是一个不依赖任何高层封装的最小完整实现，把「数据 → 掩码 → 前向 → loss → 更新」串起来。跑通它比跑通 TRL 更有价值，因为每一步都可见。

#### 3.1.1 数据文件

`data/sft_demo.jsonl`，每行一条：

```json
{"messages": [{"role": "user", "content": "用一句话解释什么是过拟合。"}, {"role": "assistant", "content": "模型把训练数据里的噪声也背了下来，导致在新数据上表现变差。"}]}
{"messages": [{"role": "user", "content": "把 3.14 保留一位小数。"}, {"role": "assistant", "content": "3.1"}]}
```

#### 3.1.2 完整训练脚本

```python
import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"   # 用 Instruct 版：ChatML 特殊 token 已经训练过
IGNORE = -100

tokenizer = AutoTokenizer.from_pretrained(MODEL)
tokenizer.padding_side = "right"       # 训练用右 padding；推理生成时才用左 padding
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


class SFTDataset(Dataset):
    def __init__(self, path, max_len=1024):
        self.rows = [json.loads(line) for line in open(path, encoding="utf-8")]
        self.max_len = max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        messages = self.rows[idx]["messages"]

        # 完整序列：含最后一轮 assistant 回答和结尾 EOS
        full_ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False
        )
        # 仅 prompt 的序列：多一个 assistant 开头标记
        prompt_ids = tokenizer.apply_chat_template(
            messages[:-1], tokenize=True, add_generation_prompt=True
        )
        n_prompt = len(prompt_ids)

        labels = [IGNORE] * n_prompt + full_ids[n_prompt:]

        full_ids = full_ids[: self.max_len]
        labels = labels[: self.max_len]

        return {"input_ids": full_ids, "labels": labels}


def collate(batch):
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids, labels, attention_mask = [], [], []
    for x in batch:
        pad = max_len - len(x["input_ids"])
        input_ids.append(x["input_ids"] + [tokenizer.pad_token_id] * pad)
        labels.append(x["labels"] + [IGNORE] * pad)
        attention_mask.append([1] * len(x["input_ids"]) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids),
        "labels": torch.tensor(labels),
        "attention_mask": torch.tensor(attention_mask),
    }


model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda()
dataset = SFTDataset("data/sft_demo.jsonl")
loader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=collate)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)

model.train()
for epoch in range(2):
    for step, batch in enumerate(loader):
        batch = {k: v.cuda() for k, v in batch.items()}

        # labels 不要自己右移，HF 的 *ForCausalLM 内部已做 shift
        out = model(**batch)
        loss = out.loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()

        if step % 10 == 0:
            print(f"epoch={epoch} step={step} loss={loss.item():.4f}")
```

这段代码有两个和 Qwen 直接相关的选择：用 **Instruct 版**而不是 base，因为 base 的 ChatML 特殊 token 没训练过；`padding_side` 显式设成 `right`，避免推理配置串进来。原因见 4.1 和 4.2。

#### 3.1.3 验证掩码是否正确

这一步别省。训练前先打印一条样本，确认「要被学习的文本」和「只要被看见的文本」分得干干净净：

```python
sample = dataset[0]
ids, labels = sample["input_ids"], sample["labels"]

trained = [t for t, l in zip(ids, labels) if l != IGNORE]
context = [t for t, l in zip(ids, labels) if l == IGNORE]

print("参与 loss 的文本：")
print(tokenizer.decode(trained))
print("只作为上下文的文本：")
print(tokenizer.decode(context))
```

预期输出：

```text
参与 loss 的文本：
用一句话解释什么是过拟合。<|im_end|>
模型把训练数据里的噪声也背了下来，导致在新数据上表现变差。<|im_end|>

只作为上下文的文本：
<|im_start|>system
...
<|im_start|>user
```

如果两段输出反了、或者 prompt 里混进了 assistant 的内容，说明 `n_prompt` 算错了。

#### 3.1.4 用 TRL 的等价写法

生产上更常用 TRL 的 `SFTTrainer`，它内部做了分块、packing、分布式和日志。语义和上面完全一致：

```python
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig

ds = load_dataset("json", data_files="data/sft_demo.jsonl", split="train")

trainer = SFTTrainer(
    model="Qwen/Qwen2.5-1.5B-Instruct",
    train_dataset=ds,
    args=SFTConfig(
        output_dir="out/sft",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=1e-5,
        num_train_epochs=2,
        max_length=1024,
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
    ),
)
trainer.train()
```

版本注意：`SFTConfig` 是较新版本的入口，老版本用的是 `TrainingArguments` + `max_seq_length`；如果你的 TRL 版本较老，参数名会对不上。另外新版提供了 `assistant_only_loss=True`，在模板带 `{% generation %}` 标记时可以直接跳过手算 prompt 长度这一步。

#### 3.1.5 在 verl 里做 SFT

如果后续要接 PPO / GRPO，用 verl 自带的 FSDP SFT 入口可以让「SFT 模型 → RL 训练」的权重格式直接对齐，省掉一次转换。它的源码是单文件 `verl/trainer/fsdp_sft_trainer.py`，默认配置在 `verl/trainer/config/sft_trainer.yaml`。

```bash
torchrun -m verl.trainer.fsdp_sft_trainer \
    data.train_files=$HOME/data/gsm8k/train.parquet \
    data.val_files=$HOME/data/gsm8k/test.parquet \
    data.prompt_key=question data.response_key=answer \
    data.micro_batch_size_per_gpu=8 \
    model.partial_pretrain=deepseek-ai/deepseek-coder-6.7b-instruct \
    trainer.total_epochs=4 trainer.logger=['console','wandb']
```

和前面代码的对照关系：

| 最小实现 | verl 配置 |
| --- | --- |
| `apply_chat_template` + 手算 prompt 长度 | 内部 `SFTDataset` 处理，数据换成了 parquet 的 `prompt` / `response` 两列 |
| `labels[prompt] = -100` | `data.multiturn.enable` 控制多轮掩码 |
| `AdamW(lr=1e-5)` | `optim.lr`、`optim.lr_scheduler`、`optim.warmup_steps_ratio` |
| `torch_dtype=bf16` | `model.fsdp_config.model_dtype` |
| 全参微调 | `model.lora_rank=0` 为全参，大于 0 走 LoRA |

注意它和 2.x 的 jsonl 只是**容器不同**：内容还是 prompt/response，只是从 jsonl 换成了 parquet，便于分布式按行切分。

#### 3.1.6 训练完怎么判断成功了

光看 loss 不够。按这个顺序验收：

1. **loss 曲线**：整体下降且不震荡；验证集 loss 有单独的下降趋势；
2. **格式合规率**：抽取 100 条，看输出是否稳定符合模板/JSON/长度要求；
3. **业务指标**：在你的评测集上跑分，和 SFT 前的 base 模型对比；
4. **通用能力**：跑一遍通用 benchmark，确认没有明显退化（防遗忘）；
5. **人工抽检 20 条**：机器指标看不出「答得很像但没用」这类问题。

五条里有一条不达标，先回到第二节查数据，而不是调参。

### 3.2、swift实现

[ms-swift](https://github.com/modelscope/ms-swift)（ModelScope SWIFT）是阿里开源的微调框架。和 3.1 的手写脚本相比，它把「套模板 → 算掩码 → 组 batch → 分布式训练」全部内置，一条命令就能跑起来，代价是中间的细节被藏起来了。

#### 3.2.1、训练数据转 arrow 格式

**为什么要转 arrow**

arrow 是 HuggingFace `datasets` 的底层存储格式：列式存储 + 内存映射，读取时零拷贝。它解决两个实际问题：

1. **反复解析 jsonl 很慢**。一个 epoch 要把文件扫好几遍，每条都要 `json.loads` 再分词；转成 arrow 后，这些开销只在第一次发生时付一次。
2. **多卡/多机避免重复预处理**。8 张卡各自 tokenize 一遍同样的数据是纯浪费，缓存落盘后所有 rank 共享同一份。

**先确认数据格式**

swift 的标准输入是 messages 格式，和 2.1.1 的 ShareGPT 式完全一致：

```json
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

它也认 alpaca 式（`instruction` / `input` / `output`）、`query` / `response`、带 `history` 的多轮格式，会自动转成 messages。列名对不上时用 `--columns` 做映射，例如 `--columns '{"query": "instruction", "response": "output"}'`。

**三条转法，按需选**

| 方式 | 做法 | 适用 |
| --- | --- | --- |
| 交给它自动转 | 直接 `--dataset ./data.jsonl` | 绝大多数情况，什么都不用做 |
| 提前显式导出 | `swift export --to_cached_dataset true ...` | 数据大、想先确认 tokenize 没问题 |
| 自己用 datasets 存 | `Dataset.from_list(...).save_to_disk(...)` | 需要自己控制字段和分片 |

第一种方式下，第一次运行的结果会缓存到：

```text
~/.cache/modelscope/datasets/map_cache/<fingerprint>.arrow
```

fingerprint 由「数据内容 + 预处理代码 + 数据集配置」共同算出，三者任一变化都会生成新缓存。相关开关：

- `--load_from_cache_file true`：训练时读缓存（正式训练建议开；改预处理逻辑调试时关掉）；
- `MODELSCOPE_CACHE=/shared/cache`：换缓存目录，**多机训练必须指向共享存储**，否则各节点各自预处理，可能出现数据不一致甚至卡住。

第三种方式的最小代码：

```python
import json
from datasets import Dataset

rows = [json.loads(line) for line in open("data/sft_demo.jsonl", encoding="utf-8")]
Dataset.from_list(rows).save_to_disk("data/sft_demo_arrow")
```

之后 `--dataset data/sft_demo_arrow` 即可。

**转之前先自查**

| 检查 | 不通过会怎样 |
| --- | --- |
| 每条都有 `messages` 且非空 | 预处理直接报错或产出空样本 |
| 最后一轮是 `assistant` | 没有可学的目标，掩码全 0 |
| `content` 不是空字符串 | loss 恒为 0 |
| 无完全重复行 | 模型开始背句子 |
| 渲染后长度在 `--max_length` 内 | 被截断到只剩 prompt |

#### 3.2.2、训练

**LoRA 微调（最常用）**

```bash
swift sft \
    --model Qwen/Qwen2.5-7B-Instruct \
    --train_type lora \
    --dataset ./data/sft_demo.jsonl \
    --torch_dtype bfloat16 \
    --num_train_epochs 2 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --learning_rate 1e-4 \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --max_length 2048 \
    --split_dataset_ratio 0 \
    --warmup_ratio 0.05 \
    --logging_steps 5 \
    --save_steps 100 \
    --output_dir output/sft_lora \
    --system '你是一个简洁的中文助手。'
```

几点说明：

- `--target_modules all-linear` 把 LoRA 挂到所有线性层（含 MLP），比只挂 `q_proj/k_proj/v_proj/o_proj` 效果好，显存只多一点；
- `--lora_rank 8` + `--lora_alpha 32`：alpha 常取 rank 的 4 倍，相当于放大 LoRA 分支的初始影响；
- `--split_dataset_ratio 0` 关掉自动切验证集（默认会切一小部分），自己给了 `--val_dataset` 时不需要它；
- `--system` 是全局默认 system，数据集里自带的 system 优先级更高。

**全参微调**

```bash
NPROC_PER_NODE=4 swift sft \
    --model Qwen/Qwen2.5-7B-Instruct \
    --train_type full \
    --deepspeed zero3 \
    --dataset ./data/sft_demo.jsonl \
    --torch_dtype bfloat16 \
    --num_train_epochs 2 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 1e-5 \
    --max_length 2048 \
    --output_dir output/sft_full
```

全参的学习率要比 LoRA 小一个量级（ $1\times10^{-5}$ 对 $1\times10^{-4}$ ），原因见 1.6 的表。

**和 3.1 手写脚本逐项对照**

| 手写脚本里的一行 | swift 对应参数 |
| --- | --- |
| `tokenizer.apply_chat_template(...)` | `--template`（按模型自动匹配，一般不用写） |
| 手算 `n_prompt` 并给 labels 填 -100 | 内部 preprocessor 自动完成 |
| `optimizer = AdamW(lr=1e-5)` | `--learning_rate 1e-5` |
| `DataLoader(batch_size=2)` | `--per_device_train_batch_size 2` |
| 手写 `for epoch in range(2)` | `--num_train_epochs 2` |
| `max_len=1024` | `--max_length 2048` |
| `torch_dtype=torch.bfloat16` | `--torch_dtype bfloat16` |
| 梯度累积的手写循环 | `--gradient_accumulation_steps 8` |
| 全参训练 | `--train_type full` + `--deepspeed zero3` |
| 只训 LoRA | `--train_type lora` + `--lora_rank` / `--lora_alpha` |

一句话：**3.1 帮你理解每一步在干什么，3.2 帮你在不关心细节时把它跑起来。**

**训完怎么用**

```bash
# 合并 LoRA 到基座，导出完整权重
swift export \
    --adapters output/sft_lora/v0-20260101-120000/checkpoint-100 \
    --merge_lora true

# 直接交互式验证
swift infer \
    --adapters output/sft_lora/v0-20260101-120000/checkpoint-100 \
    --stream true \
    --temperature 0
```

**版本提醒**：swift 的参数名在版本间有调整（例如 `--tuner_type` 与 `--train_type`、`--to_cached_dataset` 的具体用法），以 `swift sft --help` 和 `swift export --help` 为准。

**三种实现方式怎么选**

| 维度 | 手写 PyTorch（3.1） | TRL（3.1.4） | ms-swift（3.2） |
| --- | --- | --- | --- |
| 代码量 | 约 100 行 | 约 15 行 | 1 条命令 |
| 每一步是否可见 | 全部可见 | 部分 | 基本隐藏 |
| 多卡 / ZeRO | 自己搭 | 依赖 accelerate | 内置 DeepSpeed / FSDP |
| 模板与掩码 | 自己算，易错 | 内置 | 内置，适配模型最多 |
| 适合场景 | 学习原理、自定义 loss | 快速实验 | 生产训练、多模型对比 |

学习路径建议：**先用 3.1 跑通一遍，知道 labels 和 loss 长什么样；再用 TRL 或 swift 提速；出问题时回到手写版本定位。**

---

## 四、以 Qwen 系列为例的实战要点

前三节讲的是通用原理，这一节补上 Qwen 系列的具体差异——它们不是「可选知识」，用错了会直接训崩，或者训成复读机。

### 4.1 选哪个 Qwen 做起点

| 模型 | 典型用途 | 显存可行性 |
| --- | --- | --- |
| Qwen2.5-0.5B / 1.5B / 3B-Instruct | 跑通流程、验证数据和掩码 | 单卡 24GB 绰绰有余 |
| Qwen2.5-7B-Instruct | 领域微调的主力尺寸 | LoRA 单卡可行，全参要 4 卡以上 |
| Qwen2.5-14B / 32B-Instruct | 追求质量的生产模型 | 需要 ZeRO3 / FSDP |
| Qwen2.5-Coder-* | 代码任务 | 与通用版模板一致 |
| Qwen3-* | 需要长链推理的场景 | 有 thinking 模式，见 4.3 |

**尺寸选择**：数据不到 1 万条时，先拿 7B + LoRA 跑通；评估分数不够再考虑放大，别一上来就 32B 全参。

**Base 还是 Instruct**：这是 Qwen 上最容易选错的一步。

| | Qwen2.5-*-Base | Qwen2.5-*-Instruct |
| --- | --- | --- |
| 是否做过 SFT / DPO | 否 | 是 |
| ChatML 特殊 token | **没训练过** | 已充分训练 |
| 套 Instruct 模板的结果 | 梯度可能直接 NaN | 正常 |
| 数据量需求 | 大（十万级起） | 中等（千~万级） |
| 主要风险 | 模板用错直接崩 | 过拟合、原有风格漂移 |

结论：**要做格式、风格、领域行为的对齐，从 Instruct 起步；要注入大量新知识或新语言，才从 Base 起步。**

### 4.2 Qwen 的特殊 token 与三个坑

Qwen2.5 全系列共用一套特殊 token：

| token | id | 作用 |
| --- | --- | --- |
| `<\|endoftext\|>` | 151643 | 预训练序列结束标记，Qwen2.5 也常拿它当 pad |
| `<\|im_start\|>` | 151644 | 一轮对话开始 |
| `<\|im_end\|>` | 151645 | 一轮对话结束（assistant 说完就该停） |

ChatML 渲染出来是这样：

```text
<|im_start|>system
你是一个简洁的中文助手。<|im_end|>
<|im_start|>user
TCP 和 UDP 的区别？<|im_end|>
<|im_start|>assistant
TCP 可靠有连接，UDP 不可靠无连接。<|im_end|>
```

**坑一：Base 模型不能用 Instruct 的模板。**

`<|im_start|>` 和 `<|im_end|>` 在 base 的词表里**存在**，但对应的 embedding 从未被训练过。直接拿 Instruct 的 chat template 去训 base，loss 可能一开始就是 NaN 或剧烈震荡。base 做 SFT 的正确做法是纯文本拼接、用 `<|endoftext|>` 收尾。

**坑二：pad 与 eos 混用会导致「停不下来」。**

Qwen2.5 的部分模型把 `pad_token` 直接设成 `<|endoftext|>`。如果训练时没把 pad 位置的 label 设成 -100，模型会学到「输出结束符之后继续输出」；推理时又用错停止标记，就表现为无限生成。两条规则：

- 训练：pad 位置必须 `labels = -100`，且 `attention_mask = 0`；
- 推理：停止标记以模型目录下 `generation_config.json` 的 `eos_token_id` 为准，不要凭记忆写死。保险起见可以同时把 `["<|im_end|>", "<|endoftext|>"]` 设为停用词。

**坑三：EOS 被追加两次。**

Qwen2.5 的 ChatML 模板本身就以 `<|im_end|>\n` 结尾。如果再用 `add_eos_token=True` 或依赖框架自动追加，序列尾部会多一个结束标记——模型会学到「说完还要再说一个结束符」。用 `apply_chat_template(..., tokenize=True)` 直接拿结果，或者显式传 `add_eos_token=False`。

### 4.3 Qwen3 的 thinking 模式

从 Qwen3 开始，模型有「先思考再回答」的两种模式，SFT 时必须明确选一种：

```python
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=False,
    enable_thinking=False,      # 关掉思考，只学直接回答
)
```

- `enable_thinking` 默认是 `True`；设为 `False` 时，模板会在 assistant 开头预填一个空的 `` 块，让模型跳过推理；
- 单条样本也可以在 user / system 消息里写 `/think` 和 `/no_think`，模型按最近一次出现的标记决定；
- **训练数据别只给非推理样本**：只训直接回答会让推理能力退化，官方做法是「思考模式融合」，把两类数据混在一起训（常见配比约 3:1）；
- 如果用 `assistant_only_loss=True`，注意预填的空 `` 块不属于模型要生成的内容，别让它进入 loss（TRL 在这方面有过已知 bug，建议打印掩码确认）。

一句话：**Qwen2.5 只有「怎么答」，Qwen3 多了一个「要不要先想」的维度，训练数据要和推理时的开关保持一致。**

### 4.4 Qwen 的推荐超参

| 项 | LoRA | 全参 |
| --- | --- | --- |
| 学习率 | $1\times10^{-4}$ | $1\times10^{-5}$ ~ $2\times10^{-5}$ |
| epoch | 2 ~ 3 | 1 ~ 2（Instruct 起点） |
| rank / alpha | 8 ~ 32 / 32 ~ 64 | — |
| target modules | `all-linear`，或 q/k/v/o + gate/up/down | — |
| max_length | 2048 ~ 8192 | 同左 |
| 全局 batch | 32 ~ 128 | 64 ~ 256 |
| warmup | 3% ~ 5% | 3% |
| 精度 | bf16 | bf16 |
| 并行 | 单卡即可 | ZeRO3 / FSDP |

两个和 Qwen 直接相关的经验：

- **从 Instruct 起步时 epoch 要更少**。它已经在这个分布上训过，再多训两轮就是过拟合，典型信号是回答开始复读、多样性下降；
- **长上下文任务不要盲开 YaRN**。先用原生长度跑通，确认是长度瓶颈再改 RoPE 配置，否则会白白损伤短文本能力。

### 4.5 一个端到端的最小清单

1. **确认模板**（训练前必做）：

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
print(tok.apply_chat_template(
    [{"role": "user", "content": "你好"}],
    tokenize=False,
    add_generation_prompt=True,
))
```

2. **确认掩码**：用 3.1.3 的脚本打印「参与 loss 的文本」；
3. **训练**：单卡 LoRA 用 3.1.2，多卡 / 生产用 3.2.2；
4. **验证**：`swift infer` 或 transformers 直接 generate，停止标记用 `generation_config.json` 里的 `eos_token_id`；
5. **评测**：业务集 + 通用集各跑一遍，确认没退化（见 3.1.6）。

---

## 概念速查

| 概念 | 一句话 |
| --- | --- |
| SFT | 用「指令-回答」对做最大似然，让模型学会按格式回答 |
| labels | 与 input_ids 等长，不参与 loss 的位置填 -100 |
| ignore_index | `CrossEntropyLoss` 里跳过 -100 的机制，即 mask 的实现 |
| shift-by-one | 用位置 $t$ 的 logits 预测位置 $t+1$ 的 token，HF 内部自动完成 |
| chat template | 把结构化对话渲染成 token 序列的规则，训练推理必须一致 |
| packing | 多条短样本拼成长序列提高吞吐，必须做 attention 隔离 |
| replay | 混入少量预训练/通用数据，防止灾难性遗忘 |
| arrow | datasets 的列式存储格式，swift 用它做数据集缓存，多卡共享 |
| `<\|im_end\|>` | Qwen 的轮次结束标记，assistant 说完就该停 |
| thinking 模式 | Qwen3 的能力：先推理再回答，由 `enable_thinking` 控制 |
| Base vs Instruct | Base 没训过 ChatML 特殊 token，套 Instruct 模板会崩 |
| 灾难性遗忘 | 只学新任务导致原有能力退化，SFT 数据越窄越严重 |

**最容易混淆的三组**：

- **「prompt 不参与 loss」不等于「prompt 不参与前向」**——前者对，后者错，response 必须能看到 prompt；
- **shift 只做一次**——自己右移了就别再让 HF 移；
- **mask 的边界是 response 的第一个 token**，不是 user 的最后一个 token，中间差着 assistant 开头标记。

**和后续章节的衔接**：SFT 输出的模型同时扮演 PPO 里的两个角色——Actor 的初始权重，以及 Reference 模型的冻结副本。所以 SFT 阶段的数据质量会同时决定 RL 的起点高度和 KL 约束的基准线，这一章的坑会在后面被放大。详见 [04-1 PPO 训练全流程](04-1-2%20ppo.md)。