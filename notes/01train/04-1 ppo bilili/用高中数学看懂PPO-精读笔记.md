<style>
article img, figure img { max-width: 100%; height: auto; display: block; margin: 0 auto; }
figure { margin: 1.6em 0; }
figcaption { font-size: 0.88em; color: #6b6459; text-align: center; margin-top: 0.5em; }
blockquote p, blockquote { text-align: left; }
</style>

# 用高中数学看懂 PPO · 视频精读笔记

> **视频**：《大模型强化学习1 | 用高中数学看懂PPO》 ｜ **UP 主**：宾大出逃 AI_PhD ｜ **时长**：11 分 27 秒 ｜
> **BV 号**：BV13W4J6kEPL ｜ **原片**：https://www.bilibili.com/video/BV13W4J6kEPL/
>
> 本文由该视频的硬字幕与画面幻灯片整理而成，公式与术语做了补全，便于复习。
> 文中标"我"的推导与计算是整理时补上的，视频本身没有展开。

![REINFORCE → PPO：一步不跳，每一步都代入真的数](assets/img/01_intro.jpg)

---

## 目录

1. 一句话版本
2. 全片时间轴
3. 这条公式是怎么一步步长出来的
4. 把"训练大模型"翻译成一道小学题
5. 目标函数 $J(\theta)$ 到底在算什么
6. 五步推出 REINFORCE
7. 为什么算不出来：2²⁴⁶ 个答案
8. log-derivative trick：从 π 的梯度里拆出一个 π
9. 一条解答 = 一串 token：log π 到底怎么算
10. 减基线：把分数换成"比平均好多少"
11. 一批数据用好几次：重要性采样
12. clip：改够了就踩刹车
13. 放回 RLHF：InstructGPT 与 GRPO
14. 术语速查表
15. 自测题（含答案）
16. 参考资料

---

## 1. 一句话版本

**PPO = REINFORCE + 基线（降方差）+ 重要性采样（一批数据多用几次）+ clip（别改太猛）。**

口诀：

> **先求期望，再换形状；减个基线，借旧样本；比值别飘，clip 刹车。**

三个"为什么"：

| 加的东西 | 解决的问题 | 代价 |
| --- | --- | --- |
| log-derivative trick | 让"求导之后"还能写成期望，才能抽样 | 无 |
| 基线（减平均分） | 降低单次估计的方差 | 要多算一个平均值 |
| 重要性采样 | 一批数据用多次，省采样成本 | 新旧模型差太多时估计会偏 |
| clip | 防止新模型跑太远、比值失控 | 引入超参 $\varepsilon$ |

---

## 2. 全片时间轴

| 时间 | 章节（画面右上角导航） | 这节在讲什么 |
| --- | --- | --- |
| 00:00 – 00:25 | 开场 | REINFORCE → PPO，一步不跳，每一步代真数 |
| 00:25 – 01:30 | ① 例题和符号 | 长方形题、token、1024 次尝试 |
| 01:30 – 01:50 | ② 梯度 | 参数 $\theta$ 是什么，为什么要对它求梯度 |
| 01:50 – 05:03 | ③ 推导 | 五步推出 REINFORCE |
| 05:03 – 05:54 | ④ 一条解答 = 一串 token | 为什么"整条答案的概率"小到 $10^{-24}$ |
| 05:54 – 07:26 | ⑤ 基线 | 减掉平均分，梯度不变、方差变小 |
| 07:26 – 09:03 | ⑥ 一批数据用好几次 | 重要性采样 |
| 09:03 – 10:24 | ⑦ clip | 比值截断，实测 4950 → 115 |
| 10:24 – 11:27 | ⑧ 放回 RLHF | InstructGPT 的两样东西、DeepSeek 的 GRPO |

---

## 3. 这条公式是怎么一步步长出来的

![全链条与参考文献](assets/img/27_chain.jpg)

视频最后一页把四代公式摆在一起，这是全片的地图：

$$
\text{REINFORCE:}\quad \nabla_\theta J = \mathbb{E}_{y\sim \pi_\theta}\Big[ R(y)\ \nabla_\theta \log \pi_\theta(y\mid x) \Big]
$$

$$
\text{减基线:}\quad \nabla_\theta J = \mathbb{E}\Big[ (R-b)\ \nabla_\theta \log \pi_\theta \Big]
$$

$$
\text{重要性采样:}\quad L(\theta) = \mathbb{E}_{\pi_{\text{old}}}\Big[ r(\theta)\ A \Big]
$$

$$
\text{clip:}\quad L^{\text{CLIP}}(\theta) = \mathbb{E}\Big[ \min\big( r\ A,\ \mathop{\mathrm{clip}}(r,\ 1-\varepsilon,\ 1+\varepsilon)\ A \big) \Big]
$$

注意：前三行是**梯度**（要往哪走），第四行是**目标函数**（写成 loss 交给框架自动求导）。这两者在本片里是同一件事的两种写法，第 12 节会说明它们怎么对上。

---

## 4. 把"训练大模型"翻译成一道小学题

### 4.1 例题

![例题与符号](assets/img/02_example.jpg)

> 一个长方形，周长 36 厘米，长是宽的两倍，面积是多少？

心算一下：长 + 宽 = 18，宽 = 6，长 = 12，面积 = **72**。

这道题在片中的作用不是考算术，而是把它当 **"判分器"** ——模型写出答案，我们只需要知道它写得对不对。后面所有公式里的 $R(y)$，在这道题上就是"判对 = 1，判错 = 0"。

### 4.2 一一对应的翻译表

| 小学题里的东西 | 大模型里的东西 | 符号 |
| --- | --- | --- |
| 题干 | 提示词 / 输入 | $x$ |
| 学生 | 模型（策略） | $\pi_\theta$ |
| 学生的一次解题过程 | 模型采样出的一条解答 | $y$ |
| 学生写下的每个字 | token（一个词，或词的一部分） | — |
| 老师打分 | 奖励 | $R(y)$ |
| 学生的解题习惯 | 模型参数 | $\theta$ |

![参数 θ](assets/img/04_theta.jpg)

**反直觉点 1：模型不是"算"出答案，而是"抽"出答案。**
模型一个 token 一个 token 地采样，直到写完；同一道题每次写出来的话都可能不一样。所谓训练，就是调整"抽样习惯"，让好答案被抽中的概率变大。

**反直觉点 2： $J$ 不是模型自己算的，是别人打的。**
从头到尾没有对分数 $R$ 求过导。 $R$ 只要是个数就行——可以是判对错的程序，可以是 RLHF 里的打分模型，也可以是人。

![R 的三种来源](assets/img/14_r_source.jpg)

---

## 5. 目标函数 $J(\theta)$ 到底在算什么

模型在这道题上试了 1024 次，对了 920 次，正确率约 90%。

![1024 次的成绩单](assets/img/03_trials.jpg)

于是这个模型在这道题上的"成绩"就是：

$$
J(\theta) = \sum_y \pi_\theta(y\mid x)\ R(y)
$$

符号逐个看：

- $\pi_\theta(y\mid x)$：给定题目 $x$，模型写出解答 $y$ 的概率；
- $R(y)$：这条解答的分数；
- $\sum_y$：把所有可能解答加起来。

因为 $\sum_y \pi_\theta(y\mid x)$ 本身等于 1，所以 $J(\theta)$ 是一个**加权平均**：每一条解答按它被写出来的概率加权，乘以它的分数。写成一句话：

> **平均分 = $\sum$ 概率 × 分数**

### 5.1 放到这道题上

分数只有 0 和 1，于是：

$$
J = \sum_{y\ \text{对}} \pi_\theta(y\mid x)\cdot 1 \ +\ \sum_{y\ \text{错}} \pi_\theta(y\mid x)\cdot 0 \ =\ P(\text{写对}) \approx 0.9
$$

![J 就是正确率](assets/img/06_J_value.jpg)

写错的那部分乘 0 全没了，剩下的就是"所有正确解答的概率之和"，也就是正确率 0.9。**这就是为什么说强化学习的目标函数很朴素：它就是想把这个平均数推高。**

### 5.2 怎么改？靠梯度

参数有成千上万个，瞎调肯定不行。视频里给的定义很朴素：**先只看一个参数，把它调大一点点，看 $J$ 跟着变了多少。两个变化量一除，就是导数，也就是斜率。**

![梯度的数值定义](assets/img/05b_gradient.jpg)

$$
\frac{\partial J}{\partial \theta_1} \approx \frac{J(\theta_1 + 0.001) - J(\theta_1)}{0.001}
$$

这就是高中里的"导数 = 变化率"：横轴是某个参数，纵轴是目标函数 $J$，曲线在某点的斜率就是梯度分量。

| 斜率 | 含义 | 该往哪走 |
| --- | --- | --- |
| $\gt\ 0$ | 调大这个参数， $J$ 会变大 | 继续调大 |
| $\lt\ 0$ | 调大这个参数， $J$ 会变小 | 反向调小 |
| $\approx 0$ | 到了平顶或山谷 | 停 |

**反直觉点 3：梯度不是"往最高处跳"，只是"指出上坡方向"。** 走多远由学习率决定，这也是后面 PPO 要用 clip 限制每步幅度的原因。

---

## 6. 五步推出 REINFORCE

### 第一步：把"平均分"写成求和

![第一步](assets/img/05_step1.jpg)

$$
J(\theta) = \sum_y \pi_\theta(y\mid x)\ R(y)
$$

### 第二步：两边对 $\theta$ 求导

![第二步](assets/img/07_step2.jpg)

$$
\nabla_\theta J = \sum_y \nabla_\theta \Big[ \pi_\theta(y\mid x)\ R(y) \Big]
$$

这里用了一条高中知识：**先加再求导 = 先求导再加**（求导是线性的），所以梯度符号可以搬进求和号里面。 $R(y)$ 不含 $\theta$，是常数，原样保留。

于是：

$$
\nabla_\theta J = \sum_y R(y)\ \nabla_\theta \pi_\theta(y\mid x)
$$

到这里就卡住了。下一节说卡在哪。

---

## 7. 为什么算不出来：2²⁴⁶ 个答案

### 7.1 问题一：要枚举所有 $y$

上式要对**所有可能的解答**求和。一条解答有 246 个 token，每个 token 的候选可能是几万个，全部组合是天文数字，根本列不完。

### 7.2 问题二：即使只算一条，概率也极小

![为什么算不出来](assets/img/08_why_hard.jpg)

> 就拿模型写的一条正确解答来说：一共 246 个 token，模型写出它的概率，还不到 $10^{-24}$。

**手算验证一下**（这是我自己反推的，视频只给了结论）：若整条概率 $p^{246}\approx 10^{-24}$，则平均每个 token 的正确率

$$
p \approx (10^{-24})^{1/246} = 10^{-24/246} \approx 10^{-0.0976} \approx 0.80
$$

也就是说，每一步有 80% 的概率写对，连乘 246 次之后，整条正确的概率就只剩 $0.8^{246}\approx 1.5\times10^{-24}$。**每一步都不算离谱，连起来就小到看不见。** 这就是为什么不能直接算，必须抽样。

### 7.3 唯一能抽样的形状

![期望 = 抽样平均](assets/img/09_expectation.jpg)

$$
\sum_y \pi_\theta(y\mid x)\ [\cdots] \ =\ \mathbb{E}_{y\sim\pi_\theta}[\cdots] \ \approx\ \frac{1}{N}\sum_{i=1}^{N}[\cdots]
$$

- 左边：概率 × 某个量，再加起来 —— 这叫**期望**，也就是平均值；
- 右边：抽 $N$ 条，每条算一次，再取平均 —— 这叫**蒙特卡洛估计**。

于是有了判据：

> **只要式子是"π 乘上某个量，再全部加起来"的形状，就能靠抽样来估。**

### 7.4 但手上的式子不是这个形状

![手上的式子](assets/img/10_grad_problem.jpg)

$$
\nabla_\theta J = \sum_y R(y)\ \boldsymbol{\nabla_\theta \pi_\theta(y\mid x)}
$$

乘的是 **π 的梯度**，不是 π 本身。所以要想办法，从 π 的梯度里"拆出"一个 π 来。

---

## 8. log-derivative trick：从 π 的梯度里拆出一个 π

### 8.1 乘一个 π，再除一个 π

![第三步](assets/img/11_log_trick.jpg)

$$
\nabla_\theta \pi_\theta = \pi_\theta \cdot \frac{\nabla_\theta \pi_\theta}{\pi_\theta}
$$

乘完再除，等于什么都没变。

### 8.2 认出后面那坨就是"对 log 求导"

由链式法则：

$$
\nabla_\theta \log \pi_\theta = \frac{1}{\pi_\theta}\nabla_\theta \pi_\theta = \frac{\nabla_\theta \pi_\theta}{\pi_\theta}
$$

代回去：

$$
\boxed{\ \nabla_\theta \pi_\theta \ =\ \pi_\theta\ \nabla_\theta \log \pi_\theta\ }
$$

> **π 的梯度 = π 乘上 log π 的梯度。**

这就是 **log-derivative trick**（对数求导技巧）。它把"不可抽样的梯度"变成了"π 乘上某个量"，形状对上了。

口诀：**"乘 π 除 π，换出 log。"**

---

### 8.3 第四步：代回第二步

![第四步](assets/img/12_step4.jpg)

$$
\nabla_\theta J = \sum_y \pi_\theta(y\mid x)\ R(y)\ \nabla_\theta \log \pi_\theta(y\mid x)
$$

求和号里又出现了"概率 π 乘上某个量"，正是期望的形状。

### 8.4 第五步：用抽样估计

![第五步](assets/img/13_step5.jpg)

$$
\nabla_\theta J \ =\ \mathbb{E}_{y\sim\pi_\theta}\Big[ R(y)\ \nabla_\theta \log \pi_\theta(y\mid x) \Big]
\ \approx\ \frac{1}{N}\sum_{i=1}^{N} R(y_i)\ \nabla_\theta \log \pi_\theta(y_i\mid x)
$$

**这就是 REINFORCE（Williams, 1992）。** 操作流程：

1. 用当前模型抽 $N$ 条解答；
2. 每条判个分 $R(y_i)$；
3. 把"分数 × 这条解答的 log 概率的梯度"取平均；
4. 沿这个方向更新参数。

### 8.5 写成代码就是这个 loss

![loss](assets/img/15_loss.jpg)

$$
\mathcal{L}(\theta) = -\frac{1}{N}\sum_{i=1}^{N} R(y_i)\ \log \pi_\theta(y_i\mid x)
$$

逐符号拆解：

| 符号 | 含义 | 说明 |
| --- | --- | --- |
| $R(y_i)$ | 第 $i$ 条的分数 | **当常数用，不回传梯度** |
| $\log \pi_\theta(y_i\mid x)$ | 这条解答的 log 概率 | 可导，梯度由框架算 |
| 前面的负号 | 把"最大化"变成"最小化" | 优化器只会往下走 |
| $\frac{1}{N}\sum$ | 取平均 | 减小单次噪声 |

对它求导，负负得正，正好得到上面那个梯度。

**反直觉点 4：REINFORCE 不惩罚错答案，只奖励对答案。**
这道题上 $R$ 只有 0 和 1，错答案乘 0，梯度贡献直接归零。也就是说，这条 loss 只做一件事：**把写对的解答的 log 概率推高**。它不会主动去压低错答案——错答案只是"没被奖励"而已。想让模型远离错误答案，靠的是"相对概率被挤下去"，而不是直接惩罚。

### 8.6 手算一遍：真的抽 8 条

视频里真的让模型抽了 8 条：**7 条写对（72），1 条写错（162）**。

![真的抽了 8 条](assets/img/13b_samples8.jpg)

代进第五步的式子（ $N=8$）：

$$
\nabla_\theta J \approx \frac{1}{8}\sum_{i=1}^{8} R(y_i)\ \nabla_\theta \log \pi_\theta(y_i\mid x)
= \frac{1}{8}\Big( \underbrace{\nabla\log\pi_1 + \cdots + \nabla\log\pi_7}_{7\ \text{条对的},\ R=1} \Big) + \frac{1}{8}\cdot 0
$$

- 写错的那条 $R=0$，**整项消失**；
- 剩下 7 条，每条都把自己的 log 概率往上推，**力度都是 $1/8$**。

一句话：**"写对的解答，让它以后更容易被写出来。"**

---

## 9. 一条解答 = 一串 token：log π 到底怎么算

### 9.1 整条概率是连乘

模型是一个 token 一个 token 写出来的，所以整条解答的概率等于每个 token 概率的连乘：

$$
\pi_\theta(y\mid x) = \prod_{t=1}^{T} \pi_\theta(y_t \mid x,\ y_{\lt t})
$$

比如那条写对的解答，前三个 token 的概率分别是 0.089、0.732、0.846，一直乘到第 246 个。

### 9.2 取 log，连乘变连加

$$
\log \pi_\theta(y\mid x) = \sum_{t=1}^{T} \log \pi_\theta(y_t \mid x,\ y_{\lt t})
$$

高中学过：**乘积的 log，等于各自 log 的和。** 这一步是 PPO 一切实现的基础——不然 246 个数连乘会直接下溢成 0。

### 9.3 手算

$$
\ln 0.089 \approx -2.41,\qquad \ln 0.732 \approx -0.31
$$

把 246 项全加起来，得到 $\log\pi \approx -56.2$。

**顺手验算一下**：平均每个 token 的 log 概率是 $-56.2 / 246 \approx -0.23$，还原成概率 $e^{-0.23}\approx 0.80$——正好对上第 7 节反推出来的"平均每步 80% 写对"。

### 9.4 梯度的含义

$$
\nabla_\theta \log \pi_\theta(y\mid x) = \sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(y_t \mid x,\ y_{\lt t})
$$

**推一整条解答，就是把 246 个 token 每个都往上推一点**（按这条解答的分数加权）。反过来，跑前向时每个 token 的 log 概率都要保存下来，正是为了这一步反传。

### 9.5 这里埋着 REINFORCE 的三个弱点

| 弱点 | 表现 | 后文怎么补 |
| --- | --- | --- |
| 分数太粗 | 一个分数落到 246 个 token 上，**到底哪一步最关键，它分不清** | 用基线 / 优势给每个 token 加权 |
| 只学对的 | 写错的那条 $R=0$ 直接消失，模型只学到"多写对的"，没人告诉它"别写错的" | 减掉平均分后，错的会被压下去 |
| 噪声大 | 90% 的时候本来就写对，每次往刚抽到的那几条上推，方向很随机 | 基线降方差 |

---

## 10. 减基线：把分数换成"比平均好多少"

### 10.1 想减，但必须先证明不影响梯度

![基线要证明的东西](assets/img/16_baseline_goal.jpg)

> 可凭什么能减？减掉的这一项，平均下来必须是零，不然梯度就变了。

要证明的目标：常数 $b$ 乘上 log 概率的梯度，期望为 0。

### 10.2 证明（三行）

$$
\mathbb{E}_{y\sim\pi_\theta}\big[ b\ \nabla_\theta \log \pi_\theta(y\mid x) \big]
= b\sum_y \pi_\theta \cdot \frac{\nabla_\theta \pi_\theta}{\pi_\theta}
= b\sum_y \nabla_\theta \pi_\theta
= b\ \nabla_\theta \underbrace{\sum_y \pi_\theta(y\mid x)}_{=\ 1}
= b\ \nabla_\theta 1 = 0
$$

关键一步：**所有概率加起来恒等于 1**，它是常数，求导为 0。所以减去任何常数，都只是"减去一个梯度为零的东西"，平均梯度不变。

### 10.3 于是有了 advantage

![减基线后的梯度](assets/img/17_baseline.jpg)

$$
\nabla_\theta J = \mathbb{E}\Big[ (R-b)\ \nabla_\theta \log \pi_\theta \Big]
$$

![advantage](assets/img/18_advantage.jpg)

$$
A = R - b
$$

$A$ 叫 **advantage（优势）**，中文也译作"优势函数"，衡量的是：

> **这条解答比平均水平好多少。**

### 10.4 为什么这样更好

| | 用 $R$ | 用 $A=R-b$ |
| --- | --- | --- |
| 梯度平均值 | 不变 | 不变（已证明） |
| 单次估计的方差 | 大 | 小 |
| 直观含义 | "这条得了 8 分" | "这条比平均高 2 分" |

类比：考了 80 分，光看 80 不知道该高兴还是难过；知道"班级平均 60 分"，才知道自己高 20 分。**基线就是那个"班级平均分"。**

口诀：**"减均值不偏，方差变小。"**

### 10.5 代进那 8 条看看

仍用第 8.6 节那 8 条样本，取基线 $b = 0.9$（当前平均分）：

| 样本 | $R$ | $A = R - b$ | 效果 |
| --- | --- | --- | --- |
| 7 条写对 | 1 | $1 - 0.9 = +0.1$ | 往上推一点 |
| 1 条写错（162） | 0 | $0 - 0.9 = \mathbf{-0.9}$ | **被狠狠往下压** |

关键变化：**写错的那条不再是"什么都没发生"，而是被明确压下去**——这正是 REINFORCE 缺的那一半。

视频里还给了实测数据：

| 指标 | 不减基线 | 减掉平均分 |
| --- | --- | --- |
| 抽 8 条时梯度方向估反的比例 | 40.5% | **29.7%** |
| 要达到同样精度需要抽多少条 | 约 56 条 | **8 条** |

也就是说，**同样的采样成本下，减基线相当于把有效样本量提了 7 倍**。

---

## 11. 一批数据用好几次：重要性采样

### 11.1 痛点

REINFORCE 是 **on-policy** 的：采样用的模型 = 正在更新的模型，更新一步，旧样本就"过期"了，只能扔掉重新采样。大模型采样极贵，这太浪费。

> 能不能一批数据，反复用好几次？

### 11.2 三步推导

![重要性采样](assets/img/19_importance.jpg)

**第一步**：把新模型下的平均写开

$$
\mathbb{E}_{y\sim\pi_\theta}\big[f(y)\big] = \sum_y \pi_\theta(y)\ f(y)
$$

**第二步**：乘一个 $\pi_{\text{old}}$，再除一个 $\pi_{\text{old}}$

$$
= \sum_y \pi_{\text{old}}(y)\cdot \frac{\pi_\theta(y)}{\pi_{\text{old}}(y)}\ f(y)
$$

**第三步**：认出这又是个期望，只不过概率换成了旧模型的

$$
= \mathbb{E}_{y\sim\pi_{\text{old}}}\left[ \frac{\pi_\theta(y)}{\pi_{\text{old}}(y)}\ f(y) \right]
$$

一句话：**用旧样本算平均，每条乘上一个"新概率 ÷ 旧概率"的比值。**

### 11.3 把 f 换成优势 A

![PPO 目标的前身](assets/img/20_ppo_objective.jpg)

$$
L(\theta) = \mathbb{E}_{\pi_{\text{old}}}\big[\ r(\theta)\ A \ \big],
\qquad r(\theta) = \frac{\pi_\theta(y\mid x)}{\pi_{\text{old}}(y\mid x)}
$$

画面上的话："比值乘以优势，再取平均。"

### 11.4 它和 REINFORCE 是什么关系

![PPO 就是减了基线的 REINFORCE](assets/img/21_ppo_is_reinforce.jpg)

对 $r(\theta)$ 求梯度：分母 $\pi_{\text{old}}$ 是固定的常数，所以

$$
\nabla_\theta r(\theta) = \frac{\nabla_\theta \pi_\theta}{\pi_{\text{old}}}
$$

当 $\pi_{\text{old}} = \pi_\theta$（也就是**第一步更新**，新旧模型还是同一个）时：

$$
\nabla_\theta r = \frac{\nabla_\theta \pi_\theta}{\pi_\theta} = \nabla_\theta \log \pi_\theta
$$

于是目标函数的梯度退化成 $\mathbb{E}\big[(R-b)\nabla_\theta\log\pi\big]$，**正好是减了基线的 REINFORCE**。

> **第一步更新：PPO = 减了基线的 REINFORCE。** 后面几步，比值负责修正新旧模型的差别。

### 11.5 数值感受一下

| $\pi_{\text{old}}$ | $\pi_\theta$ | 比值 $r$ | 含义 |
| --- | --- | --- | --- |
| 0.10 | 0.10 | 1.0 | 还没更新，比值恒为 1 |
| 0.10 | 0.05 | 0.5 | 新模型更不倾向这条 |
| 0.10 | 0.20 | 2.0 | 新模型更倾向这条，样本被"放大"2 倍 |
| 0.10 | 0.0005 | 0.005 | 新模型几乎不写这条，权重被压到接近 0 |

**反直觉点 5：比值不是"进步了多少"，而是"这条样本现在还算不算数"。**
它是在给旧样本重新加权：新模型更认可的就放大，不认可的就压小。

---

## 12. clip：改够了就踩刹车

### 12.1 比值太大很危险

![同一批数据用得越多，比值越极端](assets/img/23b_ratio_axis.jpg)

同一批数据用得越多，新模型离旧模型越远，比值就越极端。原因很直接：这些样本是按旧模型采的，它们代表不了新模型看到的世界；比值一旦失控，一次更新就可能把模型带偏。

### 12.2 PPO 的办法

![CLIP 目标](assets/img/22_clip.jpg)

$$
L^{\text{CLIP}}(\theta) = \mathbb{E}\Big[ \min\big( r\ A,\ \mathop{\mathrm{clip}}(r,\ 1-\varepsilon,\ 1+\varepsilon)\ A \big) \Big]
$$

论文例子 $\varepsilon = 0.2$，于是 $r$ 只在 $[0.8,\ 1.2]$ 之间算数。

逐项拆：

| 部分 | 作用 |
| --- | --- |
| $r\ A$ | 原来的重要性采样目标 |
| $\mathop{\mathrm{clip}}(r,1-\varepsilon,1+\varepsilon)$ | 把比值截断在区间内 |
| $\min(\cdot,\cdot)$ | 在"原值"和"截断值"之间取小 |

### 12.3 为什么用 min：只截"过度"的那个方向

分两种情况看，这是理解 clip 的关键：

**当 $A\gt 0$（这条答案比平均好）**

- $r$ 涨到 $1+\varepsilon$ 以上： $\mathop{\mathrm{clip}}$ 把 $r$ 压回 $1+\varepsilon$，再乘 $A$ 就比 $rA$ 小， $\min$ 取到**截断值** → 不再继续加码；
- $r$ 掉到 $1-\varepsilon$ 以下： $\mathop{\mathrm{clip}}$ 把 $r$ 抬到 $1-\varepsilon$，乘 $A$ 后**比 $rA$ 大**， $\min$ 取到**原值** $rA$ → 照常算，不额外惩罚。

**当 $A\lt 0$（这条答案比平均差）**

- $r$ 掉到 $1-\varepsilon$ 以下：截断值乘 $A$ 变小， $\min$ 取**截断值** → 不再继续加码；
- $r$ 涨到 $1+\varepsilon$ 以上：原值乘 $A$ 更小， $\min$ 取**原值** → 照常算。

一句话总结（原片原话）：

> **clip 只在"已经改够了"的时候踩刹车。改错了方向，它不拦着你改回来。**

![clip 的直觉](assets/img/24_clip_intuition.jpg)

### 12.4 实测对照

![clip 前后对比](assets/img/23_clip_result.jpg)

实验条件：Qwen2.5-0.5B-Instruct，同一道题的 16 条解答，同一批数据，Adam 更新 10 步，学习率 $5\times10^{-6}$。

| 指标 | 不 clip | 加 clip |
| --- | --- | --- |
| 最大的比值 | **4950** | **115** |
| 新旧模型的 KL 散度 | 2.54 | 0.23 |
| 跑出 $[0.8, 1.2]$ 的 token 占比 | 18.8% | 12.2% |

**怎么读这张表：**

- 最大比值从 4950 降到 115 —— 失控被摁住了，但仍远大于 1.2，说明**clip 不是把比值锁死**；
- KL 从 2.54 降到 0.23 —— 新模型离旧模型更近，训练更稳；
- 跑出范围的 token 仍有 12.2% —— 这些 token 只是**不再贡献推力**，不是被删掉。

**反直觉点 6：clip 不是"把比值锁在 [0.8,1.2]"那么简单。**
它只是让跑出范围的 token 不再贡献推力，模型本身仍可以继续变化。真正决定方向的是 $A$，clip 只负责"别贪多"。

---

## 13. 放回 RLHF：InstructGPT 与 GRPO

### 13.1 InstructGPT 的 PPO：多了两样

![InstructGPT 的两样东西](assets/img/25_instructgpt.jpg)

**第一样：价值网络当基线**

$$
b_t = V_\psi(x,\ y_{\lt t})
$$

看着写了一半的解答，预测"最终能拿几分"，当作每个 token 的基线。这样基线不再是全局常数，而是**每个位置一个预测值**，方差压得更低。

**第二样：KL 惩罚改分数**

$$
R = r_\phi(x,y) - \beta \log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}
$$

- $r_\phi$：打分模型给的分；
- $\pi_{\text{ref}}$：训练前的模型（reference）；
- $\beta$：扣多少。

在分数里扣掉一项：**新模型离训练前的模型越远，扣得越多**，免得它去钻打分模型的空子（reward hacking）。

### 13.2 DeepSeek 的 GRPO：不要价值网络

![GRPO](assets/img/26_grpo.jpg)

$$
A_i = \frac{R_i - \mathop{\mathrm{mean}}(R_1,\dots,R_G)}{\mathop{\mathrm{std}}(R_1,\dots,R_G)}
$$

每题抽一组（ $G$ 条）解答，**用组内平均分当基线，再除以标准差**。省掉了价值网络，同时自带归一化。

### 13.3 三代方案对比

| 方案 | 基线 $b$ 从哪来 | 需要价值网络 | 典型用途 |
| --- | --- | --- | --- |
| REINFORCE | 没有（或常数） | 否 | 教学、小规模 |
| PPO（InstructGPT） | 价值网络 $V_\psi$ 逐步预测 | **是** | RLHF 对齐 |
| GRPO（DeepSeek） | 组内平均分 $\mathop{\mathrm{mean}}(R)$ | 否 | 推理类任务 |

**共性一句话：三个算法要解决的其实是同一个问题——"基线怎么给"。**

---

## 14. 术语速查表

| 术语 | 英文 | 一句话解释 |
| --- | --- | --- |
| 策略 | policy $\pi_\theta$ | 模型本身：给定输入，输出每条答案的概率 |
| token | token | 一个词或词的一部分，采样和打分的最小单位 |
| 轨迹 / 解答 | trajectory / response $y$ | 模型采样出来的一整条答案 |
| 奖励 | reward $R$ | 这条答案的分数，只要是个数就行 |
| 基线 | baseline $b$ | 用来相减的参照值，常见取平均分 |
| 优势 | advantage $A=R-b$ | 这条答案比平均好多少 |
| 比值 | ratio $r=\pi_\theta/\pi_{\text{old}}$ | 旧样本在新模型下的权重 |
| 重要性采样 | importance sampling | 用旧分布的样本估新分布的期望 |
| on-policy | — | 采样模型 = 正在训练的模型 |
| off-policy | — | 用别的（旧的）样本训练 |
| KL 散度 | KL divergence | 衡量两个分布差多远 |
| 截断 | clip | 把数值限制在区间内 |
| 奖励作弊 | reward hacking | 模型钻打分器的漏洞，分数虚高 |

---

## 15. 自测题（含答案）

**Q1.** 为什么 $J(\theta)=\sum_y \pi_\theta(y\mid x)R(y)$ 可以理解成"平均分"？

<details><summary>答案</summary>

因为 $\sum_y \pi_\theta(y\mid x)=1$，所有概率加起来是 1，所以这是一个**加权平均**：每条解答按被写出的概率加权、乘以它的分数。分数取 1/0 时， $J$ 就退化成"正确率"。

</details>

**Q2.** log-derivative trick 解决了什么卡点？

<details><summary>答案</summary>

第二步求导后得到 $\sum_y R(y)\nabla_\theta \pi_\theta$，乘的是 **π 的梯度**，不是 π 本身，形状不是"概率 × 某个量"，没法用抽样估计。用 $\nabla_\theta\pi_\theta=\pi_\theta\nabla_\theta\log\pi_\theta$ 把 π 拆出来后，式子才重新变成期望的形状。

</details>

**Q3.** 减掉基线为什么不改变梯度？

<details><summary>答案</summary>

因为 $\mathbb{E}[b\nabla\log\pi]=b\sum_y\pi_\theta\cdot\frac{\nabla\pi_\theta}{\pi_\theta}=b\nabla_\theta\sum_y\pi_\theta=b\nabla_\theta 1=0$。概率和恒为 1，常数求导为 0，所以减掉的那项期望是 0。

</details>

**Q4.** 为什么说"第一次更新时 PPO 就等于减了基线的 REINFORCE"？

<details><summary>答案</summary>

第一次更新时 $\pi_{\text{old}}=\pi_\theta$，此时 $\nabla_\theta r=\nabla_\theta\pi_\theta/\pi_{\text{old}}=\nabla_\theta\pi_\theta/\pi_\theta=\nabla_\theta\log\pi_\theta$，目标函数的梯度退化成正宗的 REINFORCE 形式。之后新旧模型分开，靠比值 $r$ 修正。

</details>

**Q5.**（陷阱）clip 是不是把比值锁死在 $[1-\varepsilon,1+\varepsilon]$ 里？

<details><summary>答案</summary>

**不是。** clip 只是让跑出范围的 token **不再贡献推力**，模型本身仍可继续变化。实测里加了 clip 后最大比值仍有 115，远大于 1.2，正说明这一点。

</details>

**Q6.**（陷阱）REINFORCE 会惩罚错误答案吗？

<details><summary>答案</summary>

**不会直接惩罚。** loss 是 $-\frac1N\sum R\log\pi$，错答案 $R=0$，整项为 0，梯度贡献为零。它只是把正确答案的 log 概率往上推，错误答案的相对概率被动下降。

</details>

**Q7.** 计算题：某 token 在旧模型下概率 0.1，在新模型下 0.25，比值是多少？若 $A=+2$、 $\varepsilon=0.2$，clip 后的这一项是多少？

<details><summary>答案</summary>

$r=0.25/0.1=2.5$。 $\mathop{\mathrm{clip}}(2.5,0.8,1.2)=1.2$。因为 $A\gt 0$， $\min(2.5\times2,\ 1.2\times2)=\min(5,\ 2.4)=2.4$。也就是说，这条样本只按 1.2 的权重算，不再是 2.5。

</details>

---

## 16. 参考资料

视频画面给出的文献清单：

- Williams, R. J. (1992). *Simple statistical gradient-following algorithms for connectionist reinforcement learning.* —— REINFORCE 原文
- Sutton & Barto (2018). *Reinforcement Learning: An Introduction*, 第 13 章 —— 策略梯度
- Schulman et al. (2017). *Proximal Policy Optimization Algorithms.* —— PPO 原文
- Ouyang et al. (2022). *Training language models to follow instructions with human feedback.* —— InstructGPT
- Shao et al. (2024). *DeepSeekMath.* —— GRPO

片中实测：Qwen2.5-0.5B-Instruct 做这道题的 1024 条解答，代码见视频简介（README）。

---

## 附：全片字幕

由视频自带硬字幕逐条识别整理（89 条，含时间戳），见：

- [transcript.md](transcript.md) —— Markdown 版
- [transcript.html](transcript.html) —— 同目录 HTML 版
