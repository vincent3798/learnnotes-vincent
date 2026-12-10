# PPO 训练全流程与核心原理解析

## 一、核心思想与模型角色

PPO（Proximal Policy Optimization，近端策略优化）的核心思路是**“小步快跑”**：先让智能体与环境交互收集一批经验数据，然后在这批数据上反复进行多轮（Epochs）小批量更新；更新时通过“裁剪（Clip）”机制强制限制新旧策略的变化幅度，防止模型训崩。

### 1.1、四个核心模型（RLHF 架构）

在大语言模型对齐（RLHF）中，PPO 通常需要协同运行 4 个模型：

- **Actor（策略模型，需更新）**：负责根据上文生成回复 Token，并根据优势信号优化生成策略。
- **Reference（参考模型，全程冻结）**：保留原始 SFT 模型的输出分布，通过计算与 Actor 的 KL 散度，防止模型为了刷高分而丧失原有语言能力。
- **Reward Model（奖励模型，全程冻结）**：在整句回复生成完毕后，对完整文本给出一个全局总分 $R\_{RM}$ 。
- **Critic（价值模型，需更新）**：预测每个 Token 位置的预期总回报 $V(s\_t)$ ，作为基准线（Baseline）辅助计算优势函数 $A\_t$ 。

---

## 二、PPO 完整计算与训练流程

### 2.1、阶段一：四模型初始化与状态设定

在训练启动前加载 4 个模型，并设定初始冻结状态以解决 Critic 冷启动问题：

1. **Actor（策略模型）**：加载 SFT 模型权重。若配置了冷冻/热身步数（如前 50 步），**初始设为冻结状态（`requires_grad = False`）**。
2. **Reference（参考模型）**：加载 SFT 模型权重，**全程冻结**（初始权重与 Actor 完全相同）。
3. **Reward Model（奖励模型）**：加载训练好的 RM 权重，**全程冻结**。
4. **Critic（价值模型）**：**直接复制 Reward Model 的权重**作为底座，将输出头替换为输出维度为 `1` 的线性层（`v_head`），**全程开启梯度更新**。

---

### 2.2、阶段二：Rollout 经验采样（收集 128 条独立轨迹）

每个训练迭代 Step 都会先执行一次采样（以 `rollout_batch_size = 128` 为例）：

1. **生成回复**：从数据集中抽取 **128 个不同 Prompt**，由 Actor 为每个问题**各自生成 1 条完整回复**（共 128 条 `Prompt + Response` 轨迹，注意：不是单题采样 128 次）。
2. **前向传播记录基准值（无梯度计算）**：
   - **概率计算**：
     - **冷冻期（Actor 冻结）**：Actor 与 Reference 权重完全一致，输出概率严格相等（ $\log \pi\_{\theta\_{old}} \equiv \log \pi\_{ref}$ ），**KL 散度严格为 0**（工程上可跳过 Reference 前向传播以节省算力）。
     - **解冻期（Actor 参与更新）**：分别跑 Actor 和 Reference 前向传播，记录每个生成 Token 的旧对数概率 $\log \pi\_{\theta\_{old}}(a\_t \mid s\_t)$ 和参考对数概率 $\log \pi\_{ref}(a\_t \mid s\_t)$ 。
   - **Reward Model 打分**：对每条轨迹的**最后一个 Token（EOS 结束符）** 给出整句总分 $R\_{RM}$ 。
   - **Critic 初始估值**：对整条轨迹做前向传播，记录每个 Token 位置的初始价值预测 $V\_{old}(s\_t)$ 。

---

### 2.3、阶段三：单 Token KL 估算与 GAE 价值倒推

拿到采样数据后，组装每步奖励并将句尾总分逐层向前传导：

1. **组装即时奖励 $r\_t$**：
   - 利用蒙特卡洛单样本无偏估计，用实际采样的那个 Token 的对数概率差估算 KL 惩罚（工程上常使用防负数的 K3 近似；注：在冷冻期由于权重一致， $kl\_t \equiv 0$ ）：

$$
kl_t = \log \pi_{\theta_{old}}(a_t \mid s_t) - \log \pi_{ref}(a_t \mid s_t)
$$

   - **中间 Token（ $t < T$ ）**：仅有 KL 惩罚，即 $r\_t = -\beta \cdot kl\_t$ （**冷冻期严格为 `0`**）。
   - **最后一个 Token（ $t = T$ ）**：加上 RM 整句总分，即 $r\_T = R\_{RM} - \beta \cdot kl\_T$ （**冷冻期直接等于 $R\_{RM}$**）。

2. **从句尾向句首逆序倒推（GAE 计算）**：
   - 设定边界条件 $V\_{old}(s\_{T+1}) = 0$ ， $A\_{T+1} = 0$ ，从最后一个 Token $T$ 往前循环至第 1 个 Token（`for t in reversed(range(T))`）：
   - **单步惊喜/败笔（TD Error）**：

$$
\delta_t = r_t + \gamma V_{old}(s_{t+1}) - V_{old}(s_t)
$$

   - **累积优势函数（GAE Advantage）**（工程细节：拿到整批轨迹的 $A\_t$ 后，通常会在有效 Response Token 维度上做一次白化归一化 `(A - A.mean()) / (A.std() + 1e-8)` 以稳定梯度）：

$$
A_t = \delta_t + (\gamma \lambda) A_{t+1}
$$

   - **目标回报（Target Return）**（作为 Critic 本轮学习拟合的标准答案）：

$$
R_t = A_t + V_{old}(s_t)
$$

---

### 2.4、阶段四：分阶段小批量更新（Actor 冷冻期 vs 解冻协同期）

将 128 条轨迹打乱切分为多个逻辑更新批次（`mini_batch = 32`），并在显存受限时进一步切分为微批次（`micro_batch = 4`）通过梯度累积更新，循环训练 `ppo_epochs`（如 2~4）轮：

1. **Actor 冷冻期（`global_step < warmup_steps`，只练 Critic 建基准）**：
   - **跳过 Actor**：Actor 保持静止，不计算策略损失，避免早期不准确的 Critic 梯度把 Actor 带偏。
   - **单独更新 Critic**：让 Critic 重新前向传播预测最新价值 $V\_\phi(s\_t)$ ，通过带截断的均方误差损失（Clipped MSE Loss）逼近目标回报 $R\_t$ ，在大量不同结局的轨迹中**回归出每个状态前缀的“平均预期得分”（Baseline）**：

$$
\mathcal{L}_{Critic} = \frac{1}{2} \mathbb{E}_t \left[ \max\left((V_\phi(s_t) - R_t)^2, \left(\text{clip}(V_\phi(s_t), V_{old}(s_t)-\epsilon, V_{old}(s_t)+\epsilon) - R_t\right)^2\right) \right]
$$

2. **Actor 解冻期（`global_step >= warmup_steps`，双模型协同训练）**：
   - 解冻 Actor（`requires_grad = True`），此时 Critic 已经具备识别状态平均预期（Baseline）的能力。
   - **更新 Actor（PPO-Clip Loss）**：重新前向传播计算新旧策略概率比值 $r\_t(\theta) = \frac{\pi\_\theta(a\_t \mid s\_t)}{\pi\_{\theta\_{old}}(a\_t \mid s\_t)} = \exp(\log \pi\_\theta - \log \pi\_{\theta\_{old}})$ ，限制更新幅度在 $[1-\epsilon, 1+\epsilon]$ 内，结合优势 $A\_t$ 更新策略（详细 Token 级梯度机制见 **3.3 节**）：

$$
\mathcal{L}_{Actor} = -\mathbb{E}_t \left[ \min\left(r_t(\theta) A_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) A_t\right) \right]
$$

   - **同步更新 Critic**：继续按 $\mathcal{L}\_{Critic}$ 更新，使 Critic 的平均预期基准紧跟 Actor 演进后的新输出分布。

---

### 2.5、阶段五：丢弃旧经验，循环迭代

当这 128 条轨迹跑完设定的 `ppo_epochs` 后，**全部清空丢弃**（PPO 属于 On-policy 算法，旧策略采样的数据不可跨轮复用），回到**阶段二**重新用最新策略采样下一批 128 条轨迹，周而复始直至收敛。

---

## 三、核心机制补充说明

### 3.1、GAE 到底是怎么计算的？

在强化学习中，评估第 $t$ 步选的 Token 好不好，有两种极端做法：

- **只看眼前 1 步（TD(0)）**： $\delta\_t = r\_t + \gamma V(s\_{t+1}) - V(s\_t)$ 。方差小（只涉及相邻两步），但如果 Critic 还没练准，误差很大（高偏差）。
- **直接看整句最终结局（蒙特卡洛 MC）**：直接用句尾总分减去当前估值 $R\_{RM} - V(s\_t)$ 。绝对真实（无偏差），但中间受几十上百个 Token 的随机采样影响，方差极大。

**GAE 的核心思想是把“1 步惊喜、2 步惊喜、直到句尾的总惊喜”按系数 $\lambda$ 做指数加权平均**，化简为逆序递推公式：

1. **算单步惊喜（TD Error）**： $\delta\_t = r\_t + \gamma V\_{old}(s\_{t+1}) - V\_{old}(s\_t)$
2. **算累积优势（GAE Advantage）**： $A\_t = \delta\_t + (\gamma \lambda) A\_{t+1}$ （大模型 RLHF 中通常取 $\gamma = 1.0$ ， $\lambda = 0.95$ ）
3. **算 Critic 学习目标（Target Return）**： $R\_t = A\_t + V\_{old}(s\_t)$

#### 手算示例（3 个 Token 的句子）

假设处于**冷冻期**（KL 惩罚为 0，即 $r\_1=0, r\_2=0$ ），句尾总分 $R\_{RM} = 10$ （即 $r\_3 = 10$ ），超参数 $\gamma = 1, \lambda = 0.95$ 。Critic 初始估值偏低，分别猜了： $V\_1 = 2, V\_2 = 3, V\_3 = 4$ 。

从句尾 $t=3$ 开始往回倒推：

- **第 3 步（句尾 $t=3$ ）**：
  - $\delta\_3 = r\_3 + 0 - V\_3 = 10 - 4 = \mathbf{+6}$ （实际拿 10 分，比猜的 4 分高出 6 分大惊喜）
  - $A\_3 = \delta\_3 + 0 = \mathbf{+6}$
  - $R\_3 = A\_3 + V\_3 = 6 + 4 = \mathbf{10}$ （Critic 在句尾的目标值校准为 10）
- **第 2 步（ $t=2$ ）**：
  - $\delta\_2 = r\_2 + V\_3 - V\_2 = 0 + 4 - 3 = \mathbf{+1}$ （走完第 2 个词，预期从 3 涨到 4）
  - $A\_2 = \delta\_2 + 0.95 \times A\_3 = 1 + 0.95 \times 6 = \mathbf{+6.7}$ （将句尾大惊喜衰减 0.95 传了过来）
  - $R\_2 = A\_2 + V\_2 = 6.7 + 3 = \mathbf{9.7}$ （Critic 在第 2 步的目标值被拉高到 9.7）
- **第 1 步（句首 $t=1$ ）**：
  - $\delta\_1 = r\_1 + V\_2 - V\_1 = 0 + 3 - 2 = \mathbf{+1}$
  - $A\_1 = \delta\_1 + 0.95 \times A\_2 = 1 + 0.95 \times 6.7 = \mathbf{+7.365}$
  - $R\_1 = A\_1 + V\_1 = 7.365 + 2 = \mathbf{9.365}$ （Critic 在第 1 步的目标值被拉高到 9.365）

---

### 3.2、Critic 如何区分“惊喜”与“败笔”？

- **多样本均值回归建基准**：当 Critic 在大量样本中看到同一个前缀（如 `"25 × 4 = "`）有 80% 概率拿到 10 分、20% 概率拿到 0 分时，在 MSE 损失函数下，Critic 对该前缀的最优预测值会自动收敛为期望均值 **8 分**。
- **前后步落差抓转折**：
  - 若下一步生成 `"100"`，新状态估值跃升至 9.9 分，则 $\delta\_t = 9.9 - 8 = +1.9$ （识别出**惊喜**，正优势鼓励生成）；
  - 若下一步生成 `"90"`，新状态估值暴跌至 0.2 分，则 $\delta\_t = 0.2 - 8 = -7.8$ （识别出**败笔**，负优势惩罚抑制）。

---

### 3.3、如何精准对单个 Token 实施奖励/惩罚（损失函数与梯度）？

整条序列输入模型时包含三部分：`[Prompt 提问词] + [Response 生成词] + [Padding 填充词]`。要实现“指哪打哪”，精准奖惩每一个生成的 Token，依赖以下三个步骤：

#### 1. 构建有效掩码（Response Mask）过滤无关位置

生成一个与序列等长的 0/1 掩码矩阵 $M\_t \in \\{0, 1\\}$ ：

- **Prompt 提问部分**（ $M\_t = 0$ ）：问题是用户输入的，不是模型自己生成的，不参与奖惩。
- **Padding 填充部分**（ $M\_t = 0$ ）：为了对齐 Batch 长度补的占位符，不参与奖惩。
- **Response 生成部分**（ $M\_t = 1$ ，含结尾 EOS 符）：只有这些位置进入最终 Loss 求和与平均：

$$
\mathcal{L}_{Actor} = -\frac{\sum_{b, t} M_{b, t} \cdot \min\left(r_{b, t}(\theta) A_{b, t},\ \text{clip}(r_{b, t}(\theta), 1-\epsilon, 1+\epsilon) A_{b, t}\right)}{\sum_{b, t} M_{b, t}}
$$

#### 2. 提取目标 Token 概率并求导（梯度方向控制）

在词表维度（如 15 万词）上做 `log_softmax` 后，使用 `torch.gather` **只抽出当前位置实际采样出的那个 Token $a\_t$** 的对数概率 $\log \pi\_\theta(a\_t \mid s\_t)$ 。
对未触发截断时的单步损失 $\mathcal{L}\_t = -r\_t(\theta) A\_t$ 求参数 $\theta$ 的梯度（利用 $\nabla\_\theta \pi\_\theta = \pi\_\theta \nabla\_\theta \log \pi\_\theta$ ）：

$$
\nabla_\theta \mathcal{L}_t = - r_t(\theta) A_t \cdot \nabla_\theta \log \pi_\theta(a_t \mid s_t)
$$

由于优化器执行**梯度下降**（ $\theta \leftarrow \theta - \eta \nabla\_\theta \mathcal{L}\_t$ ）：

- **当某个 Token 是“惊喜”（ $A\_t > 0$ ）**： $\nabla\_\theta \mathcal{L}\_t$ 为负，梯度下降会让参数朝着**增大** $\log \pi\_\theta(a\_t \mid s\_t)$ 的方向更新（同时词表里其他词的概率会因 Softmax 归一化而相对降低），从而奖励该 Token。
- **当某个 Token 是“败笔”（ $A\_t < 0$ ）**： $\nabla\_\theta \mathcal{L}\_t$ 为正，梯度下降会让参数朝着**减小** $\log \pi\_\theta(a\_t \mid s\_t)$ 的方向更新，从而惩罚抑制该 Token。

#### 3. 截断机制（Clip）如何切断过度更新的梯度？

- 当 $A\_t > 0$ 且新概率已经涨过上限（ $r\_t(\theta) > 1 + \epsilon$ ）时，`min` 函数会选中常数项 $(1+\epsilon)A\_t$ ，其对 $\theta$ 的导数为 **0**（停止继续奖励，防止过拟合单一高分词）。
- 当 $A\_t < 0$ 且新概率已经跌破下限（ $r\_t(\theta) < 1 - \epsilon$ ）时，`min` 函数同样会选中常数项 $(1-\epsilon)A\_t$ ，其对 $\theta$ 的导数为 **0**（停止继续惩罚，防止概率归零破坏语言多样性）。

---

### 3.4、梯度累积（Gradient Accumulation）与反向传播

大模型显存有限，一次前向/反向传播往往塞不下整个 `mini_batch`（例如 32 条长文本），因此工程上引入三层批量概念，通过**梯度累积**实现“小显存跑大 Batch”：

- **`rollout_batch_size`（如 128）**：每次 Rollout 收集的总样本数。
- **`mini_batch_size`（如 32）**：每次执行 `optimizer.step()` 参数更新所依据的逻辑样本数（即 128 条数据拆成 4 个 Mini-batch 更新 4 次）。
- **`micro_batch_size`（如 4）**：单张 GPU 一次前向传播能装下的物理样本数。此时**梯度累积步数 `grad_accum_steps = 32 / 4 = 8`**。

#### 核心执行流程与细节

1. **Loss 除以累积步数（保持梯度量级一致）**：
   每跑完 1 个 `micro_batch`（4 条数据），计算其平均损失 $\mathcal{L}\_{micro}$ ，**必须先除以 `grad_accum_steps`（即除以 8）** 再调用 `.backward()`：

$$
\mathcal{L}_{scaled} = \frac{\mathcal{L}_{micro}}{G_{\mathrm{accum}}}
$$

   （注：公式分母中的 $G\_{\mathrm{accum}}$ 表示梯度累积步数 `grad_accum_steps`，为避免 GitHub 渲染异常，此处使用数学符号替代）

   这样连续累加 8 次梯度后，参数 `.grad` 中存储的梯度总和，在数学上**严格等价于一次性把 32 条数据塞进显存算出的平均梯度**。

2. **显存释放与梯度累加**：
   每次调用 `loss.backward()` 时，PyTorch 会自动释放当前 `micro_batch` 的前向传播激活值（Activations）显存，同时把算出的梯度**累加（`+=`）**到模型参数的 `.grad` 张量中（注意：前 7 步**绝不能**调用 `optimizer.zero_grad()`）。

3. **凑齐一个 Mini-batch 后统一更新**：
   当循环执行满 `grad_accum_steps`（8 次）后，执行以下三步完成一次真正的参数更新：
   - **梯度裁剪（Gradient Clipping）**：执行 `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`，防止偶发异常样本导致梯度爆炸。
   - **参数更新**：调用 `optimizer.step()`（更新 Actor 和/或 Critic 权重）以及 `lr_scheduler.step()`。
   - **清空梯度**：调用 `optimizer.zero_grad()`，准备进入下一个 Mini-batch 的累积循环。

#### 极简伪代码对照

```python
grad_accum_steps = mini_batch_size // micro_batch_size

optimizer_actor.zero_grad()
optimizer_critic.zero_grad()

for step, micro_batch in enumerate(mini_batch_loader):
    # 1. 计算当前 micro_batch 的平均 Loss（仅统计 Response Mask == 1 的 Token）
    critic_loss = compute_critic_loss(critic, micro_batch) / grad_accum_steps
    critic_loss.backward()  # 梯度累加到 critic.parameters().grad，并释放激活值显存

    # 2. 若已过冷冻期，同步累积 Actor 的梯度
    if global_step >= warmup_steps:
        actor_loss = compute_actor_loss(actor, micro_batch) / grad_accum_steps
        actor_loss.backward()  # 梯度累加到 actor.parameters().grad

    # 3. 凑齐一个完整的 mini_batch 后，统一裁剪梯度、更新参数并清零
    if (step + 1) % grad_accum_steps == 0:
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
        optimizer_critic.step()
        optimizer_critic.zero_grad()

        if global_step >= warmup_steps:
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            optimizer_actor.step()
            optimizer_actor.zero_grad()
```
