# verl PPO 训练过程详解（V1 训练器）

> 分析对象：`uni-agent-main/verl/verl/trainer/ppo/v1/trainer_base.py` 及其调用的算法/损失实现
> 核对时间：2026-12-01，行号基于本地快照
> 前置阅读：《verl-main_ppo-解读.md》（入口与编排）、《Agentic-RL-学习笔记.md》（RL 概念）
> 概念补充：§16 讲 PPO 的四个模型与 verl 的按需实例化；§17 讲本仓库里 PPO / GRPO / GSPO 的关系，以及 deepswe 配方实际在跑什么。
>
> 本文只讲一件事：**一个训练 step 里，数据从轨迹变成梯度，中间每一步算什么、写在哪、读在哪。**

---

## 0. 一分钟版本

一个 RL step 就是这条流水线（`trainer_base.py:562-612`）：

```
1  取批次 (gen)                     ReplayBuffer
2  奖励（仅 colocate 奖励模型）[可选]  RewardLoopManager
3  均衡 / padding                   driver
4  old_log_prob            [必]      actor forward
5  ref_log_prob            [可选]    ref / actor forward
6  values                  [可选]    critic forward
7  advantage               [必]      driver (CPU)
8  更新 critic             [可选]    critic backward
9  更新 actor              [必]      actor backward
```

| 编号 | 阶段 | 产出写回 TQ 的字段 | 计算位置 |
|---|---|---|---|
| 1 | 取批次 `gen` | — | driver（ReplayBuffer） |
| 2 | 奖励（colocate RM 时） | `rm_scores` | RewardLoopManager |
| 3 | 均衡 / padding | 重排索引 | driver |
| 4 | old_log_prob | `old_log_probs`, `entropy` | actor forward |
| 5 | ref_log_prob | `ref_log_prob` | ref / actor forward |
| 6 | values | `values` | critic forward |
| 7 | advantage | `advantages`, `returns`（可选 `token_level_rewards`） | driver（CPU） |
| 8 | critic 更新 | 指标 | critic backward |
| 9 | actor 更新 | 指标 | actor backward |

**一句话记忆法**：
*driver 算"账"（奖励、优势、指标），worker 算"前向/反向"（logprob、values、loss、梯度）。*

---

## 1. 数据契约：一条轨迹长什么样

### 1.1 TransferQueue 中的键值

一条轨迹在 TQ 里的 key 是 `{uid}_{session_id}_{index}`（`agent_loop_tq.py:196`）：

| 部分 | 含义 |
|---|---|
| `uid` | prompt 从 dataloader 取出时生成的 uuid；**GRPO 的分组键** |
| `session_id` | 同一 prompt 的第几次采样，`[0, n)` |
| `index` | 一个 session 内的第几条输出轨迹（多轮 agent / best-of-n 时 >0） |

tag 里带 `status`（running/success）、`prompt_len/response_len/seq_len`、`global_steps`、`min/max_global_steps`（用于 off-policy 陈旧度统计）。

value 里带的字段（`agent_loop_tq.py:186-206`）：

```
input_ids, position_ids, prompts, responses, response_mask,
loss_mask(=response_mask), old/rollout logprobs(可选),
rm_scores, extra_fields, num_turns, multi_modal_inputs, ...
```

### 1.2 `response_mask` 是所有计算的"算账范围"

- prompt 部分为 0，response 部分为 1；遇到 EOS 之后为 0。
- 所有 loss、KL、advantage 统计都只对 mask 为 1 的 token 生效。
- 这也是多轮 agent 里"工具返回的 token 不参与训练"的实现方式——agent loop 在拼接时把它们标 0。

### 1.3 `KVBatchMeta`：批次只是一串 key

V1 里训练器不持有张量，只持有 `KVBatchMeta(partition_id, keys, tags)`。每个阶段自己去 `tq.kv_batch_get(keys, select_fields=[...])` 取需要的字段，算完 `kv_batch_put` 回去。**好处**：driver 内存占用与 batch 大小解耦；**代价**：每个阶段多一次 TQ 往返。

---

## 2. 阶段 1：从 ReplayBuffer 取批次（`gen`）

`trainer_base.py:565-574`：

```python
batch, off_policy_metrics = self.replay_buffer.sample(
    global_steps=self.global_steps, partition_id="train", batch_size=sample_batch_size)
batch.extra_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
```

ReplayBuffer 做的事（`replay_buffer.py:422-512`）：

1. 每 2 秒 `tq.kv_list()` 同步一次元数据（`_sync_metadata_from_transfer_queue`）；
2. 按 `global_steps` 判定陈旧轨迹并逐出（`drop` / `wait` 两种策略）；
3. 失败组、DAPO 过滤组按策略处理并 refill；
4. **按 `prompt_global_steps` 从老到新排序**，取最早完成的 `batch_size` 个 prompt 组（FIFO，保证不饿死老样本）；
5. `kv_clear` 掉这些 prompt 的 key，返回轨迹 keys。

**为什么是 prompt 组而不是轨迹**：GRPO 必须整组一起训练，否则组内 baseline 不成立。取样单位因此是"prompt 组"，一个组包含 n 条轨迹（可能 × 多个 index）。

---

## 3. 阶段 2：奖励（可选，colocate 奖励模型时）

规则奖励（数学答案、代码测试通过与否）在采样阶段就由 agent loop 的 `_compute_score` 算好（`agent_loop.py:984`）写进 `rm_scores`。

只有**模型奖励且与训练器同卡**时，才在 `_step_once` 里补算（`trainer_base.py:577-579`）：

```python
if self.reward_loop_manager.reward_loop_worker_handles is None:
    batch = self._compute_reward_colocate(batch, metrics=metrics)
```

内部流程（`trainer_base.py:1529-1584`）：从 TQ 取 `prompts/responses/raw_prompt` → 重建 attention_mask → `compute_rm_score` → 把标量奖励展开成 token 级 `rm_scores` 写回（通常只有最后一个 response token 非零）。

---

## 4. 阶段 3：均衡与 padding

`_balance_batch`（`trainer_base.py:1608-1632`）做两件事：

1. **补齐到整除**：`upsample_batch_to_divisible_size(batch, batch_multiple, eos_id)`。
   `batch_multiple = lcm(dp_size, actor_ppo_mini_batch_size × n, critic_ppo_mini_batch_size × n)`（`_get_required_batch_multiple`，1589-1606）。补出来的样本 tag 标 `is_padding=True`，后续指标统计会剔除（`_compute_metrics` 里的 `non_padding_mask`），但它们仍会参与前向（mask 全 0，对梯度无贡献）。
2. **按 token 数重排**：用 `calculate_workload(seq_len)` 算出每条轨迹的负载，再用 `get_seqlen_balanced_partitions` 做等大小划分，重排后由 dispatch 机制自动均分给各 DP rank。

目的：避免某个 DP rank 分到一堆长序列、其他 rank 早早空转。

---

## 5. 阶段 4：old_log_prob —— PPO 的"锚点"

`_compute_old_log_prob`（`trainer_base.py:1634-1693`）。

### 5.1 两种模式

| 模式 | 触发条件 | 含义 | 策略个数 |
|---|---|---|---|
| **Decoupled（默认）** | `algorithm.rollout_correction.bypass_mode=false` | 用当前 actor 权重重新前向一遍，得到 π_old | 3 个：π_rollout / π_old / π_θ |
| **Bypass** | `bypass_mode=true` | 直接复制 rollout 时记录的 `rollout_log_probs` 当 `old_log_probs` | 2 个：π_rollout / π_θ |

```python
if bypass_recomputing_logprobs:
    data = tq.kv_batch_get(..., select_fields=["rollout_log_probs"])
    data["old_log_probs"] = data.pop("rollout_log_probs")
    tq.kv_batch_put(...); return batch
```

**为什么要重算（默认）**：
- rollout 引擎（vLLM/SGLang）与训练引擎（FSDP/Megatron）数值不完全一致，rollout logprob 有系统偏差；
- 一个 `parameter_sync_step` 周期内做多次本地更新时，π_old 必须**固定不变**，否则 PPO 的 ratio 失去参照。`separate_async` 用 CPU 保存/恢复权重来保证这一点（`trainer_separate_async.py:194-218`）。

### 5.2 具体计算

```python
batch.extra_info.update({"calculate_entropy": True, "compute_loss": False,
                         "temperature": rollout.temperature})
output = self.actor_rollout_wg.compute_log_prob(batch)
```

- 走 actor 的**纯前向**（`ActorRolloutRefWorker.compute_log_prob`，`engine_workers.py:707-713`），不建图、不反向。
- **temperature 必须与 rollout 一致**，否则 ratio 的基准就错了。
- 返回 `log_probs` 和 `entropy`（嵌套张量），按 `response_mask` 摊平后写回 TQ（1661-1671）。
- 同时记录两个指标（1676-1691）：`actor/entropy`（策略熵），以及可选 `calculate_debug_metrics`（rollout 与 actor logprob 的差异，用于排查引擎不一致）。

### 5.3 一个容易忽略的细节

rollout 阶段如果开了 `rollout.calculate_log_probs=true`，TQ 里同时存在 `rollout_log_probs`。它有三个用途：
1. Bypass 模式下当 `old_log_probs`；
2. 计算 rollout correction 的 IS 权重（见 §9）；
3. 调试指标（训练/推理引擎偏差）。

---

## 6. 阶段 5：ref_log_prob 与 KL 的两种挂法

`need_reference_policy` 为真（`use_kl_in_reward` 或 `use_kl_loss`）才有这一步（`trainer_base.py:588-591`）。

### 6.1 计算

`_compute_ref_log_prob`（1695-1719）：

- 独立 ref worker → `ref_policy_wg.compute_ref_log_prob`
- **LoRA / adapter 场景**（`ref_in_actor=true`）→ 直接复用 actor worker，但传 `no_lora_adapter=True`（1703-1709），等价于"关掉适配器就是参考模型"。

结果按 `response_mask` 摊平写入 `ref_log_prob`。

### 6.2 KL 的两种挂法（二选一或都开）

| 挂法 | 配置 | 作用位置 | 公式 |
|---|---|---|---|
| **KL in reward** | `algorithm.use_kl_in_reward=true` | 奖励侧（阶段 7） | `r_t ← r_t − β · KL_t(π_old‖π_ref)` |
| **KL in loss** | `actor.use_kl_loss=true` | loss 侧（阶段 9） | `L ← L_pg + β · mean(KL_t(π_θ‖π_ref))` |

**KL in reward**（`ray_trainer.py:78-117`）：

```python
kld = core_algos.kl_penalty(old_log_probs, ref_log_prob, kl_penalty) * response_mask
beta = kl_ctrl.value
token_level_rewards = token_level_scores - beta * kld
kl_ctrl.update(current_kl=..., n_steps=batch_size)     # adaptive 时会更新 β
```

`kl_ctrl` 由 `algorithm.kl_ctrl.type` 决定：`fixed`（β 固定）或 `adaptive`（按当前 KL 朝 `target_kl` 调整，`core_algos.py:153-192`）。

**KL in loss** 在阶段 9 的 `ppo_loss` 里（`losses.py:143-153`）。

### 6.3 KL 估计器（`core_algos.py:2216-2251`）

| 名称 | 公式 | 说明 |
|---|---|---|
| `kl` / `k1` | `logp − logpref` | 无偏但方差大 |
| `abs` | `abs(logp − logpref)` | 恒非负 |
| `mse` / `k2` | `0.5 (logp − logpref)²` | 梯度正确，期望有偏 |
| `low_var_kl` / `k3`（**默认**） | `exp(Δ) − Δ − 1`，Δ = logpref − logp | 低方差、非负 |
| 后缀 `+` | 前向用 k1/k3，反向用 k2（straight-through） | 兼顾无偏与梯度正确 |

默认配置：`actor.kl_loss_type=low_var_kl`、`kl_loss_coef=0.001`、`algorithm.kl_penalty=kl`。

---

## 7. 阶段 6：critic values

`_compute_values`（`trainer_base.py:1721-1741`）：

```python
output = self.critic_wg.infer_batch(batch)     # 纯前向
ray.get(output.futures)
# values 按 mask 摊平写回 TQ
```

只有 `need_critic(config)` 为真才执行。默认 `adv_estimator=gae` 时自动启用；GRPO 时通常不启用（省一个模型和一份显存）。

value 的含义：**每个 token 位置上"从该 token 往后还能拿多少奖励"的估计**，作为 GAE 的 baseline。

---

## 8. 阶段 7：advantage —— 训练信号的来源

`_compute_advantage`（`trainer_base.py:1743-1802`）是全流程最"算法"的一步。分四小步：

### 8.1 组装奖励

```python
fields = ["uid","response_mask","rm_scores","rollout_log_probs","old_log_probs","ref_log_prob","values"]
data = tq.kv_batch_get(keys=batch.keys, partition_id=..., select_fields=fields)
data.batch["token_level_scores"] = data.batch["rm_scores"]
```

然后按配置应用 KL 惩罚（`trainer_base.py:1753-1760`）：

```python
if algorithm.use_kl_in_reward:
    data, kl_metrics = apply_kl_penalty(data, kl_ctrl=..., kl_penalty=...)
else:
    data.batch["token_level_rewards"] = data.batch["token_level_scores"]
```

注意 `apply_kl_penalty` 用的是 **`old_log_probs` vs `ref_log_prob`**（`ray_trainer.py:100-102`），即 π_old 与 π_ref 的 KL，而不是当前 π_θ。这是与 TRL 一致的实现。

### 8.2 rollout correction（可选）

当训练引擎与推理引擎分布不一致、或异步模式轨迹陈旧时（`algorithm.rollout_correction.*`）：

```python
rollout_correction = rollout_corr_config is not None and "rollout_log_probs" in data.batch and not bypass_recomputing_logprobs
if rollout_correction:
    data, is_metrics = compute_rollout_correction_and_add_to_batch(data, rollout_corr_config)
```

它基于 `rollout_log_probs / old_log_probs` 计算重要性采样权重：

- `rollout_is`：`token` / `sequence` 级 IS 权重，阈值截断（TIS）或 IcePop 上下界；
- `rollout_rs`：拒绝采样（按 k1/k3 统计量过滤）；
- 结果写进 `rollout_is_weights`，在 actor 的 policy loss 里乘到 per-token loss 上（`core_algos.py:1363-1365`）。

### 8.3 选择估计器

V1 用 `compute_advantage_for_multi_trajectories` 包了一层（`v1/utils.py:148-217`），行为分两类：

#### A. GAE（`algorithm.adv_estimator=gae`）

`core_algos.py:216-263`，逐 token 从后往前递推：

```
δ_t = r_t + γ·V_{t+1} − V_t
A_t = δ_t + γ·λ·A_{t+1}
return_t = A_t + V_t
```

- `response_mask=0` 的位置不更新 `nextvalues` / `lastgaelam`（255-256 行），即跳过多轮 agent 中非模型生成的 token；
- 最后对 advantage 做 **`masked_whiten`**（有效 token 上零均值单位方差，262 行）。
- 默认 `gamma=1.0, lam=1.0`（`ppo_trainer.yaml:72-75`）→ 等价于 REINFORCE 式"整条 response 共享剩余回报"。

**outcome-only 奖励 + γ=1, λ=1** 时递推会化简为 `A_t = R − V_t`（R 是最终标量奖励，V_t 是该 token 位置的值估计）；如果 critic 学得好，各 token 的 advantage 接近"最终奖励减该位置 baseline"。GAE 的"逐步信用分配"只有在奖励逐步给出（如每轮工具调用有中间奖励）时才真正体现差异。

#### B. GRPO（`algorithm.adv_estimator=grpo`）

`core_algos.py:268-331`：

```
s_i = sum_t r_{i,t}                     # 每条轨迹一个标量（outcome）
A_i = (s_i − mean_group) / (std_group + ε)     # norm_adv_by_std_in_grpo=true
A_i = s_i − mean_group                          # false（Dr.GRPO）
A_i 广播到该轨迹所有 token，再乘 response_mask
```

- 分组键是 `index = uid`（`ray_trainer.py:240-245`）；
- 组内只有 1 条时 `mean=0, std=1`（315-317 行），advantage 等于原始分数；
- 不需要 critic —— 组内均值就是 baseline。

**V1 的多轨迹广播**（`v1/utils.py:178-217`）是一个 agent 特化细节：

1. 一个 session 可能产出多条 output（index>0），**只有 index 最大的那条**参与组内统计；
2. 在最终 output 上算出组相对 advantage；
3. 取该输出**第一个有效 response token 位置的 advantage 标量**（`first_nnz_indices`），广播给同一 session 的**所有 output 的所有 token**。

含义：一次 agent 会话的成败，统一归因到它产出的每条轨迹上，避免同一 session 的多份输出各自算 baseline 造成信号割裂。

### 8.4 写回

```python
output = {"advantages": ..., "returns": ...}
if use_kl_in_reward: output["token_level_rewards"] = ...
if rollout_correction: output["rollout_is_weights"] = ...
batch = tq.kv_batch_put(keys=batch.keys, partition_id=..., fields=output)
```

`returns` 是给 critic 回归的目标；GRPO 下 advantages 与 returns 相同（没有 value 网络）。

---

## 9. 阶段 8：critic 更新

`_update_critic`（`trainer_base.py:1804-1825`）：

```python
ppo_mini_batch_size = critic.ppo_mini_batch_size * rollout.n
extra_info = {
    "global_batch_size": ppo_mini_batch_size,
    "mini_batch_size":    ppo_mini_batch_size,
    "epochs":             critic.ppo_epochs,
    "seed":               critic.data_loader_seed,
    "dataloader_kwargs":  {"shuffle": critic.shuffle},
    "temperature":        rollout.temperature,
}
output = self.critic_wg.train_mini_batch(batch)
```

损失函数在 worker 初始化时绑定（`_setup` 里 `self.critic_wg.set_loss_fn(partial(value_loss, config=critic_cfg))`，`trainer_base.py:323-324`），实现在 `losses.py:158-216`：

```
V_clip = clip(V_θ, V_old − ε_v, V_old + ε_v)
L_vf   = 0.5 · mean_mask( max( (V_θ − R)², (V_clip − R)² ) )
```

默认 `critic.cliprange_value=0.5`（`critic.yaml:61`），`lr=1e-5`。

指标：`critic/vf_loss`、`critic/vf_clipfrac`、`critic/vpred_mean`。

注意 `V_old` 是阶段 6 存进 TQ 的 `values`，不是当前前向的值——和 PPO 的 old policy 是同一个思路。

---

## 10. 阶段 9：actor 更新（PPO 的核心）

`_update_actor`（`trainer_base.py:1827-1870`）：

```python
ppo_mini_batch_size = actor.ppo_mini_batch_size * rollout.n
extra_info = {
    "calculate_entropy": actor.calculate_entropy or actor.entropy_coeff != 0.0,
    "global_batch_size": ppo_mini_batch_size,
    "mini_batch_size":    ppo_mini_batch_size,
    "epochs":             actor.ppo_epochs,
    "seed":               actor.data_loader_seed,
    "dataloader_kwargs":  {"shuffle": actor.shuffle},
    "temperature":        rollout.temperature,
}
output = self.actor_rollout_wg.update_actor(batch)
```

调用链：

```
PPOTrainer._update_actor
  → ActorRolloutRefWorker.update_actor        (engine_workers.py:720-722)
    → TrainingWorker.train_mini_batch         (engine_workers.py:244-340)
      → 切 mini-batch → train_batch           (engine_workers.py:344+)
        → engine.train_batch(data, loss_fn)   # FSDP/Megatron 前向+反向+优化器
          → loss_fn = partial(ppo_loss, config=actor_config)   (engine_workers.py:650)
```

### 10.1 mini-batch 是怎么切的

`train_mini_batch`（`engine_workers.py:244-340`）：

```python
mini_batch_size_per_gpu = mini_batch_size // dp_size
dataloader = tu.make_iterator(data, mini_batch_size=mini_batch_size_per_gpu,
                              epochs=epochs, seed=seed + dp_rank,
                              dataloader_kwargs={"shuffle": ...})
for batch_idx, mini_batch_td in enumerate(dataloader):
    ...
    actor_output = self.train_batch(mini_batch_td)
    update_lr_scheduler = (batch_idx == total_num_iterations - 1)
```

要点：

- **`ppo_mini_batch_size` 是全局值**，实际每卡 batch = `ppo_mini_batch_size × n / dp_size`；
- `ppo_epochs` 默认 1（`actor.yaml:119`）、`shuffle` 默认 false（122）；
- micro-batch（`ppo_micro_batch_size_per_gpu` 或动态 bsz）是在 engine 内部再切的，用于控制显存；
- **LR scheduler 每个 `_step_once` 只走一步**（最后一个 mini-batch 时），与 `total_training_steps × parameter_sync_step` 的调度长度对齐（`trainer_base.py:774-784`）。

### 10.2 `ppo_loss` 的组成（`losses.py:57-155`）

```python
policy_loss = pg_loss                       # ① PPO 裁剪目标
policy_loss -= entropy_coeff * entropy_loss # ② 熵奖励
policy_loss += kl_loss_coef * kl_loss       # ③ KL 约束（use_kl_loss 时）
```

#### ① pg_loss（vanilla，`core_algos.py:1286-1376`）

逐 token 计算重要性比：

```
ratio_t = exp(clamp(logπ_θ(a_t) − logπ_old(a_t), −20, 20))
```

裁剪：

```
L1 = −A_t · ratio_t
L2 = −A_t · clip(ratio_t, 1−ε_low, 1+ε_high)
L_t = max(L1, L2)                       # 标准 PPO
```

双裁剪（dual-clip，advantage<0 时防 ratio 爆炸）：

```
L3 = −A_t · c                            # c = clip_ratio_c = 3.0
L_t = min(L3, max(L1, L2))  if A_t < 0
L_t = max(L1, L2)           otherwise
```

再乘 rollout correction 权重（若有）：

```
L_t ← L_t · w_t^IS
```

最后聚合（`agg_loss`，`core_algos.py:1140-1206`），默认 `token-mean`：

```
L_pg = Σ_t (L_t · m_t) / Σ_all (m_t)      # 全局有效 token 数
```

`dp_size`、`batch_num_tokens` 参与归一化，保证结果与并行度、梯度累积方式无关。

指标：`actor/pg_loss`、`actor/pg_clipfrac`、`actor/ppo_kl`、`actor/pg_clipfrac_lower`。

> **注意**：以上是 `loss_mode=vanilla` 的实现（库默认）。本仓库的 agent 配方默认 `loss_mode=gspo`——裁剪发生在**序列级** ratio 上，公式与 ε 取值都不同，详见 §17.4。下面的熵与 KL 部分对两种 loss 都适用。

#### ② entropy

```
L_entropy = agg_loss(entropy, response_mask)      # 只在 calculate_entropy 时计算
L ← L − entropy_coeff · L_entropy
```

默认 `entropy_coeff=0`（`actor.yaml:93`），即不做熵正则。GRPO 常用小值如 0.001 来维持探索。

#### ③ KL loss

```
kld_t = kl_penalty(logπ_θ, logπ_ref, kl_loss_type)   # 默认 low_var_kl
L ← L + kl_loss_coef · agg_loss(kld_t, response_mask)
```

默认 `kl_loss_coef=0.001`。这是 GRPO 的标准做法：KL 放 loss 而不是 reward，避免奖励尺度被 KL 项污染。

### 10.3 梯度与优化

- 反向由 engine（FSDP2 / Megatron / Veomni / Torchtitan）执行；grad clip 默认 1.0（`actor.yaml:29`）；
- 每个 mini-batch 一次 `optimizer.step()`；
- 每个 `train_mini_batch` 结束时把 `grad_norm`、`lr`、各 loss 指标 all-gather 回 driver（`engine_workers.py:182-241`）。

### 10.4 `parameter_sync_step > 1` 时发生了什么

`step()` 把一个 `train_batch_size` 切成 `parameter_sync_step` 份，每份完整跑一次九段流水线（`trainer_base.py:549-557`）。

- **同步模式**：每个子批在更新前都重新前向算 `old_log_probs`，裁剪比始终相对"该子批开始时的策略"，PPO 本身自洽。`parameter_sync_step=1` 时 rollout 数据就是当前策略生成的（on-policy）；`>1` 时同一批 rollout 数据被多个子批继续使用，从第 2 个子批起数据相对其生成策略已经 off-policy——靠 π_old 重算 + 可选的 rollout_correction 控制偏差。
- **separate_async**：`assert train_batch_size == parameter_sync_step × ppo_mini_batch_size`，并用 CPU save/restore 把 π_old **固定在整个周期内**（`trainer_separate_async.py:56-64, 194-218`），等价于"一次 PPO 更新拆成多个子批"。这要求 `checkpoint_engine.backend != naive`。

---

## 11. 阶段之后的收尾

一个 step 末（`trainer_base.py:480-527`）：

1. `save_freq` 命中 → `_save_checkpoint()`；
2. `on_step_end()`：
   - sync：`update_weights(global_steps)` 把新权重推给 rollout replica（`trainer_sync.py:35-38`）；
   - colocate_async：`update_weights` + `resume_generation_replicas`（`trainer_colocate_async.py:37-42`）；
   - separate_async：更新 standalone rollout，并决策下一步是否把训练卡借给 rollout（`trainer_separate_async.py:333-400`）；
3. `test_freq` 命中 → `_validate()`；
4. `_compute_metrics` 汇总；
5. `tq.kv_clear(keys=batch.keys)` 清理本步轨迹（`trainer_base.py:511`）；
6. `global_steps += 1`。

**权重同步是"策略更新真正生效"的时刻**：训练器里的 π_θ 每步都在变，但 rollout 引擎只有在 `update_weights` 之后才会用新权重采样。异步模式下这两者本来就允许不同步，差距由 `min/max_global_steps` 记录并作为 off-policy 指标上报（`_compute_metrics`，1982-1996）。

---

## 12. 三种模式的训练过程差异

| 环节 | sync | colocate_async | separate_async |
|---|---|---|---|
| 权重来源 | 训练中把 replica sleep，采样前唤醒 | 同上，但支持 partial rollout | 独立 rollout GPU 池，训练卡空闲时借出 |
| 采样期间训练 | 串行：整批采完才开始训练 | 同卡不并发，但支持 partial rollout：不必等整批完成即可 abort + 训练，步末恢复 | 真正并发：rollout 独立 GPU 池，训练卡空闲时还能借出（hybrid_rollout） |
| 步末动作 | `update_weights` | `update_weights` + 恢复生成 | `update_weights` + 可能的模式切换 |
| 步首动作 | — | — | 可能等待可采样数达标再切回训练 |
| stale 轨迹 | 不会出现 | 可能出现，按阈值丢弃 | 常见，需 off-policy 控制 |
| π_old | 当前权重前向 | 当前权重前向 | 周期内用 CPU 快照固定 |
| 采样预热 | 无 | `num_warmup_batches` | `num_warmup_batches` |

---

## 13. 训练相关配置速查

### actor（`config/actor/actor.yaml`）

| 键 | 默认 | 作用 |
|---|---|---|
| `ppo_mini_batch_size` | 256 | 全局 mini-batch（还会 × `rollout.n`） |
| `ppo_micro_batch_size_per_gpu` | null | 每卡前向 micro-batch；null 时用动态 bsz |
| `ppo_epochs` | 1 | 同一批数据重复更新几次 |
| `shuffle` / `data_loader_seed` | false / 42 | mini-batch 构造 |
| `clip_ratio` / `_low` / `_high` | 0.2 / 0.2 / 0.2 | PPO 裁剪 |
| `clip_ratio_c` | 3.0 | 双裁剪下界 |
| `entropy_coeff` | 0 | 熵奖励系数 |
| `use_kl_loss` / `kl_loss_coef` / `kl_loss_type` | false / 0.001 / low_var_kl | loss 侧 KL |
| `loss_agg_mode` | token-mean | 聚合方式 |
| `policy_loss.loss_mode` | vanilla | vanilla / clip-cov / kl-cov / gspo / sapo / gpg / ... |
| `optim.lr` | 1e-6 | 学习率 |
| `grad_clip` | 1.0 | 梯度裁剪 |

### algorithm（`config/ppo_trainer.yaml`）

| 键 | 默认 | 作用 |
|---|---|---|
| `adv_estimator` | gae | gae / grpo / rloo / reinforce_plus_plus / gdpo / ... |
| `gamma` / `lam` | 1.0 / 1.0 | GAE 衰减 |
| `norm_adv_by_std_in_grpo` | true | GRPO 是否除以组内 std |
| `use_kl_in_reward` / `kl_penalty` | false / kl | 奖励侧 KL |
| `kl_ctrl.type` / `kl_coef` | fixed / 0.001 | β 是否自适应 |
| `filter_groups.enable` | false | DAPO 组过滤（全对/全错组丢弃） |
| `rollout_correction.*` | 关闭 | IS/RS/Bypass 模式 |

### critic（`config/critic/critic.yaml`）

| 键 | 默认 | 作用 |
|---|---|---|
| `enable` | null | 默认仅 gae 时启用 |
| `ppo_mini_batch_size` | = actor 的值 | |
| `cliprange_value` | 0.5 | value 裁剪 |
| `optim.lr` | 1e-5 | |

---

## 14. 一次 GRPO 的数值走查（帮助建立直觉）

假设：`n=4`、组内奖励 `[1, 0, 0, 1]`、`norm_adv_by_std_in_grpo=true`、`epsilon=1e-6`。

```
mean = 0.5
std  = sqrt((( 1-0.5)^2 + (0-0.5)^2 + (0-0.5)^2 + (1-0.5)^2) / 4) = 0.5
A_1 = (1 - 0.5) / (0.5 + 1e-6) = +1.0
A_2 = (0 - 0.5) / 0.5         = -1.0
A_3 = -1.0
A_4 = +1.0
```

每条轨迹的 advantage 标量再乘 `response_mask` 铺满所有 response token 后进入 PPO：

```
ratio_t = exp(logπ_θ − logπ_old)
A=+1 的轨迹：鼓励提高这些 token 的概率（ratio 增大，loss 降低）
A=−1 的轨迹：鼓励降低这些 token 的概率
```

若某 token 的 `ratio` 超出 `[0.8, 1.2]`，裁剪项生效，梯度消失——**一个 mini-batch 内最多把这批 token 的概率推动约 20%**，`ppo_epochs` 越大、`parameter_sync_step` 越多，这种"多推几次"的机会越多，但偏离 π_old 越远越不稳。

---

## 15. 读训练过程时最容易误解的点

1. **`old_log_probs` 不是 rollout 的 logprob**（默认情况下是重新前向算的；deepswe 等配方 `bypass_mode=true` 时例外，二者相等）。看到配置里同时有 `rollout_log_probs` 和 `old_log_probs` 不要混。
2. **GRPO 不需要 critic**，但仍然有 `values` 字段出现在 TQ 里（可能为空），`_compute_metrics` 用 `use_critic` 决定是否统计。
3. **`ppo_mini_batch_size` 会乘 `rollout.n`**（`_update_actor` 1829-1830）。配 `n=8` 时实际全局 mini-batch 是 `256×8=2048`，不是 256。
4. **advantage 在 driver 上算**（CPU），不是 worker。所以 GRPO 的组统计不会引入额外通信。
5. **多轮 agent 的 token 级信用分配**：若奖励只在回合末给出，γ=1、λ=1 时 GAE 化简为 `A_t = R − V_t`——同一条轨迹共享同一个 R，差异全部来自 baseline。需要真正的过程信用分配时，应在 agent loop 里按轮写 token 级 reward（或改用过程奖励模型）。
6. **KL 惩罚用的是 π_old 而非 π_θ**（in-reward 模式）。所以同一步内多次本地更新不会让 KL 项"越训越大"，它约束的是采样策略与参考策略的距离。
7. **padding 样本参与前向但不参与指标**：它们 mask 全 0，loss 贡献为 0，但会占算力。
8. **LR 每 `_step_once` 只 step 一次**，不是每 mini-batch；调度长度要乘 `parameter_sync_step`。
9. **`rollout_is_weights` 乘在 per-token loss 上**，不是乘在 advantage 上；两种做法在数学上等价（对 vanilla），但代码里是前者。
10. **权重同步之前，rollout 用的还是旧策略**：异步训练里这是特性不是 bug，但要靠 `trajectory_staleness` 指标监控。

---

## 16. PPO 的四个模型：经典形态与 verl 的按需实例化

### 16.1 经典 PPO-RLHF 的四个模型

InstructGPT 式的 PPO 训练确实有四个模型：

```
π_θ     actor        策略，要训练
π_ref   reference    KL 锚点，冻结
R_φ     reward       打分模型，冻结
V_ψ     critic       价值函数，估计 baseline，要训练
```

另外算上 rollout 引擎——它是 π_θ 权重的**推理副本**（vLLM/SGLang），不算第五个"模型"，但实际占第五份显存。所以工程上常说"四个模型、五份权重"。

### 16.2 verl 里角色齐全，但按需创建

`ppo/utils.py:27-41` 的 `Role` 枚举列出了所有角色：`Actor / Rollout / ActorRollout / Critic / RefPolicy / RewardModel / ActorRolloutRef / Env / TeacherModel`。

| 模型 | Role | 是否必需 | 启用条件 | 配置键 |
|---|---|---|---|---|
| Actor π_θ | `ActorRollout` / `ActorRolloutRef` | **必需** | — | `actor_rollout_ref.actor.*` |
| Rollout 副本 | `Rollout` | **必需**（V1） | 总是需要推理引擎 | `actor_rollout_ref.rollout.*` |
| Reference π_ref | `RefPolicy` | 可选 | `algorithm.use_kl_in_reward` 或 `actor.use_kl_loss`（`ppo/utils.py:75-79`） | `actor_rollout_ref.ref.*` |
| Critic V_ψ | `Critic` | 可选 | `critic.enable` 显式设置时以它为准；否则 `adv_estimator == gae`（`ppo/utils.py:96-107`） | `critic.*` |
| Reward R_φ | `RewardModel` | 可选 | `reward.reward_model.enable`（`ppo/utils.py:89-93`） | `reward.reward_model.*` |
| Teacher | `TeacherModel` | 可选 | `distillation` 启用 | `distillation.*` |

`_init_resource_pool_mgr`（`trainer_base.py:788-848`）按这些判定把 worker 注册进 `role_worker_mapping`；没有注册的角色不会起 actor。

### 16.3 三个容易忽略的省资源机制

1. **LoRA 训练时 ref 复用 actor**：`ref_in_actor = lora_rank > 0 or lora_adapter_path is not None`（`trainer_base.py:234-239`）。此时不额外加载参考模型，前向时传 `no_lora_adapter=True` 即可（`trainer_base.py:1703-1709`）。
2. **actor / rollout / ref 共卡**：`actor_rollout_ref` 这个名字就是"三者共享一个 WorkerGroup、一组 GPU"，由 `actor_rollout_ref.hybrid_engine` 控制。
3. **奖励模型可独立成池**：`reward.reward_model.enable_resource_pool=true` 时占用独立的 `reward_pool`，否则与训练共享 `global_pool`（`trainer_base.py:822-835`）。

### 16.4 四个模型分别出现在九段流水线的哪里

| 阶段 | 用到的模型 |
|---|---|
| 采样（rollout） | rollout 副本 |
| 2 奖励（colocate） | R_φ |
| 4 old_log_prob | π_θ |
| 5 ref_log_prob | π_ref（或关 adapter 的 π_θ） |
| 6 values | V_ψ |
| 8 更新 critic | V_ψ 前向 + 反向 |
| 9 更新 actor | π_θ 前向 + 反向 |

**所以"四个模型"是 PPO-RLHF 的完整形态；实际起几个，取决于三个 `need_*` 判定和 KL 开关。**

---

## 17. PPO / GRPO / GSPO 的关系：这个仓库到底在跑什么

### 17.1 三个开关是正交的

verl 里"算法"不是一个枚举，而是三组独立配置的组合：

| 维度 | 配置键 | 可选值（节选） | 决定什么 |
|---|---|---|---|
| 优势估计 | `algorithm.adv_estimator` | gae / grpo / rloo / reinforce_plus_plus / gdpo / … | advantage 怎么算，是否需要 critic |
| 策略损失 | `actor.policy_loss.loss_mode` | vanilla / gspo / sapo / clip-cov / kl-cov / gpg / dro / … | ratio 在 token 级还是序列级、怎么裁剪 |
| KL 约束 | `algorithm.use_kl_in_reward`、`actor.use_kl_loss` | 开/关 | 是否需要 reference 模型 |

`main_ppo` 这个名字是历史命名，指整个"裁剪式策略梯度 + Ray 分布式"框架，不代表一定用 GAE。

### 17.2 两个默认值并不相同

| | 库默认（`ppo_trainer.yaml`） | agent 配方默认（`examples/*/run_train.sh`） |
|---|---|---|
| `adv_estimator` | `gae`（`ppo_trainer.yaml:78`） | `grpo`（如 `deepseek_harness/run_train.sh:55`） |
| critic | 自动启用 | 自动关闭（非 gae） |
| reward | 通常是模型 | 规则/沙箱判定，无模型 |
| loss_mode | `vanilla`（`actor.yaml:61`） | `gspo`（`run_train.sh:66`） |

也就是说：**默认配置是经典 PPO；agent 配方是 GRPO 的优势 + GSPO 的损失。**

### 17.3 deepswe 配方的实际参数

`examples/deepseek_harness/run_train.sh:55-66, 76`：

```bash
ADV_ESTIMATOR=grpo            # 组相对优势
N=8                           # 每组 8 条轨迹
LOSS_MODE=gspo                # 序列级重要性比
CLIP_RATIO_LOW=4e-4
CLIP_RATIO_HIGH=4e-4
CLIP_RATIO_C=10.0
BY_PASS_MODE=True             # old_log_probs = rollout_log_probs，不重算
USE_KL_IN_REWARD=False  KL_COEF=0.0
USE_KL_LOSS=False       KL_LOSS_COEF=0.0
ACTOR_LR=1e-6
```

由此推出的"实际形态"：

| 项 | 结论 | 依据 |
|---|---|---|
| critic | 不创建 | `adv_estimator=grpo`，且脚本未设 `critic.enable` |
| reference | 不创建 | 两个 KL 开关都是 False → `need_reference_policy=False` |
| reward model | 不创建 | 奖励来自 `run_task` 的 `TaskResult`（`reward.custom_reward_function`） |
| old_log_prob | 不重算 | `bypass_mode=True` → `_compute_old_log_prob` 直接复制 `rollout_log_probs`（`trainer_base.py:1640-1648`） |
| rollout correction | 跳过 | bypass 模式下不算 IS/RS（`trainer_base.py:1766-1769`） |
| 实际模型 | **actor + rollout 副本** | 上述五条 |

### 17.4 GSPO 与 PPO-clip 的差别

`core_algos.py:1546-1619`：

```
序列级 log-ratio：  Δ_i = (1/|y_i|) Σ_t log(π_θ/π_old)
序列级重要性比：    s_i = exp(Δ_i)                       （长度归一化后）
token 级损失：      L_{i,t} = −A_i · sg[s_i] · (π_θ,t / sg[π_θ,t])
裁剪：              max(L, −A_i · clip(s_i, 1−ε, 1+ε))
```

- 与 vanilla 的区别：**裁剪的对象是整条序列的 ratio**，不是逐 token 的 ratio；token 项只作为 straight-through 的梯度通道。
- 因此 ε 取 `4e-4` 这种量级才合理（token 级 PPO 用 0.2）。`clip_ratio_c=10.0` 在 GSPO 里不参与计算，保留只是脚本通用。
- 代码注释也说明：论文推荐 `seq-mean-token-mean` 聚合，这里支持多种 `loss_agg_mode`，配方默认 `token-mean`（`run_train.sh:65`）。

### 17.5 想切换算法时改哪里

| 目标 | 改动 |
|---|---|
| GRPO + token 级 PPO clip | `policy_loss.loss_mode=vanilla`，`clip_ratio` 恢复到 0.2 量级 |
| 经典 PPO（带 critic） | `adv_estimator=gae`，自动启用 critic；`rollout.n` 可回到 1 |
| 加 KL 约束 | `actor.use_kl_loss=true`（GRPO 常用）或 `algorithm.use_kl_in_reward=true`；此时会实例化 ref |
| 用模型奖励 | `reward.reward_model.enable=true`，配置 `reward.reward_model.*` |
| 回到重算 old_logprob | `algorithm.rollout_correction.bypass_mode=false` |

### 17.6 一句话自检

看启动命令里这四项就能判断在跑什么：

```
adv_estimator        → 组相对(grpo) 还是 critic(gae)
policy_loss.loss_mode→ 序列级(gspo) 还是 token 级(vanilla)
bypass_mode          → 是否重算 old_logprob
use_kl_loss / use_kl_in_reward → 是否有 reference 模型
```

四项按 deepswe 默认取值，就是"GRPO 优势 + GSPO 损失 + 两策略 + 无 reference"。

---

## 18. 相关文件索引

| 文件 | 作用 |
|---|---|
| `trainer/ppo/v1/trainer_base.py` | 九段流水线的调度与各阶段 driver 端实现 |
| `trainer/ppo/v1/utils.py` | `compute_advantage_for_multi_trajectories`（GRPO 多轨迹广播）、指标聚合 |
| `trainer/ppo/core_algos.py` | 所有 advantage 估计器、policy loss、value loss、KL、agg_loss |
| `trainer/ppo/ray_trainer.py:78-282` | `apply_kl_penalty` 与 `compute_advantage`（V1 复用） |
| `trainer/ppo/rollout_corr_helper.py` | IS/RS 权重、bypass 模式 |
| `workers/utils/losses.py` | `ppo_loss` / `value_loss` 的组合方式 |
| `workers/engine_workers.py` | `train_mini_batch` / `train_batch` / `update_actor` / loss 绑定 |
| `config/actor/actor.yaml` | actor 全部训练超参默认值 |
| `config/critic/critic.yaml` | critic 超参默认值 |
