# Agentic RL 学习笔记

> 基于三个项目整理：
> - **verl** `@2bc6ac4`：训练/推理引擎（PPO、GRPO、AgentLoop、TransferQueue）
> - **uni-agent** `main`：Agent 运行时（Task / Sandbox / Agent / Tool / Gateway / Framework）
> - **verl-recipe** `@e7f8895`：可运行的训练配方（char_count、r1、dapo、retool、swe_agent、langgraph_agent、collabllm …）
>
> 笔记目标：把"LLM 的 RL"从公式落到工程，弄清三个项目各管什么、一次训练到底发生了什么、奖励和轨迹怎么设计。

---

## 目录

1. [把 RL 放回 LLM 语境](#1-把-rl-放回-llm-语境)
2. [三种训练范式：SFT / RLVR / Agentic RL](#2-三种训练范式sft--rlvr--agentic-rl)
3. [verl：RL 训练引擎](#3-verlrl-训练引擎)
4. [verl-recipe：配方怎么读、怎么选](#4-verl-recipe配方怎么读怎么选)
5. [uni-agent：Agentic RL 的运行时](#5-uni-agentagentic-rl-的运行时)
6. [三个项目如何拼成一条训练链路](#6-三个项目如何拼成一条训练链路)
7. [奖励设计笔记](#7-奖励设计笔记)
8. [训练稳定性与工程坑](#8-训练稳定性与工程坑)
9. [从 0 到 1 的实战路线](#9-从-0-到-1-的实战路线)
10. [速查表与术语](#10-速查表与术语)

---

## 1. 把 RL 放回 LLM 语境

### 1.1 LLM 的 RL 是一个 MDP

| RL 概念 | 在 LLM/Agent 里对应什么 |
|---|---|
| 状态 `s` | prompt + 历史对话 + 工具观察 + 环境状态 |
| 动作 `a` | 生成一个 token；多轮时"一次工具调用"是一串 token 动作 |
| 策略 `π` | 语言模型（参数 θ） |
| 奖励 `r` | 结果奖励：答案对不对、测试过不过、补丁匹配不匹配 |
| 轨迹 `τ` | `(prompt_ids, response_ids, response_mask, logprobs)` |
| 回合 | 一次完整 episode：从 prompt 到最终答案/补丁 |

LLM RL 的特殊之处：

1. **动作空间是词表**，但真正有意义的动作粒度是"一次回复"或"一次工具调用"。
2. **奖励通常只在末尾**（稀疏、结果导向），所以需要 group 采样或 critic 来估基线。
3. **环境很慢**（工具、容器、测试），所以 rollout 必须异步、批量、可并发。
4. **上下文不可逆**：多轮里工具返回会被重新编码成 token，一旦和模型实际生成的 token 不一致，策略梯度就会偏。

### 1.2 目标函数与 PPO 的一句话版本

```text
max_θ  E_{τ~π_θ} [ R(τ) ]  −  β · KL(π_θ ‖ π_ref)
```

- `R(τ)`：整条轨迹的回报（通常是标量结果奖励）。
- `KL`：防止新策略跑离参考模型太远。
- PPO 用 **clip** 限制每次更新的比率 `π_θ/π_old`，避免一步更新过大。

实际实现里，KL 有两种放法（verl 两个开关）：

| 开关 | 含义 |
|---|---|
| `algorithm.use_kl_in_reward=True` | KL 作为奖励惩罚项，加在 reward 上 |
| `actor_rollout_ref.actor.use_kl_loss=True` | KL 作为单独的 loss 项 |

两者选其一或按配方配置，不要重复惩罚。

### 1.3 为什么 Agentic RL 比单轮 RL 难

| 难点 | 具体表现 | 工程对策 |
|---|---|---|
| 长程 | 几十到几百轮工具调用 | 异步 rollout、超时、失败隔离 |
| 稀疏奖励 | 只有最后测试通过才给 1 | 结果奖励 + 中间 shaping（谨慎） |
| 上下文不一致 | 工具返回重编码后 token 对不上 | token-in-token-out、Gateway 记账 |
| 环境慢 | 容器启动、pytest 几分钟 | 远程沙箱、并发、warm pool |
| 非平稳 | 并发会话相互影响 | 每 session 独立状态、TQ 解耦 |
| 信用分配 | 多角色/多步，谁贡献了奖励 | 共享奖励、角色奖励、过程奖励 |

---

## 2. 三种训练范式：SFT / RLVR / Agentic RL

| 维度 | SFT | RLVR（可验证奖励 RL） | Agentic RL |
|---|---|---|---|
| 数据 | (prompt, 标准答案/轨迹) | (prompt, 可验证答案) | (prompt, 环境/任务) |
| 奖励 | 无（交叉熵） | 规则校验：答案对/错 | 环境结果：测试、补丁、任务完成 |
| 轨迹 | 单条 | 单轮或短多轮 | 长程多轮、工具调用 |
| 典型配方 | `train_sft.sh` | `char_count`、`r1`、`dapo` | `swe_agent`、uni-agent SWE、`retool` |
| 难点 | 数据质量 | 奖励设计、过拟合 | 环境、并发、轨迹对齐、信用分配 |

口诀：**SFT 学格式，RLVR 学对错，Agentic RL 学过程。**

三者不是互斥的：常见路径是 SFT → RLVR → Agentic RL；`char_count` 配方就是先 SFT 再 GRPO 的例子。

---

## 3. verl：RL 训练引擎

### 3.1 组件地图

| 组件 | 作用 | 代码/文档位置 |
|---|---|---|
| PPO Trainer | 采样 → 计算优势 → 更新 actor | `verl/trainer/` |
| Actor / Ref / Critic | 策略、参考模型、价值模型 | `verl/workers/` |
| Rollout Engine | vLLM / SGLang 生成 | `actor_rollout_ref.rollout` |
| Reward Manager | 规则奖励、模型奖励、自定义函数 | `reward.custom_reward_function` |
| AgentLoop | 用户自定义 agent 循环 | `verl/experimental/agent_loop/` |
| LLMServerClient | 客户端到推理引擎的代理 | `verl/workers/rollout/llm_server.py` |
| TransferQueue | rollout 与 trainer 异步解耦 | `verl/utils/transferqueue_utils.py` |

### 3.2 一次 PPO step 的顺序

```text
1. trainer 从 dataloader 取一个 batch
2. rollout：把 batch 交给 AgentLoopManager / AgentFramework
3. 每个 prompt 生成 n 条轨迹（GRPO 的 group）
4. 计算奖励（规则 / 模型 / 自定义函数）
5. 计算优势（GAE / GRPO group / RLOO）
6. actor 更新若干 epoch（PPO clip + KL）
7. ref 模型同步（按需）
8. 记录指标、保存 checkpoint
```

### 3.3 AgentLoop：verl 的 agent 接口

核心契约（`docs/advance/agent_loop.rst`）：

```python
class AgentLoopBase(ABC):
    async def run(self, sampling_params, **kwargs) -> AgentLoopOutput: ...

class AgentLoopOutput(BaseModel):
    prompt_ids: list[int]
    response_ids: list[int]
    response_mask: list[int]   # 1=模型生成，0=工具/环境上下文
```

要点：

- **一个 prompt 只返回一条轨迹**；多轨迹"仍在讨论中"。
- `AgentLoopOutput.response_mask` 已经决定了哪些 token 参与 loss。
- 数据集里可以用 `agent_name` 选择不同 AgentLoop（如 `tool_agent_loop` / `single_turn_agent_loop`），但它们**共用同一个 policy**。
- 启用条件：`data.return_raw_chat=True`、`actor_rollout_ref.rollout.mode=async`。

### 3.4 为什么是 token-in-token-out，而不是 chat API

verl 文档给了一个非常关键的工程理由：

> 把工具调用后的消息用 chat template 重新编码，得到的 token 和模型实际生成的 token **不一定相同**（tool parser 会改写内容、decode-encode 有损）。对推理服务无所谓，对 RL 是致命的——轨迹会偏离策略分布。

所以 AgentLoop 直接拿 `prompt_ids` 调 `LLMServerClient.generate`，拿回 `response_ids`，而不是"聊天消息 → 再编码"。

这也是 uni-agent 的 Gateway 存在的根本原因：**替任意 HTTP Agent 做同样的记账**。

### 3.5 GRPO 在 verl 里怎么开

```bash
algorithm.adv_estimator=grpo \
actor_rollout_ref.rollout.n=8 \
data.train_batch_size=... \
actor_rollout_ref.actor.ppo_mini_batch_size=...
```

- 每个 prompt 采样 `n` 条回复，组成一个 group。
- 优势 = 组内归一化：`(r_i − mean(r)) / std(r)`。
- 不需要 critic（省显存、省一个模型）。
- 全组奖励相同时优势为 0，可以用 `filter_groups` 丢掉这类组（DAPO 的动态采样）。

### 3.6 PPO / GRPO / DAPO / RLOO 对照

| 算法 | 基线 | 是否需要 critic | 典型配置 |
|---|---|---|---|
| PPO | GAE + value function | 是 | `adv_estimator=gae` |
| GRPO | 组内均值/方差 | 否 | `adv_estimator=grpo`, `rollout.n>1` |
| RLOO | leave-one-out 均值 | 否 | `adv_estimator=rloo` |
| DAPO | GRPO + clip-higher + 动态采样 + token-level loss + 过长惩罚 | 否 | `dapo` 配方 |

---

## 4. verl-recipe：配方怎么读、怎么选

### 4.1 一个配方的解剖

每个 recipe 目录基本都长这样：

```text
<recipe>/
├── README.md              # 任务、数据、硬件、跑法
├── REQUIRED_VERL.txt      # 配套 verl 版本（tag / commit / main）
├── config/                # trainer / agent 配置
├── 数据准备脚本            # prepare_data.py / process_dataset.py
├── reward*.py             # 奖励函数
├── agent loop / 入口       # *_agent_loop.py / main_*.py
└── run_*.sh               # 启动脚本
```

**先读 `REQUIRED_VERL.txt`**，它决定你要装哪个 verl；版本不匹配是最常见的失败原因。

### 4.2 配方选型表（该提交）

| 配方 | 任务 | 算法 | 适合学什么 |
|---|---|---|---|
| `char_count` | 数数（可验证） | SFT + GRPO | 最小 RLVR 闭环、单卡 8GB |
| `r1` | 数学推理 | GRPO | R1 复现、长 CoT |
| `dapo` | 数学 | DAPO | clip-higher、动态采样、过长惩罚 |
| `retool` | 工具调用 | GRPO | 多轮工具、sandbox reward |
| `swe_agent` | SWE 代码 | GRPO | SWE-agent + Docker + ModelProxy + patch reward |
| `langgraph_agent` | 数学表达式 | GRPO | 用 LangGraph 写 AgentLoop |
| `collabllm` | 多轮协作 | RL | 多轮奖励聚合（准确率/互动性/token 成本） |
| `fault_recover` | 容错 | PPO | AgentLoop 故障恢复 |
| `spo` / `sppo` | 多轮 | 变体 | 多轮 RL 算法对比 |

### 4.3 配方里的通用套路

1. **数据**：verl 风格 parquet，至少 `prompt` + `reward_model.ground_truth`；Agent 场景还要 `extra_info`（镜像、仓库、元数据）。
2. **奖励**：`custom_reward_function.path/name` 指向一个 Python 函数。
3. **Agent**：`agent_loop_config_path` 指定 agent loop 配置（或 `agent_loop_manager_class` 换成 uni-agent）。
4. **采样**：`rollout.n` 是 GRPO 的 group size；评估用 `val_kwargs.n`。
5. **批量**：`train_batch_size` 与 `ppo_mini_batch_size` 有整除/倍数关系，不同模式约束不同。

### 4.4 一个最小启动命令的形状

```bash
python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  data.train_files=... data.val_files=... \
  actor_rollout_ref.model.path=... \
  actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.agent.agent_loop_config_path=... \
  custom_reward_function.path=... custom_reward_function.name=... \
  trainer.total_epochs=... trainer.n_gpus_per_node=...
```

---

## 5. uni-agent：Agentic RL 的运行时

### 5.1 四层抽象

| 抽象 | 负责什么 | 一句话 |
|---|---|---|
| `Sandbox` | 执行环境 | 容器、命令、文件、上传下载 |
| `Tool` / `Toolbox` | 模型可见的动作 | schema + 有状态的 `run()` |
| `Agent` | 谁解题、循环怎么跑 | 白盒自己跑循环，黑盒启动外部 harness |
| `Task` | 一个可运行任务 | 起沙箱、建 Agent、算奖励、返回 `TaskResult` |

上层再叠两个系统层：

- **Gateway**：模型 API ↔ rollout 引擎，负责 token 级记账。
- **Framework**：批量调度、奖励选择、轨迹写 TransferQueue。

### 5.2 Gateway 记的是什么账

一条 `Trajectory`（`uni_agent/gateway/session/types.py`）：

```text
prompt_ids          初始 prompt 的 token
response_ids        模型生成 + 轮间上下文 token
response_mask       1=模型生成（参与 loss），0=工具/上下文（不参与）
response_logprobs   生成侧 logprob（异步/off-policy 校正用）
chain_id            会话内第几条链
extra_fields        role / policy_name / session_group_id / ...
```

Gateway 还处理三件容易忽略的事：

| 机制 | 作用 |
|---|---|
| `enable_last_assistant_rollback` | 只改写最后一条 assistant 时回滚复用原链，避免冗余轨迹 |
| `coalesce_reserved_exact_requests` | 同一 session 内完全相同的在途请求合并，吸收传输重试 |
| `use_tree_trajectory_manager` | 用前缀树共享多条链的历史（默认关闭） |

### 5.3 Framework 的批量与奖励

- 一个 prompt 跑 `rollout.n` 个 session；每个 session 独立 Gateway session。
- 奖励来源优先级（`uni_agent/framework/framework.py` 的 `_select_reward_source`）：

```text
自定义 Reward Worker + custom scorer  >  runner 返回的 reward  >  Reward Worker  >  无奖励（rm_scores=0）
```

- 轨迹写入 TransferQueue：
  - prompt 级：`{uid}`
  - 轨迹级：`{uid}_{session_index}_{trajectory_index}`
- 失败隔离：一个 session 失败不影响兄弟 session；只有全部失败才让整个 batch 报错。

### 5.4 `mask_unfinished_episode` 到底 mask 了什么

- 只把 `response_mask` / `loss_mask` 清零；
- **`rm_scores` 里仍然保留奖励**；
- 所以它不贡献梯度，但仍参与 GRPO 组均值/方差，仍要付一次前向+反向。

一句话：**它让"没跑完"的样本不教模型，但仍会影响同组其他样本的优势。**

### 5.5 多智能体 / 多策略

uni-agent 的 `examples/multi_policy` 提供了完整的 MARL 形态：

```text
一个样本 → 一个 session group
  ├─ role=planner  → policy_1 → URL 1
  ├─ role=coder    → policy_2 → URL 2
  └─ role=reviewer → policy_3 → URL 3
        ↓
  外部 MAS 进程（或自写编排器）按角色调用 URL
        ↓
  finalize 所有 role session → 轨迹带 role/policy 标签
        ↓
  团队奖励广播 → TQ → 每个 policy 的 trainer 各取各的轨迹
```

三种拓扑：

| 拓扑 | 训练对象 | 资源 | 适用 |
|---|---|---|---|
| 单策略·单轨迹 | 1 个 policy | 1× | 快速验证、LangGraph 多角色图 |
| 单策略·多角色多轨迹 | 1 个 policy | ~1× | 按角色筛选/分析轨迹 |
| 多策略·每角色一个 policy | N 个 policy | N× | 角色专精（示例 24 GPU） |

---

## 6. 三个项目如何拼成一条训练链路

### 6.1 总图

```text
数据（parquet）
  ↓
verl Trainer（PPO/GRPO）
  ↓  actor_rollout_ref.rollout
Rollout Adapter
  ├─ verl 原生：AgentLoopManager / AgentLoopBase
  └─ uni-agent：AgentFrameworkRolloutAdapter
        ↓
   Agent 运行时（Task / Agent / Tool / Sandbox）
        ↓
   模型请求（OpenAI / Anthropic 协议）
        ↓
   Gateway Session（记账）
        ↓
   vLLM / SGLang（真正生成 token）
        ↓
   Trajectory（prompt_ids / response_ids / mask / logprobs）
        ↓
   奖励（规则 / 测试 / 模型）
        ↓
   TransferQueue
        ↓
   verl Trainer 更新参数
```

### 6.2 两条推理路径

| 路径 | 链路 | 是否产出 token 轨迹 | 用途 |
|---|---|---|---|
| 外部 API | Task → Agent → 外部模型 | 否 | 评测、调试 |
| verl Gateway | Task → Agent → Gateway → vLLM | 是 | 训练、可复现推理 |

### 6.3 分工表

| 层 | verl | uni-agent | verl-recipe |
|---|---|---|---|
| 训练算法 | ✅ PPO/GRPO/DAPO | 复用 verl | ✅ 配方级参数 |
| 轨迹捕获 | AgentLoop | ✅ Gateway | 复用 verl AgentLoop |
| 环境/沙箱 | 不自带 | ✅ 多 provider | ✅ 任务级 Docker/远程 |
| 奖励 | RewardManager | ✅ Task/Worker | ✅ 每配方自定义 |
| 多智能体 | ❌（单 policy） | ✅ session group + 多 policy | ❌（单 agent 配方） |
| 可运行示例 | 少量 | 多 | ✅ 大量 |

---

## 7. 奖励设计笔记

### 7.1 结果奖励 vs 过程奖励

| 类型 | 例子 | 优点 | 风险 |
|---|---|---|---|
| 结果奖励 | 测试通过、答案精确匹配 | 难作弊、实现简单 | 稀疏、信用分配难 |
| 过程奖励 | 每步格式、工具使用、计划质量 | 信号密 | 容易被 reward hacking |
| 混合 | 结果为主 + 过程小权重 | 兼顾 | 权重难调 |

配方里的实际做法：

| 配方/任务 | 奖励 |
|---|---|
| `char_count` | 精确匹配 + 格式 |
| `r1` | 数学答案校验 |
| `swe_agent` | patch 匹配（精确/部分/错误文件分档） |
| uni-agent SWE | 沙箱里跑测试 → `resolved` |
| `collabllm` | 准确率 + 互动性 + token 成本加权 |

### 7.2 团队奖励与信用分配

- 多智能体默认是**共享团队奖励**：最终结果广播给所有角色。
- 这会让"搭便车"的角色也拿到奖励；改进方式：
  1. 角色奖励 shaping：用 `TaskResult.extra_info` 里的角色信号；
  2. 过程奖励：每步/每角色单独打分；
  3. 只训练关键角色（例如只训 coder，planner/reviewer 用固定模型）。
- 在 uni-agent 里，**默认的 `_select_reward_source` 会把同一个分广播给所有 role 轨迹**；要按角色区分，需要继承 `MultiAgentGatewayFramework` 重写。

### 7.3 奖励作弊的常见形态

| 作弊 | 例子 | 对策 |
|---|---|---|
| 格式套利 | 只输出答案不推理 | 校验过程/增加格式约束 |
| 测试作弊 | 改测试文件 | 固定测试、禁止改测试 |
| 补丁匹配套利 | 套用参考 patch 的模式 | 用真实测试奖励 |
| 长度套利 | 越长越好 | 长度惩罚/成本项 |
| 团队搭便车 | 不干活也拿分 | 角色信号/过程奖励 |

---

## 8. 训练稳定性与工程坑

### 8.1 轨迹对齐（最重要）

- 不要在 RL 训练中使用会**改写历史**的 history processor（如 `last_n_observations`、`closed_window`）。
- 需要控上下文时，在**文本进入历史之前**截断（如 `max_observation_length`）。
- 否则 rollout 轨迹与 PPO 更新时的 token 序列不一致，轻则 KL 爆炸，重则完全不收敛。

### 8.2 mask 语义

| 字段 | 含义 |
|---|---|
| `response_mask` | 1=模型生成，0=工具返回/上下文 |
| `loss_mask` | 实际参与 loss 的 token（通常等于 response_mask） |
| `rm_scores` | 稀疏奖励，通常只在最后一个 token 位置有值 |

### 8.3 稳定性旋钮

| 旋钮 | 作用 |
|---|---|
| `clip_ratio_low/high` | PPO 比率裁剪 |
| `use_kl_loss` / `kl_loss_coef` | 约束策略漂移 |
| `entropy_coeff` | 鼓励探索（过大不收敛） |
| `filter_groups` | 丢掉全对/全错的组（GRPO 无优势） |
| `overlong_buffer_len` / penalty | 过长惩罚（DAPO） |
| `rollout_log_probs` / TIS | 异步 off-policy 校正 |

### 8.4 批量与并发

- `train_batch_size`、`ppo_mini_batch_size`、`rollout.n` 三者要满足各自约束。
- 多策略 `separate_async`：`train_batch_size = parameter_sync_step × ppo_mini_batch_size`。
- 并发上限：uni-agent 的 `max_concurrent_sessions`、Gateway `gateway_count`、沙箱容量要匹配。

### 8.5 版本与依赖

- 每个 recipe 的 `REQUIRED_VERL.txt` 是权威版本。
- uni-agent 把 verl 作为 workspace member，与 verl-recipe 的 pin 不同，**不要混装**。
- Ray worker 与 driver 的 Python、驱动、包版本必须一致。

### 8.6 可观测性

- verl：console / file / wandb / tensorboard。
- uni-agent：`agent_framework.log_dir` 下的 `framework.log`、`task.log`、`trajectory.json/npz`。
- 多智能体：`agents/<role>/` 分角色轨迹；TQ 里带 `role/policy_name` 标签。
- Ray dashboard 看资源与长尾会话。

---

## 9. 从 0 到 1 的实战路线

### Phase 0：跑通最小 RLVR（1 天）

```bash
# char_count：单卡 8GB，SFT + GRPO 全链路
pip install verl==0.6.1
python3 create_dataset.py
bash train_sft.sh
bash train_grpo.sh
```

验收：验证分数从 SFT 的 ~0.43 提到 GRPO 的 ~0.6（README 数据）。

### Phase 1：单 agent 多轮（2–3 天）

- 选 `retool` 或 `langgraph_agent`，理解 `agent_loop_config_path`、工具、多轮 mask。
- 验收：能生成多轮轨迹，`response_mask` 里工具 token 为 0，奖励正确回传。

### Phase 2：代码 Agent（1 周）

- 用 `swe_agent` 配方（旧提交，单机 Docker）或 uni-agent + SWE-bench/SWE-reBench。
- 验收：一个 batch 能跑完，沙箱里测试执行成功，reward 非零，checkpoint 正常保存。

### Phase 3：规模化 / 多智能体（按需）

- 单策略多角色：uni-agent `multi_policy`，`role_policy_mapping` 全部指向同一 policy。
- 多策略：planner/coder/reviewer 各一个 policy，按示例分配 GPU。
- 验收：每个 role 都有轨迹、TQ 记录带 role/policy 标签、每个 policy 都有 loss 下降。

### 每阶段都要看的指标

| 指标 | 看什么 |
|---|---|
| `reward` / `acc` | 是否真的在涨 |
| `response_len` | 是否长度作弊 |
| `kl` | 是否漂移过大 |
| `clip_ratio` | 更新是否被大量裁剪 |
| `num_turns` | 是否退化成单轮 |
| `finished` 比例 | 长程任务是否大量超时 |
| 失败原因 | 沙箱、超时、格式、工具 |

---

## 10. 速查表与术语

### 10.1 配置键速查

| 配置 | 含义 |
|---|---|
| `algorithm.adv_estimator` | `gae` / `grpo` / `rloo` / `grpo_loo` |
| `actor_rollout_ref.rollout.n` | 每个 prompt 的采样数（GRPO group） |
| `actor_rollout_ref.rollout.mode` | `async` 才能用 AgentLoop |
| `data.return_raw_chat` | 把原始 chat 传给 AgentLoop |
| `actor_rollout_ref.rollout.agent.agent_loop_config_path` | AgentLoop 配置 |
| `custom_reward_function.path/name` | 自定义奖励 |
| `trainer.total_epochs` / `total_training_steps` | 训练时长（不同 trainer 用不同字段） |
| `transfer_queue.enable` | 异步轨迹队列 |
| `agent_framework.gateway_count` | Gateway actor 数（uni-agent） |
| `agent_runners.<name>.max_concurrent_sessions` | 每 runner 并发（uni-agent） |
| `mask_unfinished_episode` | 未完成 episode 是否清零 loss mask |

### 10.2 代码入口速查

| 想找 | 去哪里 |
|---|---|
| AgentLoop 接口 | `verl/experimental/agent_loop/agent_loop.py` |
| AgentLoop 设计说明 | `verl/docs/advance/agent_loop.rst` |
| Agentic RL 入门 | `verl/docs/start/agentic_rl.rst` |
| 最小 GRPO 例子 | `verl-recipe/char_count/` |
| SWE agent 配方 | `verl-recipe/swe_agent/` |
| LangGraph 配方 | `verl-recipe/langgraph_agent/` |
| Gateway 记账 | `uni-agent/uni_agent/gateway/session/session.py` |
| 批量调度与 TQ | `uni-agent/uni_agent/framework/framework.py` |
| 多智能体多策略 | `uni-agent/examples/multi_policy/` |
| 任务与奖励 | `uni-agent/uni_agent/tasks/` |

### 10.3 术语表

| 术语 | 含义 |
|---|---|
| 轨迹 / trajectory | 一条 token 级训练样本 |
| rollout | 用当前策略采样轨迹 |
| group | GRPO 里同一 prompt 的 n 条采样 |
| advantage | 相对基线的好坏，GRPO 用组内归一化 |
| KL | 与参考策略的散度，防漂移 |
| clip | PPO 限制更新幅度 |
| mask | 哪些 token 参与 loss |
| TQ / TransferQueue | rollout 与 trainer 的异步队列 |
| session / chain | Gateway 会话 / 会话内一条对话链 |
| MAS | 多智能体系统（multi-agent system） |
| RLVR | 可验证奖励的强化学习 |

---

## 附：三句话总结

1. **verl 是引擎**：PPO/GRPO 的采样、优势、更新、调度都在这里；AgentLoop 是它给 agent 场景开的接口。
2. **verl-recipe 是模板**：每个配方是一套"数据 + 奖励 + agent loop + 启动脚本"，用 `REQUIRED_VERL.txt` 锁版本。
3. **uni-agent 是运行时**：把任意 Agent 的模型请求经 Gateway 记成 token 轨迹，并支持多智能体、多策略和规模化并发。
