# verl 训练实现详解：从 main_ppo 到梯度

> 分析对象：`E:\learnnotes-vincent\notes\scrip\999-uni-agent\verl\verl\trainer\`（本地快照）
> 核对时间：2026-12-01；所有行号均基于本地快照
> **路径约定**：全文所有 `verl/verl/...` 均相对学习笔记根目录 `999-uni-agent/`，即完整路径为
> `E:\learnnotes-vincent\notes\scrip\999-uni-agent\verl\verl\...`
> （注意：`verl` 仓库与 `uni-agent-main` 是同级目录；`examples/` 位于 `uni-agent-main/` 下。）
> 姊妹篇（与本文件同目录）：《verl-main_ppo-解读.md》（入口与配置）、《verl-PPO训练过程-解读.md》（算法流程）
>
> 本文回答四个问题：
> 1. `verl/verl/trainer/main_ppo.py` 怎么把训练"跑起来"？
> 2. 四个模型在代码里分别是什么类、怎么构造、提供哪些方法？
> 3. 奖励、优势函数、损失数据分别在哪里算、长什么样？
> 4. 梯度、反向传播、参数更新、权重同步是怎么落到 GPU 上的？

---

## 0. 一图看懂调用关系

### 0.1 进程与角色拓扑

```mermaid
flowchart TB
    subgraph Driver["Driver 进程（CPU）"]
        M["main_ppo.main()"] --> RP["run_ppo()"]
        RP --> TR["TaskRunnerV1（Ray actor）"]
        TR --> PT["PPOTrainer"]
        PT --> RB["ReplayBuffer"]
        PT --> RLM["RewardLoopManager（driver 侧句柄）"]
        PT --> CEM["CheckpointEngineManager"]
    end

    subgraph Pool["训练 GPU 资源池 global_pool（每卡一个 Ray worker）"]
        WG1["Ray Worker 0<br/>WorkerDict: ActorRolloutRefWorker + TrainingWorker(critic)"]
        WG2["Ray Worker 1<br/>WorkerDict: ActorRolloutRefWorker + TrainingWorker(critic)"]
    end

    subgraph Rollout["Rollout 副本（同卡 server 模式）"]
        S1["vLLM / SGLang Server 0"]
        S2["vLLM / SGLang Server 1"]
    end

    subgraph RLW["reward_loop_worker_*（Ray actors, CPU）"]
        RW1["RewardLoopWorker"]
    end

    subgraph ALW["AgentLoopWorker（Ray actors, CPU）"]
        AW1["AgentLoopWorkerTQ / uni-agent Adapter"]
    end

    TR -->|"初始化"| WG1 & WG2
    PT -->|"LLMServerManager.create"| S1 & S2
    WG1 -.->|"init_hybrid / 共享 GPU"| S1
    WG2 -.-> S2
    AW1 -->|"HTTP generate"| S1 & S2
    AW1 -->|"compute_score.remote"| RW1
    PT -->|"generate_sequences"| AW1
    PT -->|"update_weights"| CEM
    CEM -->|"naive: 进程内权重拷贝"| S1
    CEM -->|"nccl/nixl: 跨进程传输"| S2
```

三个关键事实：

1. **训练代码只在 `PPOTrainer`（driver）和 Ray Worker 里运行**，`verl/verl/trainer/main_ppo.py` 不参与任何张量计算。
2. **actor、ref、critic 在同一批 training worker 进程里**（每个 GPU 一个 Ray worker）；rollout 是**同卡的独立 server 进程**（vLLM/SGLang），通过 HTTP 提供服务。
3. **奖励和采样可以发生在 driver 之外**：agent loop worker 在 rollout 期间直接调 reward worker 打分，结果写进 TransferQueue，driver 训练时只读。

### 0.2 一个训练 step 的调用链

```mermaid
sequenceDiagram
    participant D as PPOTrainer(driver)
    participant TQ as TransferQueue
    participant RB as ReplayBuffer
    participant A as ActorRolloutRefWorker
    participant C as TrainingWorker(critic)
    participant R as RewardLoopWorker

    Note over D: enter step()
    D->>RB: sample(batch_size)
    RB->>TQ: kv_list / kv_clear（轮询+逐出）
    RB-->>D: KVBatchMeta(keys)

    D->>A: compute_log_prob(batch)
    A->>A: infer_batch → FSDPEngineWithLMHead
    A-->>TQ: 写回 log_probs / entropy

    D->>A: compute_ref_log_prob(batch)
    A->>A: self.ref.infer_batch（forward_only）
    A-->>TQ: 写回 ref_log_prob

    D->>C: infer_batch(batch)
    C->>C: FSDPEngineWithValueHead
    C-->>TQ: 写回 values

    D->>D: 组装 rewards + advantage（CPU）
    D->>TQ: 写回 advantages / returns

    D->>C: train_mini_batch(batch)
    C->>C: zero_grad → forward → backward → clip → step
    C-->>D: metrics（loss / grad_norm）

    D->>A: update_actor(batch)
    A->>A: train_mini_batch → FSDPEngineWithLMHead
    A-->>D: metrics（pg_loss / pg_clipfrac / entropy）

    D->>A: update_weights(global_steps)
    A->>A: get_per_tensor_param → rollout.update_weights
```

### 0.3 全局调用表

> 说明：下面表格里的 "worker 方法" 在物理上可能落在同一个 Ray 进程（`WorkerDict` 把 actor/ref/critic 合在一起），但 driver 侧是按角色子控制器分别调用的。

| 阶段 | driver 方法（`verl/verl/trainer/ppo/v1/trainer_base.py`） | worker 方法 | engine 方法 |
|---|---|---|---|
| old_log_prob | `_compute_old_log_prob` (1634) | `ActorRolloutRefWorker.compute_log_prob` (710) | `TrainingWorker.infer_batch` (399) → `BaseEngine.infer_batch` → `FSDPEngine.forward_backward_batch` (728) |
| ref_log_prob | `_compute_ref_log_prob` (1695) | `compute_ref_log_prob` (703) | 同上（`self.ref`） |
| values | `_compute_values` (1721) | `critic_wg.infer_batch` | `FSDPEngineWithValueHead` |
| critic 更新 | `_update_critic` (1804) | `critic_wg.train_mini_batch` (244) | `BaseEngine.train_batch` (113) |
| actor 更新 | `_update_actor` (1827) | `actor_rollout_wg.update_actor` (720) → `self.actor.train_mini_batch` | 同上（`self.actor`） |
| 权重同步 | `checkpoint_manager.update_weights` | `ActorRolloutRefWorker.update_weights` (735) | `get_per_tensor_param` (981) |

---

## 1. 入口：main_ppo 如何把训练跑起来

### 1.1 三行核心代码

```python
# verl/verl/trainer/main_ppo.py
@hydra.main(config_path="config", config_name="ppo_trainer", version_base=None)
def main(config): ...
```

**先厘清一个容易混淆的点**：`config_name="ppo_trainer"` 只决定 Hydra 加载哪个**配置根文件**（`verl/verl/trainer/config/ppo_trainer.yaml`），它**不决定训练器类型**。真正决定训练器的是这个 YAML 里的两个键：

| 配置项 | 默认值 | 作用 |
|---|---|---|
| `trainer.use_v1` | `true`（`verl/verl/trainer/config/ppo_trainer.yaml:232`） | 选 `TaskRunnerV1` 还是 v0 的 `TaskRunner` |
| `trainer.v1.trainer_mode` | `sync`（`verl/verl/trainer/config/ppo_trainer.yaml:238`） | 注册表键，决定 `get_trainer_cls()` 返回哪个训练器类 |

所以在**没有任何 override** 的情况下：入口加载 `verl/verl/trainer/config/ppo_trainer.yaml` → `use_v1=true` → `trainer_mode=sync` → 构造 `PPOTrainerSync`（`verl/verl/trainer/ppo/v1/trainer_sync.py:24`）。**"默认跑 sync"是配置里的默认值，不是 `config_name` 的语义。**

要切异步，改的是 `trainer.v1.trainer_mode=colocate_async|separate_async`（deepswe 配方就是这样覆盖的），而不是换 `config_name`；`config_name` 只会换成另一个配置根文件（如 `verl/verl/trainer/config/ppo_megatron_trainer.yaml`）。

`main()` 做三件事（`verl/verl/trainer/main_ppo.py:170-196`）：

```python
auto_set_device(config)                 # NPU 自动切 device
validate_config(...)                    # 校验 ref/critic 开关
run_ppo(config, TaskRunnerV1 if config.trainer.use_v1 else main_ppo_v0.TaskRunner)
```

`run_ppo()`（35-103）做两件事：初始化 Ray（runtime_env 合并），然后：

```python
runner = task_runner_class.remote()
ray.get(runner.run.remote(config))
```

**训练入口的本质**：把整个配置对象序列化，扔给一个 Ray actor，让它在独立进程里构造 `PPOTrainer` 并跑 `fit()`。driver 只负责等待和最终退出。

### 1.2 TaskRunnerV1 的六步

`TaskRunnerV1.run()`（`verl/verl/trainer/main_ppo.py:137-167`）：

```python
trainer_cls = get_trainer_cls(config.trainer.v1.trainer_mode)   # ① 默认 sync（verl/verl/trainer/config/ppo_trainer.yaml:238）；可选 colocate_async / separate_async
config.transfer_queue.enable = True                              # ② 强制开启 TQ
tq.init(config.transfer_queue)                                   # ③ 初始化 KV 存储
self.trainer = trainer_cls(config=config)                        # ④ 仅构造 Python 对象
self.trainer.init()                                              # ⑤ 起 worker / server / reward / checkpoint
self.init_agent_loop_manager()                                   # ⑥ 起采样端
self.trainer.fit(self.agent_loop_manager)                        # ⑦ 训练循环
```

**④ 和 ⑤ 的区分很重要**：

- `PPOTrainer.__init__`（`verl/verl/trainer/ppo/v1/trainer_base.py:120-137`）只做纯 Python 的事：读开关（`need_critic` / `need_reference_policy`）、建 `ReplayBuffer`（V1 用 `ReplayBuffer`，异步用 `ReplayBufferAsync`）、建指标累加器。不碰 Ray、不碰 GPU。
- `PPOTrainer.init()` = `_setup()` + `on_init_end()`（214-224），`_setup` 才是重活（226-394），下一节展开。

---

## 2. 四个模型在代码中的实现

### 2.1 总览

| 模型 | 配置段 | Worker 类 | 内部对象 | Engine（FSDP 后端时） | 模型类型 |
|---|---|---|---|---|---|
| Actor π_θ | `actor_rollout_ref.actor` | `ActorRolloutRefWorker` | `self.actor` = `TrainingWorker` | `FSDPEngineWithLMHead` | `language_model` |
| Reference π_ref | `actor_rollout_ref.ref` | 同一个 `ActorRolloutRefWorker` | `self.ref` = `TrainingWorker` | `FSDPEngineWithLMHead`（`forward_only=True`） | `language_model` |
| Critic V_ψ | `critic` | `TrainingWorker`（WorkerDict 子控制器） | — | `FSDPEngineWithValueHead` | `value_model` |
| Reward R_φ | `reward.reward_model` | 不是训练 worker：`RewardLoopWorker` + vLLM/SGLang server | — | 推理引擎（pooling） | `reward_model` |
| Rollout 副本 | `actor_rollout_ref.rollout` | `RolloutReplica`（server 进程） | `self.rollout` = `ServerAdapter` | vLLM/SGLang | 同一份 π 权重 |

关键代码位置：

- `ActorRolloutRefWorker`：`verl/verl/workers/engine_workers.py:453`
- `TrainingWorker`：`verl/verl/workers/engine_workers.py:78`
- `EngineRegistry.new`：`verl/verl/workers/engine/base.py:339`（按 `model_type + backend` 选引擎）
- FSDP 引擎注册：`verl/verl/workers/engine/fsdp/transformer_impl.py:1153`（language_model）、`:1615`（value_model）

### 2.2 资源池：谁是同一个 worker，谁单独起

`_init_resource_pool_mgr`（`verl/verl/trainer/ppo/v1/trainer_base.py:788-848`）决定角色到 worker/资源池的映射：

```python
role = ActorRolloutRef if need_reference_policy and not ref_in_actor else ActorRollout
role_worker_mapping[role] = ray.remote(ActorRolloutRefWorker)
mapping[role] = "global_pool"

if need_critic(config):
    role_worker_mapping[Role.Critic] = ray.remote(TrainingWorker)
    mapping[Role.Critic] = "global_pool"

# 奖励模型不注册 worker 类，只占资源池；由 RewardModelManager 起 server
mapping[Role.RewardModel] = "reward_pool" if enable_resource_pool else "global_pool"
```

三个要点：

1. **actor + rollout + ref 共用一个 worker group**：每个 GPU 上一个 `ActorRolloutRefWorker` 进程，里面同时持有 actor 引擎、ref 引擎（若需要）和 rollout server 的适配器。这就是 `actor_rollout_ref` 命名的由来。
2. **critic 是独立的 worker 类，但默认与 actor 共池**：两者都映射到 `global_pool`，`_setup` 里 `create_colocated_worker_cls(class_dict)`（`verl/verl/trainer/ppo/v1/trainer_base.py:306-317`，实现见 `verl/verl/single_controller/ray/base.py:1012`）把它们合成一个 `WorkerDict`，每个 GPU 的一个 Ray worker 进程里同时持有 actor 引擎、ref 引擎和 critic 引擎。driver 侧拿到的是按角色切分的子控制器（`all_wg["actor_rollout"]`、`all_wg["critic"]`），调用时只路由给对应子对象。
3. **奖励模型永不注册为训练 worker**：只保留资源池映射，真正的模型由 `RewardModelManager` 以推理 server 的形式拉起（`verl/verl/experimental/reward_loop/reward_model.py:27`）。

### 2.3 Actor：从配置到 FSDP 引擎

**构造链**（`verl/verl/trainer/ppo/v1/trainer_base.py:240-253, 327-330`；`verl/verl/workers/engine_workers.py:596-654`）：

```
config.actor_rollout_ref.actor (DictConfig)     # engine / optim / checkpoint / loss 超参
config.actor_rollout_ref.model (DictConfig)     # HF 模型与 tokenizer
  └─ omega_conf_to_dataclass → ActorConfig + model_config
       └─ TrainingWorkerConfig(model_type="language_model", model_config=..., ...)
            └─ TrainingWorker(config)
                 └─ EngineRegistry.new(model_type, backend=engine.strategy, ...)
                      └─ FSDPEngineWithLMHead(...)
                           └─ initialize() → _build_model_optimizer()
```

`TrainingWorker.__init__`（`verl/verl/workers/engine_workers.py:85-158`）里：

```python
initialize_global_process_group_ray()       # 建分布式进程组
self.engine = EngineRegistry.new(
    model_type=self.config.model_type,       # "language_model"
    backend=self.config.engine_config.strategy,  # "fsdp" / "fsdp2" / "megatron" / ...
    model_config=..., engine_config=..., optimizer_config=..., checkpoint_config=...)
```

`FSDPEngine.initialize()`（`verl/verl/workers/engine/fsdp/transformer_impl.py:207-238`）→ `_build_model_optimizer()`（592-631）：

```python
module = self._build_module()                 # HF AutoModel/AutoModelForCausalLM
if self._is_lora: module = self._build_lora_module(module)
module = self._build_fsdp_module(module)      # FSDP1 或 FSDP2 包装
if not engine_config.forward_only:
    optimizer = self._build_optimizer(module)
    lr_scheduler = self._build_lr_scheduler(optimizer)
```

FSDP 包装细节（389-500）：

| 项 | FSDP1 | FSDP2 |
|---|---|---|
| 包装 API | `FSDP(...)` | `fully_shard(...)` |
| 混合精度 | `MixedPrecision(param_dtype=bf16, reduce_dtype=fp32, buffer_dtype=fp32)` | `MixedPrecisionPolicy(param_dtype, reduce_dtype, cast_forward_inputs=True)` |
| fp16 损失缩放 | `ShardedGradScaler(growth_interval=400)` | 同左 |
| 参考模型省显存 | `forward_only=True → CPUOffload(offload_params=True)` | `forward_only=True → CPUOffloadPolicy(pin_memory=True)` |
| 分片策略 | `get_sharding_strategy(mesh, zero3_enable=reshard_after_forward)` | 同左 |

**Actor 对外的方法**（由 `@register(dispatch_mode=...)` 暴露给 driver）：

| 方法 | 位置 | 作用 |
|---|---|---|
| `init_model()` | `verl/verl/workers/engine_workers.py:544` | 构造 `self.ref` / `self.actor` / `self.rollout` |
| `set_loss_fn(ppo_loss)` | 535 | 把 loss 函数注入 `self.actor` |
| `compute_log_prob(data)` | 710 | `self.actor.infer_batch`，`compute_loss=False` |
| `update_actor(data)` | 720 | `self.actor.train_mini_batch` |
| `update_weights(...)` | 735 | 权重同步（见 §6） |
| `save_checkpoint/load_checkpoint` | 444-450 | 委托 `self.actor.engine` |

### 2.4 Reference：同一个 worker 里的第二个引擎

`init_model()`（548-594）：

```python
if "ref" in self.role:
    with open_dict(self.config.ref):
        self.config.ref.ppo_mini_batch_size = self.config.actor.ppo_mini_batch_size
        self.config.ref.ppo_micro_batch_size = self.config.ref.pop("log_prob_micro_batch_size", None)
        ...
    ref_config: ActorConfig = omega_conf_to_dataclass(self.config.ref)
    ref_config.model_config = deepcopy(model_config)
    ref_config.model_config.mtp = MtpConfig(enable=False)   # ref 不需要 MTP
    self.ref = self.ref_worker_cls(config=ref_training_config)
    self.ref.reset()
```

配置里 `verl/verl/trainer/config/ref/dp_ref.yaml` 写死 `fsdp_config.forward_only: True`，因此：

- 不建 optimizer / lr_scheduler（`_build_model_optimizer` 620-627）；
- FSDP 包装时开 **CPU offload**，参数大部分时间待在 CPU，只在 `compute_ref_log_prob` 时上卡；
- 与 actor 共享同一份 `model_config`（权重不共享，是独立副本），但 ref 永远冻结。

`ref_in_actor`（LoRA 场景）时，**不创建 `self.ref`**：`verl/verl/trainer/ppo/v1/trainer_base.py:338-339` 直接把 `ref_policy_wg = actor_rollout_wg`，前向时传 `no_lora_adapter=True`（`verl/verl/workers/engine_workers.py:404, 426`），等价于"关掉 adapter 的 actor"。

### 2.5 Critic：另一个模型类型的引擎

构造（`verl/verl/trainer/ppo/v1/trainer_base.py:264-287`）：

```python
critic_cfg: CriticConfig = omega_conf_to_dataclass(self.config.critic)
worker_cfg = TrainingWorkerConfig(
    model_type="value_model",              # ← 关键，决定用 FSDPEngineWithValueHead
    model_config=critic_cfg.model,
    engine_config=critic_cfg.engine,
    optimizer_config=critic_cfg.optim,
    checkpoint_config=critic_cfg.checkpoint,
)
self.role_worker_mapping[Role.Critic] = ray.remote(TrainingWorker)
```

随后（319-325）：

```python
self.critic_wg.reset()                                  # engine.initialize()
self.critic_wg.set_loss_fn(partial(value_loss, config=critic_cfg))
```

**模型结构**：critic 用同一个基座模型，但把 LM head 换成 1 维 value head。HF 侧通常加载成 `AutoModelForTokenClassification(num_labels=1)`（代码注释提到 Qwen3ForTokenClassification，`verl/verl/workers/engine/fsdp/transformer_impl.py:1633`），`FSDPEngineWithValueHead.prepare_model_outputs` 取 `output.logits.squeeze(-1)` 作为每个 token 的 value。

`infer_batch` 和 `train_mini_batch` 与 actor 完全同构，只是 loss 换成 `value_loss`。

### 2.6 Reward model：不是训练 worker，是推理 server

`RewardLoopManager.__init__`（`verl/verl/experimental/reward_loop/reward_loop.py:279-310`）：

```python
if self.config.reward.reward_model.enable:
    self.reward_model_manager = RewardModelManager(config.reward.reward_model, rm_resource_pool)
    self.reward_router_address = self.reward_model_manager.get_router_address()
self.reward_loop_workers_class = ray.remote(RewardLoopWorker)
self._init_reward_loop_workers()          # 纯 CPU actor，按节点轮询分布
```

`RewardModelManager`（`verl/verl/experimental/reward_loop/reward_model.py:27`）：

- 用**和 rollout 相同的 replica 类**（`get_rollout_replica_class(rollout_config.name)`，70 行）拉起 vLLM/SGLang server；
- 模型路径是 `reward.reward_model.model_path`，任务类型是 **discriminative / pooling**（不是生成）；
- 起一个 router/load balancer，worker 通过 HTTP 访问。

`RewardLoopWorker.compute_score_disrm`（`verl/verl/experimental/reward_loop/reward_loop.py:231-270`）：

```python
if engine_name == "vllm":
    output = await self._post_request({"model": ..., "input": prompt, "use_activation": False}, "classify")
    rm_score = output["data"][-1]["probs"][-1]
elif engine_name == "sglang":
    output = await self._post_request(..., "v1/embeddings")
    rm_score = output["data"][-1]["embedding"][-1]
```

**结论**：奖励模型在工程上是"一个带分类头的推理服务"，没有 optimizer、没有反向传播、不参与 `_setup` 的 WorkerGroup。

### 2.7 Rollout：同一份权重的推理副本

`LLMServerManager`（`verl/verl/workers/rollout/llm_server.py:364`）负责：

- 计算副本数：`world_size // (tp * dp * pp)`（434-470）；
- 为每个副本创建 `RolloutReplica`（vLLM/SGLang/TRT-LLM，389 行 `get_rollout_replica_class`）；
- hybrid 模式下 `server.init_hybrid(worker_group)` 让 server 复用训练 worker 的 GPU；
- 维护全局 load balancer 与 `LLMServerClient`（43 行）。

**它不是"第四个训练模型"**：没有参数更新逻辑，权重来自 actor 的 `get_per_tensor_param()`，由 checkpoint engine 推送（§6）。异步训练里，它的版本可能落后于 actor，这就是 `min/max_global_steps` 记录的来源。

### 2.8 Teacher（可选第五个）

`distillation` 启用时，`MultiTeacherModelManager` 起教师推理 server，`AgentLoopWorker._compute_teacher_logprobs` 在采样时取 top-k logprob（`verl/verl/experimental/agent_loop/agent_loop.py:1048-1072`），loss 换成 `distillation_ppo_loss`（`verl/verl/workers/engine_workers.py:643-646`）。默认关闭。

---

## 3. 奖励是怎么实现的

### 3.1 两条路径

| 路径 | 触发条件 | 计算位置 | 结果 |
|---|---|---|---|
| 规则 / 自定义函数 | `reward.reward_model.enable=false`，或提供 `reward.custom_reward_function` | `RewardLoopWorker`（采样期间，并行于 rollout） | `reward_score` + `reward_extra_info` |
| 判别式模型（disrm） | `reward.reward_model.enable=true` 且 `enable_resource_pool=true` | 同上，但 worker 内部 HTTP 调 RM server | 同上 |
| 同卡奖励模型 | `enable=true` 且 `enable_resource_pool=false` | **训练 step 内**，driver 调 `_compute_reward_colocate`（`verl/verl/trainer/ppo/v1/trainer_base.py:1529`） | `rm_scores` 写回 TQ |

`reward_loop_worker_handles` 的语义（`verl/verl/experimental/reward_loop/reward_loop.py:312-322`）：

```python
if not reward_model.enable or reward_model.enable_resource_pool:
    return self.reward_loop_workers     # 可以和 rollout 并行算奖励
return None                             # 同卡 RM，必须等采样完、rollout 睡下后再算
```

这也决定了 agent loop 里 `enable_async_reward = self.reward_loop_worker_handles is not None`（`verl/verl/experimental/agent_loop/agent_loop.py:986`）。

### 3.2 规则奖励的完整时序

```mermaid
sequenceDiagram
    participant AL as AgentLoopWorker
    participant RLW as RewardLoopWorker
    participant RM as NaiveRewardManager
    participant FN as default_compute_score / 自定义函数

    AL->>AL: 多轮 rollout 结束，得到 outputs[-1]
    AL->>AL: 拼 prompt+response 成 DataProto（含 raw_prompt/data_source/ground_truth）
    AL->>RLW: compute_score.remote(data)   （随机选一个 worker）
    RLW->>RM: run_single(data)
    RM->>RM: decode(response_ids)
    RM->>FN: compute_score(data_source, solution_str, ground_truth, extra_info)
    FN-->>RM: float 或 {"score": ..., ...}
    RM-->>RLW: {"reward_score": s, "reward_extra_info": {...}}
    RLW-->>AL: 同样结构
    AL->>AL: final_output.reward_score = s；extra_fields["reward_extra_info"] = ...
```

代码：

- `verl/verl/experimental/agent_loop/agent_loop.py:984-1046`：`_compute_score` 只给 `outputs[-1]` 打分，其余 output 复用同一个分数（`verl/verl/trainer/ppo/v1/agent_loop_tq.py:175-178` 广播）；
- `verl/verl/experimental/reward_loop/reward_manager/naive.py:34-99`：解码 → 调 `compute_score` → 兼容同步/异步函数（`inspect.iscoroutinefunction`）→ 返回 score 与额外信息；
- `verl/verl/experimental/reward_loop/reward_loop.py:138-155`：`compute_score_batch` 对 batch 内每条 `asyncio.create_task` 并发。

### 3.3 `rm_scores` 长什么样

两处组装，语义一致但实现不同：

**agent loop 路径**（`verl/verl/experimental/agent_loop/agent_loop.py:143-148`，`AgentLoopOutput.as_dict`）：

```python
rm_scores = torch.zeros_like(output["response_mask"], dtype=torch.float32)
rm_scores[-1] = reward_score        # 只放在最后一个 response token 上
```

**driver 侧组装**（`verl/verl/experimental/reward_loop/reward_manager/base.py:61-82`，`assemble_rm_scores`）：

```python
valid_response_length = attention_mask[:, prompt_length:].sum(dim=1)
rm_scores[arange, valid_response_length - 1] = scores   # 放在最后一个有效 token
```

于是整条轨迹的奖励表现为：**token 级张量，仅最后一个响应 token 非零，其余为 0**。这解释了两件事：

- GRPO 里 `scores = token_level_rewards.sum(dim=-1)` 直接得到标量奖励；
- GAE 里奖励从最后一个 token 往前按 γ 衰减反传。

### 3.4 写回 TQ

`AgentLoopWorkerTQ._agent_loop_postprocess`（`verl/verl/trainer/ppo/v1/agent_loop_tq.py:153-230`）：

```python
field = output.as_dict()                 # 含 rm_scores / rollout_log_probs / response_mask
field.update(kwargs)                     # 含 global_steps / uid / session_id / ...
field["loss_mask"] = field["response_mask"]
field["input_ids"] = cat(prompts, responses)
field["position_ids"] = ...
tq.async_kv_batch_put(keys=f"{uid}_{session_id}_{i}", fields=..., tags=...)
```

训练侧 `_step_once` 第 1 步取到的 `KVBatchMeta` 背后就是这些字段。

### 3.5 奖励的"额外信息"

`reward_extra_info`（如 `acc`、`passed_tests`、`num_turns`）不参与梯度，只用于：

- DAPO 组过滤（`algorithm.filter_groups.metric`，`_resolve_filter_groups_metric`，`verl/verl/trainer/ppo/v1/trainer_base.py:187-212`）；
- 日志与验证集统计（`_validate`，`verl/verl/trainer/ppo/v1/trainer_base.py:1115-1140`）；
- `_compute_metrics` 里的分类指标表。

---

## 4. 优势函数是怎么实现的

### 4.1 入口与输入组装

`PPOTrainer._compute_advantage`（`verl/verl/trainer/ppo/v1/trainer_base.py:1743-1802`）：

```python
fields = ["uid","response_mask","rm_scores","rollout_log_probs",
          "old_log_probs","ref_log_prob","values"]
data = tq.kv_batch_get(keys=batch.keys, partition_id=..., select_fields=fields)

data = DataProto(batch=data.to_padded_tensor())
data.batch["token_level_scores"] = data.batch["rm_scores"]
```

**注意两次格式转换**：

1. TQ 里是 **nested（jagged）张量**（一条轨迹一个变长序列）；
2. driver 上 `to_padded_tensor()` 变成 `(bsz, max_len)` 的 padded 张量，才能做组统计与逐 token 递推。

### 4.2 KL 惩罚（in-reward 模式）

```python
if self.config.algorithm.use_kl_in_reward:
    data, kl_metrics = apply_kl_penalty(data, kl_ctrl=self.kl_ctrl_in_reward,
                                        kl_penalty=self.config.algorithm.kl_penalty)
else:
    data.batch["token_level_rewards"] = data.batch["token_level_scores"]
```

`apply_kl_penalty`（`verl/verl/trainer/ppo/ray_trainer.py:78-117`）：

```python
kld = kl_penalty(old_log_probs, ref_log_prob, kl_penalty) * response_mask
token_level_rewards = token_level_scores - kl_ctrl.value * kld
kl_ctrl.update(current_kl=mean(kld), n_steps=batch_size)   # adaptive 时更新 β
```

`kl_ctrl` 在 `PPOTrainer.__init__` 建好（127 行）：`fixed` → β 固定；`adaptive` → 按 `target_kl` 调整（`verl/verl/trainer/ppo/core_algos.py:153-192`）。

### 4.3 rollout correction（可选）

```python
rollout_correction = (config.rollout_correction is not None
                      and "rollout_log_probs" in data.batch
                      and not bypass_mode)
if rollout_correction:
    data, is_metrics = compute_rollout_correction_and_add_to_batch(data, cfg)
```

`verl/verl/trainer/ppo/rollout_corr_helper.py:1013-1067`：

- 用 `old_log_probs / rollout_log_probs` 算 IS 权重（`rollout_is`：token/sequence 级，阈值截断或 IcePop 上下界）；
- `rollout_rs` 做拒绝采样，直接改写 `response_mask`（被拒 token 不参与训练）；
- 权重写入 `rollout_is_weights`，在 actor loss 里逐 token 相乘（`verl/verl/trainer/ppo/core_algos.py:1363-1365`）。

### 4.4 GAE（默认估计器）

`verl/verl/trainer/ppo/core_algos.py:216-263`，逐 token 从后往前：

```python
nextvalues = 0; lastgaelam = 0
for t in reversed(range(gen_len)):
    delta = rewards[:, t] + gamma * nextvalues - values[:, t]
    lastgaelam_ = delta + gamma * lam * lastgaelam
    nextvalues = values[:, t] * mask[:, t] + (1 - mask[:, t]) * nextvalues
    lastgaelam = lastgaelam_ * mask[:, t] + (1 - mask[:, t]) * lastgaelam
    advantages_reversed.append(lastgaelam)
advantages = stack(reversed)
returns = advantages + values
advantages = masked_whiten(advantages, response_mask)    # 有效 token 上零均值单位方差
```

两个实现细节：

- `response_mask=0` 的位置**冻结** `nextvalues` 与 `lastgaelam`，等价于"跳过工具返回的 token 做信用分配"；
- `masked_whiten` 只在有效 token 上做标准化，避免 padding 拉低方差。

### 4.5 GRPO 与多轨迹广播

`verl/verl/trainer/ppo/ray_trainer.py:235-247` 调 `compute_grpo_outcome_advantage`（`verl/verl/trainer/ppo/core_algos.py:268-331`）：

```python
scores = token_level_rewards.sum(dim=-1)          # 每条轨迹一个标量
for idx in groups: mean[idx] = mean(scores in group); std[idx] = std(scores in group)
A_i = (s_i - mean[g_i]) / (std[g_i] + eps)        # norm_adv_by_std_in_grpo=True
A_i 广播到该轨迹所有 token，再乘 response_mask
```

分组的 `index` 是 `data.non_tensor_batch["uid"]`（prompt 粒度的 uuid）。

**agent 场景的包装层** `compute_advantage_for_multi_trajectories`（`verl/verl/trainer/ppo/v1/utils.py:148-217`）：

```python
# 1) 每个 {uid}_{session_id} 只取 index 最大的 output 参与组统计
final_indices, row_to_local_index = ...
final_data = compute_advantage(data.select_idxs(final_indices), ...)
# 2) 取每条最终轨迹第一个有效 token 的 advantage 标量
first_nnz = final_data.batch["response_mask"].argmax(dim=1)
final_scores = final_data.batch["advantages"][arange, first_nnz]
# 3) 广播回同一 session 的所有 output 的所有 token
scores = final_scores[row_to_local_index].unsqueeze(-1) * response_mask
data.batch["advantages"] = scores
data.batch["returns"] = scores
```

含义：一次 agent 会话的成败，统一作为该会话所有输出轨迹的共同信号。

### 4.6 写回 TQ

```python
output = {"advantages": ..., "returns": ...}
if use_kl_in_reward: output["token_level_rewards"] = ...
if rollout_correction: output["rollout_is_weights"] = ...
tq.kv_batch_put(keys=batch.keys, partition_id=..., fields=output)
```

`_compute_advantage` 里用 `response_to_nested(...)` 把 padded 张量转回 nested 再写（`verl/verl/trainer/ppo/v1/trainer_base.py:1795-1800`）。

---

## 5. 损失数据与损失函数

### 5.1 actor 的数据视图

`TrainingWorker.train_mini_batch`（`verl/verl/workers/engine_workers.py:244-340`）接到的是一个 `TensorDict`，其中：

- `input_ids / position_ids / responses / response_mask` 等以 **nested** 形式存在（`pad_mode=NO_PADDING`）；
- `advantages / old_log_probs / ref_log_prob / rollout_is_weights` 也在同一 TensorDict 里，由 driver 经 dispatch 切成各 rank 的切片。

`ppo_loss`（`verl/verl/workers/utils/losses.py:57-155`）做的第一件事就是**选字段并转 padded**：

```python
fields = ["response_mask", "old_log_probs", "advantages"]
if "rollout_is_weights" in data: fields.append("rollout_is_weights")
if "ref_log_prob" in data: fields.append("ref_log_prob")
data = data.select(*fields).to_padded_tensor()

response_mask = data["response_mask"].to(bool)
old_log_prob = data["old_log_probs"]
advantages   = data["advantages"]
```

同时 `model_output`（引擎前向产物）里的 `log_probs` / `entropy` 通过 `no_padding_2_padding` 对齐成同样的 `(bsz, len)`：

```python
log_prob = no_padding_2_padding(model_output["log_probs"], data)
entropy  = no_padding_2_padding(model_output["entropy"], data)  # 若计算了
```

### 5.2 损失的三部分

```python
policy_loss = pg_loss                                   # ①
if entropy is not None:
    policy_loss -= entropy_coeff * entropy_loss         # ②
if config.use_kl_loss:
    policy_loss += kl_loss_coef * kl_loss               # ③
```

#### ① pg_loss

由 `config.policy_loss.loss_mode` 分派（`get_policy_loss_fn`，`verl/verl/trainer/ppo/core_algos.py:70`）：

**vanilla**（1286-1376）：

```python
ratio = exp(clamp(log_prob - old_log_prob, -20, 20))
L1 = -A * ratio
L2 = -A * clamp(ratio, 1-eps_low, 1+eps_high)
L  = max(L1, L2)
if A < 0: L = min(-A * clip_ratio_c, L)          # 双裁剪，C=3.0
if rollout_is_weights is not None: L *= w        # IS 修正
pg_loss = agg_loss(L, response_mask, loss_agg_mode)
```

**gspo**（1546-1619，agent 配方默认）：

```python
seq_len = response_mask.sum(-1)
log_s  = (log_prob - old_log_prob).masked_sum / seq_len      # 序列级平均 log-ratio
log_s_t = log_prob - log_prob.detach() + log_s.detach()      # straight-through
s_t = exp(clamp(log_s_t, max=10))
L1 = -A * s_t
L2 = -A * clamp(s_t, 1-eps, 1+eps)
pg_loss = agg_loss(max(L1, L2), response_mask, loss_agg_mode)
```

#### ② 熵

```python
entropy_loss = agg_loss(entropy, response_mask, loss_agg_mode, ...)
policy_loss -= entropy_coeff * entropy_loss
```

`entropy` 由引擎在 `prepare_model_outputs` 里算（`verl/verl/workers/engine/fsdp/transformer_impl.py:1415-1427`），可走 `entropy_from_logits` 或 chunked 版本，支持 `torch.compile`。

#### ③ KL loss

```python
kld = kl_penalty(log_prob, ref_log_prob, config.kl_loss_type)   # 默认 low_var_kl (k3)
kl_loss = agg_loss(kld, response_mask, loss_agg_mode, ...)
policy_loss += kl_loss_coef * kl_loss
```

### 5.3 聚合：`agg_loss` 的并行不变性

`verl/verl/trainer/ppo/core_algos.py:1140-1206`。默认 `token-mean`：

```python
loss = masked_sum(loss_mat, loss_mask) / batch_num_tokens * dp_size
```

其中 `batch_num_tokens` 是**全局有效 token 数**：`FSDPEngine.forward_backward_batch` 在切 micro-batch 之前就通过 DP group 的 `all_reduce(SUM)` 算好并注入 `data`（`verl/verl/workers/engine/fsdp/transformer_impl.py:733-739`）。因此：

- 每个 rank 只用自己的局部 token 数做分子；
- 分母统一为全局 token 数；
- 再乘 `dp_size` 抵消 DDP/FSDP 对梯度的平均。

这保证 loss 与"DP 几卡、micro-batch 怎么切"无关，只与全局 batch 有关。其他模式（`token-sum` / `seq-mean-token-*`）同理，`seq-mean-*` 用 `global_batch_size` 归一。

### 5.4 critic 的 value loss

`verl/verl/workers/utils/losses.py:158-216` → `verl/verl/trainer/ppo/core_algos.py:2125-2185`：

```python
vpred_clipped = clip(vpreds, values - cliprange_value, values + cliprange_value)
loss1 = (vpreds - returns) ** 2
loss2 = (vpred_clipped - returns) ** 2
vf_loss = 0.5 * agg_loss(max(loss1, loss2), response_mask, ...)
```

`values` 是阶段 6 存进 TQ 的旧值（old baseline），`returns = advantages + values`（GAE）或与 advantages 相同（GRPO 下不使用 critic）。

---

## 6. 梯度、反向传播与参数更新

### 6.1 调用链

```
PPOTrainer._update_actor                    (verl/verl/trainer/ppo/v1/trainer_base.py:1827)
  └─ actor_rollout_wg.update_actor(batch)   (verl/verl/workers/engine_workers.py:720)
       └─ self.actor.train_mini_batch(batch)   (verl/verl/workers/engine_workers.py:244)
            └─ self.train_batch(mini_batch)    (verl/verl/workers/engine_workers.py:344)
                 └─ engine.train_batch(data, loss_function=self.loss_fn)   (verl/verl/workers/engine/base.py:113)
                      ├─ optimizer_zero_grad()
                      ├─ forward_backward_batch(...)      (verl/verl/workers/engine/fsdp/transformer_impl.py:728)
                      │    ├─ 计算全局 batch_num_tokens（DP all_reduce）
                      │    ├─ prepare_micro_batches(...)
                      │    └─ for micro_batch: forward_step → loss.backward()
                      └─ optimizer_step()                 (verl/verl/workers/engine/fsdp/transformer_impl.py:792)
```

### 6.2 micro-batch 的切分

`prepare_micro_batches`（`verl/verl/workers/engine/utils.py:92`）按两种模式切：

- `use_dynamic_bsz=true`：按 **token 数**装箱，`max_token_len_per_gpu` 是每卡上限；
- `use_dynamic_bsz=false`：按 **样本数**切，`micro_batch_size_per_gpu` 固定。

`BaseEngine.train_batch`（`verl/verl/workers/engine/base.py:113-132`）：

```python
maybe_fix_3d_position_ids(data)
self.optimizer_zero_grad()
outputs = self.forward_backward_batch(data, loss_function, forward_only=False)
grad_norm = self.optimizer_step()
outputs["metrics"]["grad_norm"] = grad_norm
```

### 6.3 前向：一次 micro-batch 里发生什么

`FSDPEngineWithLMHead.forward_step`（`verl/verl/workers/engine/fsdp/transformer_impl.py:1570-1612`）：

```python
micro_batch = micro_batch.to(device)
model_inputs, output_args = self.prepare_model_inputs(micro_batch)
with torch.autocast(device_type, dtype=self._autocast_dtype):     # bf16
    raw_output = self.module(**model_inputs, use_cache=False)
    model_output = self.prepare_model_outputs(raw_output, output_args, micro_batch,
                                              logits_processor_func=loss_function)
    loss, metrics = loss_function(model_output=model_output, data=micro_batch,
                                  dp_group=self.get_data_parallel_group())
```

`prepare_model_inputs`（1155-1343）的关键动作：

1. 取 `temperature`（采样温度）——**训练前向必须与 rollout 温度一致**；
2. **remove padding**：把 `(bsz, seq)` 的 padded 序列压成 `1 × total_nnz` 的 packed 序列（`input_ids.values().unsqueeze(0)`），配 `cu_seqlens` 走 FlashAttention varlen；
3. 构造 `input_ids_rmpad_rolled = roll(input_ids, -1)`——下一 token 的标签，用于算 logprob；
4. Ulysses SP 时再 pad + slice（`ulysses_pad_and_slice_inputs`）；
5. `position_ids` 可能是 2D（文本）或 `(4, 1, total_nnz)`（多模态 RoPE）。

`prepare_model_outputs`（1344-1470）：

```python
logits_rmpad = output.logits.squeeze(0)
logits_rmpad = _scale_logits_by_temperature(logits_rmpad, temperature)
entropy = compute_entropy_from_logits(logits_rmpad)          # 若 calculate_entropy
log_probs = logprobs_from_logits(logits_rmpad, input_ids_rmpad_rolled)
# SP gather + 去掉 packing 的 pad → nested_tensor_from_jagged
model_output = {"log_probs": ..., "entropy": ...}
```

用 `use_fused_kernels=true` 时改为 `output.log_probs / output.entropy`（fused linear cross-entropy，省去物化 logits 的显存）。

**value 头**（1615-1665）只是把 `output.logits.squeeze(-1)` 当作 values，其余流程相同。

### 6.4 反向传播与梯度累积

`forward_backward_batch`（728-781）：

```python
batch_num_tokens = all_reduce(loss_mask.sum(), SUM, dp_group)
micro_batches, indices = prepare_micro_batches(data, dp_group, same_micro_num_in_dp=True)

for i, micro_batch in enumerate(micro_batches):
    sync_ctx = self._gradient_sync_context(is_last_micro_batch=(i == len(micro_batches)-1))
    with sync_ctx, torch.profiler.record_function(f"micro_batch{i}"):
        loss, meta = self.forward_step(...)
        if not forward_only:
            (scaler.scale(loss) if scaler else loss).backward()
```

**梯度累积的关键优化**（696-726）：

- FSDP1：非最后一个 micro-batch 用 `module.no_sync()`；
- FSDP2：非最后一个 micro-batch `module.set_requires_gradient_sync(False)`。

含义：**每次 mini-batch 只在最后一个 micro-batch 做一次梯度 reduce-scatter**，而不是每个 micro-batch 都同步，显著减少通信。代价是未分片的梯度要暂存到最后一次 backward。

`forward_only=true`（compute_log_prob / ref / values）时用 `torch.no_grad()`，不建图、不 backward。

### 6.5 优化器更新

`optimizer_step`（792-838）：

```python
if scaler: scaler.unscale_(optimizer)                    # fp16 时先反缩放
if FSDP1:  grad_norm = module.clip_grad_norm_(clip_grad) # 默认 1.0
elif FSDP2: grad_norm = fsdp2_clip_grad_norm_(module.parameters(), clip_grad)
else:      grad_norm = torch.nn.utils.clip_grad_norm_(...)

if scaler: scaler.step(optimizer); scaler.update()
else:
    if not isfinite(grad_norm): optimizer.zero_grad()    # 非有限则跳过本次更新
    else: optimizer.step()
```

学习率调度（840-846）：

```python
lr_scheduler.step(); lr = lr_scheduler.get_last_lr()[0]
```

何时调用？`TrainingWorker.train_mini_batch`（374-379）：

```python
update_lr_scheduler = (batch_idx == total_num_iterations - 1)
if update_lr_scheduler: lr = self.engine.lr_scheduler_step()
```

即**每个 `_step_once` 只推进一次 LR**，与 `optim.total_training_steps = total_training_steps × parameter_sync_step` 对齐（`verl/verl/trainer/ppo/v1/trainer_base.py:774-784`）。

### 6.6 mini-batch 的构造与 shuffle

`train_mini_batch`（244-340）：

```python
mini_batch_size_per_gpu = mini_batch_size // dp_size
dataloader = tu.make_iterator(data, mini_batch_size=mini_batch_size_per_gpu,
                              epochs=epochs, seed=seed + dp_rank,
                              dataloader_kwargs={"shuffle": ...})
for batch_idx, mini_batch_td in enumerate(dataloader):
    actor_output = self.train_batch(mini_batch_td)
```

`make_iterator`（`verl/verl/utils/tensordict_utils.py:559-612`）用 `DataLoader` 对**索引**做采样（seed 含 dp_rank，保证各 rank 顺序不同但可复现），再 `index_select_tensor_dict` 取出切片的 nested TensorDict。

### 6.7 指标回传

`TrainingWorker._postprocess_output`（`verl/verl/workers/engine_workers.py:182-241`）：

- loss 在 DP group 上 `all_reduce(AVG)`；
- 其他指标 `allgather_dict_into_dict`；
- 附 `perf/max_memory_allocated_gb`、`mfu`（用 `FlopsCounter` 估算）；
- 只让 `is_mp_src_rank_with_outputs()` 的 rank 返回，避免重复聚合。

driver 侧 `reduce_metrics` 后并入全局 `metrics`（`verl/verl/trainer/ppo/v1/trainer_base.py:1820-1823, 1864-1868`）。

---

## 7. 权重同步：训练完怎么回到 rollout

### 7.1 两种模式

`CheckpointEngineManager.update_weights`（`verl/verl/checkpoint_engine/base.py:509-562`）：

```python
if self.backend == "naive":
    ray.get(self.actor_wg.update_weights(global_steps, mode="naive"))
    return {}
# 异步：abort → release kv_cache → build process group → send_weights → finalize → resume
```

- **naive**：同卡同步训练用。actor 与 rollout 在同一组 GPU 上，直接在进程内把权重写过去。
- **nccl / nixl / hccl / mooncake**：分离部署用。actor 端把权重切成 bucket，经通信后端的进程组传到 rollout 端，rollout 端再 `update_weights` 装进推理引擎。

### 7.2 naive 路径细节

`ActorRolloutRefWorker.update_weights`（`verl/verl/workers/engine_workers.py:734-833`）：

```python
# 1. rollout 先 resume weights（sleep 时被 unmap）
await self.rollout.resume(tags=["weights"])

# 2. 导出 HF 格式权重：生成器逐张量 yield
per_tensor_param, peft_config = self.actor.engine.get_per_tensor_param(
    layered_summon=self.layered_summon, base_sync_done=True)

# 3. LoRA：可能需要先同步 base，再同步 adapter；merge 模式下已合并
await self.rollout.update_weights(per_tensor_param, peft_config=..., global_steps=...)

# 4. 可选：把 actor 参数 offload 回 CPU
if self.actor.engine.is_param_offload_enabled:
    self.actor.engine.to("cpu", model=True, optimizer=False, grad=False)

# 5. barrier 后恢复 kv_cache
await asyncio.to_thread(torch.distributed.barrier)
await self.rollout.resume(tags=["kv_cache"])
```

`get_per_tensor_param`（`verl/verl/workers/engine/fsdp/transformer_impl.py:981-1066`）从 FSDP 的 `state_dict()` 导出，转换 HF key 名，按张量逐个产出，避免一次性物化整模型。

### 7.3 异步路径细节

`CheckpointEngineManager.update_weights` 异步分支：

1. `abort_replicas()`：中止 rollout 上在途请求（partial rollout 的数据先落盘）；
2. `release_kv_cache_replicas()`：只释放 KV cache，保留权重 buffer；
3. `build_process_group()`：actor worker 与 rollout worker 之间建立 NCCL/NIXL 进程组；
4. `send_weights(per_tensor_param)`：按 bucket 发送（`split_weight_chunks`，565-591）；
5. `finalize` + `resume_kv_cache_replicas()` + `resume_generation_replicas()`。

**为什么先 abort/sleep**：训练和推理共享 GPU 时，rollout 的 KV cache 会占掉训练需要的显存；而且权重 buffer 必须处于可写状态。sleep/wake 是 vLLM/SGLang 的显存管理接口。

### 7.4 同步时机

| trainer mode | 调用点 | 行为 |
|---|---|---|
| sync | `on_step_end`（`verl/verl/trainer/ppo/v1/trainer_sync.py:35`） | 每步更新 |
| colocate_async | `on_step_end` + `resume_generation_replicas`（`verl/verl/trainer/ppo/v1/trainer_colocate_async.py:37-42`） | 每步更新后恢复生成 |
| separate_async | `on_step_end`（`verl/verl/trainer/ppo/v1/trainer_separate_async.py:387-400`） | 更新 standalone rollout；hybrid 借卡时还要经过 `switch_to_rollout` |

在更新之前，rollout 用的仍是旧权重——异步训练里这是特性，差距由 `min/max_global_steps` 记录并作为 `training/off_policy/*` 指标上报。

---

## 8. 容易混淆的十个点

1. **`TrainingWorker` 不是"一个模型"，而是"一个引擎 + 优化器 + loss 函数"的容器**；actor / ref / critic 都是它，靠 `model_type` 和 `loss_fn` 区分。
2. **ref 与 actor 是两份权重，不是共享**；LoRA 场景才共享进程并按需关 adapter。
3. **critic 的输出是每个 token 一个标量**，不是整条序列一个值；GAE 需要 token 级 baseline。
4. **奖励标量只落在最后一个有效响应 token 上**（`rm_scores[-1] = score`），不是整条序列铺满。
5. **GRPO 的 advantage 在 driver 上算**，不占 GPU；GAE 也在 driver 上，但依赖 GPU 算出的 `values`。
6. **多轨迹 agent 只让每个 session 的最终输出参与组统计**，再广播回所有输出。
7. **`old_log_probs` 默认由 actor 重新前向得到**，不是 rollout logprob；bypass 模式才相等。
8. **`agg_loss` 的分母是全局 token 数**，通过 DP all_reduce 得到；这保证 loss 与卡数无关。
9. **梯度只在最后一个 micro-batch 同步**（no_sync / set_requires_gradient_sync(False)），这是梯度累积的通信优化。
10. **FSDP1 与 FSDP2 的 API 不同**：`clip_grad_norm_` vs `fsdp2_clip_grad_norm_`，`no_sync()` vs `set_requires_gradient_sync(False)`，CPU offload 分别是 `CPUOffload` / `CPUOffloadPolicy`。

---

## 9. 关键代码索引

| 主题 | 文件:行 |
|---|---|
| 入口与 TaskRunner | `verl/verl/trainer/main_ppo.py:35, 106-167, 170` |
| Trainer 构造 / 初始化 / 循环 | `verl/verl/trainer/ppo/v1/trainer_base.py:120, 214, 226, 412, 533, 562` |
| logprob / values / advantage | `verl/verl/trainer/ppo/v1/trainer_base.py:1634, 1695, 1721, 1743` |
| actor / critic 更新调度 | `verl/verl/trainer/ppo/v1/trainer_base.py:1804, 1827` |
| GRPO 多轨迹广播 | `verl/verl/trainer/ppo/v1/utils.py:148-217` |
| GAE / GRPO / KL / agg_loss | `verl/verl/trainer/ppo/core_algos.py:216, 268, 1140, 1286, 1546, 2125, 2188` |
| KL in reward / compute_advantage | `verl/verl/trainer/ppo/ray_trainer.py:78, 187` |
| Worker 容器 | `verl/verl/workers/engine_workers.py:78, 244, 344, 399, 453, 544, 720, 735` |
| 引擎抽象与训练入口 | `verl/verl/workers/engine/base.py:113, 134, 339` |
| FSDP 引擎 | `verl/verl/workers/engine/fsdp/transformer_impl.py:106, 207, 389, 592, 696, 728, 792, 1155, 1344, 1570, 1615` |
| 损失 | `verl/verl/workers/utils/losses.py:57, 158` |
| 奖励 worker / manager | `verl/verl/experimental/reward_loop/reward_loop.py:93, 273` |
| 规则奖励 | `verl/verl/experimental/reward_loop/reward_manager/naive.py:34` |
| rm_scores 组装 | `verl/verl/experimental/reward_loop/reward_manager/base.py:61` |
| agent loop 打分 | `verl/verl/experimental/agent_loop/agent_loop.py:984` |
| TQ 写回 | `verl/verl/trainer/ppo/v1/agent_loop_tq.py:153-230` |
| LLM server 管理 | `verl/verl/workers/rollout/llm_server.py:364, 434` |
| 权重同步 | `verl/verl/checkpoint_engine/base.py:380-562` |
| 配置 | `verl/verl/trainer/config/ppo_trainer.yaml`、`verl/verl/trainer/config/actor/actor.yaml`、`verl/verl/trainer/config/critic/critic.yaml`、`verl/verl/trainer/config/ref/dp_ref.yaml`、`verl/verl/trainer/config/rollout/rollout.yaml` |
