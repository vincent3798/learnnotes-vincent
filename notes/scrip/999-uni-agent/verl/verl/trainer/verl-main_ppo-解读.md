# verl `trainer/main_ppo.py` 解读：实现了什么，怎么实现的

> 分析对象：`E:\learnnotes-vincent\notes\scrip\999-uni-agent\uni-agent-main\verl\verl\trainer\main_ppo.py`
> 关联文件：`main_ppo_v0.py`、`ppo/v1/*`、`config/ppo_trainer.yaml`、`constants_ppo.py`
> 核对时间：2026-12-01，基于本地快照（uni-agent 内置的 verl，`uni_agent/version/version = 0.1.0.dev`）
> 本文所有行号均指本地快照，不以 GitHub 最新 main 为准。
> 延伸阅读：《verl-PPO训练过程-解读.md》——逐阶段讲一个训练 step 里数据如何变成梯度。

---

## 0. 先说结论

`main_ppo.py` 是一个 **200 行的"配置 → 校验 → 起 Ray → 甩给远端 TaskRunner → 等结束"的启动器**。

它本身**不做任何训练计算**，训练循环在 `ppo/v1/trainer_base.py` 的 `PPOTrainer` 里。它实现的功能可以精确地归为 7 项：

| # | 功能 | 一句话实现方式 |
|---|---|---|
| 1 | Hydra 配置装载 | `@hydra.main(config_path="config", config_name="ppo_trainer")` |
| 2 | 设备自动适配 + 配置合法性校验 | `auto_set_device()` + `validate_config()` |
| 3 | 确定性/调试环境变量预置 | 写 `os.environ`，让 Ray runtime_env 转发给所有 worker |
| 4 | Ray 集群初始化与 runtime_env 三层合并 | verl 默认 ⊕ 平台默认 ⊕ 用户 `ray_kwargs.ray_init.runtime_env` |
| 5 | 远端 TaskRunner 启动（v1/v0 分派） | `task_runner_class.remote()` + `ray.get(runner.run.remote(config))` |
| 6 | V1 训练器选择 + TransferQueue 生命周期 | `get_trainer_cls(trainer_mode)` → `tq.init()` / `tq.close()` |
| 7 | Agent Loop 扩展点注入 | 读 `rollout.agent.agent_loop_manager_class`，缺省用 `AgentLoopManagerTQ` |

**一句话记忆法**：*main_ppo 管"怎么起来"，trainer_base 管"怎么训练"，agent_loop 管"怎么采样"。*

---

## 1. 它在整个系统中的位置

```mermaid
flowchart TD
    CLI["python -m verl.trainer.main_ppo<br/>++key=value"] --> H["@hydra.main<br/>config/ppo_trainer.yaml + 子配置"]
    H --> M["main(config)<br/>main_ppo.py:170"]
    M --> D{"trainer.use_v1 ?"}
    D -->|True 默认| V1["run_ppo(config, TaskRunnerV1)"]
    D -->|False| V0["run_ppo(config, main_ppo_v0.TaskRunner)"]
    V1 --> R["run_ppo()<br/>main_ppo.py:35"]
    V0 --> R
    R --> RAY["ray.init(runtime_env=合并后)"]
    RAY --> TR["远端 TaskRunner.run(config)"]
    TR --> TQ["TransferQueue.init"]
    TR --> TRAINER["PPOTrainer.init()<br/>起 WorkerGroup / LLM Server / Reward / Checkpoint"]
    TR --> ALM["init_agent_loop_manager()<br/>AgentLoopManagerTQ 或自定义 FQN"]
    TR --> FIT["PPOTrainer.fit(agent_loop_manager)"]
```

三个层次的职责边界：

| 层 | 文件 | 职责 | 是否碰 GPU |
|---|---|---|---|
| 编排层 | `main_ppo.py` | 配置、Ray、生命周期 | 否（driver 进程） |
| 训练层 | `ppo/v1/trainer_base.py` | PPO 流水线、权重同步、checkpoint、验证 | 是（通过 Ray worker） |
| 采样层 | `experimental/agent_loop/` 或 `uni_agent/framework/` | 多轮 agent rollout、工具调用、打分 | 是（通过 vLLM/SGLang server） |

---

## 2. 逐功能拆解

### 2.1 功能一：Hydra 配置装载

**实现**（`main_ppo.py:170-171`）：

```python
@hydra.main(config_path="config", config_name="ppo_trainer", version_base=None)
def main(config):
```

- `config_path="config"` 是**相对于本文件**的目录，即 `verl/trainer/config/`。
- `config_name="ppo_trainer"` 指向 `ppo_trainer.yaml`。
- 该 yaml 的 `defaults:`（`ppo_trainer.yaml:8-50`）再组合出全部子配置：

```
model_engine: dp                     ← 引擎选择（dp / megatron / torchtitan / veomni）
actor@actor_rollout_ref.actor        ← 根据 model_engine 选 dp_actor / megatron_actor / ...
data@data                            ← legacy_data.yaml
ref@actor_rollout_ref.ref            ← dp_ref / megatron_ref / ...
rollout@actor_rollout_ref.rollout    ← rollout.yaml
model@actor_rollout_ref.model        ← hf_model.yaml
critic@critic, model@critic.model
legacy_reward_impl / reward@reward / algorithm@algorithm.rollout_correction
distillation@distillation / transfer_queue@transfer_queue
_self_                               ← 本文件的字段最后覆盖
```

**为什么要拆这么细**：同一条训练命令可以通过 `actor_rollout_ref.model_engine=megatron` 之类的一次 override 切换整套引擎配置，而不必改代码。`${model_engine}_actor` 这种插值就是为此设计的（`ppo_trainer.yaml:14`）。

命令行覆盖全部走 Hydra 语法：

```bash
python -m verl.trainer.main_ppo \
  actor_rollout_ref.model.path=Qwen/Qwen3-8B \
  actor_rollout_ref.rollout.n=8 \
  algorithm.adv_estimator=grpo \
  trainer.v1.trainer_mode=separate_async \
  +actor_rollout_ref.rollout.custom.my_key=value   # 新增键要加 +
```

---

### 2.2 功能二：设备适配与配置校验

**实现**（`main_ppo.py:177-185`）：

```python
auto_set_device(config)          # Ascend NPU 上自动把 trainer.device 改成 "npu"

validate_config(
    config=config,
    use_reference_policy=need_reference_policy(config),
    use_critic=need_critic(config),
)
```

两个判定函数在 `ppo/utils.py`，它们决定**后面要不要起 ref / critic 的 worker**：

| 判定 | 代码 | 规则 |
|---|---|---|
| 需要 ref policy？ | `ppo/utils.py:75-79` | `algorithm.use_kl_in_reward` 为真 **或** `actor_rollout_ref.actor.use_kl_loss` 为真 |
| 需要 critic？ | `ppo/utils.py:96-107` | `critic.enable` 显式设置时以它为准；未设置时，`adv_estimator == gae` 则 True，否则 False 并打警告 |

这就是为什么 **GRPO 不需要 critic**：`adv_estimator=grpo` + `critic.enable=null` → 自动 False，省掉一整个模型。

**注意一个 v1/v0 差异**：

- **V1**：校验只在 `main()` 做一次（`main_ppo.py:181`）。
- **V0**：`main()` 做一次，`TaskRunner.run()` 里又做一次（`main_ppo_v0.py:178-183`）——历史遗留的重复。

---

### 2.3 功能三：确定性 / 调试环境变量预置

**实现**（`main_ppo.py:45-55`）：

```python
rollout_cfg = config.actor_rollout_ref.rollout
rm_rollout_cfg = config.reward.reward_model.rollout
if rollout_cfg.full_determinism or (config.reward.reward_model.enable and rm_rollout_cfg.full_determinism):
    os.environ["VERL_FULL_DETERMINISM"] = "1"
    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    os.environ["PYTHONHASHSEED"] = str(rollout_cfg.seed)

trainer_logger = config.trainer.get("logger", [])
if "rl_insight" in (...):
    os.environ["VERL_RL_INSIGHT_ENABLE"] = "1"
```

**为什么必须在 `ray.init()` 之前**：这些值不是直接给本进程用的，而是由 `get_ppo_ray_runtime_env()` 在 **`ray.init()` 时**读取 `os.environ` 并写进所有 Ray actor 的 runtime_env（`constants_ppo.py:138-151`）：

```python
for key in ("VERL_FULL_DETERMINISM", "VLLM_BATCH_INVARIANT", "VERL_RL_INSIGHT_ENABLE"):
    runtime_env["env_vars"][key] = os.environ.get(key, "0")
```

设晚了（比如在 task runner 里设），rollout worker 和训练 worker 就收不到，`full_determinism` 会静默失效。

**触发条件**：`actor_rollout_ref.rollout.full_determinism=true`，或奖励模型启用且它自己的 rollout 开了确定性。

---

### 2.4 功能四：Ray 初始化与 runtime_env 三层合并

**实现**（`main_ppo.py:57-78`）：

```python
if not ray.is_initialized():
    default_runtime_env = get_ppo_ray_runtime_env(config)          # ① verl 默认
    ray_init_kwargs    = config.ray_kwargs.get("ray_init", {})
    runtime_env_kwargs = ray_init_kwargs.get("runtime_env", {})

    if config.transfer_queue.enable:
        default_runtime_env.setdefault("env_vars", {})["TRANSFER_QUEUE_ENABLE"] = "1"   # ② TQ 开关

    platform_runtime_env = get_platform().get_ray_init_kwargs().get("runtime_env", {})  # ③ 平台默认
    runtime_env = OmegaConf.merge(default_runtime_env, platform_runtime_env, runtime_env_kwargs)  # ④ 合并
    ray_init_kwargs = OmegaConf.create({**ray_init_kwargs, "runtime_env": runtime_env})
    ray.init(**OmegaConf.to_container(ray_init_kwargs))
```

四层含义：

| 层 | 来源 | 典型内容 |
|---|---|---|
| ① verl 默认 | `constants_ppo.py:85-99` | `TOKENIZERS_PARALLELISM=true`、`NCCL_DEBUG=WARN`、`VLLM_LOGGING_LEVEL=WARN`、`VLLM_ALLOW_RUNTIME_LORA_UPDATING=true`；按硬件追加 GB200 NCCL WAR / ROCm Ray 修复 / Megatron+Hopper 的 `CUDA_DEVICE_MAX_CONNECTIONS=1` |
| ② TQ 开关 | 本文件 | `TRANSFER_QUEUE_ENABLE=1` |
| ③ 平台默认 | `verl.plugin.platform` | TPU 的 `worker_process_setup_hook` 等 |
| ④ 用户配置 | `ray_kwargs.ray_init.runtime_env` | `py_executable`（uv run / 绝对路径解释器）、`working_dir`、自定义 env_vars |

**合并顺序即优先级**：后面的覆盖前面的，所以**用户配置优先级最高**——这正是 `examples/` 里能通过 `+ray_kwargs.ray_init.runtime_env.env_vars.X=...` 覆盖默认值的原因。

两个容易踩的点：

1. **`TRANSFER_QUEUE_ENABLE` 不能直接写进 `ray_init.runtime_env`**（`main_ppo.py:67-70` 的注释）：后者是 struct DictConfig，新增键会 `ConfigKeyError`。所以改为写在 defaults 层，且用 `setdefault` 不覆盖已有值。
2. **launch shell 里已存在的 env 会被过滤**（`constants_ppo.py:122-124`）：`get_ppo_ray_runtime_env` 会删掉"宿主已经设置过"的键，避免重复下发。但 `VERL_FULL_DETERMINISM / VLLM_BATCH_INVARIANT / VERL_RL_INSIGHT_ENABLE` 和确定性相关变量是**例外**，强制下发。

**`config.ray_kwargs.ray_init` 完整支持项**（`ppo_trainer.yaml:509-530`）：`num_cpus`、`runtime_env.py_executable`。

---

### 2.5 功能五：远端 TaskRunner 启动（含 nsys / timeline）

**实现**（`main_ppo.py:80-103`）：

```python
if (is_cuda_available
    and config.global_profiler.tool == "nsys"
    and config.global_profiler.get("steps")):
    assert is_nvtx_available(), "nvtx is not available ..."
    nsight_options = OmegaConf.to_container(
        config.global_profiler.global_tool_config.nsys.controller_nsight_options)
    runner = task_runner_class.options(runtime_env={"nsight": nsight_options}).remote()
else:
    runner = task_runner_class.remote()

ray.get(runner.run.remote(config))          # 阻塞直到训练结束

timeline_json_file = config.ray_kwargs.get("timeline_json_file", None)
if timeline_json_file:
    ray.timeline(filename=timeline_json_file)
```

要点：

- **TaskRunner 本身是一个 Ray actor**（`@ray.remote class TaskRunnerV1`，`main_ppo.py:106`），所以它的 `run()` 在独立进程里跑，driver 只负责等待。这是"单控制器"（single-controller）模式的体现：driver 上持有所有 WorkerGroup handle，真正计算在各 worker actor 上。
- **nsys 是加在 TaskRunner 自己身上的**：`controller_nsight_options` 采样的是 driver 侧调用栈，配合各 role 的 `worker_nsight_options`（在 `_setup` 里传给 WorkerGroup，`trainer_base.py:292-302`）才能拼出完整时间线。
- **`ray.timeline`** 是 Ray 自身的任务调度时间线，和 nsys 的 CUDA 时间线是两回事：前者看"谁在等 Ray 调度"，后者看"GPU 上在跑什么"。

---

### 2.6 功能六：V1 训练器分派 + TransferQueue 生命周期

**实现**（`main_ppo.py:106-167`）：

```python
@ray.remote
class TaskRunnerV1:
    def run(self, config):
        configure_verl_logging()
        import transfer_queue as tq
        from verl.trainer.ppo.v1 import get_trainer_cls

        trainer_cls = get_trainer_cls(config.trainer.v1.trainer_mode)   # ① 选训练器
        config.transfer_queue.enable = True                             # ② 强制开 TQ
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)
        self.config = config

        tq.init(config.transfer_queue)                                  # ③ 初始化 TQ
        succeeded = False
        try:
            self.trainer = trainer_cls(config=config)                   # ④ 构造
            self.trainer.init()                                         # ⑤ 起所有 worker
            self.init_agent_loop_manager()                              # ⑥ 起采样端
            self.trainer.fit(self.agent_loop_manager)                   # ⑦ 训练
            succeeded = True
        finally:
            try:
                tracking = getattr(self.trainer, "logger", None)
                if tracking is not None:
                    tracking.finish(exit_code=0 if succeeded else 1)    # ⑧ 关闭 wandb 等
            finally:
                tq.close()                                              # ⑨ 关 TQ
```

**① 训练器选择机制**（`trainer_base.py:2000-2027`）：

```python
TRAINER_REGISTRY = {}
def register_trainer(name): ...          # 类装饰器，注册 PPOTrainer 子类
def get_trainer_cls(name):               # 取不到时报错并列出可用项
    raise ValueError(f"Unknown trainer '{name}'. Available trainers: {available}.")
```

三个已注册实现：

| `trainer.v1.trainer_mode` | 类 | 文件 | 特点 |
|---|---|---|---|
| `sync`（默认） | `PPOTrainerSync` | `trainer_sync.py:24` | 同步、无 partial rollout、训练/rollout 共享 GPU |
| `colocate_async` | `PPOTrainerColocateAsync` | `trainer_colocate_async.py:19` | 异步、partial rollout、`FullyAsyncLLMServerClient`；采样结束 `abort_replicas + sleep_replicas`，步末 `update_weights` 后恢复生成 |
| `separate_async` | `PPOTrainerSeparateAsync` | `trainer_separate_async.py:45` | 训练与 rollout 物理分离；空闲时把训练 GPU 借给 rollout（hybrid_rollout）；支持 Decoupled PPO（`parameter_sync_step>1` 时用 CPU 保存/恢复 π_old） |

**② 为什么要硬编码 `enable=True`**：V1 的整个数据流都建立在 TransferQueue 上（见 §3），关掉就没法跑。所以即使 yaml 里写了 false 也会被覆盖；脚本层必须同步设置 `TRANSFER_QUEUE_ENABLE` 环境变量，否则 Ray worker 侧不知道要启用 TQ（`examples/deepseek_harness/run_train.sh:237-242` 专门为此写了一段注释）。

**③ 构造 vs 初始化 vs 训练的三段式**：

- `trainer_cls(config=config)` —— 只构造 Python 对象：确定 `use_critic / use_reference_policy / use_teacher_policy`，建 ReplayBuffer（`trainer_base.py:120-137`）。**不碰 Ray、不碰 GPU**。
- `trainer.init()`（`trainer_base.py:214-224`）= `_setup()` + `on_init_end()` —— 起 WorkerGroup、LLM Server、Reward Loop、Teacher、CheckpointEngine，加载 checkpoint。**这是最重的一步**。
- `trainer.fit(agent_loop_manager)` —— 进训练循环。

**⑧⑨ 的 finally 结构**：先 `tracking.finish`，再 `tq.close()`，确保 wandb 之类能记录到"训练失败"的退出码，同时 TQ 一定被关闭。

---

### 2.7 功能七：Agent Loop Manager 注入（最重要的扩展点）

**实现**（`main_ppo.py:115-135`）：

```python
def init_agent_loop_manager(self):
    from verl.trainer.ppo.v1 import AgentLoopManagerTQ

    manager_class_fqn = self.config.actor_rollout_ref.rollout.get("agent", {}).get("agent_loop_manager_class")
    if manager_class_fqn:
        agent_loop_manager_cls = load_class_from_fqn(manager_class_fqn, "AgentLoopManager")
    else:
        agent_loop_manager_cls = AgentLoopManagerTQ

    self.agent_loop_manager = agent_loop_manager_cls.create(
        config=self.config,
        llm_client=self.trainer.get_llm_client(),
        teacher_client=self.trainer.get_teacher_client(),
        reward_loop_worker_handles=self.trainer.get_reward_handles(),
    )
```

**契约只有两条**（代码注释原文）：

1. 实现 `generate_sequences` 方法；
2. 把 agent loop 的输出放进 TransferQueue。

**默认实现 `AgentLoopManagerTQ`**（`ppo/v1/agent_loop_tq.py:233-260`）：

```python
class AgentLoopManagerTQ(AgentLoopManager):
    def __init__(self, *args, **kwargs):
        self.agent_loop_workers_class = AgentLoopWorkerTQ   # 换成 TQ 版 worker
        super().__init__(*args, **kwargs)

    @classmethod
    @auto_await
    async def create(cls, *args, **kwargs):
        instance = cls(*args, **kwargs)
        await instance._init_agent_loop_workers()
        return instance

    def generate_sequences(self, prompts):
        chunkes = prompts.chunk(len(self.agent_loop_workers))
        ray.get([worker.generate_sequences.remote(chunk) ...])   # 只等到"派发完成"，不等生成完成
```

**uni-agent 就是从这里接入的**。启动脚本加两行：

```bash
+actor_rollout_ref.rollout.agent.agent_loop_manager_class=uni_agent.framework.entry.AgentFrameworkRolloutAdapter
+actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_fqn=uni_agent.framework.task_runner.run_task
```

（`examples/deepseek_harness/run_train.sh:122-131`）

也就是说：

- `main_ppo.py` **完全不知道 uni-agent 存在**，只认一个类名字符串；
- `AgentFrameworkRolloutAdapter` 满足 `generate_sequences` + 写 TQ 两条契约，内部再封装 GatewayManager（每样本一个 session）、TaskRunner（r2e_gym / swe_bench）、沙箱（GKE / openyuanrong）、工具集；
- 训练侧的 PPO 代码一行不改——**这就是 agentic RL "可插拔采样端"的边界设计**。

`create()` 里还额外注入了三个依赖，说明采样端可以拿到：LLM server client（采样用）、teacher client（on-policy 蒸馏用）、reward worker handles（规则/模型奖励用）。

---

## 3. main_ppo "甩出去"之后发生了什么

理解 `main_ppo.py` 必须知道下游，否则会误以为它缺功能。

### 3.1 `PPOTrainer._setup()`：10 步起环境

`trainer_base.py:226-394`：

| 步 | 做什么 | 关键代码 |
|---|---|---|
| 1 | tokenizer / processor | `_init_tokenizer`（703） |
| 2 | DataLoader（train/val） | `_init_dataloader`（708） |
| 3 | dump 线程池 | `_init_dump_executor` |
| 4 | ResourcePoolManager：role → worker 类、role → GPU 池 | `_init_resource_pool_mgr`（788） |
| 5 | `create_resource_pool()` | 231 |
| 6 | 构造 ActorRollout(Ref) / Critic 的 WorkerGroup | 240-317 |
| 7 | critic 初始化（可选） | 320-325 |
| 8 | actor/ref 模型引擎 `init_model()` | 328-339 |
| 9 | RewardLoopManager、TeacherManager | 342-363 |
| 10 | LLMServerManager（rollout 副本）+ CheckpointEngineManager + 加载 checkpoint | 371-392 |

### 3.2 `fit()`：训练主循环

`trainer_base.py:412-531`：

```python
if val_before_train: _validate()
if val_only: return
current_epoch = global_steps // steps_per_epoch
global_steps += 1
_reissue_inflight_prompts()          # 异步模式：重启时重发未完成的 prompt
on_train_begin()                     # 异步模式：预热若干 batch

while current_epoch < total_epochs and global_steps <= total_training_steps:
    on_step_begin()
    batch = step(metrics, timing_raw)                    # 核心
    if save_freq 命中: _save_checkpoint()
    on_step_end()                                        # sync: update_weights；async: 切换/恢复生成
    if test_freq 命中: _validate()
    _compute_metrics(...)
    _log_rollout_data(...)                               # 可选
    tq.kv_clear(keys=batch.keys, ...)                    # 清掉本步轨迹
    global_steps += 1
```

### 3.3 `step()` → `_step_once()`：一个 PPO 步的九段流水线

`step()`（533-560）先按 `parameter_sync_step` 切子批：

```python
assert train_batch_size % parameter_sync_step == 0
sample_batch_size = train_batch_size // parameter_sync_step
for trigger_idx in range(parameter_sync_step):
    self.local_trigger_step = trigger_idx
    batch = self._step_once(iter_metrics, timing_raw, sample_batch_size)
```

`_step_once()`（562-612）：

| 顺序 | 动作 | 方法 | 计时标签 | 备注 |
|---|---|---|---|---|
| 1 | 从 ReplayBuffer 取一批轨迹 | `replay_buffer.sample()` | `gen` | 阻塞轮询 TQ |
| 2 | 奖励（仅 colocate RM） | `_compute_reward_colocate` | `reward` | 规则奖励在 agent loop 里已算好 |
| 3 | 序列长度均衡 + padding | `_balance_batch` | — | 保证每个 DP rank 负载接近 |
| 4 | old_log_prob | `_compute_old_log_prob` | `old_log_prob` | 支持 bypass（直接用 rollout logprob）/ 重算两种模式 |
| 5 | ref_log_prob（可选） | `_compute_ref_log_prob` | `ref` | LoRA/适配器时直接复用 actor |
| 6 | critic values（可选） | `_compute_values` | `values` | |
| 7 | advantage / returns | `_compute_advantage` | `adv` | 内含 in-reward KL、rollout correction、GRPO/GAE 估计 |
| 8 | 更新 critic（可选） | `_update_critic` | `update_critic` | `critic_warmup` 期间只训 critic |
| 9 | 更新 actor | `_update_actor` | `update_actor` | |

每一步的输入输出都是 **`KVBatchMeta`**（key + tag 列表 + partition），真实张量存在 TQ 里，方法按需 `kv_batch_get(select_fields=[...])` 取、算完 `kv_batch_put` 回。**这是 V1 的核心设计**：训练器内存里只放"元数据 + 当前步骤需要的字段"，避免大 batch 数据在 driver 进程里反复拷贝。

### 3.4 三种模式的 hook 差异

`PPOTrainer` 提供了一组空 hook，三种实现各自覆写：

| hook | sync | colocate_async | separate_async |
|---|---|---|---|
| `on_init_end` | `update_weights` | `update_weights` | standalone + hybrid 都 `update_weights` |
| `on_train_begin` | — | 预热 `num_warmup_batches` | 预热 + hybrid 初始进 ROLLOUT 模式 |
| `on_sample_end` | `sleep_replicas`（释放 KV cache） | `abort_replicas` + `sleep_replicas`（partial rollout 中止） | — |
| `on_step_end` | `update_weights` | `update_weights` + `resume_generation` | 决策是否把训练 GPU 借给 rollout；`update_weights` |
| `prepare_step` | 投递一个 batch | 同 | 可能等待可采样数达标再切回训练 |
| `_compute_old_log_prob` | 基类 | 基类 | Decoupled PPO：用 CPU 保存/恢复 π_old，保证同一 `parameter_sync_step` 周期内参考策略固定 |

`separate_async` 的额外硬约束（`trainer_separate_async.py:56-77`）：

```python
assert train_batch_size == parameter_sync_step * ppo_mini_batch_size
assert rollout.nnodes > 0 and rollout.n_gpus_per_node > 0
assert rollout.checkpoint_engine.backend != "naive"    # 必须是 nccl/nixl/mooncake
# 启用奖励模型时必须是独立 resource pool
```

---

## 4. 数据流：一个训练 step 的完整时序

```mermaid
sequenceDiagram
    participant DL as DataLoader
    participant RB as ReplayBuffer
    participant TQ as TransferQueue
    participant ALM as AgentLoopManager(TQ/uni-agent)
    participant W as AgentLoopWorker
    participant SRV as vLLM/SGLang Server
    participant WG as Actor/Critic WorkerGroup

    Note over DL,TQ: prepare_step()
    DL->>TQ: kv_batch_put(uid, status=pending)
    DL->>ALM: generate_sequences(prompts)
    ALM->>W: 按 chunk 派发（立即返回）
    W->>TQ: kv_put(uid, status=running)
    par 每条 prompt 的 n 个 session
        W->>SRV: 多轮请求（工具调用/sandbox）
        SRV-->>W: 每轮输出 token + logprob
    end
    W->>W: 算 reward、拼接 input_ids/position_ids/loss_mask
    W->>TQ: kv_batch_put({uid}_{session}_{i}, tags={status:success, global_steps,...})
    W->>TQ: kv_put(uid, status=finished/failure)

    Note over RB,TQ: _step_once() 第 1 步
    loop 每 2s 轮询
        RB->>TQ: kv_list() 同步元数据
        RB->>RB: 逐出过期/失败/DAPO 过滤组，refill
    end
    RB->>TQ: 选最老的 batch_size 个 finished 组
    RB->>TQ: kv_clear(prompt keys)
    RB-->>WG: KVBatchMeta(keys=轨迹 keys)

    Note over WG,TQ: 第 4-9 步
    WG->>TQ: 读 input_ids，算 logprob/values，写回
    WG->>WG: advantage → update actor/critic
    WG->>TQ: 指标写回（由 driver 聚合）
```

关键点：

1. **`generate_sequences` 是"非阻塞派发"**：`AgentLoopWorkerTQ.generate_sequences` 对每条样本 `asyncio.create_task` 后立刻返回（`agent_loop_tq.py:104-108`），真正的生成在后台任务里跑。因此 trainer 可以提前投喂下一个 batch。
2. **组（group）是调度单位**：一个 prompt 的 n 条轨迹共享 key `{uid}` 的状态 tag（`pending/running/finished/failure`），只有整组结束才可被采（`replay_buffer.py:85-92`）。这是 GRPO 能按组算优势的前提。
3. **key 格式** `{uid}_{session_id}_{index}`（`agent_loop_tq.py:196`），`index` 支持一个 session 产出多条轨迹（如 best-of-n 选轨迹）。
4. **off-policy 版本控制**靠 tag 里的 `min_global_steps / max_global_steps`（`agent_loop_tq.py:214-222`）：轨迹跨的模型版本数超过 `max_off_policy_threshold` 时按 `drop` 或 `wait` 策略处理。

---

## 5. 关键配置键总表

| 概念 | 配置键 | 默认 | 影响 |
|---|---|---|---|
| 用 V1 还是 V0 | `trainer.use_v1` | `true` | 决定 `main_ppo.py:187` 走哪个 TaskRunner |
| 训练器形态 | `trainer.v1.trainer_mode` | `sync` | 注册表键，非法值直接报错并列出可用值 |
| 每个全局步的本地更新次数 | `trainer.v1.<mode>.parameter_sync_step` | 1（separate_async 为 4） | 必须整除 `data.train_batch_size` |
| 全局 batch | `data.train_batch_size` | — | 每个 step 消费的 prompt 数 |
| DataLoader 抓取粒度 | `data.gen_batch_size` | null（=train_batch_size） | 异步/DAPO/失败补采时可被强制设为 1 |
| 每条 prompt 采样数 | `actor_rollout_ref.rollout.n` | 1 | GRPO 需 >1 |
| 训练/验证采样参数 | `rollout.temperature/top_p/top_k`、`rollout.val_kwargs.*` | 1.0/1/-1；验证 0/1/-1 | |
| 采样端实现 | `rollout.agent.agent_loop_manager_class` | null → `AgentLoopManagerTQ` | uni-agent 的挂载点 |
| 默认 agent 类型 | `rollout.agent.default_agent_loop` | `single_turn_agent` | 数据集里没有 `agent_name` 时使用 |
| 优势估计 | `algorithm.adv_estimator` | `gae` | gae/grpo/...；非 gae 且 critic.enable=null 时自动关 critic |
| KL 位置 | `algorithm.use_kl_in_reward`、`actor.use_kl_loss` | false | 任一为真则需要 ref policy |
| 数据陈旧控制 | `trainer.v1.sampler.max_off_policy_threshold` / `_strategy` | 8 / `drop` | 仅异步模式生效 |
| DAPO 组过滤 | `algorithm.filter_groups.enable` 等 | false | 需流式奖励（规则奖励或独立 RM pool） |
| 异步预热 | `trainer.v1.<async_mode>.num_warmup_batches` | 1 | 支持小数（1.5 = 1 整批 + 半批） |
| 训练/rollout 是否同卡 | `actor_rollout_ref.hybrid_engine` | true | 仅 `separate_async` 允许 false |
| 权重同步后端 | `rollout.checkpoint_engine.backend` | `naive` | separate_async 必须换 nccl/nixl/mooncake |
| Ray 解释器 | `ray_kwargs.ray_init.runtime_env.py_executable` | null | uv run 或绝对路径 |
| Ray 时间线 | `ray_kwargs.timeline_json_file` | null | `ray.timeline()` 输出 |
| 性能分析 | `global_profiler.tool` / `steps` | null | nsys 时 TaskRunner 会挂 nsight options |
| 保存/验证频率 | `trainer.save_freq` / `test_freq` | -1 | -1 表示只在最后一步 |
| 断点恢复 | `trainer.resume_mode` | auto | auto/disable/resume_path |

---

## 6. 边界：main_ppo **不**做的事

读这份文件时容易产生的错觉，以及正确答案：

| 以为它做 | 实际在哪 |
|---|---|
| 建 dataset / dataloader | `PPOTrainer._init_dataloader`（`trainer_base.py:708`） |
| 起 vLLM / SGLang | `LLMServerManager.create`（`trainer_base.py:372`） |
| 计算奖励 | 规则奖励在 agent loop 的 `_compute_score`；模型奖励在 `RewardLoopManager` |
| 实现 PPO loss | `workers/` 下的 actor/critic engine（`update_actor` / `train_mini_batch`） |
| 处理多轮对话 | agent loop（`experimental/agent_loop/tool_agent_loop.py`）或 uni-agent framework |
| 保存 checkpoint | `PPOTrainer._save_checkpoint`（948） |
| 生成注意力 mask / position ids | agent loop 后处理（`agent_loop_tq.py:186-205`） |

它只保证一件事：**把正确的配置，交给正确的 TaskRunner，在正确的 Ray 环境里跑起来，并确保退出时资源被清理**。

---

## 7. 读码注意清单

1. **`trainer.use_v1` 默认 true，v0 已标记废弃**（`main_ppo.py:192-195`，提示 v0.9.0 删除）。看到"main_ppo 只有 200 行"不要奇怪，v0 的 234 行同样只是启动器，真正的老实现是 `ppo/ray_trainer.py`（1823 行），仍在被 v0 使用。
2. **`TRANSFER_QUEUE_ENABLE` 双开关**：代码里 `config.transfer_queue.enable=True` 与 runtime_env 的 `TRANSFER_QUEUE_ENABLE=1` 必须都对上，脚本层容易漏。
3. **`parameter_sync_step` 整除约束**：sync 下 `train_batch_size % parameter_sync_step == 0`（`trainer_base.py:535`）；separate_async 下更严格，要求 `train_batch_size == parameter_sync_step * ppo_mini_batch_size`（`trainer_separate_async.py:60`）。
4. **`gen_batch_size` 会被静默改成 1**：异步模式、DAPO 开启、`sync_refill_failed_groups=True` 任一成立时（`trainer_base.py:727-739`），因为补采需要精确计数。
5. **LR scheduler 的步数是"优化器步数"**：`optim.total_training_steps = total_training_steps * parameter_sync_step`（`trainer_base.py:777-784`），别拿 epoch 数直接对。
6. **验证也走 TransferQueue 和 agent loop**：`_validate()` 用 `partition_id="val"` 跑同一套采样/打分，只是不训练（`trainer_base.py:1048-1084`）。
7. **异步重启会重发在途 prompt**：`_reissue_inflight_prompts()`（910-946）从 TQ 里捞 `pending/running` 的 prompt 重新派发，并清掉旧轨迹。sync 模式直接返回 0。
8. **`on_sample_end` 在 sync 下休眠 replica**：因为 actor 和 rollout 共享 GPU，采样结束要立刻把 vLLM 的 KV cache 和权重显存还回去，否则训练 OOM。
9. **`separate_async` 会"借卡"**：训练空闲时把 hybrid replica 加回负载均衡器当 rollout 用，`on_step_end` 里用 `benefit > switch_cost` 做决策（`trainer_separate_async.py:333-400`）。
10. **uni-agent 不需要改 verl**：它只依赖 `agent_loop_manager_class` 这个 FQN 扩展点 + `custom.agent_framework.*` 这组透传配置，verl 侧一行代码都不知道它。

---

## 8. 附录：关键文件索引

| 文件 | 行数 | 作用 |
|---|---|---|
| `trainer/main_ppo.py` | 200 | Hydra 入口 + Ray 编排 + TaskRunnerV1 |
| `trainer/main_ppo_v0.py` | 234 | 旧入口（直接构造 RayPPOTrainer） |
| `trainer/constants_ppo.py` | 153 | Ray runtime_env 默认值与硬件条件分支 |
| `trainer/config/ppo_trainer.yaml` | 530 | 主配置：algorithm / trainer / profiler / skip / ray_kwargs |
| `trainer/config/rollout/rollout.yaml` | 519 | rollout 与 agent 配置（含 `agent_loop_manager_class` 注释） |
| `trainer/ppo/utils.py` | 169 | `need_reference_policy` / `need_critic` / Role 枚举 |
| `trainer/ppo/v1/trainer_base.py` | 2027 | `PPOTrainer` 全量实现 + 训练器注册表 |
| `trainer/ppo/v1/trainer_sync.py` | 44 | sync hook |
| `trainer/ppo/v1/trainer_colocate_async.py` | 51 | colocate_async hook |
| `trainer/ppo/v1/trainer_separate_async.py` | 447 | separate_async + hybrid 借卡 + Decoupled PPO |
| `trainer/ppo/v1/replay_buffer.py` | 613 | TQ 上的轨迹缓冲、组过滤、off-policy 控制 |
| `trainer/ppo/v1/agent_loop_tq.py` | 260 | AgentLoop 的 TQ 适配（生产端） |
| `examples/deepseek_harness/run_train.sh` | 407 | uni-agent + V1 的完整启动配方 |
| `uni_agent/framework/entry.py` | — | `AgentFrameworkRolloutAdapter`，扩展点的具体实现 |
