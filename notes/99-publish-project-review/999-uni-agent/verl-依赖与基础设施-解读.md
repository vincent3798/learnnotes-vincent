# verl 依赖与基础设施解读：Hydra、OmegaConf、Ray 及其他常用包

> 分析对象：`verl/`（verl 项目，`verl/verl/version/version` = `0.10.0.dev`）
> 核对时间：2026-12-06，行号基于本地快照
> **路径约定**：本文所有路径相对学习笔记根目录 `999-uni-agent/`，即
> `E:\learnnotes-vincent\notes\scrip\999-uni-agent\verl\verl\...`
> 姊妹篇：《verl-main_ppo-解读.md》《verl-PPO训练过程-解读.md》《verl-训练实现与调用关系-解读.md》

本文按"**它是什么 → verl 怎么用 → 怎么上手 → 坑在哪**"讲四类依赖：

| 类别 | 包 | 在 verl 中的角色 |
|---|---|---|
| 配置层 | `hydra-core`、`omegaconf` | 命令行入口、配置组合、类型化配置 |
| 分布式层 | `ray[default]` | 进程编排、GPU 资源调度、actor 通信 |
| 数据层 | `tensordict`、`TransferQueue`、`torchdata` | 变长轨迹、训练/采样解耦、可恢复 DataLoader |
| 推理与工具 | `vllm`、`sglang`、`transformers`、`peft`、`aiohttp`、`wandb` 等 | 采样服务、模型加载、日志 |

---

## 0. 依赖清单与版本

来自 `verl/pyproject.toml:34-53`（核心依赖）与各 extra：

| 包 | 版本约束 | 用途 | 代码中的出现频率 |
|---|---|---|---|
| `torch` | `==2.13.0`（cu130 世界） | 训练/推理底座 | 最高 |
| `ray[default]` | `>=2.41.0` | 分布式 actor 编排 | 64 处 import |
| `transformers` | `==5.12.1`（部分 extra） | 模型/分词器/chat template | 50 |
| `omegaconf` | 随 hydra | 配置对象 | 46 |
| `tensordict` | `>=0.8.0,<=0.10.0,!=0.9.0` | 变长 batch 容器 | 33 |
| `numpy` | `>=2.0.0` | 数据处理 | 33 |
| `vllm` | `==0.29.0`（extra） | rollout 推理引擎 | 20 |
| `sglang` | `==0.5.20`（extra） | rollout 推理引擎（多轮首选） | 15 |
| `hydra-core` | 未固定 | 入口与配置组合 | 8 |
| `TransferQueue` | `>=0.1.11` | 轨迹 KV 存储 | 6 |
| `torchdata` | — | `StatefulDataLoader` | 4 |
| `aiohttp` / `fastapi` / `uvicorn` | — | HTTP 客户端/服务端 | 5/3/2 |
| `wandb` | — | 实验追踪 | 配置驱动 |
| `peft` | — | LoRA | 2 |
| `pydantic` | — | `AgentLoopOutput` 等数据模型 | 6 |

安装方式：仓库用 **uv workspace**（`verl/pyproject.toml`），`uv sync --extra vllm` 之类；`scripts/refresh_uv.py` 只做 uv 策略同步，不是启动脚本。

> ⚠️ 本仓库锁定 `torch==2.13.0` + cu130，与常见本地环境（torch 2.6/cu124）不兼容，务必按仓库锁单独建环境。

---

## 1. Hydra：程序入口与配置组合

### 1.1 它是什么

Hydra 是 Facebook 开源的**配置管理 + 应用启动框架**，解决三件事：

1. **分层组合配置**：一个主 YAML 通过 `defaults:` 引用一组子 YAML（数据库、模型、优化器各一份）；
2. **命令行覆盖**：`python app.py db.host=xxx model.lr=1e-4`，无需改代码；
3. **多组实验/目录管理**：`--multirun` 扫参、自动创建 `outputs/日期/时间/` 运行目录。

Hydra 内部用 OmegaConf 表示配置对象（见 §2）。

### 1.2 verl 里的入口

`verl/verl/trainer/main_ppo.py:170`：

```python
@hydra.main(config_path="config", config_name="ppo_trainer", version_base=None)
def main(config):
    ...
```

- `config_path="config"`：相对当前模块的配置目录 → `verl/verl/trainer/config/`
- `config_name="ppo_trainer"`：主配置 → `verl/verl/trainer/config/ppo_trainer.yaml`
- `version_base=None`：不启用 Hydra 1.0 兼容模式（新版 API）
- `main(config)` 拿到的 `config` 是 `omegaconf.DictConfig`，不是 dict

### 1.3 配置组合：`defaults:` 列表

`verl/verl/trainer/config/ppo_trainer.yaml:8-50`：

```yaml
defaults:
  - model_engine: dp                              # 选引擎：dp / megatron / torchtitan / veomni
  - actor@actor_rollout_ref.actor: ${model_engine}_actor
  - data@data: legacy_data
  - ref@actor_rollout_ref.ref: ${model_engine}_ref
  - rollout@actor_rollout_ref.rollout: rollout
  - model@actor_rollout_ref.model: hf_model
  - critic@critic: ${model_engine}_critic
  - model@critic.model: hf_model
  - reward@reward: reward
  - algorithm@algorithm.rollout_correction: rollout_correction
  - transfer_queue@transfer_queue: transfer_queue
  - _self_                                       # 本文件字段最后覆盖
```

三个语法点：

| 写法 | 含义 |
|---|---|
| `- rollout: rollout` | 从 `config/rollout/` 组里选 `rollout.yaml`，放在同名节点下 |
| `- actor@actor_rollout_ref.actor: ${model_engine}_actor` | **package override**：文件放哪儿由 `@` 后面决定；`${model_engine}` 是插值 |
| `- _self_` | 显式规定本文件字段的覆盖顺序（放最后 = 优先级最高） |

因此 `ppo_trainer.yaml` 本身只写"跨组件的公共字段"（`hybrid_engine`、`algorithm`、`trainer`、`ray_kwargs`），具体 actor/rollout 参数都在子 YAML。

### 1.4 命令行覆盖

```bash
# 修改已有键
python -m verl.trainer.main_ppo \
  actor_rollout_ref.model.path=Qwen/Qwen3-8B \
  actor_rollout_ref.rollout.n=8 \
  algorithm.adv_estimator=grpo \
  trainer.v1.trainer_mode=separate_async

# 新增原本不存在的键（struct 模式下必须用 ++）
++actor_rollout_ref.rollout.mtp.enable=True

# 删除某个键
~actor_rollout_ref.rollout.multi_turn.tool_config_path

# 换主配置
--config-name ppo_megatron_trainer

# 扫参（需要 hydra 的 sweeper 插件）
--multirun trainer.v1.trainer_mode=sync,separate_async
```

verl 的 examples 大量使用 `++` 加新键，例如
`uni-agent-main/examples/quickstart/training/train_qwen3p5_dense.sh` 里的 `++actor_rollout_ref.rollout.mtp.*`。

### 1.5 常见坑

1. **`config_name` 不决定训练器**：它只选配置根文件；`trainer.v1.trainer_mode`（默认 `sync`，`verl/verl/trainer/config/ppo_trainer.yaml:238`）才决定 `PPOTrainerSync` / `PPOTrainerSeparateAsync`。
2. **新增键必须 `++`**：Hydra 默认对配置开启 struct 模式，`a.b.c=1` 若 `c` 不存在会报 `ConfigKeyError`。
3. **`.` 是路径分隔符**：键名本身含点时要转义（verl 配置里少见）。
4. **插值在解析后才可用**：直接 `config.trainer.xxx` 可能拿到 `${...}` 字符串，需要 `OmegaConf.resolve(config)`（`main_ppo.py:149` 就是这么做的）。

---

## 2. OmegaConf：配置对象与类型化实例化

### 2.1 它是什么

OmegaConf 是 **层次化、只读默认、支持插值的配置库**，Hydra 的配置就是它。核心对象：

- `DictConfig`：字典节点
- `ListConfig`：列表节点
- 支持 `${path.to.key}` 插值、`${oc.select:key,default}` 缺省选择

### 2.2 verl 中的五类用法

#### ① 插值：配置项之间引用

```yaml
# verl/verl/trainer/config/actor/actor.yaml:11
rollout_n: ${oc.select:actor_rollout_ref.rollout.n,1}

# ppo_trainer.yaml 的 defaults
- actor@actor_rollout_ref.actor: ${model_engine}_actor
```

`oc.select` 的第二个参数是"键不存在时的默认值"，这是 verl 处理可选配置的主要手段。

#### ② 合并：Runtime Env 三层叠加

`verl/verl/trainer/main_ppo.py:75`：

```python
runtime_env = OmegaConf.merge(default_runtime_env, platform_runtime_env, runtime_env_kwargs)
```

后面的覆盖前面的，所以优先级是：**用户 `ray_kwargs.ray_init.runtime_env` > 平台默认 > verl 默认**。

#### ③ 解析：把 `${...}` 全部求值

`verl/verl/trainer/main_ppo.py:149`：

```python
pprint(OmegaConf.to_container(config, resolve=True))
OmegaConf.resolve(config)
```

#### ④ 安全读取：键可能不存在

`verl/verl/trainer/constants_ppo.py` 里到处是：

```python
OmegaConf.select(config, "actor_rollout_ref.actor.strategy", default=None)
```

#### ⑤ 结构体开关：往只读配置里加字段

Hydra 传入的配置默认 struct=True（不能新增键）。需要动态写入时：

```python
from omegaconf import open_dict

with open_dict(self.config):
    self.config.data.gen_batch_size = 1          # trainer_base.py:738-739
```

`open_dict` 是临时上下文，退出后恢复只读。

### 2.3 `_target_`：配置即对象工厂

verl 大量使用 **"配置里写类路径"** 的模式：

```yaml
# verl/verl/trainer/config/ppo_trainer.yaml:69
_target_: verl.trainer.config.AlgoConfig
```

对应 `verl/verl/utils/config.py:23-65` 的 `omega_conf_to_dataclass`：

```python
if dataclass_type is None:
    return hydra.utils.instantiate(config, _convert_="partial")   # 按 _target_ 造对象
cfg = OmegaConf.merge(OmegaConf.structured(dataclass_type), config)
return OmegaConf.to_object(cfg)                                   # 转成 dataclass
```

所以 verl 的配置有**两种消费方式**：

| 方式 | 例子 | 结果 |
|---|---|---|
| 直接读字段 | `config.trainer.n_gpus_per_node` | 原始值 |
| 实例化 | `omega_conf_to_dataclass(config.actor)` | `FSDPActorConfig` 对象，带方法 |

agent loop 也用同一机制把 YAML 里的 `_target_` 实例化成 `AgentLoop` 子类（`verl/verl/experimental/agent_loop/agent_loop.py:700`）。

### 2.4 常见坑

1. **`OmegaConf.to_container` 不解析插值**，除非 `resolve=True`。
2. **struct 模式下访问不存在键会抛异常**，除非 `OmegaConf.select(..., default=...)`。
3. **`_target_` 是递归的**：`instantiate` 会继续实例化子节点里的 `_target_`；如果只想传配置对象，要用 `_recursive_=False` 或 verl 的包装（`agent_loop.py:213-220` 有专门处理）。
4. **`to_object` 后是普通 dataclass**：再想用 OmegaConf API 读它就不行了。

---

## 3. Ray：分布式编排架构

### 3.1 它是什么

Ray 是**通用的分布式计算框架**：把 Python 函数/类变成可跨进程、跨机器运行的任务（Task）与角色（Actor），并负责资源调度、对象传输和故障检测。verl 不自己写进程管理，**整个单控制器架构搭在 Ray 上**。

### 3.2 Ray 自身的架构

```mermaid
flowchart TB
    subgraph Driver["Driver 进程（用户脚本）"]
        D["ray.init() / ray.remote / ray.get"]
    end

    subgraph Head["Head 节点"]
        GCS["GCS<br/>全局控制存储<br/>actor/task 元数据、资源视图"]
    end

    subgraph N0["计算节点 0"]
        R0["Raylet<br/>本地调度器 + 对象管理器"]
        OS0["Object Store（共享内存）"]
        W00["Worker 进程<br/>执行 Task/Actor 方法"]
        W01["Worker 进程"]
    end

    subgraph N1["计算节点 1"]
        R1["Raylet"]
        OS1["Object Store"]
        W10["Worker 进程"]
    end

    D -->|"提交任务/创建 actor"| GCS
    GCS --> R0 & R1
    R0 --> W00 & W01
    R1 --> W10
    W00 <-.->|"对象零拷贝/传输"| OS0
    OS0 <-.->|"跨节点对象传输"| OS1
```

| 组件 | 职责 |
|---|---|
| **Driver** | 用户进程；调用 `ray.remote` 提交任务、`ray.get` 取结果 |
| **GCS** | 全局状态：actor 注册、资源总量、任务表；单点协调 |
| **Raylet** | 每个节点一个，本地调度 + 对象存储管理 |
| **Worker** | 执行 task 或 actor 方法的进程 |
| **Object Store（Plasma）** | 共享内存对象存储；`ray.put` 后传引用而非数据 |
| **ObjectRef** | 未来值的句柄；`ray.get(ref)` 阻塞取值 |

### 3.3 四个核心概念

#### ① Task：无状态函数

```python
@ray.remote
def f(x): return x * 2

ref = f.remote(1)      # 立即返回 ObjectRef
ray.get(ref)           # → 2
```

#### ② Actor：有状态进程

```python
@ray.remote
class Counter:
    def __init__(self): self.n = 0
    def inc(self): self.n += 1; return self.n

c = Counter.remote()   # 在某个 worker 进程里实例化
ray.get(c.inc.remote())  # 1
```

verl 的 `TaskRunnerV1`、`ActorRolloutRefWorker`、`RewardLoopWorker` 都是 Actor。

#### ③ 资源与 Placement Group

Ray 用逻辑资源描述需求：`num_cpus`、`num_gpus`、自定义资源。**Placement Group（PG）** 用于"成组、原子地"申请资源（gang scheduling），避免多机训练时某个 actor 被调度到错误节点。

verl 的 `RayResourcePool`（`verl/verl/single_controller/ray/base.py:113-171`）为每个节点创建一个 PG，bundle 形如：

```python
bundle = {"CPU": max_colocate_count, "GPU": 1}   # 每个 bundle = 一张卡
```

之后每个 worker actor 申请 `num_gpus = 1 / max_colocate_count`，因此**同一张卡上可以放多个 worker group**（actor/ref/critic/rollout 共卡）。

#### ④ Runtime Environment

`ray.init(runtime_env=...)` 把环境变量、工作目录、Python 解释器下发给**所有** worker：

```python
runtime_env = {
    "env_vars": {"NCCL_DEBUG": "WARN", ...},
    "working_dir": ...,
    "py_executable": "uv run --frozen ...",   # 可选
}
```

verl 在 `verl/verl/trainer/main_ppo.py:63-78` 做三层合并（verl 默认 ⊕ 平台 ⊕ 用户），这是"为什么 worker 能看到 `TRANSFER_QUEUE_ENABLE`、`VERL_FULL_DETERMINISM`"的原因。

### 3.4 verl 的单控制器架构：Ray 之上的一层

verl 不直接写 `actor.method.remote()`，而是抽象出 **WorkerGroup**：

```mermaid
flowchart LR
    D["Driver<br/>PPOTrainer"] -->|"wg.update_actor(batch)"| WG["RayWorkerGroup<br/>（driver 侧代理）"]
    WG -->|"dispatch：按 DP 切分"| A0["Worker actor rank0"]
    WG -->|"ray.remote 调用"| A1["Worker actor rank1"]
    WG -->|"..."| A7["Worker actor rank7"]
    A0 -->|"ray.get + collect：拼接"| WG
    WG --> D

    subgraph PG["Placement Group（每节点一个）"]
        A0
        A1
        A7
    end
```

#### ① 资源池：`RayResourcePool` / `ResourcePoolManager`

`verl/verl/trainer/ppo/v1/trainer_base.py:788-848` 根据 role 映射建池：

```python
resource_pool_spec = {
    "global_pool": [n_gpus_per_node] * nnodes,
    # 可选 "reward_pool" / "teacher_pool"
}
mapping = {Role.ActorRolloutRef: "global_pool", Role.Critic: "global_pool", ...}
```

`ResourcePoolManager.create_resource_pool()`（`verl/verl/single_controller/ray/base.py:208-229`）为每个池建 `RayResourcePool`，后者在第一次用的时候创建 placement group（`get_placement_groups`，135-171）。

#### ② Worker 进程的创建

`RayWorkerGroup._init_with_resource_pool`（`verl/verl/single_controller/ray/base.py:550-593`）：

1. 拿到 PG；
2. 遍历 `(pg_idx, local_rank)`，算全局 `rank`；
3. `_create_worker`（635-707）：
   - 通过 `runtime_env.env_vars` 注入 `WORLD_SIZE / RANK / MASTER_ADDR / MASTER_PORT / RAY_LOCAL_WORLD_SIZE`；
   - actor 申请 `num_gpus = 1 / max_colocate_count`；
   - 用 `PlacementGroupSchedulingStrategy` 精确钉到某个 bundle；
   - 命名 `name = f"{prefix}{cls}_{pg}:{local_rank}"`（便于观测与重连）。

Worker 进程启动后，`Worker.__init__`（`verl/verl/single_controller/base/worker.py:181-220`）从环境变量构造 `store`，随后 `initialize_global_process_group_ray`（`verl/verl/utils/distributed.py:83-99`）用这些值初始化 `torch.distributed` 进程组：

```python
torch.distributed.init_process_group(
    backend="cpu:gloo,cuda:nccl",
    rank=os.environ["RANK"], world_size=os.environ["WORLD_SIZE"], ...)
```

**所以 Ray 负责"进程放在哪、给几张卡"，NCCL 进程组负责"进程之间怎么通信"。**

#### ③ WorkerDict：多个角色共用一个进程

`create_colocated_worker_cls`（`verl/verl/single_controller/ray/base.py:1012-1053`）：

```python
class WorkerDict(worker_cls):
    def __init__(self):
        for key, cls in cls_dict.items():
            with temp_env_var("DISABLE_WORKER_INIT", "1"):
                self.worker_dict[key] = cls(*args, **kwargs)   # actor / ref / critic 各一份
# 再把各子类的方法按前缀挂到 WorkerDict 上
```

driver 侧用 `wg.spawn(prefix_set)`（742-775）拿到按角色切分的子 WorkerGroup，调用时 `_rebind_actor_methods` 去掉前缀。这就是"**物理同进程、逻辑多角色**"。

#### ④ 方法分发：`@register(dispatch_mode=...)`

Worker 类的方法用 `verl/verl/single_controller/base/decorator.py:398` 的 `register` 装饰：

```python
@register(dispatch_mode=Dispatch.ONE_TO_ALL)
def init_model(self): ...

@register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"), blocking=False)
def update_actor(self, data): ...
```

`WorkerGroup._bind_worker_method`（`verl/verl/single_controller/base/worker_group.py:185-255`）扫描带 `MAGIC_ATTR` 的方法，为每个方法在 WG 上绑定一个 `func_generator`（`verl/verl/single_controller/ray/base.py:49-67`）：

```
dispatch_fn(数据切分) → execute_fn(逐 actor .remote() 调用)
                     → ray.get（blocking=True 时）→ collect_fn(拼接结果)
```

#### ⑤ 常用 Dispatch 模式

| 模式 | 语义 | verl 中的典型方法 |
|---|---|---|
| `RANK_ZERO` | 只发给 rank 0 | 单点操作 |
| `ONE_TO_ALL` | 同一份参数广播给所有 worker | `init_model`、`set_loss_fn`、`save_checkpoint` |
| `ALL_TO_ALL` | 第 i 个参数给第 i 个 worker | `execute_checkpoint_engine` |
| `DP_COMPUTE_PROTO` | 把 DataProto 按 DP 切分，算完拼接 | 早期 PPO 接口 |
| `DP_COMPUTE_METRIC` | 切分计算，收集原始指标列表 | 指标类调用 |
| `make_nd_compute_dataproto_dispatch_fn(mesh_name)` | 按 worker 上报的 **dp_rank_mapping / collect_mask** 切分与收集 | V1 的 `compute_log_prob` / `update_actor` / `infer_batch` |
| `DIRECT_ROLLOUT_METHOD` | 不切分，透传 | vLLM 外部 executor |

`nd_compute` 的实现见 `verl/verl/single_controller/base/decorator.py:202-304`：

- 先 `parallel_put` 把数据放进 object store（线程池并行）；
- 按每个 worker 的 `dp_rank_mapping` 选它该拿的 chunk（同 DP 组的 rank 拿同一份）；
- 收集时只收 `collect_mask=True` 的 rank（避免多角色共进程时重复收集）；
- 最后 `concat` 回一个 DataProto。

#### ⑥ 异步调用与 Future

`blocking=False` 的方法（如 `update_actor`、`update_weights`）返回 `DataProtoFuture` 或 `ObjectRef`，driver 可先做别的事再 `ray.get` / `.get()`。verl 用它重叠"训练"与"权重同步"。

### 3.5 使用示例（最小可跑）

```python
import ray

ray.init(num_cpus=8)

@ray.remote(num_gpus=0.5)
class Worker:
    def __init__(self, rank): self.rank = rank
    def step(self, x): return x + self.rank

workers = [Worker.remote(i) for i in range(4)]
print(ray.get([w.step.remote(10) for w in workers]))   # [10, 11, 12, 13]
```

带 placement group：

```python
from ray.util.placement_group import placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

pg = placement_group([{"CPU": 2, "GPU": 1}] * 4, strategy="STRICT_PACK")
ray.get(pg.ready())

@ray.remote(num_gpus=0.5)
class W: ...
ws = [W.options(scheduling_strategy=PlacementGroupSchedulingStrategy(
        placement_group=pg, placement_group_bundle_index=i)).remote() for i in range(4)]
```

### 3.6 常见坑

1. **`ray.init` 只在 driver 调用一次**；verl 用 `if not ray.is_initialized()` 保护，便于被其他程序嵌入。
2. **runtime_env 在 `ray.init` 时定型**：之后再改 `os.environ` 不会同步到已创建的 actor。确定性变量必须在 `ray.init` 前设置（`main_ppo.py:44-51` 的注释就是这个原因）。
3. **`num_gpus` 可以是小数**：verl 用 `1/max_colocate_count` 让多个 actor 共享一张卡；不设 `CUDA_VISIBLE_DEVICES` 时由 Ray 分配。
4. **大对象走 object store**：直接 `.remote()` 传大 TensorDict 会复制；verl 用 `ray.put` + `parallel_put` 复用引用。
5. **actor 命名与生命周期**：`name=` 全局唯一，`lifetime="detached"` 让 actor 在 driver 退出后存活；`from_detached` 可重连。
6. **嵌套 remote 调用**：actor 内部再调 `ray.get` 会阻塞该 actor；verl 的异步方法用 `asyncio` + `await` 规避。
7. **节点亲和**：`NodeAffinitySchedulingStrategy` 用于把 CPU 型 worker（如 reward worker）分散到各节点（`reward_loop.py:329-341`）。

---

## 4. TensorDict：变长轨迹的容器

### 4.1 它是什么

`tensordict` 是 PyTorch 生态的**结构化张量容器**，相当于"带 batch 维的 dict"，支持：

- `batch_size` 元信息；
- 嵌套/变长张量（jagged nested tensor）；
- 非张量数据（`NonTensorData` / `NonTensorStack`）；
- `to_padded_tensor()`、索引、拼接。

### 4.2 verl 怎么用

轨迹在 TransferQueue 里以 **nested** 形式保存（一条样本一个变长序列）：

```python
# agent_loop_tq.py 写回
field["input_ids"] = torch.cat([prompts, responses])
tq.async_kv_batch_put(keys=..., fields=list_of_dict_to_tensordict(fields), tags=...)
```

训练侧按阶段转换：

| 阶段 | 形态 | 原因 |
|---|---|---|
| TQ 存储 | nested（jagged） | 不 pad，省显存 |
| driver 算 advantage | `to_padded_tensor()` | 需要 `(bsz, len)` 做组统计 |
| worker 前向 | packed（`1 × total_nnz` + `cu_seqlens`） | FlashAttention varlen 要求 |
| loss 计算 | padded | 逐 token 对齐 |

`make_iterator`（`verl/verl/utils/tensordict_utils.py:559-612`）把 TensorDict 包装成 DataLoader，按索引切 mini-batch（支持 shuffle/seed）。

### 4.3 常见坑

1. **nested tensor 的 `batch_size` 与元素长度是两回事**，`len(td)` 是样本数。
2. **`NonTensorData` 是标量级元信息**（如 `global_steps`），`NonTensorStack` 是逐样本元信息（如 `raw_prompt`）。
3. **`.to_padded_tensor()` 会物化 padding**，大 batch 时注意显存。
4. **跨进程传输前先 `.cpu()`**，否则 Ray 序列化 GPU 张量会报错（verl 的 worker 返回都 `.cpu()`）。

---

## 5. TransferQueue：训练与采样之间的 KV 存储

### 5.1 它是什么

`TransferQueue`（外部包，`import transfer_queue as tq`）是一个**面向 RL 轨迹的分布式 KV 存储**：

- key：`{uid}_{session_id}_{index}`
- value：TensorDict 字段（input_ids、rm_scores、logprobs…）
- tag：状态与元数据（`status`、`seq_len`、`global_steps`、`min/max_global_steps`）
- partition：`train` / `val`

### 5.2 在 verl 中的生命周期

```python
# TaskRunnerV1.run（main_ppo.py:153）
tq.init(config.transfer_queue)

# 采样端（agent_loop_tq.py）
tq.async_kv_put(key=uid, partition_id="train", tag={"status": "running"})
tq.async_kv_batch_put(keys=..., fields=..., tags=..., partition_id="train")

# 训练端（replay_buffer.py / trainer_base.py）
tq.kv_list()                       # 同步元数据
tq.kv_batch_get(keys=..., select_fields=[...])
tq.kv_batch_put(keys=..., fields=...)
tq.kv_clear(keys=...)              # 一个 step 结束清理
tq.close()
```

### 5.3 为什么需要它

- **解耦生产与消费**：rollout 是异步、变长的；训练需要固定 batch。TQ 是中间的缓冲层。
- **driver 不持有大张量**：训练器只拿 `KVBatchMeta(keys, tags)`，按需 `select_fields`。
- **支持 partial rollout / 断点恢复**：prompt 与轨迹都有 tag，重启后能找出 `pending/running` 的组重发。
- **多角色共享**：actor 写、critic 读、reward worker 写，都通过同一套 key。

---

## 6. 推理与服务相关包

### 6.1 vLLM / SGLang

| 包 | 角色 | 关键点 |
|---|---|---|
| `vllm` | rollout 推理引擎 | `vLLMHttpServer` 以 Ray actor 形式启动；`/v1/completions`、`/classify` |
| `sglang` | rollout 推理引擎 | 多轮 agent 任务通常选它（`rollout.name=sglang`）；支持 partial rollout 中断/恢复 |
| `sglang-router` | 多实例路由 | 负载均衡 |
| `trtllm`（可选） | TensorRT-LLM 后端 | 非纯 PyTorch |

verl 用 `LLMServerManager` 管理副本（`verl/verl/workers/rollout/llm_server.py:364`）：

- 每个副本是一个独立 server 进程（与训练 worker 共卡或独立池）；
- `LLMServerClient` 提供 `generate` 异步接口；
- `sleep()/wake_up()` 释放/恢复权重与 KV cache；
- 权重在训练步末通过 checkpoint engine 推送（见姊妹篇 §7）。

### 6.2 transformers / peft

- `transformers`：`AutoModelForCausalLM`、`AutoModelForTokenClassification`（critic）、`AutoTokenizer`、`AutoProcessor`、chat template；
- `peft`：LoRA；`ref_in_actor` 时参考模型 = 关闭 adapter 的 actor；
- 版本被固定（`transformers==5.12.1`），因为 verl 对 `AutoModel` 的输出结构与 chat template 行为有依赖。

### 6.3 aiohttp / fastapi / uvicorn

- `aiohttp`：reward worker 调 RM server（`/classify`）、agent loop 调 LLM server；
- `fastapi` + `uvicorn`：verl 自带的 HTTP server / gateway（agent loop、reward router）。

### 6.4 wandb / mlflow

`Training` 类（`verl/verl/utils/tracking.py`）根据 `trainer.logger` 列表初始化后端；`logger.log(data, step)` 统一接口。默认 `["console", "wandb"]`。

### 6.5 torchdata

`StatefulDataLoader` 用于训练 DataLoader：**可保存/恢复迭代状态**，断点续训时不会重复或跳过样本（`trainer_base.py:743-759`）。

---

## 7. 依赖之间的关系图

```mermaid
flowchart TB
    H["Hydra<br/>入口 + 配置组合"] --> O["OmegaConf<br/>DictConfig / 插值 / _target_"]
    O -->|"omega_conf_to_dataclass"| C["verl 配置 dataclass<br/>ActorConfig / RolloutConfig ..."]
    R["Ray<br/>actor / placement group / runtime_env"] --> WG["RayWorkerGroup"]
    WG --> W["Worker 进程<br/>torch.distributed 进程组"]
    C --> W
    W --> T["torch / transformers / peft"]
    W --> E["FSDP / Megatron / VeOmni / Torchtitan"]
    A["AgentLoopWorker"] --> TQ["TransferQueue"]
    A --> V["vLLM / SGLang server"]
    A --> RW["RewardLoopWorker"]
    TQ --> RB["ReplayBuffer（driver）"]
    RB --> W
    TD["TensorDict"] --- TQ
    TD --- W
```

一句话：**Hydra 决定"用什么配置"，OmegaConf 把配置变成对象，Ray 把对象放到进程里，TensorDict/TQ 负责数据怎么流动，vLLM/SGLang 负责生成。**

---

## 8. 上手建议（按依赖顺序）

1. **先跑通 Hydra 覆盖**：不加任何参数启动 `main_ppo`，用 `--cfg job` 打印解析后的配置：
   ```bash
   python -m verl.trainer.main_ppo --cfg job
   ```
2. **再理解 OmegaConf**：在 `main()` 里打断点/打印 `OmegaConf.to_yaml(config, resolve=True)`。
3. **然后看 Ray**：用 `ray list actors` / Ray Dashboard（`ray.init(dashboard_host=...)`）观察 `TaskRunnerV1`、worker、server 的分布。
4. **最后看数据流**：开 `TRANSFER_QUEUE` 的调试日志，观察 `pending/running/finished` 计数（`replay_buffer.py` 每 2 秒打印一次）。
5. **不要同时改三层**：调参先改 YAML；换算法改 `adv_estimator/loss_mode`；换并行改 `model_engine/strategy`。

---

## 9. 关键代码索引

| 主题 | 文件:行 |
|---|---|
| Hydra 入口 | `verl/verl/trainer/main_ppo.py:170` |
| 配置组合 | `verl/verl/trainer/config/ppo_trainer.yaml:8-50` |
| `_target_` 实例化 | `verl/verl/utils/config.py:23-65` |
| OmegaConf 合并 runtime_env | `verl/verl/trainer/main_ppo.py:63-78` |
| open_dict 示例 | `verl/verl/trainer/ppo/v1/trainer_base.py:738-739` |
| Ray 资源池 | `verl/verl/single_controller/ray/base.py:113-171, 208-229` |
| Worker 创建 | `verl/verl/single_controller/ray/base.py:550-707` |
| 共进程 WorkerDict | `verl/verl/single_controller/ray/base.py:1012-1053` |
| spawn 子 WorkerGroup | `verl/verl/single_controller/ray/base.py:742-775` |
| 方法绑定 / dispatch | `verl/verl/single_controller/base/worker_group.py:185-255`；`verl/verl/single_controller/base/decorator.py:398` |
| nd_compute 分发 | `verl/verl/single_controller/base/decorator.py:202-304` |
| 进程组初始化 | `verl/verl/utils/distributed.py:83-99` |
| TensorDict 工具 | `verl/verl/utils/tensordict_utils.py:377, 559` |
| TransferQueue 使用 | `verl/verl/trainer/ppo/v1/agent_loop_tq.py:225-230`；`verl/verl/trainer/ppo/v1/replay_buffer.py:422` |
| LLM server 管理 | `verl/verl/workers/rollout/llm_server.py:364` |
| 依赖声明 | `verl/pyproject.toml:34-53` |
