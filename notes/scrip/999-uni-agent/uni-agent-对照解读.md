# Uni-Agent 项目解读与对照文档

> 对象：`uni-agent-main`（verl-project/uni-agent）
> 规模：`uni_agent/` 下 179 个 Python 文件，约 31,500 行；另有 `examples/`、`docs/`、`tests/`。
> 本文用法：先看第 2 节建立全局图，再用第 3 节的**对照总表**按需跳读；第 4 节逐层精读，第 5 节给出一次 rollout 的函数级时序，第 7 节解释"为什么这么设计"。

---

## 目录

1. [一句话定位](#1-一句话定位)
2. [总体架构](#2-总体架构)
3. [概念 ↔ 代码 ↔ 配置 对照总表](#3-概念--代码--配置-对照总表)
4. [逐层精读](#4-逐层精读)
5. [一次 rollout 的完整时序](#5-一次-rollout-的完整时序)
6. [配置链路对照](#6-配置链路对照)
7. [关键设计决策解读](#7-关键设计决策解读)
8. [与 verl 原生 AgentLoop 的对照](#8-与-verl-原生-agentloop-的对照)
9. [推理 / 训练两种跑法对照](#9-推理--训练两种跑法对照)
10. [目录地图与阅读路线](#10-目录地图与阅读路线)
11. [术语表](#11-术语表)

---

## 1. 一句话定位

**Uni-Agent 是一个"把任意 Agent 运行过程接进强化学习"的框架**：它不训练模型，也不做推理引擎，而是位于 **Agent 与 verl（vLLM/SGLang）之间**，把每一次模型调用记录下来，转成带 token 级 mask / logprob / reward 的训练轨迹，并通过 TransferQueue 交给 verl 训练器。

它的三个卖点可以直接对应到三处代码：

| README 卖点 | 本质 | 代码落点 |
|---|---|---|
| Plug in any agent harness | 黑盒 Agent 只把模型 endpoint 指向 Gateway，即可被训练 | `uni_agent/gateway/` |
| Decouple agents, tasks, infrastructure | 四个可替换抽象 + 四个注册表 | `agents/`、`tasks/`、`tools/`、`sandbox/` |
| Run thousands of sessions concurrently | Ray actor 池 + 每 session 一个 Gateway 会话 + TQ 异步解耦 | `framework/framework.py`、`gateway/manager.py` |

一句话记忆：**Sandbox 提供环境，Tool 提供动作，Agent 决定怎么解题，Task 决定怎么算分，Gateway 负责"记账"，Framework 负责"并发调度与交账"。**

---

## 2. 总体架构

### 2.1 分层图（自底向上）

```text
┌───────────────────────────── verl trainer (PPO/GRPO) ─────────────────────────────┐
│  actor_rollout_ref.rollout.agent.agent_loop_manager_class                          │
│            = uni_agent.framework.entry.AgentFrameworkRolloutAdapter                │
│                                                                                    │
│  ┌────────────────────── AgentFrameworkWorker (Ray actor) ──────────────────────┐  │
│  │  GatewayAgentFramework.generate_sequences(prompts)                           │  │
│  │     ├─ 每个 prompt 开 rollout.n 个 session                                   │  │
│  │     ├─ AgentRunner（task_runner.run_task，inline 或 ray_task）               │  │
│  │     ├─ 轨迹选择 / 后处理 / 奖励打分                                          │  │
│  │     └─ 写 TransferQueue（TQ）                                                │  │
│  └──────────────────────────────────────────────────────────────────────────────┘  │
│                                                                                    │
│  ┌──────────────────── GatewayManager（driver 侧）──────────────────────────────┐  │
│  │  N 个 GatewayActor（Ray actor，每个内含 FastAPI）                            │  │
│  │    └─ 每 session 一个 GatewaySession（链 / 缓冲 / 回滚 / 合并）              │  │
│  │         └─ MessageCodec：chat template、tokenize、tool parser、多模态        │  │
│  └──────────────────────────────────────────────────────────────────────────────┘  │
│                                    │ HTTP（OpenAI / Anthropic 协议）               │
│  ┌─────────────────────────────────┴────────────────────────────────────────────┐  │
│  │  一次 episode：Task → Sandbox + Agent(+Toolbox) → Reward → TaskResult        │  │
│  └──────────────────────────────────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────────────────────────────────┘
```

### 2.2 两个数据平面

框架里始终有两条并行的"平面"，这是理解整个项目的关键：

| 平面 | 内容 | 归属 |
|---|---|---|
| **执行平面（Task/Agent/Sandbox）** | 真实世界发生了什么：容器、文件、命令、测试通过与否 | Agent 自己（白盒）或外部 harness（黑盒） |
| **记账平面（Gateway/Framework）** | 模型看到了什么、生成了哪些 token、哪些 token 参与训练 | Gateway + Framework |

执行平面的结果是一个标量 `TaskResult.reward`；记账平面产出的是一组 `Trajectory`（token 序列 + mask）。二者在 `_select_reward_source` 处汇合（`uni_agent/framework/framework.py:1092`）。

---

## 3. 概念 ↔ 代码 ↔ 配置 对照总表

### 3.1 五层抽象

| 概念 | 核心类 / 文件 | 配置位置 | 一句话职责 | 扩展方式 |
|---|---|---|---|---|
| **Sandbox** 沙箱 | `Sandbox` / `uni_agent/sandbox/base.py:338` | `task.sandbox`（provider/image/...） | 执行环境：命令、文件、上传下载、端口 | 继承 `Sandbox` 实现 `start/stop/_exec`，`@register_sandbox(name)` |
| **Tool / Toolbox** 工具 | `Tool` `Toolbox` / `uni_agent/tools/base.py:133,233` | `agent.tools: [{name, ...kwargs}]` | 模型可见的一个动作，经 Sandbox 数据平面执行 | 继承 `Tool`，`@register_tool(name)` |
| **Agent** 代理 | `Agent` / `uni_agent/agents/base.py:79` | `task.agent: {name, model, ...}` | 谁解题、循环怎么跑（白盒）或启动谁（黑盒） | 继承 `Agent` 实现 `run()`，`@register_agent(name)` |
| **Task** 任务 | `Task` / `uni_agent/tasks/base.py:118` | `task.name` + `metadata` | 组合沙箱与代理，跑完并算奖励 | 继承 `Task` 实现 `run()`，`@register_task(name)` |
| **Gateway** 网关 | `GatewayActor` `GatewaySession` | `rollout.custom.agent_framework.gateway_count` 等 | 把 HTTP 模型请求接到 rollout 引擎，记录 token 轨迹 | 新增协议适配器 `gateway/adapters/` |

四个注册表结构完全一致（这是项目最一致的设计范式）：

| 注册表 | 文件 | 懒加载映射 | 构建函数 |
|---|---|---|---|
| `AGENT_REGISTRY` | `uni_agent/agents/registry.py:18` | `AGENT_MODULES` | `build_agent(config)` |
| `TASK_REGISTRY` | `uni_agent/tasks/registry.py:19` | `TASK_MODULES` | `get_task(config)` |
| `TOOL_REGISTRY` | `uni_agent/tools/base.py:198` | 包内直接 import 注册 | `get_tool(name, sandbox, **kw)` |
| `SANDBOX_REGISTRY` | `uni_agent/sandbox/registry.py` | `SANDBOX_MODULES` | `build_sandbox(config)` |

口诀：**"注册名字、懒加载模块、按 name 派发；配置进 Pydantic，未知字段一律拒绝（extra=forbid）。"**

### 3.2 内置实现清单（对照 `registry.py` 即得）

**Agents**（`uni_agent/agents/registry.py:21-31`）

| 名称 | 性质 | 说明 |
|---|---|---|
| `react` | 白盒 | 自带循环 + host 侧工具，OpenAI 兼容 endpoint |
| `claude_code` | 黑盒 | 沙箱内跑 Claude Code CLI，说 Anthropic 协议 |
| `mini_swe_agent` | 黑盒/混合 | mini-swe-agent |
| `codex` / `openclaw` / `hermes` | 黑盒类 | 其他 harness |
| `mem_agent` | 白盒 | 带记忆的 agent |
| `deepeyes` | 白盒 | 视觉多轮 |
| `deepseek_harness` | 黑盒 | DeepSeek 系 harness |

**Tasks**（`uni_agent/tasks/registry.py:22-33`）

| 名称 | 说明 |
|---|---|
| `swe_bench` / `swe_bench_pro` / `swe_bench_multilingual` / `swe_rebench` | SWE 系列：跑测试判 resolved |
| `r2e_gym` | 代码修复训练集 |
| `terminal_bench` | 终端任务 |
| `hotpotqa` | 问答 |
| `deepeyes` | 多模态任务 |
| `harbor` | 接入 Harbor 任务格式 |
| `npu_triton_kernel` | Triton kernel 任务（`tasks/kernel_bench/`） |

**Tools**（`uni_agent/tools/__init__.py` 导入即注册）

| 配置名 | 模型可见名 | 说明 |
|---|---|---|
| `stateful_shell` | `shell` | 持久 tmux 会话，cwd/env/后台任务跨轮保留 |
| `str_replace_editor` | `str_replace_editor` | 文件编辑，host 侧维护 undo 历史 |
| `submit` / `finish` | 同名 | 无副作用控制工具，ReAct 见到即结束 episode |

**Sandboxes**（`uni_agent/sandbox/registry.py`）

| provider | 说明 |
|---|---|
| `local` | 宿主机直接执行 |
| `docker` | 本地容器（`docker cp` / stdin 写文件） |
| `e2b` | E2B 云沙箱 |
| `modal` | Modal Serverless |
| `vefaas` | 火山引擎 FaaS（规模化启动） |
| `openyuanrong` / `agent_dx` / `gke_agent_sandbox` | 其他云/K8s 后端 |

### 3.3 数据结构对照

| 结构 | 定义位置 | 关键字段 | 用途 |
|---|---|---|---|
| `AgentConfig` | `uni_agent/agents/base.py:52` | `name`, `model{base_url,api_key,model_name}` | 代理身份 + 端点；**端点由 runner 运行时注入** |
| `AgentResult` | `agents/base.py:62` | `output`, `transcript`, `info`, `finished` | 代理产物；`finished` 三态，`None` 表示"不跟踪" |
| `TaskConfig` | `tasks/base.py:30` | `name`, `sandbox`, `agent`, `prompt`, `prompt_template`, `metadata` | 两层配置合并后的产物 |
| `TaskResult` | `tasks/base.py:92` | `reward`, `accuracy`, `finished`, `extra_info` | episode 结果；四字段语义见 §7.6 |
| `Trajectory` | `gateway/session/types.py:63` | `prompt_ids`, `response_ids`, `response_mask`, `response_logprobs`, `chain_id`, `extra_fields` | 一条 token 级轨迹 |
| `TrajectoryBuffer` | `gateway/session/session.py:51` | 同上 + `generation_versions` | 构造中的可变缓冲 |
| `SessionHandle` | `gateway/session/types.py:58` | `session_id`, `base_url` | 交给 Agent 的 endpoint |
| `Sample fields` | `framework/framework.py:1270` | `raw_prompt`, `uid`, `tools_kwargs`, `agent_name`, `extra_info` | TQ 样本里带过来的字段 |

### 3.4 配置键 ↔ 代码入口

| 配置键 | 读取位置 | 作用 |
|---|---|---|
| `actor_rollout_ref.rollout.agent.agent_loop_manager_class` | verl 侧扩展点 | 固定为 `uni_agent.framework.entry.AgentFrameworkRolloutAdapter` |
| `...custom.agent_framework.gateway_count` | `framework/entry.py:91` | Gateway actor 数 |
| `...custom.agent_framework.agent_runners.<name>.runner_fqn` | `framework/framework.py:79` | Runner 的 FQN，如 `uni_agent.framework.task_runner.run_task` |
| `...agent_runners.<name>.runner_kwargs.task_config_path` | `task_runner.py:127` | run 级 Task 默认值 YAML |
| `...agent_runners.<name>.dispatch_mode` | `framework.py:64` | `inline_async`（进程内）/ `ray_task`（Ray 任务） |
| `...agent_runners.<name>.max_concurrent_sessions` | `framework.py:826` | 该 runner 的并发上限（信号量） |
| `...agent_runners.<name>.trajectory_selection` | `framework/trajectory_selection.py:34` | `all` / `longest` / `{custom_select_function:{path,name}}` |
| `...custom.agent_framework.trajectory_postprocessor_fqn` | `framework.py:426` | 评分前的轨迹后处理回调 |
| `...custom.agent_framework.mask_unfinished_episode` | `framework.py:422` | `finished=False` 时把 loss mask 清零 |
| `...custom.agent_framework.allowed_request_sampling_param_keys` | `entry.py:61` | 允许 Agent 请求覆盖的采样键（默认只有 `max_tokens`,`stop`） |
| `...custom.agent_framework.use_tree_trajectory_manager` | `entry.py:86` | 选 `TreeGatewaySession` 共享前缀树 |
| `...custom.agent_framework.coalesce_reserved_exact_requests` | `entry.py:85` | 同 session 相同在途请求合并 |
| `...custom.agent_framework.enable_last_assistant_rollback` | `entry.py:83` | 仅改写最后一条 assistant 时回滚复用链 |

---

## 4. 逐层精读

### 4.1 Sandbox 层：一个 provider = 一个类

**设计要点**：把"生命周期"和"数据平面"都收在一个类里，用窄 Protocol 给工具用。

- `SandboxBackend`（`sandbox/base.py:218`）：只含 `exec/exec_shell/read_file/write_file/upload/download/expose_port`，**不含 start/stop**。工具只依赖这个 Protocol，因此可以拿任何满足结构的对象做测试替身。
- `Sandbox`（`base.py:338`）：抽象基类，子类必须实现 `start()`、`stop()` 和 `_exec()`（注意是 `_exec`，**不要覆盖 `exec`**）。
- `exec()` 的统一错误策略（`base.py:500`）——这是本项目少见的"跨 provider 行为契约"：
  - 超时 → `ExecResult(exit_code=-1)`
  - 沙箱仍存活时的普通错误 → `exit_code=127`
  - 沙箱已死的基础设施错误 → 重新抛出
  - 子类可用 `_is_fatal_exec_error()` 把某些错误"升级"为致命
- 启动重试与限流（`base.py:439`）：`__aenter__` 重试 3 次；`SANDBOX_STARTUP_TIMEOUT`（默认 600s）、`SANDBOX_STARTUP_CONCURRENCY`（默认 64，进程级共享信号量）、`SANDBOX_STOP_TIMEOUT`（默认 120s）。
- 文件传输有"地板实现"：`read_file`/`write_file` 走 base64 over exec；大文件分块写 `/tmp` 再一次性解码，避免 `E2BIG`（`base.py:566`）。目录则打 tar.gz 走单文件通道。
- 两个能力标记：`supports_shell`（原生长连接 shell）与 `supports_reverse_tunnel`（Gateway 反向隧道，见 §7.7）。

**对照记忆**：`Sandbox` 是"环境的所有权人"，`SandboxBackend` 是"工具眼里的环境"；Task 负责 start/stop，Tool 永远不碰生命周期。

### 4.2 Tool 层：schema + 有状态 run

- `Tool`（`tools/base.py:133`）的类属性即契约：`name`、`description`、`args_model`（每次调用的参数 Pydantic 模型）、`config_model`（构造参数模型）。
- 构造时自动把 kwargs 解析进 `self.config`；`schema()` 由 `args_model` 自动生成 OpenAI function schema，`_normalize_json_schema()`（`base.py:78`）会去掉 `title`、折叠 `Optional` 的 `anyOf`、固定键序。
- 生命周期：`start()` 可预打开通道（如 shell 装 tmux），`close()` 释放；`Toolbox.__aenter__` 对每个工具带重试（默认 3 次、每次 60s 超时），失败会回滚已启动的工具。
- `Toolbox.call()`（`base.py:353`）是唯一分发口，错误语义三层：
  - `ToolCallFormatError` → `status="format_error"`，返回给模型自纠（措辞是训练过的 `Invalid action: ...`）
  - `ToolError` → `status="error"`，`Error: ...` 观察
  - 其他异常 → 记日志并**抛出**（不掩盖实现 bug）
- `ToolResult.to_observation()` 会把超长观察裁剪到 100k 字符并附提示。
- 注册名 ≠ 模型名：`stateful_shell` 在模型侧叫 `shell`（`register_tool` 只在类没定义 `name` 时才用注册名覆盖）。

**两个有状态工具的实现差异值得注意**：shell 的 tmux 通道属于 Tool 实例；编辑器 undo 历史也在 host 侧；文件本身在 Sandbox 里——三者共享同一个沙箱文件系统。

### 4.3 Agent 层：白盒 vs 黑盒

统一契约只有一句（`agents/base.py:95`）：

```python
async def run(*, sandbox, messages, workdir=None) -> AgentResult
```

| 维度 | 白盒 Agent（ReAct） | 黑盒 Agent（Claude Code） |
|---|---|---|
| 循环归谁 | Uni-Agent | 外部 harness |
| 工具 | 显式 `Toolbox` + OpenAI schema | harness 自带 |
| 模型请求 | 自己发 OpenAI 兼容请求 | CLI 发 Anthropic 请求 |
| 训练接入方式 | 请求指向 session endpoint 即可 | 设置 `ANTHROPIC_BASE_URL` 指向 session endpoint |
| 结束判定 | `submit/finish`、纯文本回复、max_steps、token 截断、超时预算 | 进程退出码 0 → `finished=True` |
| 典型配置 | `agent.name: react` | `agent.name: claude_code` |

**ReAct 的循环**（`uni_agent/agents/react/agent.py`）值得按顺序读：

1. `Toolbox.from_specs(cfg.tools, sandbox=sandbox)` 建工具集
2. `OpenAICompatibleChatModel(base_url=cfg.model.base_url, tools_schemas=...)`
3. `async with toolbox.entered(retry=3, timeout=60)`；若给了 `workdir` 且工具有 shell，先 `cd`
4. 每步 `step()`：查询模型 → 落 assistant 消息 → 无 tool_calls 即 `finished` → 否则逐个 `toolbox.call()` → 观察写回 transcript
5. 终止条件：`length` 截断 → `token_limit`；超时次数超过 `timeout_budget` → `timeout_limit`；跑满 `max_steps`
6. `finally: model.aclose()`

关键点：**ReAct 的 `AgentResult.finished` 只在 `termination_reason == "finished"` 时为真**；其余原因都算未完成（训练侧是否 mask 由 Framework 决定，见 §7.8）。

### 4.4 Task 层：episode 的所有者

`Task`（`tasks/base.py:118`）只做三件事：`run()`、`build_sandbox()`、`build_agent()`。以 `SWEBenchTask`（`uni_agent/tasks/swe_bench/task.py`）为例：

```text
cfg = self.config（已合并完的配置）
async with self.build_sandbox() as sandbox:
    if cfg.run_oracle_solution: 应用 gold patch（评测基线）
    else: agent = self.build_agent(); agent.run(sandbox, cfg.prompt, workdir="/testbed")
    result = await compute_reward(sample, sandbox, eval_timeout=...)
return TaskResult(reward=resolved, accuracy=resolved, finished=..., extra_info=result)
```

**配置的两层合并**由 `TaskConfigResolver`（`uni_agent/tasks/config.py`）实现：

```text
run 级 Task Config（文件里按 name 索引的默认值）
    → 深合并 Sample Config（数据集行序列化的 tools_kwargs.task）
    → 注入 runtime_model（base_url/api_key/model_name）
```

规则：**嵌套 dict 递归合并；list 与标量整体替换；`prompt_template` 是例外——文件里的模板始终权威**（防止数据集覆盖配方）。端点注入在最后，样本不能改端点。

`TaskConfig` 的 `agent` 字段是"多态"的：允许 `{name, ...}` 映射，经 `_resolve_agent` 用 agent 注册表派发成具体 `AgentConfig` 子类（`tasks/base.py:73`）。

### 4.5 Gateway 层：记账的核心

三件套：**Actor（路由）→ Session（状态）→ Codec（编解码）**。

#### (1) GatewayActor：Ray actor + FastAPI

`uni_agent/gateway/gateway.py:112`，由 `GatewayManager` 起 `gateway_count` 个，按 CPU 节点轮转放置（`manager.py:51`）。

暴露三条模型 API 路由（`gateway.py:198-226`）：

```text
POST /sessions/{session_id}/v1/chat/completions   # OpenAI Chat
POST /sessions/{session_id}/v1/responses         # OpenAI Responses
POST /sessions/{session_id}/v1/messages          # Anthropic Messages
```

处理流程（以 chat 为例，`gateway.py:247`）：
`openai_to_internal(payload)` 把线上格式降为内部规范请求 → 采样键白名单校验 → `session.run_generation(internal, backend)` → `openai_build_response/stream_response` 回升线上格式。

**注意：Gateway 不做解码/流式生成**。它等 `run_generation` 拿到完整结果后再序列化；所谓 "StreamingResponse" 是对已完成结果的 SSE 包装。

`create_session`（`gateway.py:383`）把 `SessionHandle(session_id, base_url=.../sessions/{id}/v1)` 返回给 Framework，这就是 Agent 看到的 `model.base_url`。

#### (2) GatewaySession：链、缓冲、三项"黑魔法"

`uni_agent/gateway/session/session.py:197`。一个 session 内可能有**多条链**（并发请求、子 agent、压缩摘要等各自成链）。

- `ChainState`（`session.py:92`）：一条线性链的消息历史、tool schemas、`TrajectoryBuffer`、多模态数据、`last_assistant_start` 快照。
- `TrajectoryBuffer`（`session.py:51`）：`prompt_ids/response_ids/response_mask/response_logprobs/routed_experts`。
  **mask 语义是整个训练的关键**：`1` = 模型自己生成的 token（参与 loss），`0` = 工具结果等"延续上下文"（不参与 loss）。
- 容量限制：`prompt_length + response_length` 是总预算；准备阶段发现放不下，就直接返回 `finish_reason="length"` 且不调用引擎（`session.py` 中的 `capacity_exhausted` 分支）。
- **最后一条 assistant 回滚**（`enable_last_assistant_rollback`）：客户端只改写了最后一条 assistant 时，回滚到该轮起点重编码，而不是新开链——避免产生冗余轨迹。
- **在途请求合并**（`coalesce_reserved_exact_requests`）：同 session 内 provider-normalized 完全相同的请求（messages+tools+sampling+agent_context 指纹一致）共享一次生成结果，用于吸收传输层重试。

#### (3) MessageCodec：模型无关的编解码

职责（`gateway/session/codec.py`）：套 chat template、增量编码工具观察、把 token 解码成文本/tool calls、适配 OpenAI/Anthropic、抽取多模态输入。**tool parser 必须与模型 chat template 匹配**（如 `qwen3_coder`），否则工具调用解析会错。

#### (4) Trajectory 产物

`finalize_session`（`gateway.py:423`）返回 `list[Trajectory]`，每条形如：

```text
prompt_ids | response_ids | response_mask | response_logprobs?
chain_id | num_turns | extra_fields{materialization_reason, agent_context, ...}
```

### 4.6 Framework 层：并发调度 + 交账

代码集中在 `uni_agent/framework/framework.py`（1440 行，全项目最大文件），分四块理解：

#### (1) 装配（`entry.py`）

```text
AgentFrameworkRolloutAdapter.create()
  ├─ build_gateway_manager(config, llm_client)      # driver 侧持有，活得更久
  ├─ AgentFrameworkWorker.remote(...)               # Ray actor，tq.init()
  └─ _wait_until_framework_ready(...)               # 最多等 600s，避免"僵尸 actor"
```

`AgentFrameworkRolloutAdapter` 满足 verl 的 `agent_loop_manager_class` 契约，配置文件里一行 YAML 即可换掉 verl 原生 AgentLoop。

#### (2) 三层并发结构

`generate_sequences`（`framework.py:559`）→ `_run_batch_rollouts`（:605）→ `_run_prompt_rollouts`（:665）→ `_run_session_rollout`（:739）→ `_run_agent_episode`（:854）。

```text
batch（一个 TensorDict）
 └─ 每个 prompt（sample_index）
     ├─ TQ 写 prompt 状态 running
     ├─ rollout.n 个 session 并发
     │   ├─ TQ 写 session 状态 running（若 TQ schema 支持）
     │   ├─ create Gateway session
     │   ├─ 运行 runner（inline_async 或 ray_task）
     │   ├─ finalize → 轨迹选择 → 后处理 → 打分
     │   ├─ 写轨迹到 TQ：{uid}_{session_index}_{traj_index}
     │   └─ TQ 写 session 状态 finished/failure
     └─ 至少一个 session 成功 → prompt 状态 finished，否则 failure
```

**失败隔离**：`asyncio.gather(..., return_exceptions=True)`，一个 prompt 失败不影响整批；只有**所有** rollout 都失败才抛错（`framework.py:598`）。

**并发限流**：每个 runner 一个 `asyncio.Semaphore(max_concurrent_sessions)`；信号量按事件循环懒建（Ray actor 里 `__init__` 和运行 loop 可能不同）。

**超时治理**（ray_task 模式）：`asyncio.wait_for(session_timeout_seconds)` → 先 `ray.cancel(graceful)` 等 30s → 仍不退出再 `force=True` 强杀（`framework.py:1059`）。

#### (3) 奖励来源优先级（`_select_reward_source`，:1092）

```text
有 streaming RewardLoopWorker 句柄 且 配了 custom reward function
    → 用 Worker 打分（"reward_loop_worker"）
否则若 runner 返回了非 None 的 reward
    → 直接采用（"agent_runner"）
否则若有 Worker 句柄
    → 用 Worker 打分
否则
    → 无奖励，rm_scores 全 0
```

#### (4) 轨迹 → 训练记录（`_trajectory_to_tq_field_and_tag`，:1314）

| 字段 | 来源 | 说明 |
|---|---|---|
| `prompts`/`responses`/`input_ids` | Trajectory | 拼成一条序列 |
| `response_mask`/`loss_mask` | Trajectory.response_mask | `mask_unfinished_episode` 且 `finished=False` 时清零 |
| `rollout_log_probs` | Trajectory | 参与重要性采样 |
| `routed_experts` | Trajectory | MoE 路由记录，对齐到 seq len |
| `rm_scores` | reward | **最后一个 token 位置放标量 reward**，其余 0 |
| `extra_fields.reward_extra_info` | reward_metrics | 验证指标 |
| tags | 计算得到 | `global_steps/min/max`、`prompt_len/response_len`、`uid`、`materialization_reason` |

---

## 5. 一次 rollout 的完整时序

以训练脚本 `examples/quickstart/training/train_qwen3p5_dense.sh` 的配置为例（`dispatch_mode=ray_task`、`runner_fqn=uni_agent.framework.task_runner.run_task`、`trajectory_selection=longest`）：

```text
 1. verl trainer 取 batch，调用 AgentFrameworkRolloutAdapter.generate_sequences(prompts)
 2. AgentFrameworkWorker.generate_sequences → GatewayAgentFramework.generate_sequences
 3. 对每个 prompt：取 uid、raw_prompt、tools_kwargs（含序列化的 task 配置）
 4. 对该 uid 并发 rollout.n 个 session，每个：
    a. gateway_manager.create_session(session_id, sampling_params, metadata)
       - 选负载最小的 GatewayActor（创建前先占坑，避免惊群）
       - GatewaySession 拿到 SessionHandle(base_url=.../sessions/<id>/v1)
    b. 派发 runner：
       - ray_task：_run_agent_runner_ray_task.remote(...)（仅 runner 在 Ray 里跑）
       - inline_async：直接 await self._inline_runners[name](...)
    c. task_runner.run_task(session=..., tools_kwargs=..., raw_prompt=...)
       - TaskConfigResolver 合并 task 配置 + 样本 + 运行时 model
       - 若 sandbox 配了 proxy_port：改写 base_url 为 127.0.0.1:<port>，注入 upstream
       - get_task(config) → Task 实例 → await task.run()
    d. Task.run：
       - async with build_sandbox()：启动容器（带重试/限流）
       - build_agent()：按 name 懒加载 Agent
       - agent.run(sandbox, messages, workdir)：Agent 向 session URL 发模型请求
       - 每次请求：GatewayActor → openai_to_internal → session.run_generation
                    → MessageCodec 编码 → LLMServerClient（vLLM/SGLang）生成
                    → 增量写进 TrajectoryBuffer（工具轮 mask=0）
       - compute_reward(...)：在沙箱里跑评测
       - 返回 TaskResult(reward, accuracy, finished, extra_info)
    e. Framework finalize_session(session_id) → list[Trajectory]
    f. trajectory_selection（longest 时按 mask 和、响应长度、轮数取一条）
    g. 可选 trajectory_postprocessor
    h. _select_reward_source 决定最终 reward
    i. 写 TQ：每个 trajectory 一条 {uid}_{session_index}_{traj_index}
    j. 写 session 终态；prompt 至少一个 session 成功则 finished
 5. verl ReplayBuffer 从 TQ 异步取走，进入 PPO/GRPO 训练
```

关键理解：**Gateway 在 Agent 与引擎之间，runner 只负责"跑任务"，两者通过 HTTP 解耦**。这也解释了为什么黑盒 Agent 可以无感接入——它只是把 endpoint 换了。

---

## 6. 配置链路对照

同一条任务，从数据集行到最终执行对象：

| 阶段 | 载体 | 示例 | 由谁消费 |
|---|---|---|---|
| 数据集行 | parquet | `prompt=[{role:user,content:...}]`；`extra_info.tools_kwargs.task={name,sandbox,metadata}` | trainer → TensorDict |
| run 级默认 | `task_config.yaml` | `- name: swe_bench` + `sandbox.provider: modal` + `agent.name: react` + `prompt_template` | `TaskConfigResolver.from_file` |
| 合并 | 内存 dict | file defaults ⟵ 深合并 sample ⟵ 注入 runtime_model | `resolver.resolve()` |
| 类型化 | Pydantic | `TaskConfig` 子类（`SWEBenchTaskConfig` 等） | `get_task(config)` |
| 执行 | Python 对象 | `Task` / `Agent` / `Toolbox` / `Sandbox` | `task.run()` |

训练脚本里的对应关系（`train_qwen3p5_dense.sh:231-241`）：

```bash
++actor_rollout_ref.rollout.agent.agent_loop_manager_class=uni_agent.framework.entry.AgentFrameworkRolloutAdapter
++actor_rollout_ref.rollout.custom.agent_framework.gateway_count=32
++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_fqn=uni_agent.framework.task_runner.run_task
++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.dispatch_mode=ray_task
++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.max_concurrent_sessions=1024
++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_kwargs.task_config_path=examples/quickstart/training/task_config_react.yaml
++actor_rollout_ref.rollout.custom.agent_framework.mask_unfinished_episode=False
++reward.custom_reward_function.path=pkg://uni_agent.framework.task_runner
```

**配置对照的实用结论**：想换 Agent 或换任务，只动 `task_config.yaml`；想换并发/调度/记账策略，只动 `agent_framework.*`；想换执行后端，只动 `sandbox.provider`。三层互不牵连——这就是"解耦"的兑现方式。

---

## 7. 关键设计决策解读

### 7.1 为什么需要 Gateway？直接给 Agent 一个 API key 不行吗？

不行。训练需要三样外部 API 不会给你的东西：

1. **token 级输入**（`input_ids`/`attention_mask`/`position_ids`）——要按模型自己的 tokenizer 和 chat template 重新编码；
2. **token 级归属**（`response_mask`）——哪些 token 是模型生成的、哪些是工具返回的上下文；
3. **生成侧统计**（`rollout_log_probs`、`routed_experts`）——做 off-policy 校正和 MoE 路由分析。

Gateway 把"任意 HTTP 客户端"翻译成"可训练 token 序列"，这是它存在的唯一理由。它本身**不生成 token**（文档明确写了 "The Gateway is not an inference engine"）。

### 7.2 白盒与黑盒为什么能共存？

因为两者在框架眼里都只是 `AgentRunner` 的一个实现：给定 `session`（endpoint）和 `raw_prompt`，跑一个任务，返回 `TaskResult`。白盒在进程内自己发请求，黑盒在沙箱内起 CLI——Gateway 侧看到的都是普通 HTTP 请求。

### 7.3 为什么一个 session 会有多条"链"？

真实 harness 不是单线程的：Claude Code 会开子 agent、做标题生成、做上下文压缩；同一 session 还可能收到并发请求。每条请求/分支各自一条链，finalize 时展开成多条 `Trajectory`，再由 `trajectory_selection` 决定留哪些。

- `all`：全留（默认）
- `longest`：留模型 token 最多的一条（并列时比响应长度、轮数、输入顺序）
- 自定义函数：`select_trajectories(session_id, trajectories)`，返回什么留什么；空列表 = 丢弃该 session；抛异常 = 回退为 all；被丢弃的写 `dropped_trajectory.*` 供审计。

### 7.4 为什么有"最后一条 assistant 回滚"？

Agent 常见行为：先输出一段，发现错了，改写最后一条 assistant 再继续。如果每次都新开链，训练数据会出现大量共享前缀的冗余轨迹，且 token/mask/logprob 对不齐。回滚到该轮起点重编码，保证对齐且不产生冗余轨迹。

### 7.5 为什么要合并"相同的在途请求"？

传输层重试（超时后重发）会造成同一请求被生成两次，浪费算力且产生重复轨迹。指纹 = provider-normalized 的 `messages + tools + sampling_params + agent_context`，JSON 键序和空白不影响。合并是 session 级的、只对在途请求生效；owner 失败/取消会把失败分发给所有 waiter。需要"故意并发采样相同请求"时，配置 `coalesce_reserved_exact_requests: false`。

### 7.6 TaskResult 四字段的语义边界（容易混）

| 字段 | 进入训练的方式 | 不当成什么 |
|---|---|---|
| `reward` | runner 来源时直接作最终分；有 custom scorer 时作为打分输入 | 不是"指标集合" |
| `accuracy` | 变试验证指标 `acc` | 不是奖励 |
| `finished` | **事实**：episode 是否正常结束；训练是否使用由 Framework 的 `mask_unfinished_episode` 决定 | 不是奖励信号，不是指标 |
| `extra_info` | 结构化上下文，放进 `runner_reward_info.reward_context` | 不会被聚合为指标 |

### 7.7 Gateway 反向隧道（in-sandbox agent 的关键）

沙箱里的 CLI 可能访问不到 Ray 节点 IP。配置 `sandbox_kwargs.proxy_port` 后，`task_runner._inject_gateway_tunnel`（`task_runner.py:38`）把 `model.base_url` 改写成 `http://127.0.0.1:<proxy_port>/sessions/<id>/v1`，并把真实 gateway `host:port` 注入为 `upstream`。provider 必须声明 `supports_reverse_tunnel=True`，否则显式报错而不是静默失败。

### 7.8 `mask_unfinished_episode` 到底 mask 了什么？

只 mask **loss**：`response_mask`/`loss_mask` 全 0，但 `rm_scores` 仍保留奖励。因此：

- 该轨迹不贡献策略梯度、不计入 loss 归一化；
- 但它仍参与 GRPO/RLOO 的组均值/方差，会"扰动同 uid 兄弟样本的优势"；
- 且仍要付出一次前向+反向的算力。

文档的建议很直白：把未完成 episode 当作"让 baseline 保持诚实的证据"，而不是从 batch 里删掉的样本。

### 7.9 失败处理哲学

| 层级 | 策略 |
|---|---|
| 单条工具调用 | 格式错/业务错转观察给模型自纠；实现 bug 抛出 |
| 单条 session | 异常 → abort 该 session，兄弟 session 不受影响 |
| 单个 prompt | 任一 session 成功即 `finished` |
| 整个 batch | 全部失败才抛错 |
| 沙箱 | 超时=-1、活着的普通错误=127、死了才重抛；启动失败重试 3 次 |
| runner 卡死 | 优雅 cancel → 30s → 强杀 |

一句话：**"能局部化的失败绝不上升为整批失败"**——长程任务里会话延迟和失败模式差异极大，这是规模化的前提。

---

## 8. 与 verl 原生 AgentLoop 的对照

| 维度 | verl 原生 `AgentLoopManager` / `AgentLoopWorker` | Uni-Agent `AgentFrameworkRolloutAdapter` |
|---|---|---|
| 接入点 | `agent_loop_manager_class` 扩展点 | 同一个扩展点，换成 Uni-Agent 实现 |
| Agent 循环 | verl 代码里的多轮循环 + verl tools | Runner 自定义；白盒黑盒皆可 |
| 模型调用 | verl 内部直接调引擎 | 经 Gateway HTTP，协议无关 |
| 轨迹捕获 | verl 自己记录 | Gateway 的 Chain/Buffer 记录，含链、回滚、合并 |
| 外部 harness | 难以直接接入 | 黑盒 harness 只需改 endpoint |
| 奖励 | RewardManager | Runner `TaskResult` + 可选 RewardLoopWorker + custom scorer |
| 交付方式 | 直接返回 batch | 写 TransferQueue，异步解耦 |

代码里的佐证：`framework.py:232` 的注释写明 `_trajectory_to_reward_dataproto` 字段形状对齐 `verl/experimental/agent_loop/agent_loop.py:753-772` 的 `AgentLoopWorker._compute_score`；`docs/source/concepts/gateway-and-trajectories.md` 也明确说 Uni-Agent 是"插件"，verl 仍是训练与推理引擎。

---

## 9. 推理 / 训练两种跑法对照

| 维度 | 外部 API 推理 | verl Gateway 推理/训练 |
|---|---|---|
| 入口 | `examples/inference/parallel_infer_api.py` | `parallel_infer_verl.py` / 训练脚本 |
| 模型调用 | Task → Agent → 外部 API（绕过 Gateway） | Task → Agent → Gateway → vLLM/SGLang |
| 是否产出 token 轨迹 | 否 | 是 |
| 奖励 | Task 自己算 | Runner + 可选 Worker + custom scorer |
| 数据出口 | 直接统计 | TransferQueue → ReplayBuffer |
| 用途 | 评测、调试、模型能力摸底 | 与训练一致的推理、RL、SFT 数据合成 |
| 配置要点 | `--base-url/--model/--api-key` | `--model-path`、`--tool-parser`、`--task-config`、`agent_framework.*` |

注意：外部 API 模式的 `run_infer_react.sh` 里也保留了 verl 模式的完整命令，正好对照两种入口。

---

## 10. 目录地图与阅读路线

### 10.1 建议阅读顺序（按依赖自底向上）

```text
第 1 天：抽象与配置
  docs/source/concepts/index.md
  uni_agent/tasks/base.py
  uni_agent/tasks/config.py（TaskConfigResolver）
  uni_agent/agents/base.py
  uni_agent/sandbox/base.py（只看 start/stop/_exec/exec 策略）

第 2 天：白盒闭环
  uni_agent/tools/base.py
  uni_agent/tools/shell.py、edit_file.py
  uni_agent/agents/react/agent.py
  uni_agent/tasks/swe_bench/task.py + reward.py

第 3 天：记账平面
  uni_agent/gateway/session/types.py（Trajectory）
  uni_agent/gateway/session/session.py（ChainState/TrajectoryBuffer/run_generation）
  uni_agent/gateway/session/codec.py（粗读）
  uni_agent/gateway/gateway.py（三条路由）
  uni_agent/gateway/manager.py

第 4 天：框架与训练接入
  uni_agent/framework/entry.py
  uni_agent/framework/framework.py（按 §4.6 的四块读）
  uni_agent/framework/task_runner.py
  uni_agent/framework/trajectory_selection.py
  examples/quickstart/training/train_qwen3p5_dense.sh（只看 231-241 行附近）

第 5 天：黑盒与进阶
  uni_agent/agents/claude_code/agent.py
  uni_agent/gateway/session/tree_session.py
  uni_agent/agent_aware_router/（可选，独立子系统）
```

### 10.2 目录职责速查

| 目录 | 职责 | 是否核心 |
|---|---|---|
| `uni_agent/agents/` | 代理实现 + 注册表 | 核心 |
| `uni_agent/tasks/` | 任务实现 + 配置解析 + 注册表 | 核心 |
| `uni_agent/tools/` | host 侧工具 | 核心 |
| `uni_agent/sandbox/` | 沙箱 provider | 核心 |
| `uni_agent/gateway/` | 模型 API ↔ 轨迹记录 | 核心 |
| `uni_agent/framework/` | 批量调度、奖励、TQ 写入 | 核心 |
| `uni_agent/agent_aware_router/` | KV-cache 感知的负载均衡插件 | 独立子系统 |
| `uni_agent/rl_insight/` | 训练监控埋点适配 | 可选 |
| `uni_agent/logging/` | 会话级日志上下文 | 辅助 |
| `uni_agent/vllm_plugins/` | vLLM 原生哈希插件 | 可选 |
| `examples/` | 可运行配方 | 必看 |
| `docs/source/concepts/` | 官方概念文档 | 必看 |
| `verl/`（子模块） | 训练与推理引擎 | 外部依赖 |

---

## 11. 术语表

| 术语 | 含义 |
|---|---|
| **Episode** | 一次任务求解的完整过程，由 Task 拥有，产出 `TaskResult` |
| **Session** | Gateway 侧的一次模型交互会话，对应一个 `SessionHandle` 和一个 endpoint |
| **Chain** | session 内一条线性对话轨迹；一个 session 可有多条链 |
| **Trajectory** | finalize 后的一条 token 级训练样本 |
| **Trajectory materialization** | 把 session 内的链展开成 `Trajectory` 的过程 |
| **Runner / AgentRunner** | 连接 Framework 与 Task 的可调用对象，如 `run_task` |
| **TransferQueue (TQ)** | rollout 与 trainer 之间的异步数据队列 |
| **rollout.n** | 每个 prompt 采样多少个 session |
| **mask_unfinished_episode** | 对未完成 episode 清零 loss mask 的开关 |
| **coalescing** | 合并同 session 内完全相同的在途请求 |
| **rollback** | 回滚最后一条 assistant，复用原链重编码 |
| **reverse tunnel** | 把沙箱内的 127.0.0.1:<port> 转发到 Gateway 的通道 |

---

## 附：三组易混点速记

1. **`finished` ≠ 奖励**：它是事实；是否训练由 `mask_unfinished_episode` 决定；即使 mask 了，奖励仍进 `rm_scores` 影响组归一化。
2. **`Sandbox` ≠ `SandboxBackend`**：前者管生命周期，后者是工具用的窄接口；工具永远不 start/stop。
3. **`gateway_count` ≠ 并发上限**：前者是 Gateway actor 数，后者是每个 runner 的 `max_concurrent_sessions`；session 在 actor 间按负载路由。
