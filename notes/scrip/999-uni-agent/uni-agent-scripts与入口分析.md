# Uni-Agent `scripts/` 与项目启动源头分析

> 分析对象：<https://github.com/verl-project/uni-agent/tree/main/scripts>
> 核对时间：2026-11-30（上游 main 最新提交 `0709641`，2026-11-27）
> 本地快照：`uni-agent-main`（`uni_agent/version/version` = `0.1.0.dev`）

---

## 0. 结论先行

1. **`scripts/` 不是项目的运行入口，也不是"源头"**。GitHub main 上该目录当前**只有一个文件** `refresh_uv.py`（3,578 字节），和本地快照逐字节一致。
2. 它是一个**构建期维护工具**：把 `verl/pyproject.toml` 里的 uv 策略（override、index、dependency-metadata 等）同步到根 `pyproject.toml` 的生成块里，避免手改配置漂移。
3. 项目真正的"源头"是下面这条链：

```text
pyproject.toml（包元数据 + uv workspace + vLLM 插件入口）
    ├─ uv.lock（锁定全部依赖）
    ├─ verl/（作为 workspace member 的推理/训练引擎）
    └─ scripts/refresh_uv.py（把 verl 的 uv 策略生成进根配置）
            ↓ 安装
      uni_agent/ 包（Sandbox / Tool / Agent / Task / Gateway / Framework）
            ↓ 启动
      examples/inference/*.py（推理入口）
      examples/quickstart/training/*.sh（训练入口）
      verl 的 agent_loop_manager_class（训练期挂载点）
```

4. 如果你原本想找的是"一键安装 / 一键启动脚本"：**它不在 `scripts/`**，而在 `docs/source/quickstart/` 与 `examples/`。`scripts/` 名字容易让人误解。

---

## 1. 事实核对：`scripts/` 里到底有什么

### 1.1 上游目录清单

通过 GitHub Contents API 读取 `main` 分支（2026-11-30）：

| 类型 | 大小 | 文件 |
|---|---|---|
| file | 3,578 B | `refresh_uv.py` |

没有 `setup.sh`、`install.sh`、`train.sh`、`run.sh` 之类的启动脚本。

### 1.2 本地快照与上游一致性

| 文件 | 本地 vs 上游 main |
|---|---|
| `scripts/refresh_uv.py` | 完全一致（3,578 B） |
| `pyproject.toml` | 完全一致（5,163 B） |

结论：就这两个"源头文件"而言，本地快照与 2026-11-27 的 main 没有差异。

### 1.3 `refresh_uv.py` 的定位（原文摘要）

脚本自己的 docstring 说得很清楚：

> uv natively supports the verl dependency through `tool.uv.workspace/sources`; **this script is not needed** to reference or install a workspace member. However, workspace membership does not inherit all `tool.uv` settings: **overrides, for example, are read only from the workspace root**, ignoring member declarations.

官方文档也把它定义为"maintenance helper, not a UV requirement"（`docs/source/quickstart/uv.md:141`）。

---

## 2. 真正的"源头"：四层入口

按"从安装到跑起来"的顺序，项目的入口分为四层：

| 层 | 入口 | 触发方式 | 作用 |
|---|---|---|---|
| **构建层** | `pyproject.toml` | `uv sync` / `pip install` | 包元数据、依赖、uv workspace、vLLM 插件注册 |
| **维护层** | `scripts/refresh_uv.py` | 手动或 CI `--check` | 同步 verl 的 uv 策略，防止配置漂移 |
| **库层** | `uni_agent/__init__.py`、`uni_agent/framework/entry.py` | `import uni_agent` / verl 配置 | 提供抽象层与训练挂载点 |
| **运行层** | `examples/inference/*.py`、`examples/quickstart/training/*.sh` | 命令行 | 真正跑推理/训练 |

下面逐层展开。

---

## 3. `pyproject.toml`：项目的"总装图"

文件 211 行，可以分成四段读。

### 3.1 包元数据（第 1–56 行）

| 字段 | 值 | 解读 |
|---|---|---|
| `name` | `uni-agent` | PyPI 包名 |
| `requires-python` | `>=3.10,<3.13` | 包本身支持 3.10–3.12 |
| `license` | `Apache-2.0` | |
| 运行时依赖 | `verl`、`fastapi`、`httpx`、`openai`、`pydantic>=2`、`tensordict>=0.10` 等 | 注意 **`verl` 是硬依赖**，但通过 workspace 指到本地子模块 |
| 可选依赖 | `modal` / `e2b` / `vefaas` / `gke` / `swebench` / `insight` | 每个沙箱后端一组 extra，按需安装 |
| `[project.entry-points."vllm.general_plugins"]` | `uni_agent_native_hash = "uni_agent.vllm_plugins.native_hash:register"` | **vLLM 启动时自动加载的插件**，用于原生前缀哈希元数据 |

这里有一个关键设计：**核心包不绑定任何沙箱 SDK**，`modal`、`e2b` 等都是 extra；代码里再用懒加载（`SANDBOX_MODULES`）保证没装 SDK 也不影响 import。

### 3.2 工具配置（第 58–143 行）

- ruff：行宽 120，排除 `verl`，first-party 是 `verl`
- mypy：整体 `ignore_errors = true`，只对少量 verl 模块放开检查
- setuptools：`packages.find include = ["uni_agent*"]`；package-data 带 `version/*` 和 `agent_aware_router/configs/*.yaml`
- pytest markers：`cpu` / `gpu` / `npu` / `level0` / `level1`

### 3.3 生成块：`# BEGIN GENERATED VERL UV POLICY`（第 145 行起）

这一段**不是手写的**，由 `scripts/refresh_uv.py` 生成。内容逐项对照：

| 生成内容 | 值 | 为什么需要 |
|---|---|---|
| `tool.uv.environments` | 仅 `python_full_version >= '3.12'`、linux x86_64 / aarch64 | 锁定可复现的安装环境；训练栈只支持这些平台 |
| `tool.uv.override-dependencies` | `transformers==5.12.1`、`numpy>=2.0.0`、`kernels>=0.14.1,<0.15`、cusparselt 按架构区分 | 解决 verl 依赖树里的版本冲突 |
| `[[tool.uv.dependency-metadata]]` | `megatron-core 0.19.2`、`megatron-bridge 0.6.2`、`veomni 0.1.12`、`torchtitan 0.3.0`、`TransferQueue` | 这些包没有完整元数据，uv 需要显式声明 |
| `[[tool.uv.index]]` | `pytorch-cu130`、`pytorch-cpu`、`verl-wheelhouse`（均 `explicit = true`） | 指定 CUDA/CPU wheel 与 verl 预编译 wheel 的来源 |
| `[tool.uv.workspace]` | `members = ["verl"]` | 把 verl 作为**同一个环境里的 workspace 成员** |
| `[tool.uv.sources]` | `verl = { workspace = true }` | 让 `verl` 依赖解析到子模块，而不是 PyPI |

**注意 `explicit = true`**：这些 index 只对显式指定的包生效，不会污染普通依赖解析。

### 3.4 为什么需要"生成"而不是"手写"

uv 的规则是：`override-dependencies`、`dependency-metadata`、`index` 这类设置**只从 workspace 根读取，member 里声明会被忽略**。而 verl 子模块自己维护了一套完整策略。如果不复制到根：

- 直接从 verl 安装时能解析的依赖，在 uni-agent 根 workspace 里会解析失败或版本漂移；
- 手动复制又容易在 `verl/` 升级时忘记同步。

于是有了 `refresh_uv.py`：**把"复制"变成可生成、可校验的动作**。

---

## 4. `scripts/refresh_uv.py` 深度解读

### 4.1 输入与输出

```text
输入：verl/pyproject.toml 的 [tool.uv]
输出：根 pyproject.toml 中
      "# BEGIN GENERATED VERL UV POLICY" 之后的内容
```

### 4.2 核心逻辑（`main()`）

```python
root = Path(__file__).resolve().parents[1]          # 仓库根
upstream = tomllib.loads((root / "verl/pyproject.toml").read_text())["tool"]["uv"]

inherited = {                                        # 只继承四个键
    key: upstream[key]
    for key in ("environments", "override-dependencies",
                "dependency-metadata", "index")
    if key in upstream
}

policy  = table("tool.uv", inherited)                # 生成 [tool.uv] 及子表
policy += "\n" + table("tool.uv.workspace", {"members": ["verl"]})
policy += "\n" + table("tool.uv.sources", {"verl": {"workspace": True}})
write_generated(root / "pyproject.toml", policy, args.check)
```

三个细节值得注意：

1. **只继承 4 个键**。`sources`、`conflicts` 等仍留在 verl member 上，脚本注释解释了原因：不要在 Uni-Agent 的 extra 上再造一个独立的 backend-conflict 维度。
2. **`write_generated` 是幂等的**：比较新旧文本，相同就不写。
3. **`--check` 模式**：过期时不写文件，直接 `SystemExit` 报错。这让 CI 能守住"生成块必须最新"。

### 4.3 生成器的实现细节

- `value()`：自己序列化 str/bool/int/float/list/dict，保证输出稳定（不依赖第三方 TOML 写入器）。
- `table()`：递归展开嵌套表，列表元素按行缩进，`[[...]]` 用于数组表（即 `[[tool.uv.dependency-metadata]]`）。
- `MARKER`：写文件时保留 marker 之前的全部手写内容，只替换 marker 之后的部分——**生成块与手写配置边界清晰**。

### 4.4 三种使用场景

| 场景 | 命令 | 是否必需 |
|---|---|---|
| 日常安装 | `uv sync --locked` / `uv run --locked` | **不运行**脚本，用已提交的 pyproject + uv.lock |
| 升级 verl 子模块后 | `python3.12 scripts/refresh_uv.py` → `uv lock` → 再 `--check` | 必需 |
| CI / 提交前 | `python scripts/refresh_uv.py --check` | 必需（`ci-gpu.yml:79`） |

官方升级流程（`docs/source/quickstart/uv.md`）：

```bash
python3.12 scripts/refresh_uv.py
uv lock --python 3.12
python3.12 scripts/refresh_uv.py --check
uv lock --check --python 3.12
```

并明确要求：**子模块 pin、生成策略、根 lockfile 三者一起提交**。

### 4.5 触发点（仓库内）

| 位置 | 用法 |
|---|---|
| `.github/workflows/ci-gpu.yml:79` | `python scripts/refresh_uv.py --check` |
| `docs/source/quickstart/uv.md:141` | 定义为 maintenance helper |
| `tests/uni_agent/filter-paths.yml` | 把脚本加入相关测试的路径过滤 |

---

## 5. 从"源头"到跑起来：四条启动链路

### 5.1 安装链（所有链路的前置）

```text
uv run --locked --all-packages --python 3.12 \
       --extra vllm --extra megatron --extra swebench --extra vefaas \
       <command>
    │
    ├─ 读根 pyproject.toml + uv.lock
    ├─ 把 verl/ 作为 workspace member 一起装进同一环境
    └─ 同时安装 uni_agent 包与 verl 训练/推理栈
```

训练脚本里把它封装成 `UV_RUN` 数组，并转成 Ray 的 `py_executable`（`train_qwen3p5_dense.sh` 开头）：

```bash
UV_RUN=(uv run --locked --all-packages --python 3.12
    --extra "${rollout_name}" --extra megatron --extra swebench
    --extra "${UV_SANDBOX_EXTRA:-vefaas}")
printf -v RAY_PY_EXECUTABLE '%q ' "${UV_RUN[@]}" python
```

**关键点**：verl 不是运行时 `pip install` 的，也不是独立 venv，而是**和 uni-agent 共享同一个 uv workspace 环境**。这是 `refresh_uv.py` 存在的根本原因。

### 5.2 外部 API 推理链

入口：`examples/inference/parallel_infer_api.py`

```text
parallel_infer_api.py
  ├─ load_dataset(parquet)
  ├─ TaskConfigResolver.from_file(--task-config)
  ├─ 每个样本：resolver.resolve(sample, runtime_model={base_url, api_key, model_name})
  ├─ get_task(task) → Task
  └─ await Task.run()
        └─ Sandbox + Agent → 直接请求你启动的 OpenAI 兼容服务
```

特点：**绕过 Gateway**，不产生 token 轨迹；适合评测和调试。

### 5.3 verl 推理链

入口：`examples/inference/parallel_infer_verl.py`

```text
parallel_infer_verl.py
  ├─ LLMServerManager（verl 启动 vLLM/SGLang）
  ├─ AgentFrameworkRolloutAdapter.create(...)
  ├─ generate_sequences_and_wait(prompts)
  └─ 从 TransferQueue 读回 rm_scores 统计分数
```

特点：与训练完全同一条 rollout 栈，产出 token 级轨迹。

### 5.4 训练链

入口：`examples/quickstart/training/train_*.sh`

```text
train_qwen3p5_dense.sh
  └─ verl trainer（main_ppo）
       └─ agent_loop_manager_class =
            uni_agent.framework.entry.AgentFrameworkRolloutAdapter
            ├─ build_gateway_manager → GatewayActor 池
            ├─ AgentFrameworkWorker(ray) → GatewayAgentFramework
            └─ generate_sequences → 每 prompt n 个 session → TQ
```

对应的 Hydra 配置在脚本第 231–241 行，这部分在上一份《对照解读》§6 已展开。

### 5.5 vLLM 插件链

```text
vLLM 启动
  → 读 entry point "vllm.general_plugins"
  → uni_agent.vllm_plugins.native_hash:register
  → 供 agent_aware_router 读取原生前缀哈希元数据
```

这条链只在启用 agent-aware router 时才产生实际作用。

---

## 6. 从 `scripts/` 看项目的设计取向

### 6.1 "单环境"策略

| 方案 | 做法 | 优点 | 缺点 | Uni-Agent 的选择 |
|---|---|---|---|---|
| verl 作为 pip 依赖 | `pip install verl` | 简单 | 版本与源码不同步、难改引擎 | ✗ |
| verl 独立 venv | 两个环境 | 隔离 | 类型/协议易漂移，Ray 需转发解释器 | ✗ |
| **verl 作为 workspace member** | 根 pyproject + `verl/` | 同环境、可改源码、锁文件一致 | 需要同步 uv 策略 | ✓ |

选择 workspace 的直接后果就是：**必须有 `refresh_uv.py` 来抹平"根不继承 member 配置"的规则差异**。

### 6.2 "生成 + 校验"而非"手写 + 记忆"

- 生成块有明确 marker，手写区与生成区物理隔离；
- `--check` 把"忘了同步"变成 CI 失败；
- 生成器只用标准库 `tomllib`，不引入额外依赖。

### 6.3 "scripts 最小化，配方放 examples"

项目没有把所有入口塞进 `scripts/`：

- **构建/维护** → `scripts/`
- **可运行配方** → `examples/`
- **文档** → `docs/source/`
- **包本体** → `uni_agent/`

这是一条很干净的职责边界：`scripts/` 只放"改仓库自身配置"的工具。

---

## 7. 实操建议与常见坑

### 7.1 想跑起来，正确的起点

```bash
# 1) 安装（在仓库根，Python 3.12）
uv sync --locked --all-packages --python 3.12 --extra vllm --extra swebench

# 2) 先跑通沙箱
python examples/quickstart/sandbox/demo.py

# 3) 外部 API 推理（最快验证任务链路）
BASE_URL=... MODEL=... python examples/inference/parallel_infer_api.py \
    --data-path <parquet> --task-config examples/quickstart/inference/task_config_react.yaml --limit 4

# 4) verl 推理 / 训练
bash examples/quickstart/inference/run_infer_react.sh
bash examples/quickstart/training/train_qwen3p5_dense.sh
```

### 7.2 常见坑

| 坑 | 原因 | 对策 |
|---|---|---|
| `uv sync` 报依赖冲突 | 根 pyproject 的生成块过期 | 跑 `refresh_uv.py` 后重新 `uv lock` |
| 升级 verl 后行为异常 | 只更新了子模块，没更新生成块/lock | 按 §4.4 四步走，三者一起提交 |
| 在 Python 3.10/3.11 下装不上 | uv environments 限定 3.12 + linux | 用 3.12；非 linux 平台不在该 uv 策略覆盖范围 |
| 改了 `verl/pyproject.toml` 不生效 | uv 根不继承 member 的 override/index | 跑 `refresh_uv.py` 同步到根 |
| 以为 `scripts/` 有启动脚本 | 目录名误导 | 启动看 `examples/`，安装看 `docs/quickstart/` |

### 7.3 本机验证备注

本机 `HTTP_PROXY/HTTPS_PROXY` 指向 `socks5://127.0.0.1:1080`，但该代理当前不可用；访问 GitHub API 需显式 `curl --noproxy '*'`。这只是本机网络环境，与项目本身无关。

---

## 8. 总结

- **`scripts/` 的真相**：一个 91 行的构建期维护脚本，负责把 verl 的 uv 策略生成到根 `pyproject.toml`，并用 `--check` 防止漂移。它不是入口，也不是"项目源头"的全部。
- **项目的源头链路**：`pyproject.toml`（元数据 + workspace + 插件入口）→ `uv.lock`（锁定）→ `uni_agent/`（抽象层）→ `examples/`（运行配方）→ verl 的 `agent_loop_manager_class`（训练挂载）。
- **一句话记忆**：**`scripts/` 管"装得上"，`uni_agent/` 管"跑得通"，`examples/` 管"跑起来"，`verl` 管"训得动"。**

---

## 附：本文引用的关键位置

| 内容 | 位置 |
|---|---|
| uv 策略生成块起点 | `pyproject.toml:145` |
| workspace / sources | `pyproject.toml:203` 起 |
| vLLM 插件入口 | `pyproject.toml:44` |
| Python 版本约束 | `pyproject.toml:22` |
| 生成器主逻辑 | `scripts/refresh_uv.py:71-91` |
| 生成器序列化 | `scripts/refresh_uv.py:29-58` |
| CI 校验 | `.github/workflows/ci-gpu.yml:79` |
| 官方说明 | `docs/source/quickstart/uv.md:141-165` |
| 训练挂载配置 | `examples/quickstart/training/train_qwen3p5_dense.sh:231-241` |
