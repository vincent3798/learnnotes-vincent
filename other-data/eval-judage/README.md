# 开源评测代码仓清单（按框架与能力分类）

本目录为模型评测学习资料，本文是其中的**代码仓选型清单**。配套教材正文见
[模型评测方法-指标、基准与实施.md](模型评测方法-指标、基准与实施.md)（另有 [HTML 版](模型评测方法-指标、基准与实施.html)），
本文对应其第 4 章（基准地图）与 5.2（常用工具）。

**目录**

- [一、通用评测框架（harness）](#一通用评测框架harness)
- [二、经典 benchmark 官方仓](#二经典-benchmark-官方仓)
- [三、RAG / 应用 / Agent 评测](#三rag--应用--agent-评测)
- [四、多模态与中文](#四多模态与中文)
- [五、按能力对照：测什么 → 跑哪个仓](#五按能力对照测什么--跑哪个仓)
- [六、三条选型路线](#六三条选型路线)
- [七、使用提醒](#七使用提醒)
- [附录：一页速查](#附录一页速查)

> 数据来源：GitHub REST API 直查，星数与更新时间截至 **2026-12-04**。
> 口径说明：只收"能跑出分数"的仓库；可观测/追踪平台单独列在第三节并标注。星数反映热度，不反映质量。

---

## 一、通用评测框架（harness）

跑分的基础设施。**先选框架，再选基准**——框架决定了 prompt 模板、答案抽取和 few-shot 的实现，跨框架的分数不可直接比较。

| 仓库 | ★ | 最近更新 | 定位与取舍 |
|---|---|---|---|
| [openai/evals](https://github.com/openai/evals) | 19.8k | 2026-04 | 框架 + benchmark 注册表。适合快速跑单个基准，社区注册表质量参差 |
| [EleutherAI/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | 14.6k | 2026-11 | **学术界事实标准**。200+ 任务、25+ 后端（HF / vLLM / OpenAI 兼容 / llama.cpp）。写论文、复现榜单选它 |
| [microsoft/promptflow](https://github.com/microsoft/promptflow) | 11.3k | 2026-12 | 应用编排 + 批量评测。偏工程侧，基准少 |
| [open-compass/opencompass](https://github.com/open-compass/opencompass) | 7.7k | 2026-12 | 上海 AI Lab。**中文基准覆盖最好**，100+ 数据集，国产模型支持全 |
| [openai/simple-evals](https://github.com/openai/simple-evals) | 4.7k | 2026-04 | 极简实现（MMLU / GPQA / DROP / MGSM 等），**代码短、适合读源码学评测怎么实现** |
| [modelscope/evalscope](https://github.com/modelscope/evalscope) | 3.8k | 2026-12 | 阿里。LLM / VLM / AIGC 一站式，中文模型接入方便 |
| [UKGovernmentBEIS/inspect_ai](https://github.com/UKGovernmentBEIS/inspect_ai) | 3.4k | 2026-12 | 英国 AI 安全研究所。**Agent 与安全评测最强**，支持多轮工具调用、沙箱执行 |
| [stanford-crfm/helm](https://github.com/stanford-crfm/helm) | 3.0k | 2026-09 | 多维度综合评估（准确性 / 鲁棒性 / 公平性 / 效率），学术严谨但跑起来重 |
| [huggingface/lighteval](https://github.com/huggingface/lighteval) | 2.6k | 2026-11 | HF 官方轻量 harness，多后端、配置化 |
| [huggingface/evaluate](https://github.com/huggingface/evaluate) | 2.5k | 2026 | **只有指标库**（BLEU / ROUGE / BERTScore / perplexity），不是跑分框架，常被 harness 内部调用 |

**最小上手（lm-evaluation-harness）**

```bash
pip install lm-eval
lm_eval --model hf --model_args pretrained=Qwen/Qwen2.5-7B-Instruct \
        --tasks mmlu,gsm8k,humaneval --num_fewshot 5 --batch_size 4
```

---

## 二、经典 benchmark 官方仓

这些是"题目 + 判分脚本"的出处，通常是论文配套代码。**数据文件多在 HuggingFace，GitHub 仓只放评测逻辑**，安装和跑法看各自 README。

### 2.1 代码与软件工程

| 仓库 | ★ | 最近更新 | 说明 |
|---|---|---|---|
| [SWE-bench/SWE-bench](https://github.com/SWE-bench/SWE-bench) | 6.3k | 2026-09 | 2,294 个真实 GitHub issue；Verified 子集 500 条。当前最硬的编码评测 |
| [openai/human-eval](https://github.com/openai/human-eval) | 3.4k | 2026-10 | HumanEval 原始仓，164 题，pass@k |
| [evalplus/evalplus](https://github.com/evalplus/evalplus) | 1.8k | 2025-10 | HumanEval+/MBPP+，补测试用例防过拟合 |
| [LiveCodeBench/LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench) | 1.0k | 2025-07 | 持续抓新题，抗污染 |
| [bigcode-project/bigcode-evaluation-harness](https://github.com/bigcode-project/bigcode-evaluation-harness) | 1.1k | 2025-07 | 代码模型专用 harness（多语言） |
| [bigcode-project/bigcodebench](https://github.com/bigcode-project/bigcodebench) | 0.5k | 已归档 | 复杂函数调用型代码题，数据在 HF |

### 2.2 Agent 与工具调用

| 仓库 | ★ | 最近更新 | 说明 |
|---|---|---|---|
| [THUDM/AgentBench](https://github.com/THUDM/AgentBench) | 3.8k | 2026-02 | 8 类环境（OS / DB / KG / 网页 / 卡牌…），ICLR'24 |
| [xlang-ai/OSWorld](https://github.com/xlang-ai/OSWorld) | 3.3k | 2026-11 | 真实桌面环境 GUI Agent，跑起来重（需虚拟机） |
| [sierra-research/tau2-bench](https://github.com/sierra-research/tau2-bench) | 2.6k | 2026-12 | 工具调用 + 模拟用户多轮交互，电信/航空等域 |
| [sierra-research/tau-bench](https://github.com/sierra-research/tau-bench) | 1.5k | 2026-03 | τ-bench 初代，tau2 的前身 |
| [openai/mle-bench](https://github.com/openai/mle-bench) | 1.8k | 2026 | ML 工程 Agent（Kaggle 竞赛复现） |
| [harbor-framework/terminal-bench](https://github.com/harbor-framework/terminal-bench) | 1.2k | 2026-12 | 终端任务，容器化执行 |

### 2.3 知识与推理

| 仓库 | ★ | 最近更新 | 说明 |
|---|---|---|---|
| [openai/simple-evals](https://github.com/openai/simple-evals) | 4.7k | 2026-04 | MMLU / GPQA / DROP / MGSM 的极简跑法 |
| [centerforaisafety/hle](https://github.com/centerforaisafety/hle) | 1.8k | 2026 | Humanity's Last Exam，专家级难题，抗饱和 |
| [hendrycks/test](https://github.com/hendrycks/test) | 1.6k | 2023-05 | MMLU 原始仓。**已停更**，仅作历史参考，实际跑用 harness 内置版本 |
| [openai/grade-school-math](https://github.com/openai/grade-school-math) | 1.5k | 已归档 | GSM8K 数据集出处 |
| [LiveBench/LiveBench](https://github.com/LiveBench/LiveBench) | 1.4k | 2026-12 | 每月换题、抗污染，覆盖数学/代码/推理 |

### 2.4 长上下文、检索、向量

| 仓库 | ★ | 最近更新 | 说明 |
|---|---|---|---|
| [embeddings-benchmark/mteb](https://github.com/embeddings-benchmark/mteb) | 3.5k | 2026-12 | 向量/embedding 模型评测标准 |
| [beir-cellar/beir](https://github.com/beir-cellar/beir) | 2.3k | 2025-10 | 检索（IR）异构基准，18 数据集 |
| [THUDM/LongBench](https://github.com/THUDM/LongBench) | 1.3k | 2025-01 | 长文本任务集（v1/v2），中英双语 |

### 2.5 文档解析

| 仓库 | ★ | 最近更新 | 说明 |
|---|---|---|---|
| [opendatalab/OmniDocBench](https://github.com/opendatalab/OmniDocBench) | 2.2k | 2025 | 文档解析综合基准（版面、表格、公式），CVPR'25 |

---

## 三、RAG / 应用 / Agent 评测

这一档星数最高，因为它们同时服务"上线前测试"和"线上监控"。**注意区分评测库与可观测平台：前者能判分，后者主要是采集 trace。**

| 仓库 | ★ | 最近更新 | 类型 | 说明 |
|---|---|---|---|---|
| [langfuse/langfuse](https://github.com/langfuse/langfuse) | 38.2k | 2026-12 | 可观测 + eval | 自托管首选，trace + 数据集回放 + LLM-as-judge |
| [promptfoo/promptfoo](https://github.com/promptfoo/promptfoo) | 28.0k | 2026-12 | 评测 + 红队 | 声明式 YAML 配置，适合 CI 里跑回归 |
| [SWE-agent/SWE-agent](https://github.com/SWE-agent/SWE-agent) | 20.9k | 2026 | Agent 本体 | 配 SWE-bench 用；也是读 Agent 评测环境的好素材 |
| [comet-ml/opik](https://github.com/comet-ml/opik) | 23.6k | 2026-12 | 可观测 + eval | 评测、实验追踪、监控一体 |
| [confident-ai/deepeval](https://github.com/confident-ai/deepeval) | 19.9k | 2026-12 | 评测库 | "LLM 的 pytest"，G-Eval / 幻觉 / 毒性等 40+ 指标 |
| [vibrantlabsai/ragas](https://github.com/vibrantlabsai/ragas) | 16.5k | 2026-11 | RAG 评测 | 忠实度 / 相关性 / 上下文精度，RAG 评测事实标准 |
| [Giskard-AI/giskard-oss](https://github.com/Giskard-AI/giskard-oss) | 6.0k | 2026-12 | 测试 + 安全 | 自动生成对抗样本，扫 Agent 漏洞 |
| [AgentOps-AI/agentops](https://github.com/AgentOps-AI/agentops) | 6.0k | 2026 | 可观测 | Agent 会话追踪、成本统计 |
| [truera/trulens](https://github.com/truera/trulens) | 3.7k | 2026-12 | 评测库 | 检索质量与 groundedness 追踪 |

**典型用法（deepeval）**

```python
from deepeval import evaluate
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase

case = LLMTestCase(input="年假怎么算？", actual_output=agent_reply, retrieval_context=docs)
evaluate([case], [AnswerRelevancyMetric(), FaithfulnessMetric()])
```

---

## 四、多模态与中文

### 4.1 多模态

| 仓库 | ★ | 最近更新 | 说明 |
|---|---|---|---|
| [EvolvingLMMs-Lab/lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) | 4.5k | 2026-12 | 多模态版 lm-eval-harness，文本/图像/视频/音频 |
| [open-compass/VLMEvalKit](https://github.com/open-compass/VLMEvalKit) | 4.5k | 2026-12 | 220+ 多模态模型、80+ 榜单，国产模型覆盖好 |
| [opendatalab/OmniDocBench](https://github.com/opendatalab/OmniDocBench) | 2.2k | 2025 | 文档解析专项 |

### 4.2 中文

| 仓库 | ★ | 最近更新 | 说明 |
|---|---|---|---|
| [jeinlee1991/chinese-llm-benchmark](https://github.com/jeinlee1991/chinese-llm-benchmark) | 6.5k | 2026-11 | 民间维护的中文超级评测，模型覆盖最全（质量需自行判断） |
| [CLUEbenchmark/CLUE](https://github.com/CLUEbenchmark/CLUE) | 4.3k | 2025 | 中文 NLU 元老（分类/阅读理解时代），对 LLM 参考价值下降 |
| [CLUEbenchmark/SuperCLUE](https://github.com/CLUEbenchmark/SuperCLUE) | 3.3k | 2026-02 | 中文大模型综合榜单 |
| [FreedomIntelligence/LLMZoo](https://github.com/FreedomIntelligence/LLMZoo) | 2.9k | 2023-11 | 已停更，数据/模型归档 |

> C-Eval、CMMLU 的数据在 HuggingFace（`ceval/ceval-exam`、`haonan-li/CMMLU`），直接用 OpenCompass 跑即可。

---

## 五、按能力对照：测什么 → 跑哪个仓

对齐教材 4.1 的基准地图，给出"落地的仓"。

| 能力 | 代表基准 | 推荐入口 |
|---|---|---|
| 世界知识 / 专业深度 | MMLU、MMLU-Pro、GPQA | lm-evaluation-harness（内置）、simple-evals |
| 中文知识 | C-Eval、CMMLU | OpenCompass |
| 数学与推理 | GSM8K、MATH、AIME | lm-evaluation-harness、simple-evals |
| 代码生成 | HumanEval、MBPP、LiveCodeBench | evalplus、bigcode-evaluation-harness |
| 软件工程 | SWE-bench | SWE-bench 官方仓 + SWE-agent |
| 指令遵循 | IFEval | lm-evaluation-harness（`ifeval` 任务） |
| 对话质量 | MT-Bench、AlpacaEval、Arena | FastChat / 官方仓（需裁判模型） |
| 长上下文 | RULER、LongBench、NIAH | LongBench 官方仓、lm-eval `ruler` |
| 工具调用 | BFCL、τ-bench | tau2-bench、inspect_ai |
| Agent | AgentBench、OSWorld、GAIA | AgentBench、OSWorld、inspect_ai |
| 多模态 | MMMU、MMBench、MathVista | lmms-eval、VLMEvalKit |
| RAG / 应用 | 自定义 | ragas、deepeval |
| 安全 / 真实性 | TruthfulQA、XSTest、红队 | inspect_ai、promptfoo（红队模式）、giskard |
| 向量 / 检索 | MTEB、BEIR | mteb、beir |

---

## 六、三条选型路线

- **学术复现 / 写论文**：lm-evaluation-harness（主）+ simple-evals（核对实现）+ 对应 benchmark 官方仓（对齐官方数字）。报告必须写清框架版本与 shot 数。
- **国产模型 / 中文场景**：OpenCompass 或 evalscope（主）+ VLMEvalKit（多模态）+ chinese-llm-benchmark（看社区榜单）。
- **业务上线 / Agent 产品**：deepeval 或 ragas（离线 CI）+ promptfoo（回归与红队）+ langfuse 或 opik（线上监控）。评测集用业务真实数据自建，公开 benchmark 只作参考。

---

## 七、使用提醒

1. **星数 ≠ 质量**。本清单里 `microsoftarchive/promptbench`（2.8k）、`bigcodebench`（0.5k）已归档，`hendrycks/test`、`LLMZoo` 停更多年，看 `最近更新` 列再决定。
2. **数据集不在 GitHub**。GAIA、MMLU-Pro、AIME 等的数据在 HuggingFace，GitHub 仓只有评测逻辑；仓库 README 里的 HF 链接才是数据出处。
3. **跨框架分数不可比**。同一基准在 lm-eval 与 OpenCompass 里的 prompt、抽取规则、few-shot 都不同，差几个点是常事。
4. **代码评测必须沙箱**。HumanEval / SWE-bench 会执行模型生成的代码，用容器或专用沙箱，别在主机直接跑。
5. **Agent 评测波动大**。同模型跑两次差 5 个点是常态，至少跑 3 次报均值 + 方差。
6. **注意饱和与污染**。MMLU 等老基准已接近满分，优先选 LiveBench / LiveCodeBench 这类滚动更新的基准。

---

## 附录：一页速查

```
框架层  lm-evaluation-harness · openai/evals · OpenCompass · evalscope · inspect_ai · HELM · lighteval
指标层  huggingface/evaluate · deepeval · ragas
数据集层  官方 benchmark 仓 + HuggingFace（GAIA / C-Eval / MMLU-Pro / AIME …）
应用层  ragas · deepeval · promptfoo · giskard
平台层  langfuse · opik · langwatch · agentops
```
