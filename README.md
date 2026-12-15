# learnnotes-vincent

大模型训练与推理的学习笔记仓库：从神经网络基础，到预训练 / CPT / SFT / RL 全流程，再到 MiniMind、uni-agent 与 verl 的源码级解读，以及收集的面试题库。

- 主体内容在 `notes/`，是我自己整理、写成教材与源码笔记的部分
- `other-data/` 是从 GitHub 收集的外部题库与资料，按原样存放

---

## 目录结构

```text
learnnotes-vincent/
├── README.md
├── notes/                          # 自己写的笔记（主体）
│   ├── 00pretrain-sft-资源评估.md
│   ├── 01train/                    # 训练主线：预训练 → CPT → SFT → RL
│   ├── 02eval/                     # 模型评测：指标、基准与实施
│   ├── 03train_framework/          # PyTorch / DeepSpeed / Megatron / Ray
│   ├── 04 Neural_Network/          # 神经网络与深度学习 教材 + 练习册
│   └── 99-publish-project-review/  # 成稿与源码解读（内容最重）
└── other-data/                     # 外部题库与资料
    ├── AI-Training-Inference-Framework/     训练/推理框架清单（1 个 readme）
    ├── AIGC-Interview-Book-main/            综合 AI 面试题库（1180 文件，1.1 G）
    ├── llm-interview-zh-main/               大模型面试 100 问（16 文件，432 K）
    └── llm_interview_note-main/             大模型面试笔记，按章节组织（856 文件，329 M）
```

## 内容导航

| 模块 | 内容 | 位置 |
| --- | --- | --- |
| 训练主线 | 预训练、CPT、SFT、RL 与 PPO / DPO / DAPO / GSPO / OPSD | [`notes/01train`](notes/01train) |
| 模型评测 | 评测指标、基准选择与实施方法 | [`notes/02eval`](notes/02eval) |
| 训练框架 | PyTorch、DeepSpeed、Megatron、Transformer、Ray | [`notes/03train_framework`](notes/03train_framework) |
| 神经网络基础 | 原理精讲 + 深度学习教材，配套练习册 | [`notes/04 Neural_Network`](notes/04%20Neural_Network) |
| 成稿区 | 四本成稿教材 + MiniMind / uni-agent 源码解读 | [`notes/99-publish-project-review`](notes/99-publish-project-review) |
| 外部题库 | 综合 AI 面试、大模型面试、100 问 | [`other-data`](other-data) |
| 相关仓库 | 推理 / 训练框架与数学补充资料 | [见第 4 节](#4-推理--训练框架) |

---

## 1. notes —— 平时笔记

### 1.1 训练主线 `notes/01train`

按训练阶段推进。文件名编号有历史遗留（如 `02 cpt` 与 `02 sft`、`03 rola`），按语义阅读即可：

1. [00.md](notes/01train/00.md) —— 总览
2. [01 pretrain.md](notes/01train/01%20pretrain.md) —— 预训练
3. [02 cpt.md](notes/01train/02%20cpt.md) —— 继续预训练（CPT）
4. [02 sft.md](notes/01train/02%20sft.md) —— 监督微调
5. [03 rola.md](notes/01train/03%20rola.md) —— LoRA
6. [04 RL.md](notes/01train/04%20RL.md) —— 强化学习总览

**强化学习专题：**

- PPO
  - [04-1-1 ppo 推导过程.md](notes/01train/04-1-1%20ppo%20推导过程.md)
  - [04-1-2 ppo.md](notes/01train/04-1-2%20ppo.md)
  - [04-1-3 ppo 从推导到工程.md](notes/01train/04-1-3%20ppo%20从推导到工程.md)
  - [04-1-4 价值网络.md](notes/01train/04-1-4%20价值网络.md)
  - [04-1 ppo - 副本.md](notes/01train/04-1%20ppo%20-%20副本.md)（早期版本）
- DPO
  - [04-2 DPO.md](notes/01train/04-2%20DPO.md)
  - [04-2-2 DPO推导过程.md](notes/01train/04-2-2%20DPO推导过程.md)
  - [04-4 大模型强化学习6-DPO-精读笔记.md](notes/01train/04-4%20大模型强化学习6-DPO-精读笔记.md)
- DAPO / GSPO：[04-3-2 DAPO和GSPO-精读笔记.md](notes/01train/04-3-2%20DAPO和GSPO-精读笔记.md)
- OPSD：[04-5 大模型强化学习7-OPSD-精读笔记.md](notes/01train/04-5%20大模型强化学习7-OPSD-精读笔记.md)
- 原始 transcript（未整理的对话记录）：共 6 篇（`*transcript*.md`）

配图在 [`assets/img/`](notes/01train/assets/img)（104 张 jpg），视频抽帧在 `assets/frames_fine/`。

另：[00pretrain-sft-资源评估.md](notes/00pretrain-sft-资源评估.md) 是训练前的显存 / 算力资源评估。

### 1.2 模型评测 `notes/02eval`

- [模型评测方法-指标、基准与实施.md](notes/02eval/模型评测方法-指标、基准与实施.md) —— 主教材
- [README.md](notes/02eval/README.md) —— 开源评测代码仓清单（按框架与能力分类）

### 1.3 训练框架 `notes/03train_framework`

- [00pytorch.md](notes/03train_framework/00pytorch.md)
- [01deepspeed.md](notes/03train_framework/01deepspeed.md)
- [02Megatron.md](notes/03train_framework/02Megatron.md)
- [03ray.md](notes/03train_framework/03ray.md)

> `01 pytorch`、`02 deepspeed`、`03 transformer` 三个子目录是早期占位（目前为空），成稿都在 `99-publish-project-review` 下。

### 1.4 神经网络基础 `notes/04 Neural_Network`

两套教材，各配练习 / 训练册：

| 教材 | 配套 |
| --- | --- |
| [神经网络原理精讲-教材.md](notes/04%20Neural_Network/神经网络原理精讲-教材.md) | [神经网络原理精讲-训练册.ipynb](notes/04%20Neural_Network/神经网络原理精讲-训练册.ipynb) |
| [神经网络与深度学习-教材.md](notes/04%20Neural_Network/神经网络与深度学习-教材.md) | [神经网络与深度学习-练习册.ipynb](notes/04%20Neural_Network/神经网络与深度学习-练习册.ipynb) |
| PyTorch 模块全解 | [PyTorch模块全解-练习题册.ipynb](notes/04%20Neural_Network/PyTorch模块全解-练习题册.ipynb) |

配图（卷积、激活、优化器、Attention、GPT 结构等）在 [`imag/`](notes/04%20Neural_Network/imag)，30 张 SVG。

### 1.5 成稿区 `notes/99-publish-project-review`

```text
99-publish-project-review/
├── 01 pytorch/          PyTorch 实战、模块全解、MiniMind 版 + 7 个 .ipynb
├── 02 deepspeed/        DeepSpeed 实战 + code/(3 py) + configs/(4 json)
├── 03 transformer/      transformers 实战：分词器、模型与生成
├── 04 Neural_Network/   4 个 .ipynb + mlp_model.pt
├── 999-minimind-解读/   MiniMind 源码解读
│   └── minimind-master/ 完整源码(89 文件/14M) + trainer/ 下 9 篇 note_*-详解.md
└── 999-uni-agent/       uni-agent-main(2244 文件/32M) + verl + verl-recipe
                         + verl 两篇解读
```

**与训练框架对应的成稿：**

- PyTorch：[PyTorch实战-从张量到GPU训练与大模型微调.md](notes/99-publish-project-review/01%20pytorch/PyTorch实战-从张量到GPU训练与大模型微调.md)、[PyTorch模块全解-API与知识点对照.md](notes/99-publish-project-review/01%20pytorch/PyTorch模块全解-API与知识点对照.md)、[PyTorch源码实战-MiniMind版.md](notes/99-publish-project-review/01%20pytorch/PyTorch源码实战-MiniMind版.md)
- DeepSpeed：[DeepSpeed实战-ZeRO、显存算账与分布式训练.md](notes/99-publish-project-review/02%20deepspeed/DeepSpeed实战-ZeRO、显存算账与分布式训练.md)，配 `code/`（显存算账、ZeRO 模拟、配置检查）与 `configs/`（ZeRO-2 / ZeRO-3 / offload）
- Transformers：[transformers实战-分词器、模型与生成.md](notes/99-publish-project-review/03%20transformer/transformers实战-分词器、模型与生成.md)

**源码解读：**

- MiniMind：[MiniMind-源码解读.md](notes/99-publish-project-review/999-minimind-解读/MiniMind-源码解读.md)，源码逐文件笔记在 `minimind-master/trainer/`（pretrain / full_sft / lora / dpo / ppo / tokenizer / rollout_engine / train_agent / trainer_utils）
- uni-agent + verl：[verl-依赖与基础设施-解读.md](notes/99-publish-project-review/999-uni-agent/verl-依赖与基础设施-解读.md)、[verl-训练实现与调用关系-解读.md](notes/99-publish-project-review/999-uni-agent/verl-训练实现与调用关系-解读.md)

---

## 2. other-data —— GitHub 收集

| 目录 | 仓库 | 内容 | stars |
| --- | --- | --- | --- |
| `AIGC-Interview-Book-main` | [WeThinkIn/AIGC-Interview-Book](https://github.com/WeThinkIn/AIGC-Interview-Book) | 综合 AI 面试题库：AI Agent、大模型、多模态（含精华版）、AIGC 图像/视频/数字人、具身智能、机器学习/深度学习、模型部署、大厂高频题、编程基础等 20+ 主题 | 5.4k |
| `llm_interview_note-main` | [wdndev/llm_interview_note](https://github.com/wdndev/llm_interview_note) | 大模型面试笔记，按章节组织：01 大语言模型基础 → 10 大模型应用，含 RAG、评估、分布式、推理等，附 `pdf_note/` 与 `html/` | 15.5k |
| `llm-interview-zh-main` | [zieang88888/llm-interview-zh](https://github.com/zieang88888/llm-interview-zh) | 大模型面试 100 问（`大模型面试100问.html` + `topics/`） | 15 |
| `AI-Training-Inference-Framework` | — | 训练 / 推理框架的资料索引（单个 readme） |  |

---

## 3. 补充知识仓

| 仓库 | 方向 | 备注 | stars |
| --- | --- | --- | --- |
| [LLMForEverybody](https://github.com/luhengshiwo/LLMForEverybody) | 大模型相关 | 中文大模型入门资料，梳理 LLM 基本概念、术语与原理，适合当概念速查 | 7.6k |
| [AI-Engineering](https://github.com/hanj4096/AI-Engineering/tree/main) | 大模型相关 | AI 工程学习资料库 —— 从 GPU 计算到 LLM 应用的完整技术栈深度解析 | 4 |
| [awesome-math](https://github.com/rossant/awesome-math) | 数学 | 精选的高质量数学学习、教学和实践资源列表，涵盖纯数学、应用数学、计算、形式证明以及 AI 在数学中的应用 | 17.3k |
| [MathFoundationRL](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning/tree/main) | 数学 / 强化学习 | 强化学习数学基础（赵世钰） | 18.8k |
| [cartificial_intelligence](https://github.com/chensongpoixs/cartificial_intelligence) | 高等数学 · 概率论 | 个人整理的 AI 学习笔记合集，数学基础部分覆盖概率论等前置知识 | 4 |
| [MIT-Highlights-of-Calculus](https://github.com/smzztx/MIT-Highlights-of-Calculus) | 高等数学 · 微积分 | MIT 微积分公开课（Gilbert Strang）的笔记整理，用于补微积分直觉 | 68 |
| [MIT-Linear-Algebra-Notes](https://github.com/MLNLP-World/MIT-Linear-Algebra-Notes) | 高等数学 · 线性代数 | MIT 线性代数公开课（Gilbert Strang）的中文笔记，由 MLNLP-World 组织整理 | 3.9k |

---

## 4. 推理 / 训练框架

### 推理框架

| 项目 | 说明 |
| --- | --- |
| [vllm-project/vllm](https://github.com/vllm-project/vllm) | 高吞吐 LLM 推理引擎（PagedAttention） |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | 高性能 LLM 服务 / 推理框架（RadixAttention） |
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | C/C++ 实现的本地推理，支持 GGUF 量化 |
| [ollama/ollama](https://github.com/ollama/ollama) | 本地一键拉取、运行大模型 |
| [NVIDIA/TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) | NVIDIA GPU 上的高性能推理优化库 |

### 训练框架

| 项目 | 说明 |
| --- | --- |
| [microsoft/DeepSpeed](https://github.com/microsoft/DeepSpeed) | 微软分布式训练优化库（ZeRO、offload 等） |
| [NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM) | NVIDIA 大规模 Transformer 训练框架 |
| [Ascend/MindSpeed](https://github.com/Ascend/MindSpeed) | 昇腾（Ascend）大模型训练加速套件 |
| [unslothai/unsloth](https://github.com/unslothai/unsloth) | 大模型微调加速（LoRA / QLoRA），省显存、提速 |
| [huggingface/trl](https://github.com/huggingface/trl) | HuggingFace 后训练工具库（SFT、DPO、PPO、GRPO 等） |
| [modelscope/ms-swift](https://github.com/modelscope/ms-swift) | 魔搭社区的大模型微调与部署框架 |

---

> 本仓库为个人学习笔记，源码解读部分对应的版权归原项目（MiniMind、uni-agent、verl）所有，仅供学习参考。
