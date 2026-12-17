# Tokenizer（分词器）原理与实践

> 以本地模型 `E:\models\Qwen3-VL-2B-Instruct` 为例，所有数字、token、id 均为该模型 `tokenizer.json` 的真实值。

一句话总结：**文本先被切成字节并映射成"可见的伪字符"，再按训练好的合并规则（BPE）拼成词表里的 subword，最后查表变成整数 id 喂给 Embedding；生成时反向查表、拼回字节、按 UTF-8 解码回文字。图片则不走文本词表，而是用 `<|image_pad|>` 占位，真实内容由视觉编码器产生的连续向量替换。**

---

## 0. 全流程总览

```
┌─────────────────────────────── 文本编码（Encode）──────────────────────────────┐
│  "Hello, 你好"                                                                  │
│      │ ① 特殊 token 切分（AddedVocabulary，字面匹配，不参与 BPE）                  │
│      │ ② Normalizer：Unicode NFC 归一化                                          │
│      │ ③ Pre-Tokenizer：正则切分（Split）→ 字节→伪字符映射（ByteLevel）             │
│      │ ④ BPE：反复合并"合并优先级最高"的相邻字节对，直到不能再合并                    │
│      │ ⑤ 查 vocab 表：token 字符串 → 整数 id                                      │
│      │ ⑥ Post-Processor：本例无 BOS 等额外添加                                     │
│      ▼                                                                          │
│  input_ids = [9707, 11, ...]  ──► Embedding [L, 2048] ──► (+位置编码 RoPE) ──► Transformer
└─────────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────── 文本解码（Decode）──────────────────────────────┐
│  ids ──► id_to_token 查表 ──► 伪字符 ──► 逆映射回字节 ──► UTF-8 解码 ──► 原文本      │
│  [9707, 11, 1879, ...] ──► "Hello, world! ..."                                  │
└─────────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────── 图文混合（Qwen3-VL）────────────────────────────┐
│  image ─► smart_resize ─► 16×16 patch ─► Vision Encoder ─► 2×2 merge ─► N 个向量  │
│                                                                            │    │
│  text  ─► <|vision_start|><|image_pad|>…(重复 N 次)…<|vision_end|> ─► ids  │    │
│                     ▲                                                      ▼    │
│                     └──── 用 N 个视觉向量替换 input_ids==151655 位置的 Embedding ──┘
└─────────────────────────────────────────────────────────────────────────────────┘
```

---

## 1. 分词器的原理

### 1.1 为什么需要分词器

神经网络只能吃数字。文本是 Unicode 字符串，需要转换成整数序列。但转换方式不是"一个字符一个编号"这么简单，因为：

| 粒度 | 词表规模 | 单 token 信息量 | 问题 |
|---|---|---|---|
| 字符级 | 小（几千） | 太小 | 序列长、语义弱、注意力计算开销 O(L²) 暴涨 |
| 词级 | 极大（几十万+） | 太大 | 未登录词 OOV 无解、词形变化爆炸 |
| **子词级（Subword / BPE）** | 折中（本例约 15 万） | 适中 | 高频词整词一个 token，低频词拆成常见片段，永不 OOV |

所以现代 LLM 几乎都采用 **Subword + BPE**：用有限的词表覆盖任意文本，同时尽量让常见片段只占一个 token。

### 1.2 BPE 的核心思想

BPE（Byte Pair Encoding）最初是数据压缩算法，被 GPT-2 引入分词：

1. 初始状态：每个基本单元（这里是**单个字节**）都是独立符号。
2. 统计语料中相邻符号对的出现频率。
3. 把出现最多的相邻对合并成一个新符号，加入词表。
4. 重复 2~3 步，直到词表达到目标大小。

训练结束后会得到两样东西：

- **vocab**：token 字符串 → id 的映射表。
- **merges**：合并规则的有序列表，**列表顺序就是合并优先级**（越靠前越先合并）。

### 1.3 为什么是 Byte-Level BPE

Qwen3-VL 用的是 **Byte-Level BPE**（GPT-2 风格）：基本单元不是字符、不是 Unicode 码点，而是 **UTF-8 字节**。好处：

- **永不出现 `<unk>`**（256 个字节覆盖一切文本，包括生僻字、emoji、乱码）。本模型 `unk_token` 就是 `null`。
- 不需要为每种语言单独设计词表，多语言一视同仁。
- 中文一个字 = 3 个 UTF-8 字节，可以被 BPE 合并成 1 个 token（如"你好"），实现压缩。

为了能"把字节当字符写进词表和 merges 文件"，GPT-2 设计了一套 **bytes ↔ 可见 Unicode 字符** 的双射：

- 可见 ASCII 符号保持不变（`!` `"` `#` … 直接用）。
- 不可见/控制字节映射到 U+0100 之后的字符上，例如：

| 原始字节 | 映射后的伪字符 | 含义 |
|---|---|---|
| `0x20` | `Ġ`（U+0120） | 空格 |
| `0x0A` | `Ċ`（U+010A） | 换行 `\n` |
| `0x09` | `ĉ`（U+0109） | 制表符 `\t` |

这也解释了为什么打开 `vocab.json` 看到的中文 token 像乱码：

```
"好"  UTF-8 = E5 A5 BD  →  映射字符  å  ¥  ½   （完整映射串：å¥½）
"你"  UTF-8 = E4 BD A0  →  映射字符  ä  ½  ł   （完整映射串：ä½ł）
"你好" = ä½łå¥½  →  id 108386（一个 token）
"加法" = åĬł + æ³ķ → id 24339 + 93883（两个 token）
```

> 注意：这**不是编码错误**，而是字节级词表的正常表示。解码时这些伪字符会被原样逆映射回字节。

### 1.4 本模型分词器的"家底"

从 `tokenizer.json` 实际读出的关键数字：

| 项目 | 值 | 说明 |
|---|---|---|
| `model.type` | `BPE` | |
| 基础单字节 token | 256 个 | id 0 ~ 255，按映射字符 Unicode 码点排序 |
| `merges` 数量 | 151,387 | id = 256 + 合并排名 |
| `vocab` 数量 | 151,643 | 256 + 151,387，id 0 ~ 151,642，完全连续无空洞 |
| `added_tokens` | 26 个 | id 151,643 ~ 151,668，独立于 BPE 词表 |
| 实际占用总 token 数 | 151,669 | vocab + added_tokens |
| 模型 `vocab_size` | 151,936 | `config.json`，Embedding 矩阵行数，最后 267 行是预留/填充 |
| `normalizer` | `NFC` | Unicode 规范化 |
| `pre_tokenizer` | Split 正则 + ByteLevel | `add_prefix_space: false` |
| `post_processor` | ByteLevel（无 BOS） | `add_bos_token: false` |
| `decoder` | ByteLevel | 逆映射字节 |
| `max_length` | 262,144 | 见 `tokenizer_config.json`，与 `config.json` 一致 |

两个实用规律（已用真实数据验证）：

- 单字节 token id 0~255：`'!'`=0、`','`=11、`'Ġ'`(空格)=220、`'Ċ'`(换行)=198。
- 合并 token id = 256 + 它在 `merges` 列表中的下标。例如 `Ġtokenizer` 在 `merges` 中排名 45702 → id = 256 + 45702 = 45958。

---

## 2. 分词相关文件如何相互协同工作

### 2.1 模型目录里的分词相关文件

分词不是只靠一个 `tokenizer.json` 完成的：**“怎么切、怎么合并、怎么查 id”是机械规则，放在 `tokenizer.json`；而“哪个 id 是 eos、哪些 id 是特殊标记、图片占几个位置、对话怎么拼”这些语义分散在几个 config 里**，各司其职又必须对齐。

| 文件 | 大小 | 谁读取 | 在链路中的作用 |
|---|---|---|---|
| `tokenizer.json` | 7.0 MB | 分词器后端（`tokenizers` 库） | **分词核心配方**：词表、合并规则、预切分正则、归一化、解码器、26 个 added tokens |
| `tokenizer_config.json` | 10.8 KB | `AutoTokenizer` / 处理器 | **分词语义配置**：`eos_token`、`pad_token`、`additional_special_tokens`、`added_tokens_decoder`、`chat_template`、`model_max_length`、`tokenizer_class` |
| `chat_template.json` | 5.5 KB | 处理器 | 对话模板的独立副本，实测与 `tokenizer_config.json` 里的 `chat_template` 完全相同 |
| `vocab.json` | 2.8 MB | Slow tokenizer（`use_fast=False` 时） | 旧版 token→id 表，与 `tokenizer.json` 的 `model.vocab` 等价 |
| `merges.txt` | 1.7 MB | Slow tokenizer | 旧版合并规则，与 `tokenizer.json` 的 `model.merges` 等价 |
| `preprocessor_config.json` | 390 B | 图像处理器（`Qwen2VLImageProcessorFast`） | 图像 resize / patch / merge 参数：`patch_size=16`、`merge_size=2`、`temporal_patch_size=2`、像素上下限、均值方差 |
| `video_preprocessor_config.json` | 385 B | 视频处理器（`Qwen3VLVideoProcessor`） | 视频版参数（`shortest_edge=4096`、`longest_edge=25165824`），patch/merge 取值与图像一致 |
| `config.json` | 1.5 KB | 模型本体 | 结构与 id 契约：`image_token_id=151655`、`video_token_id=151656`、`vision_start_token_id=151652`、`vision_end_token_id=151653`，以及 `vision_config` 里的 `patch_size=16`、`spatial_merge_size=2` |

### 2.2 加载时各文件如何“合体”

```
AutoTokenizer.from_pretrained("Qwen3-VL-2B-Instruct")
   ├─ ① 读 tokenizer_config.json
   │      确定类（tokenizer_class: Qwen2Tokenizer）以及 eos_token / pad_token /
   │      additional_special_tokens / added_tokens_decoder / chat_template / model_max_length
   ├─ ② 读 tokenizer.json
   │      按字段装配后端流水线：added_tokens → normalizer(NFC) → pre_tokenizer(Split+ByteLevel)
   │      → BPE model(vocab + merges) → post_processor → decoder
   └─ ③ 合成为 fast tokenizer（Qwen2TokenizerFast）
          机制来自 tokenizer.json，语义来自 tokenizer_config.json

AutoProcessor.from_pretrained("Qwen3-VL-2B-Instruct")
   ├─ ④ 读 chat_template.json（或 tokenizer_config.chat_template）
   │      把 messages 列表渲染成带 <|im_start|> / <|im_end|> / <|vision_start|> 的字符串
   ├─ ⑤ 读 preprocessor_config.json + video_preprocessor_config.json
   │      把图片/视频变成 pixel_values + image_grid_thw / video_grid_thw
   └─ ⑥ 把上述 tokenizer 包进来组成 Qwen3VLProcessor
          文本中 1 个 <|image_pad|> 先按图像网格展开成 N 个，再交给 tokenizer 编码
```

几个关键的跨文件约束：

1. **机制与语义分离**：`tokenizer.json` 里也有 26 个 added tokens（带 `special` 标志），`tokenizer_config.json` 里的 `added_tokens_decoder` 列出同样 26 个并补充 `eos`/`pad`/`additional_special_tokens` 归属。两者必须指向同一批 id，否则 `skip_special_tokens`、生成停止条件会错位。
2. **`vocab.json`/`merges.txt` 只是兼容副本**：正常加载走 `tokenizer.json`（fast 路径）；只有指定 `use_fast=False` 才会去读它们。
3. **id 契约跨文件对齐**：`tokenizer.json`/`tokenizer_config.json` 定义的 151643 `<|endoftext|>`、151644/151645 `<|im_start|>`/`<|im_end|>`、151652/151653 视觉起止、151655 `<|image_pad|>`、151656 `<|video_pad|>`，必须与 `config.json` 里的 `eos_token_id`、`image_token_id`、`vision_start_token_id` 等完全一致；模型正是按这些 id 去找“哪里该放视觉向量”的。
4. **多模态参数对齐**：`preprocessor_config.json` 的 `merge_size=2` 与 `config.json` 的 `vision_config.spatial_merge_size=2` 必须一致。文本侧占位符展开数量 `N = (H/32) × (W/32)` 依赖 `patch_size × merge_size = 32`，Vision Encoder 输出的视觉向量数也是同一个公式——两边对不上，替换 Embedding 时会因长度不等报错。
5. **对话格式的源头是模板**：`chat_template`（`chat_template.json` 或 `tokenizer_config.json`）决定什么时候产出 `<|im_start|>` 和 `<|image_pad|>`，分词器只负责把这些标记一对一编码成固定 id；同一个模板在 assistant 生成开头插入 `<|im_start|>assistant\n` 等提示。
6. **生成阶段反向配合**：模型逐 token 采样，命中 `tokenizer_config` 的 `eos_token`（151645 `<|im_end|>`）即停止；输出的 ids 交给 `tokenizer.json` 的 ByteLevel decoder 还原成文本。

### 2.3 `tokenizer.json` 的内部结构（真实值）

```jsonc
{
  "version": "1.0",
  "truncation": null,               // 不在这里截断
  "padding": null,                  // 不在这里填充
  "added_tokens": [                 // 26 个"整块匹配"的 token（详见第 4 节）
    {"id": 151644, "content": "<|im_start|>", "special": true, "lstrip": false, "rstrip": false, "single_word": false, "normalized": false},
    {"id": 151655, "content": "<|image_pad|>", "special": true, ...},
    {"id": 151657, "content": "<tool_call>", "special": false, ...},
    ...
  ],
  "normalizer": {"type": "NFC"},
  "pre_tokenizer": {
    "type": "Sequence",
    "pretokenizers": [
      {
        "type": "Split",
        "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},
        "behavior": "Isolated",
        "invert": false
      },
      {
        "type": "ByteLevel",
        "add_prefix_space": false,
        "trim_offsets": false,
        "use_regex": false
      }
    ]
  },
  "post_processor": {"type": "ByteLevel", "add_prefix_space": false, ...},
  "decoder": {"type": "ByteLevel", ...},
  "model": {
    "type": "BPE",
    "unk_token": null,
    "byte_fallback": false,
    "fuse_unk": false,
    "vocab": { "!": 0, "\"": 1, ..., "Ġ": 220, ..., "Ġtokenizer": 45958, ... },  // 151,643 项
    "merges": ["Ġ Ġ", "ĠĠ ĠĠ", "i n", "Ġ t", ...]                                  // 151,387 条
  }
}
```

### 2.4 编码的完整流水线（7 步）

加载时，`tokenizers` 库会按 JSON 里的字段**装配出一条流水线**：

```
输入字符串
  │
  ├─[1] AddedVocabulary：先匹配 added_tokens
  │      把出现在文本里的 <|im_start|>、<|im_end|>、<|image_pad|> 等整体切出来，
  │      直接赋固定 id，不经过归一化、不经过正则、不参与 BPE 合并
  │
  ├─[2] Normalizer：Unicode NFC
  │      把等价组合字符归一化（如 e + ́ → é），使同一文本的不同写法映射到相同 token
  │
  ├─[3] Pre-Tokenizer 第一段：Split 正则
  │      把剩余文本按正则切成若干"预片段"，片段之间**永远不会**被 BPE 合并
  │
  ├─[4] Pre-Tokenizer 第二段：ByteLevel
  │      每个片段 UTF-8 编码为字节 → 用 bytes_to_unicode 映射为伪字符序列
  │      （空间 -> Ġ，换行 -> Ċ，中文三字节 -> ä½ł 等）
  │
  ├─[5] BPE Model：合并
  │      对每个片段独立执行：反复找出相邻符号对中 rank 最小的一对并合并，
  │      直到没有可合并的 pair；最后每个符号查 vocab 得 id
  │
  ├─[6] Post-Processor：本例为 ByteLevel 直通，不加 BOS/EOS（add_bos_token=false）
  │
  ▼
Encoding(ids, tokens, type_ids, offsets, attention_mask, special_tokens_mask, overflowing)
```

#### 第 3 步：预切分正则到底在切什么

```
(?i:'s|'t|'re|'ve|'m|'ll|'d)   |  [^\r\n\p{L}\p{N}]?\p{L}+  |  \p{N}  |
 ?[^\s\p{L}\p{N}]+[\r\n]*      |  \s*[\r\n]+                  |  \s+(?!\S) | \s+
```

| 分支 | 匹配内容 | 例子 |
|---|---|---|
| 1 | 英文缩写后缀 | `I'm` → `I` + `'m` |
| 2 | 可选前缀（空格/标点）+ 连续字母 | ` Hello`、`(a` |
| 3 | **单个数字** | `12345` → `1` `2` `3` `4` `5`（逐位切，不跨位合并） |
| 4 | 可选空格 + 连续标点/符号 + 行尾换行 | `):\n`、`Ġ#` |
| 5 | 连续换行 | `\n\n` → `ĊĊ` |
| 6 | 行尾空白（不吞下一词的首空格） | 多空格场景 |
| 7 | 其余连续空白 | `   ` → `ĠĠĠ` |

实测结果：

```text
'12345'       -> ['1','2','3','4','5']              ids [16,17,18,19,20]
'Hello123'    -> ['Hello','1','2','3']              ids [9707,16,17,18]
'2026-12-17'  -> ['2','0','2','6','-','1','2','-','1','7']
'hello world' -> ['hello','Ġworld']                 ids [14990,1879]
'  hello   world  ' -> ['Ġ','Ġhello','ĠĠ','Ġworld','ĠĠ']
"I'm don't"   -> ['I',"'m",'Ġdon',"'t"]             ids [40,2776,1513,944]
'a\n\nb'      -> ['a','ĊĊ','b']                     ids [64,271,65]
```

> 关键点：数字被切成一位一位，所以大数字通常占多个 token。这是 Qwen 系列的特征，做数值计算时要心里有数。

#### 第 5 步：BPE 合并过程（真实轨迹）

以 `" tokenizer"`（带前导空格）为例，ByteLevel 后是 10 个伪字符 `Ġ t o k e n i z e r`，每一步选当前 rank 最小的相邻对合并：

```text
初始: ['Ġ','t','o','k','e','n','i','z','e','r']
step 1: ('Ġ','t')       rank 3      -> ['Ġt','o','k','e','n','i','z','e','r']
step 2: ('e','r')       rank 5      -> ['Ġt','o','k','e','n','i','z','er']
step 3: ('e','n')       rank 12     -> ['Ġt','o','k','en','i','z','er']
step 4: ('Ġt','o')      rank 55     -> ['Ġto','k','en','i','z','er']
step 5: ('i','z')       rank 193    -> ['Ġto','k','en','iz','er']
step 6: ('k','en')      rank 2456   -> ['Ġto','ken','iz','er']
step 7: ('iz','er')     rank 2879   -> ['Ġto','ken','izer']
step 8: ('Ġto','ken')   rank 3694   -> ['Ġtoken','izer']
step 9: ('Ġtoken','izer') rank 45702 -> ['Ġtokenizer']  -> id 256+45702 = 45958
```

中文 `" 你好"`（空格 + 你好）的轨迹：

```text
初始: ['Ġ','ä','½','ł','å','¥','½']
step 1: ('ä','½') rank 8263   -> ['Ġ','ä½','ł','å','¥','½']
step 2: ('å','¥') rank 26839  -> ['Ġ','ä½','ł','å¥','½']
step 3: ('å¥','½') rank 52545 -> ['Ġ','ä½','ł','å¥½']
step 4: ('ä½','ł') rank 56312 -> ['Ġ','ä½ł','å¥½']
step 5: ('ä½ł','å¥½') rank 108130 -> ['Ġ','ä½łå¥½']   // "你好" 合成 1 个 token
最终 ids: [220, 108386]
```

没有前导空格时 `"你好"` 直接是 `[108386]`。

### 2.5 真实编码示例

```python
from tokenizers import Tokenizer
tk = Tokenizer.from_file(r"E:\models\Qwen3-VL-2B-Instruct\tokenizer.json")

tk.encode("Hello, world! tokenizer is working.").ids
# [9707, 11, 1879, 0, 45958, 374, 3238, 13]
#  tokens: ['Hello', ',', 'Ġworld', '!', 'Ġtokenizer', 'Ġis', 'Ġworking', '.']

tk.encode("你好，世界！分词器是怎么工作的？").ids
# [108386, 3837, 99489, 6313, 17177, 99689, 31548, 107343, 104360, 11319]
#  tokens: ['ä½łå¥½', 'ï¼Į', 'ä¸ĸçķĮ', 'ï¼ģ', 'åĪĨ', 'è¯į', 'åĻ¨', 'æĺ¯æĢİä¹Ī', 'å·¥ä½ľçļĦ', 'ï¼Ł']
# 16 个汉字/标点 -> 10 个 token
```

| 文本 | 字符数 | token 数 | 说明 |
|---|---|---|---|
| `Hello, world! tokenizer is working.` | 36 | 8 | 英文高频词整词成 token |
| `你好，世界！分词器是怎么工作的？` | 16 | 10 | 中文约 1.6 字符/token；"你好""世界""怎么"等高频组合已合并 |
| `def add(a, b):\n    return a + b  # 加法` | 38 | 15 | 代码与缩进也被切分（`ĠĠĠ` 表示 3 个连续空格） |
| `12345` | 5 | 5 | 数字逐位 |

### 2.6 位置编码之前，张量长什么样

经过 tokenizer + chat template + Embedding 查表后、进入 Transformer 位置编码（RoPE/M-RoPE）之前，核心张量如下（以单条对话、batch=1、序列长度 L 为例）：

| 张量 | 形状 | 类型 | 含义 |
|---|---|---|---|
| `input_ids` | `[1, L]` | int64 | token id 序列 |
| `attention_mask` | `[1, L]` | int64 | 有效 token 为 1（本例无 padding，全 1） |
| `position_ids` | `[3, 1, L]` | int64 | Qwen3-VL 使用 3 轴 M-RoPE；纯文本时三行相同，均为 `0,1,2,...,L-1` |
| `inputs_embeds` | `[1, L, 2048]` | bfloat16 | `input_ids` 查 Embedding 表后的向量；多模态时图像占位位置会被视觉向量替换 |

细节：

- **chat template** 在分词前由 Jinja 模板拼好角色标记。一条纯文本对话实际被编码为：

```text
"<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n"
→ tokens: ['<|im_start|>','user','Ċ','ä½łå¥½','<|im_end|>','Ċ','<|im_start|>','assistant','Ċ']
→ ids:    [151644, 872, 198, 108386, 151645, 198, 151644, 77091, 198]
```

  其中 `user`=872、`assistant`=77091、`system`=8948 都是普通 BPE token；只有 `<|im_start|>`/`<|im_end|>` 是特殊 token。

- **Embedding**：模型 `embed_tokens.weight` 形状为 `[151936, 2048]`，bfloat16；`tie_word_embeddings: true` 表示输出层 `lm_head` 与输入 Embedding 共享权重。151669~151935 这 267 行未被 tokenizer 使用。
- **位置编码**：不在 Embedding 阶段加，而是在每层 Attention 里对 Q/K 施加 RoPE。本模型 `head_dim=128`、`rope_theta=5,000,000`；因为支持图像/视频，用多模态 3D RoPE（M-RoPE），`mrope_section=[24, 20, 20]`（24+20+20=64 对，正好覆盖 head_dim/2）。
- 纯文本时 `position_ids` 三行相等；含图像时三行在图像区间分别变成时间/行/列网格坐标（见第 5.5 节）。

---

## 3. 输出时如何还原回文本

### 3.1 解码的三步

```
ids [9707, 11, 1879, 0, 45958, ...]
  │
  ├─ ① id_to_token 查表（vocab + added_tokens）
  │     9707 -> 'Hello', 11 -> ',', 1879 -> 'Ġworld', 0 -> '!', ...
  │
  ├─ ② ByteLevel 解码：伪字符 -> 原始字节
  │     按 bytes_to_unicode 的逆映射逐字符还原：'Ġ' -> 0x20，'Ċ' -> 0x0A，
  │     'ä' -> 0xE4，'½' -> 0xBD，'ł' -> 0xA0 ...
  │     所有字节按顺序拼接成一个 bytearray
  │
  └─ ③ UTF-8 解码：bytearray.decode('utf-8', errors='replace')
        b'Hello, world!' -> "Hello, world!"
        b'\xe4\xbd\xa0\xe5\xa5\xbd' -> "你好"
```

为什么必须是"先拼字节、再整体 UTF-8 解码"：因为 UTF-8 是多字节编码，一个汉字的 3 个字节或一个 emoji 的 4 个字节**可能被拆到不同 token 里**。必须等字节拼齐后再解码，才能得到正确字符。

实测：

```python
tk.decode([9707, 11, 1879, 0, 45958, 374, 3238, 13])
# 'Hello, world! tokenizer is working.'

tk.decode([108386])
# '你好'

tk.decode([151644, 872, 198, 108386, 151645, 198], skip_special_tokens=False)
# '<|im_start|>user\n你好<|im_end|>\n'

tk.decode([151644, 872, 198, 108386, 151645, 198])   # tokenizers 库默认 skip_special_tokens=True
# 'user\n你好\n'
```

### 3.2 特殊 token 在解码中的行为

- `special: true` 的 token（如 151644 `<|im_start|>`）：内容直接是原始字符串，解码时**是否保留**由 `skip_special_tokens` 决定。
- `special: false` 但仍在 `added_tokens` 中的 token（如 `<tool_call>`、`<think>`）：同样整块编码/解码，但通常被视为普通文本，`skip_special_tokens=True` 时**不会**被跳过。
- 注意默认值差异：`tokenizers.Tokenizer.decode` 默认 `skip_special_tokens=True`；`transformers` 的 `tokenizer.decode` 默认 `skip_special_tokens=False`。
- 本模型 `clean_up_tokenization_spaces: false`，不会自动把 `" ."` 合并成 `"."` 之类的后处理。

### 3.3 流式输出的坑：token 边界切在 UTF-8 字符中间

以家庭 emoji `👨‍👩‍👧` 为例，实际分词为：

```text
tokens: ['ĠðŁĳ', '¨', 'âĢ', 'į', 'ðŁĳ©', 'âĢ', 'į', 'ðŁĳ§']
ids:    [61804,   101,  378,  235,  145233, 378,  235,  145665]
```

`👨`（F0 9F 91 A8）被拆成了 `'ĠðŁĳ'`（F0 9F 91）+ `'¨'`（A8）两个 token。单独解码未完成的 token：

```python
tk.decode([101])            # '�'   字节不完整，无法组成合法 UTF-8
tk.decode([101, 378, 235])  # '�\u200d'  仍有残留
tk.decode([61804, 101])     # ' 👨'  字节拼齐后正常
```

所以流式生成时不能"每来一个 token 就独立 decode 一次"直接拼接；正确做法是维护**字节缓冲 / 增量解码器**，或对累计 ids 整体 decode（HF `TextStreamer` 等的做法）。

---

## 4. 特殊编码（Added Tokens）及其作用

`tokenizer.json` 里 `added_tokens` 共 26 个，id 151643 ~ 151668。它们都有 `normalized: false`（不参与 NFC）、`lstrip/rstrip: false`、`single_word: false`，编码时**精确字面匹配、整块成为 1 个 token**，优先级高于 BPE（所以 `<|image_pad|>` 不会被拆成 `<`、`|` 等字符）。

| ID | Token | `special` | 作用 |
|---|---|---|---|
| 151643 | `<|endoftext|>` | true | 文本模型的 `bos_token_id`；同时是 `pad_token`（Qwen 无专用 pad，借用它做 padding 填充） |
| 151644 | `<|im_start|>` | true | ChatML 角色/轮次开始标记，模板中每轮对话开头必用 |
| 151645 | `<|im_end|>` | true | ChatML 轮次结束标记；**`eos_token`，生成到此 id 停止** |
| 151646 | `<|object_ref_start|>` | true | 视觉 grounding：引用目标对象开始（如"框出那个杯子"） |
| 151647 | `<|object_ref_end|>` | true | 目标引用结束 |
| 151648 | `<|box_start|>` | true | 边界框坐标开始（输出/输入检测框坐标） |
| 151649 | `<|box_end|>` | true | 边界框坐标结束 |
| 151650 | `<|quad_start|>` | true | 四边形（旋转框/点选）坐标开始 |
| 151651 | `<|quad_end|>` | true | 四边形坐标结束 |
| 151652 | `<|vision_start|>` | true | 视觉内容区间开始（`config.json: vision_start_token_id`） |
| 151653 | `<|vision_end|>` | true | 视觉内容区间结束（`vision_end_token_id`） |
| 151654 | `<|vision_pad|>` | true | 视觉侧填充占位标记（预留） |
| 151655 | `<|image_pad|>` | true | **图像 token 占位符**，每个经过 merge 的视觉 token 对应一个（`image_token_id`） |
| 151656 | `<|video_pad|>` | true | 视频 token 占位符（`video_token_id`） |
| 151657 | `<tool_call>` | false | 工具调用开始 |
| 151658 | `</tool_call>` | false | 工具调用结束 |
| 151659 | `<|fim_prefix|>` | false | 代码补全 FIM：前缀 |
| 151660 | `<|fim_middle|>` | false | 代码补全 FIM：中间待填部分 |
| 151661 | `<|fim_suffix|>` | false | 代码补全 FIM：后缀 |
| 151662 | `<|fim_pad|>` | false | 代码补全 FIM：填充 |
| 151663 | `<|repo_name|>` | false | 仓库级代码理解：仓库名标记 |
| 151664 | `<|file_sep|>` | false | 仓库级代码理解：文件分隔符 |
| 151665 | `<tool_response>` | false | 工具返回内容开始 |
| 151666 | `</tool_response>` | false | 工具返回内容结束 |
| 151667 | `<think>` | false | 思考/推理内容开始（Qwen3 思考模式） |
| 151668 | `</think>` | false | 思考/推理内容结束 |

要点：

- `special: true` 共 14 个（151643~151656），其中 `tokenizer_config.json` 的 `additional_special_tokens` 列了 13 个（不含 `<|endoftext|>`，因为它是 `bos_token`/`pad_token` 字段单独配置的）。
- `special: true` 与 `special: false` 的区别主要影响解码时的 `skip_special_tokens` 过滤，以及训练时是否视为"不应出现在普通文本中的控制符"；两者在编码时都享受同样的整块匹配待遇。
- **作用本质**：普通 BPE token 表示"内容"，特殊 token 表示"结构/控制"——告诉模型谁在说话、轮次边界、图像在哪、何时调用工具、何时开始思考。它们不会被 BPE 拆碎，模型可以稳定地把特定 id 与特定结构语义绑定。
- Qwen 没有 `bos`（`bos_token: null`，`add_bos_token: false`），序列第一条 token 就是 `<|im_start|>`。

---

## 5. 图像文本分词：Qwen3-VL 如何把图片变成 token

### 5.1 核心思想：占位符 + 连续向量替换

图片**不是**被"分词"成像素词表里的词，而是：

1. 文本侧只放一个占位符 `<|image_pad|>`（id 151655）；
2. 图像处理器把图片切成固定大小的 patch 送入 Vision Encoder；
3. Vision Encoder 输出的每个视觉特征向量，**直接替换输入 Embedding 中一个 `<|image_pad|>` 位置的向量**。

所以 `input_ids` 里连续的 151655 相当于一排"座位号"，真正坐进去的是 Vision Encoder 算出来的 2048 维向量。

### 5.2 完整处理链路

```
图片（如 640×480）
  │
  ├─① smart_resize：宽高调整到 32 的倍数，并满足像素数范围
  │     factor = patch_size × merge_size = 16 × 2 = 32
  │     min_pixels = 65536 (256×256)，max_pixels = 16,777,216 (4096×4096)   ← preprocessor_config.json
  │     （保持宽高比尽量接近；极端长宽比 >200 直接报错）
  │
  ├─② 归一化：mean=[0.5,0.5,0.5] std=[0.5,0.5,0.5] → 像素映射到 [-1, 1]
  │
  ├─③ Patchify：
  │     patch_size = 16，temporal_patch_size = 2（单张图复制成 2 帧凑时间维度）
  │     每个 patch 展平维度 = 3 × 2 × 16 × 16 = 1536
  │     grid_thw = (grid_t=1, grid_h=H/16, grid_w=W/16)
  │     pixel_values 形状 = [grid_t*grid_h*grid_w, 1536]
  │
  ├─④ 文本侧占位符展开（Qwen3VLProcessor）：
  │     num_image_tokens = grid_t*grid_h*grid_w / merge_size² = (H/32) × (W/32)
  │     把文本中的 1 个 <|image_pad|> 替换成 num_image_tokens 个 <|image_pad|>
  │
  ├─⑤ 分词：每个 <|image_pad|> 作为 added token 精确匹配 → id 151655
  │     外面包着 151652 <|vision_start|> 和 151653 <|vision_end|>
  │
  ├─⑥ Vision Encoder（24 层、hidden 1024、16 head）编码每个 16×16 patch
  │     再经 spatial_merge_size=2 的 2×2 邻域合并 + MLP，投影到 out_hidden_size=2048
  │     最终得到 num_image_tokens 个 2048 维向量
  │
  └─⑦ 多模态融合：
        inputs_embeds = embed_tokens(input_ids)            # [L, 2048]
        找到 input_ids == 151655 的位置，用视觉向量逐位替换
        （DeepStack：视觉编码器第 5、11、17 层的中间特征还会额外注入文本解码器对应层）
        然后正常进入 Transformer + M-RoPE
```

### 5.3 `smart_resize` 与 token 数量的关系

- 缩放因子 `factor = patch_size × merge_size = 16 × 2 = 32`，所以 H、W 都会对齐到 32 的倍数。
- 视觉 token 数公式：

```text
num_image_tokens = (grid_h × grid_w) / merge_size²
                 = (H / 16 × W / 16) / 4
                 = (H / 32) × (W / 32)
```

也就是：**每 32×32 像素对应 1 个视觉 token（2048 维）**。

| 原图 | resize 后 | grid_thw | patch 数 | 视觉 token 数 |
|---|---|---|---|---|
| 640×480 | 640×480（已是 32 倍数） | (1, 40, 30) | 1200 | 300 |
| 1000×600 | 992×608 | (1, 62, 38) | 2356 | 589 |
| 256×256 | 256×256（min_pixels=65536） | (1, 16, 16) | 256 | 64 |

### 5.4 占位符展开：真实编码验证

以 640×480 图片为例，`num_image_tokens = 300`。聊天模板先产出：

```text
<|im_start|>user
<|vision_start|><|image_pad|><|vision_end|>描述这张图<|im_end|>
<|im_start|>assistant
```

展开前分词（单个 `<|image_pad|>`）：

```text
tokens: ['<|im_start|>','user','Ċ','<|vision_start|>','<|image_pad|>','<|vision_end|>','æııè¿°','è¿Ļå¼ł','åĽ¾','<|im_end|>','Ċ','<|im_start|>','assistant','Ċ']
ids:    [151644, 872, 198, 151652, 151655, 151653, 53481, 108893, 28029, 151645, 198, 151644, 77091, 198]
```

处理器把 1 个 `<|image_pad|>` 替换成 300 个后：

```text
序列长度 L = 313
151655 (<|image_pad|>) 出现次数 = 300
其余 13 个 id 不变：
[151644, 872, 198, 151652, 151653, 53481, 108893, 28029, 151645, 198, 151644, 77091, 198]
```

其中"描述这张图"被切成 3 个 token：`描述`=53481、`这张`=108893、`图`=28029。

模型内部对应关系：

```text
input_ids:   [151644, 872, 198, 151652, 151655 × 300, 151653, 53481, 108893, 28029, 151645, 198, 151644, 77091, 198]
                                        │
                                        ▼  逐个位置替换
inputs_embeds[位置 i] = visual_embeds[k]   (k = 0..299，每个 2048 维)
pixel_values: [1200, 1536] ──Vision Encoder(24 层)──► 1200 个 patch 特征 ──2×2 merge──► [300, 2048]
image_grid_thw: [[1, 40, 30]]
```

注意：`<|vision_start|>` 和 `<|vision_end|>` 本身仍是普通文本 Embedding，只有 151655 位置被替换。

### 5.5 M-RoPE 位置编码（图像 token 的三维坐标）

纯文本时三个轴位置相同（0,1,2,...）。图片区间内，三个轴分别取 `(t, h, w)`：

- `t`：时间轴，单张图片 `llm_grid_t = 1`，取值相同；
- `h`：行方向，`0 .. H/32-1`（640×480 例子中 `0..39`）；
- `w`：列方向，`0 .. W/32-1`（例子中 `0..29`）；

即图像 token 的 `position_ids` 三行分别是"行号、列号、常数"的组合（实际实现里每个轴都是 `arange` 平铺，并加上前面文本结束后的偏移 `st_idx`），图片之后的文本从 `max+1` 继续递增。这就是为什么配置里 `rope_scaling.mrope_section = [24, 20, 20]`：head_dim=128 的 64 个频率对，按 24/20/20 分给时间/高/宽三个轴，使视觉 token 同时感知二维空间位置。

### 5.6 视频的简要差异

- 文本占位符换成 `<|video_pad|>`（id 151656），区间同样由 `<|vision_start|>`/`<|vision_end|>` 包裹。
- 视频按帧采样后 `temporal_patch_size=2` 每两帧组成一个时间 patch，`video_grid_thw` 的 `t` 是时间 patch 数。
- 每帧的视觉 token 数为 `frame_seqlen = grid_h × grid_w / 4`；`Qwen3VLProcessor` 会把占位符展开为逐帧的 `<时间戳文本><|vision_start|><|video_pad|> × frame_seqlen<|vision_end|>`，总占位数为 `grid_t × frame_seqlen = prod(video_grid_thw) / 4`。
- 位置编码同样用 3D M-RoPE，时间信息由时间戳文本承载（`get_rope_index` 里把 `video_grid_thw` 的 `t` 统一重置为 1）。

### 5.7 文本 token 与视觉 token 对比

| 维度 | 文本 token | 视觉 token（图像） |
|---|---|---|
| 来源 | BPE 查表（id + Embedding 行） | Vision Encoder 输出的连续向量 |
| `input_ids` 中的值 | 各种词表 id | 统一是 151655 `<|image_pad|>` |
| 占输入 Embedding 的方式 | `embed_tokens[id]` | 用视觉特征向量**替换**该位置 |
| 向量维度 | 2048 | 2048（经 merger 投影到与文本同维） |
| 一个 token 代表什么 | 字节/子词片段 | 32×32 像素区域（16×16 patch 经 2×2 合并） |
| 位置编码 | (pos, pos, pos) | (t, h, w) 三维网格坐标 |
| 是否经过 BPE | 是 | 只对占位符字符串做 token 化，图像内容完全不经过 BPE |

---

## 6. 常见问题速查

| 问题 | 答案 |
|---|---|
| 为什么中文 token 在 `vocab.json` 里像乱码？ | Byte-Level 用 GPT-2 bytes_to_unicode 把 UTF-8 字节映射成可见伪字符，`你好` = `ä½łå¥½`，不是乱码也不是编码错误 |
| 会不会出现 `<unk>`？ | 不会。256 个单字节 token 保证任意 UTF-8 文本都能编码；本模型 `unk_token: null` |
| 词表到底多大？ | 词表 151643（id 0~151642）+ added_tokens 26（151643~151668）= 151669 个实际 token；模型 Embedding `vocab_size=151936`，多出的 267 行未使用 |
| id 怎么分配？ | 0~255 单字节符号（按映射字符码点排序）；合并 token 的 id = 256 + merges 列表排名；added tokens 固定 151643~151668 |
| 为什么数字会被切得很碎？ | 预切分正则里 `\p{N}` 只匹配单个数字，数字逐位成预片段，跨位不能合并 |
| 为什么 `<|im_start|>` 不会被拆？ | 它在 `added_tokens` 中，编码前先做字面整块匹配，优先级高于归一化和 BPE |
| 生成何时停止？ | 生成到 `eos_token` = `<|im_end|>`（151645） |
| 为什么 `pad_token` 是 `<|endoftext|>`？ | Qwen 没有单独的 pad，借用 151643；训练/批处理 padding 时填充它并配合 `attention_mask` |
| 为什么推理时 attention_mask 不能省？ | padding 的 151643 需要 mask 掉，否则会影响注意力和位置编码 |
| 最大上下文多长？ | 262,144（`tokenizer_config.model_max_length` = `config.text_config.max_position_embeddings`） |
| 文本要加 BOS 吗？ | 不加，`add_bos_token: false`、`bos_token: null`；对话格式由 chat template 的 `<|im_start|>` 开始 |
| 图片 640×480 占多少 token？ | 300 个视觉位置（151655 × 300），公式 `(H/32)×(W/32)` |
| 图文模型里图片经过分词器了吗？ | 只有占位符字符串 `<|image_pad|>` 经过分词器变成 id 151655；真实图像内容走 `preprocessor_config.json` → image processor → Vision Encoder |

---

## 附：一键复现本文所有数据

```python
from tokenizers import Tokenizer
import json

MODEL = r"E:\models\Qwen3-VL-2B-Instruct"
tk = Tokenizer.from_file(MODEL + r"\tokenizer.json")
cfg = json.load(open(MODEL + r"\tokenizer.json", encoding="utf-8"))

print("vocab:", len(cfg["model"]["vocab"]), "merges:", len(cfg["model"]["merges"]),
      "added:", len(cfg["added_tokens"]))

for s in [
    "Hello, world! tokenizer is working.",
    "你好，世界！分词器是怎么工作的？",
    "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>描述这张图<|im_end|>\n<|im_start|>assistant\n",
]:
    e = tk.encode(s)
    print(s[:30], "->", e.tokens, e.ids, "len:", len(e.ids))
    assert tk.decode(e.ids, skip_special_tokens=False) == s
```

> 注意：解码时 `skip_special_tokens=False` 才能还原出含 `<|im_start|>` 等特殊标记的原始文本；若为 `True`，这些控制标记会被过滤掉。
