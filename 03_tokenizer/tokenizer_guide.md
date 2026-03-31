# 🔤 Phase 3: Tokenizer 详解 — 文本如何变成数字

> 🎯 目标: 理解 LLaMA 3 的 Tokenizer 工作原理
> ⏱️ 预计学习时间: 1 小时
> 📝 配套脚本: `tokenizer_explore.py`

---

## 1. 为什么需要 Tokenizer?

```
GPU 只能处理数字 (tensor), 不能直接处理文本。
Tokenizer 就是文本和数字之间的"翻译器"。

类比你的领域:
- 就像 GPU 命令解析器将 API 调用解析为 opcode + operands
- Token ID 就是 "opcode", 每个 token 是一个基本语义单元

"Hello, how are you?"
       ↓ Tokenizer
[15339, 11, 1268, 527, 499, 30]   ← 6 个 token
       ↓ Embedding
[vec_0, vec_1, vec_2, vec_3, vec_4, vec_5]  ← 6 个向量
       ↓ Transformer
[...]
       ↓ 解码
"I'm doing well!"
```

---

## 2. BPE (Byte-Pair Encoding) 算法

LLaMA 3 使用 **tiktoken** 实现的 BPE 分词:

```
BPE 的核心思想: 从字节开始, 反复合并最频繁的字节对

训练阶段 (Meta 做的, 你不需要做):
  初始词表: 所有 256 个字节
  
  Round 1: 统计所有字节对频率
    "th" 出现 100000 次 → 合并为新 token "th"
  Round 2: 
    "the" 出现 50000 次 → 合并为新 token "the"
  Round 3:
    "ing" 出现 40000 次 → 合并为新 token "ing"
  ...
  重复直到词表达到 128,256 个 token

推理阶段 (你做的):
  "Hello" → 按照学到的合并规则分割:
  "H" + "ello" → 查表 → [15339]  (整个 "Hello" 是一个 token)
  
  "antidisestablishmentarianism" → 会被拆成多个 token
  "anti" + "dis" + "establish" + "ment" + "arian" + "ism"
```

### LLaMA 3 vs LLaMA 2 Tokenizer 区别

```
┌──────────────┬────────────────┬────────────────┐
│              │ LLaMA 2         │ LLaMA 3         │
├──────────────┼────────────────┼────────────────┤
│ 算法          │ SentencePiece   │ tiktoken (BPE)  │
│ 词表大小      │ 32,000          │ 128,256         │
│ 编码效率      │ 较低            │ 较高 (30%+)     │
│ 多语言支持    │ 一般            │ 更好            │
│ 特殊 token   │ [BOS], [EOS]    │ 更多控制 token  │
└──────────────┴────────────────┴────────────────┘

更大的词表意味着:
- 同样的文本用更少的 token 表示 → 推理更快
- 但 Embedding 层更大 (128K × hidden_dim)
- 最后的 LM Head 也更大 (hidden_dim × 128K)
```

---

## 3. 特殊 Token

```
LLaMA 3 的对话模板使用特殊 token 来标记结构:

<|begin_of_text|>              ← 文本开始
<|start_header_id|>system<|end_header_id|>    ← 系统提示
You are a helpful assistant.
<|eot_id|>                     ← 轮次结束

<|start_header_id|>user<|end_header_id|>      ← 用户输入
Hello!
<|eot_id|>

<|start_header_id|>assistant<|end_header_id|> ← 模型回复
Hi there!
<|eot_id|>

类比: 这就像网络协议中的帧头/帧尾标记
```

---

## 4. 参考链接

- [OpenAI tiktoken GitHub](https://github.com/openai/tiktoken)
- [Hugging Face Tokenizers 文档](https://huggingface.co/docs/tokenizers)
- [BPE 算法论文](https://arxiv.org/abs/1508.07909)
- [Andrej Karpathy: minbpe](https://github.com/karpathy/minbpe) — BPE 最小实现

---

## 📝 下一步

```bash
python3 tokenizer_explore.py
```
