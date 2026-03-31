# 🚀 Phase 4: LLaMA 3 推理详解

> 🎯 目标: 理解 LLM 推理的完整流程, 亲手运行模型
> ⏱️ 预计学习时间: 2-3 小时
> 📝 配套脚本: `basic_inference.py` (快速体验) / `manual_inference.py` (深度理解)

---

## 1. 推理的两个阶段

LLM 推理和传统的 CNN 推理不同, 它是一个 **自回归 (Autoregressive)** 过程:

```
┌─────────────────────────────────────────────────────────────────────┐
│                                                                     │
│  Phase 1: Prefill (预填充)                                          │
│  ─────────────────────                                              │
│  处理整个 prompt, 一次性计算所有 token 的 attention                   │
│                                                                     │
│  输入: "What is a GPU?"  (5 tokens)                                 │
│                                                                     │
│  ┌─────┬─────┬────┬────┬─────┐                                     │
│  │What │ is  │ a  │GPU │  ?  │  ← 5 个 token 并行处理               │
│  └──┬──┴──┬──┴──┬─┴──┬─┴──┬──┘                                     │
│     │     │     │    │    │                                          │
│     ▼     ▼     ▼    ▼    ▼                                          │
│  ┌─────────────────────────────┐                                    │
│  │    Transformer (并行)        │  ← 大矩阵乘, Compute-bound        │
│  └─────────────────────────────┘                                    │
│     │     │     │    │    │                                          │
│     ▼     ▼     ▼    ▼    ▼                                          │
│  [KV₁] [KV₂] [KV₃] [KV₄] [KV₅]  ← 保存 KV Cache                  │
│                           │                                          │
│                           ▼                                          │
│                     logits → "A" (第一个输出 token)                   │
│                                                                     │
│  特征: seq_len=5 的大矩阵运算, GPU 利用率高                          │
│                                                                     │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  Phase 2: Decode (解码, 逐 token 生成)                               │
│  ────────────────────────────                                       │
│  每次只处理 1 个新 token, 利用 KV Cache 避免重复计算                  │
│                                                                     │
│  Step 1: 输入 "A"                                                   │
│  ┌───┐                                                              │
│  │ A │  ← 只有 1 个 token!                                          │
│  └─┬─┘                                                              │
│    │    ┌──────────────────┐                                        │
│    │    │  KV Cache (cached)│  ← 复用 Prefill 的 KV                  │
│    │    │  [KV₁~KV₅]       │                                        │
│    ▼    └──────────────────┘                                        │
│  ┌─────────────────────────────┐                                    │
│  │    Transformer (seq=1)      │  ← 很窄的矩阵乘, Memory-bound!     │
│  └─────────────────────────────┘                                    │
│    │                                                                 │
│    ▼                                                                 │
│  logits → "GPU"  +  [KV₆ 追加到 Cache]                              │
│                                                                     │
│  Step 2: 输入 "GPU" → 输出 "is" + [KV₇]                            │
│  Step 3: 输入 "is"  → 输出 "a"  + [KV₈]                            │
│  ...                                                                 │
│                                                                     │
│  特征: batch=1 的小矩阵运算, 瓶颈是读模型权重的带宽               │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 2. KV Cache 详解

```
为什么需要 KV Cache?
─────────────────

没有 KV Cache 的推理 (每步重新计算):
  Step 1: Attention("What is a GPU?")          ← 计算 5 个 token
  Step 2: Attention("What is a GPU? A")        ← 计算 6 个 token (前5个重复!)
  Step 3: Attention("What is a GPU? A GPU")    ← 计算 7 个 token (前6个重复!)
  → 计算量: O(N²) — 随着生成越来越慢!

有 KV Cache 的推理:
  Step 1: Attention("What is a GPU?")          ← 计算 5 个, 缓存 KV
  Step 2: Attention("A") + Cache[1:5]          ← 只计算 1 个新 token!
  Step 3: Attention("GPU") + Cache[1:6]        ← 只计算 1 个新 token!
  → 计算量: O(N) — 线性增长

KV Cache 大小:
  每层每 token: 2 × num_kv_heads × head_dim × sizeof(dtype)
  
  LLaMA 3.2-1B (FP16):
  = 2 × 8 × 64 × 2 bytes = 2,048 bytes/token/layer
  × 16 layers = 32,768 bytes/token = 32 KB/token
  
  生成 1000 tokens: 32 KB × 1000 = 32 MB  (很小!)
  生成 128K tokens: 32 KB × 128K = 4 GB   (显存大户!)

类比你的领域:
  KV Cache 就像 GPU 的 tile buffer / 帧缓冲
  - 存储中间计算结果, 避免重复计算
  - 随着序列增长, 占用越来越多显存 → 需要管理策略
  - PagedAttention: 类似操作系统的虚拟内存分页管理
```

---

## 3. 采样策略

```
模型输出 logits 后, 需要选择下一个 token:

logits: [2.1, -0.5, 3.4, 1.2, ..., 0.8]  (128,256 个值)
              ↓ softmax
probs:  [0.01, 0.001, 0.05, 0.005, ..., 0.003]
              ↓ 采样策略

┌─────────────────────────────────────────────────────────────┐
│ Greedy Decoding (贪心):                                      │
│   next_token = argmax(probs)                                 │
│   总是选概率最高的 → 确定性输出, 但可能重复/无聊              │
│                                                              │
│ Temperature Sampling:                                        │
│   probs = softmax(logits / temperature)                      │
│   temperature < 1: 更确定 (分布更尖锐)                       │
│   temperature > 1: 更随机 (分布更平坦)                       │
│   temperature = 0: 等价于 greedy                             │
│                                                              │
│ Top-K Sampling:                                              │
│   只从概率最高的 K 个 token 中采样                            │
│   过滤掉低概率的垃圾 token                                   │
│                                                              │
│ Top-P (Nucleus) Sampling:                                    │
│   只从累积概率 ≤ P 的 token 中采样                           │
│   动态调整候选集大小                                          │
│                                                              │
│ 实际使用: 通常 top_p=0.9, temperature=0.6 组合使用           │
└─────────────────────────────────────────────────────────────┘
```

---

## 4. 参考链接

- [Hugging Face generate() 文档](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
- [KV Cache 图解](https://magazine.sebastianraschka.com/p/understanding-large-language-models)
- [Efficient Transformers Survey](https://arxiv.org/abs/2009.06732)

---

## 📝 下一步

```bash
# 先体验最简推理
python3 basic_inference.py

# 再深入理解每一步
python3 manual_inference.py
```
