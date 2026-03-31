# 📐 Phase 1: LLaMA 3 模型架构详解

> 🎯 目标: 从 GPU 硬件工程师的视角理解 Transformer 和 LLaMA 3 架构
> ⏱️ 预计学习时间: 2-3 小时
> 📝 配套脚本: `explore_model_structure.py`

---

## 1. 从宏观到微观: LLaMA 3 是什么?

LLaMA 3 是 Meta 发布的大语言模型 (LLM), 属于 **Decoder-Only Transformer** 架构。  
简单类比: 如果把 GPU 看作一个复杂的硬件流水线, 那么 LLaMA 3 就是一个复杂的 **数据处理流水线**:

```
输入文本 "Hello" 
    ↓
[Tokenizer: 文本→数字]  ← 类比: CPU 端的命令预处理
    ↓
[Embedding: 数字→向量]  ← 类比: 地址映射 / 查表
    ↓
[Transformer Block × N] ← 类比: GPU Shader 流水线 (重复的计算单元)
    │
    ├─ [Self-Attention]  ← 核心! 类比: 全局数据依赖分析
    ├─ [FFN (前馈网络)]    ← 类比: ALU 密集计算
    └─ [RMSNorm]          ← 类比: 数据归一化
    ↓
[LM Head: 向量→概率]    ← 类比: 输出 buffer → 显示
    ↓
输出 token "World"
```

---

## 2. LLaMA 3 系列模型规格

| 模型 | 参数量 | 层数 | 隐藏维度 | 注意力头数 | KV头数 | 上下文长度 |
|------|--------|------|----------|-----------|--------|-----------|
| LLaMA 3.2-1B | 1.24B | 16 | 2048 | 32 | 8 | 128K |
| LLaMA 3.2-3B | 3.21B | 28 | 3072 | 24 | 8 | 128K |
| LLaMA 3.1-8B | 8.03B | 32 | 4096 | 32 | 8 | 128K |
| LLaMA 3.1-70B | 70.6B | 80 | 8192 | 64 | 8 | 128K |

> 💡 **为什么 KV 头数 < 注意力头数?**  
> 这就是 **GQA (Grouped Query Attention)**, 后面会详细讲。

---

## 3. 核心组件详解

### 3.1 Tokenizer (分词器)

```
作用: 将人类文本转换为模型可处理的数字序列

"Hello, how are you?" 
    ↓ Tokenizer (BPE 算法)
[15339, 11, 1268, 527, 499, 30]

类比你的领域:
- 类似于 GPU 命令解析器将 API 调用转换为 GPU 可执行的命令包
- Token 就像 GPU 指令的 opcode
```

LLaMA 3 使用 **tiktoken** (Byte-Pair Encoding), 词表大小 128,256。

### 3.2 Embedding (嵌入层)

```
作用: 将 token ID 映射为高维向量

Token ID: 15339 ("Hello")
    ↓ 查表 (128256 × hidden_dim 的矩阵)
向量: [0.12, -0.34, 0.56, ..., 0.78]  (维度=2048 for 1B)

类比你的领域:
- 就是一个大的 Look-Up Table (LUT)
- 类似 GPU 的纹理采样: 用索引查大表得到数据
- 内存访问模式: 随机读取, 对 cache 不友好
```

### 3.3 Transformer Block (核心!)

这是 LLaMA 3 的核心计算单元, 重复 N 次 (1B 模型重复 16 次):

```
                    ┌─────────────────────────┐
                    │   Transformer Block      │
                    │                          │
    输入 x ─────────┤                          │
         │          │  ┌───────────────┐       │
         │          │  │  RMSNorm      │       │ ← Pre-Normalization
         │          │  └───────┬───────┘       │
         │          │          │               │
         │          │  ┌───────▼───────┐       │
         │          │  │  Self-Attn    │       │ ← 注意力计算 (GQA)
         │          │  │  (GQA)        │       │
         │          │  └───────┬───────┘       │
         │          │          │               │
         ├──────────┤──── + ◄──┘ (残差连接)     │ ← Residual Connection
         │          │          │               │
         │          │  ┌───────▼───────┐       │
         │          │  │  RMSNorm      │       │ ← Pre-Normalization
         │          │  └───────┬───────┘       │
         │          │          │               │
         │          │  ┌───────▼───────┐       │
         │          │  │  FFN (SwiGLU) │       │ ← 前馈网络
         │          │  └───────┬───────┘       │
         │          │          │               │
         └──────────┤──── + ◄──┘ (残差连接)     │ ← Residual Connection
                    │          │               │
                    │     输出 y               │
                    └─────────────────────────┘
```

#### 3.3.1 RMSNorm (Root Mean Square Normalization)

```python
# 公式: y = x / sqrt(mean(x²) + ε) * γ
# 相比 LayerNorm, RMSNorm 去掉了 mean centering, 计算更快

# GPU 视角: 这是一个 element-wise 操作 + reduction (求均值)
# CUDA 实现: 通常一个 kernel 搞定, 利用 shared memory 做 reduction
```

**为什么用 RMSNorm 而不是 LayerNorm?**
- 计算量减少 ~30% (少了一次 mean 计算)
- 效果基本一致
- GPU 友好: 减少一次 reduction 操作

#### 3.3.2 Self-Attention with GQA (核心中的核心!)

这是 LLM 最关键的部分, 也是 GPU 计算最密集的地方:

```
Self-Attention 计算流程:

输入: X ∈ R^{seq_len × hidden_dim}

Step 1: 投影 (Linear Projection)
  Q = X × W_Q    (Query:  seq_len × head_dim × num_heads)
  K = X × W_K    (Key:    seq_len × head_dim × num_kv_heads)  ← GQA: KV头更少!
  V = X × W_V    (Value:  seq_len × head_dim × num_kv_heads)

Step 2: 应用 RoPE (旋转位置编码)
  Q = RoPE(Q)    ← 给 Q 加上位置信息
  K = RoPE(K)    ← 给 K 加上位置信息

Step 3: 注意力计算
  Score = (Q × K^T) / sqrt(head_dim)    ← 计算相关性分数
  Score = Causal_Mask(Score)             ← 因果掩码(只能看之前的)
  Attn = Softmax(Score)                  ← 归一化为概率
  Out = Attn × V                         ← 加权求和

Step 4: 输出投影
  Output = Concat(heads) × W_O
```

**GQA (Grouped Query Attention) — 关键优化!**

```
传统 Multi-Head Attention (MHA):
  Q: 32 heads  ←→  K: 32 heads  ←→  V: 32 heads
  
  每个 Q head 对应一个 K head 和一个 V head
  KV Cache 大小 = 32 × 2 × seq_len × head_dim

Grouped Query Attention (GQA) — LLaMA 3 使用:
  Q: 32 heads  ←→  K: 8 heads  ←→  V: 8 heads
  
  每 4 个 Q heads 共享 1 个 K/V head
  KV Cache 大小 = 8 × 2 × seq_len × head_dim  (减少 4 倍!)

┌─────────────────────────────────────────────────┐
│  MHA:   Q0 Q1 Q2 Q3 Q4 Q5 ... Q31              │
│         │  │  │  │  │  │      │                 │
│         K0 K1 K2 K3 K4 K5 ... K31               │
│                                                  │
│  GQA:   Q0 Q1 Q2 Q3 │ Q4 Q5 Q6 Q7 │ ...       │
│         └──┬──┘      │ └──┬──┘      │           │
│            K0        │    K1        │           │
│                                                  │
│  4 个 Q heads 共享 1 组 KV  ← 省显存!           │
└─────────────────────────────────────────────────┘

GPU 工程师视角:
- KV Cache 是推理时的主要显存消耗
- GQA 将 KV Cache 减少为 MHA 的 1/4
- 类似你们做的 memory compression 或 shared buffer
- 减少了 memory bandwidth 需求 → 推理更快
```

#### 3.3.3 RoPE (Rotary Position Embedding)

```
传统位置编码: 加一个固定的位置向量
  x' = x + pos_embedding[position]

RoPE: 用旋转矩阵编码位置
  q' = R(θ_pos) × q
  k' = R(θ_pos) × k
  
  其中 R(θ) 是 2D 旋转矩阵:
  R(θ) = [cos(θ), -sin(θ)]
         [sin(θ),  cos(θ)]

核心性质: 
  q'ᵀ × k' = qᵀ × R(θ_m - θ_n)ᵀ × k
  → 注意力分数只依赖于相对位置 (m-n)!

GPU 工程师视角:
- RoPE 是 element-wise 操作, 非常适合 GPU 并行
- 每个 element 做一次 sin/cos + 乘加, 计算密度低
- 通常和 Q/K 投影 fuse 到一个 kernel 中
```

#### 3.3.4 FFN (Feed-Forward Network) with SwiGLU

```
传统 FFN:
  FFN(x) = W2 × ReLU(W1 × x)

LLaMA 3 的 SwiGLU FFN:
  FFN(x) = W_down × (SiLU(W_gate × x) ⊙ (W_up × x))
  
  其中:
  - W_gate: hidden_dim → intermediate_dim
  - W_up:   hidden_dim → intermediate_dim  
  - W_down: intermediate_dim → hidden_dim
  - SiLU = x × sigmoid(x) (Swish 激活函数)
  - ⊙ = element-wise 乘法

中间维度 intermediate_dim 通常是 hidden_dim 的 ~2.67 倍
(1B 模型: 2048 → 8192)

GPU 工程师视角:
- 这里有 3 个大的矩阵乘法 (GEMM), 是计算最密集的部分
- W_gate 和 W_up 的计算可以并行 (没有数据依赖)
- SiLU 是 element-wise 操作, 通常 fuse 到 GEMM kernel 的 epilogue
- 这部分是 compute-bound, GPU 利用率较高
```

---

## 4. 完整的前向传播流程

```
输入: "Hello, how are you?"

Step 1: Tokenize
  tokens = [15339, 11, 1268, 527, 499, 30]
  shape: (1, 6)  ← (batch_size, seq_len)

Step 2: Embedding
  x = embed(tokens)
  shape: (1, 6, 2048)  ← (batch, seq_len, hidden_dim)

Step 3: Transformer Blocks (× 16 for 1B model)
  for layer in range(16):
      ┌─ h = rmsnorm(x)
      │  q, k, v = linear(h)       ← 3 个 GEMM
      │  q, k = rope(q, k)         ← element-wise
      │  attn_out = attention(q,k,v) ← GEMM + Softmax
      │  attn_out = linear(attn_out) ← 1 个 GEMM
      │  x = x + attn_out          ← 残差连接
      │
      ├─ h = rmsnorm(x)
      │  gate = linear(h)           ← 1 个 GEMM
      │  up = linear(h)             ← 1 个 GEMM  
      │  ffn = silu(gate) * up      ← element-wise
      │  ffn = linear(ffn)          ← 1 个 GEMM
      └─ x = x + ffn               ← 残差连接

Step 4: Final RMSNorm
  x = rmsnorm(x)

Step 5: LM Head (输出投影)
  logits = linear(x)  ← (1, 6, 128256)  最后一个位置的 logits 预测下一个 token
  
Step 6: Sampling
  next_token = sample(softmax(logits[:, -1, :]))
  → 得到下一个 token!
```

---

## 5. 计算量分析 (GPU 工程师关心的)

以 LLaMA 3.2-1B 为例 (hidden_dim=2048, intermediate_dim=8192, 16 layers):

### 每层 Transformer Block 的 GEMM 操作:

| 操作 | 矩阵大小 | FLOPs (seq_len=1) | 类型 |
|------|----------|-------------------|------|
| Q 投影 | (1,2048) × (2048,2048) | 8.4M | Compute |
| K 投影 | (1,2048) × (2048,512) | 2.1M | Compute |
| V 投影 | (1,2048) × (2048,512) | 2.1M | Compute |
| QK^T | (1,32,1,64) × (1,32,64,S) | 4K×S | Memory-bound |
| Score×V | (1,32,1,S) × (1,32,S,64) | 4K×S | Memory-bound |
| O 投影 | (1,2048) × (2048,2048) | 8.4M | Compute |
| Gate 投影 | (1,2048) × (2048,8192) | 33.6M | Compute |
| Up 投影 | (1,2048) × (2048,8192) | 33.6M | Compute |
| Down 投影 | (1,8192) × (8192,2048) | 33.6M | Compute |

> 🔑 **关键洞察**: 
> - Prefill 阶段 (处理整个 prompt): **Compute-bound** (大矩阵乘)
> - Decode 阶段 (逐 token 生成): **Memory-bound** (batch=1, 矩阵很窄)
> - 这和你做 GPU 性能调优时的 roofline 分析完全一致!

---

## 6. LLaMA 3 vs 其他模型的架构对比

```
┌─────────────┬──────────┬──────────┬──────────┬──────────┐
│ 特性         │ LLaMA 3  │ GPT-2    │ LLaMA 1  │ Mistral  │
├─────────────┼──────────┼──────────┼──────────┼──────────┤
│ 架构类型     │ Dec-Only │ Dec-Only │ Dec-Only │ Dec-Only │
│ Attention   │ GQA      │ MHA      │ MHA      │ GQA+SWA  │
│ 位置编码     │ RoPE     │ Learned  │ RoPE     │ RoPE     │
│ 归一化       │ RMSNorm  │ LayerNorm│ RMSNorm  │ RMSNorm  │
│ FFN         │ SwiGLU   │ GELU     │ SwiGLU   │ SwiGLU   │
│ 词表大小     │ 128K     │ 50K      │ 32K      │ 32K      │
│ Pre/Post Norm│ Pre      │ Pre      │ Pre      │ Pre      │
│ Bias        │ No       │ Yes      │ No       │ No       │
└─────────────┴──────────┴──────────┴──────────┴──────────┘
```

---

## 7. 参考链接

- [LLaMA 3 技术报告](https://arxiv.org/abs/2407.21783)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Transformer 原始论文
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) — RoPE 论文
- [GQA: Training Generalized Multi-Query Transformer](https://arxiv.org/abs/2305.13245) — GQA 论文
- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) — SwiGLU 论文
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) — 可视化讲解

---

## 📝 下一步

运行配套脚本来实际观察模型结构:
```bash
python3 explore_model_structure.py
```
然后进入 `02_software_stack/` 学习软件栈层次。
