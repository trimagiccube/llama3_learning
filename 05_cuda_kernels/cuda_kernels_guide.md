# ⚡ Phase 5: CUDA 算子映射分析 — 你最感兴趣的部分

> 🎯 目标: 搞清楚 LLaMA 3 推理时到底 launch 了哪些 CUDA kernel
> ⏱️ 预计学习时间: 2-3 小时
> 📝 配套脚本: `profile_inference.py` / `trace_cuda_ops.py`
> 🔗 你的背景: CUDA 算子对你来说是最亲切的部分!

---

## 1. LLaMA 3 的计算图 → CUDA Kernel 映射

```
每个 Transformer 操作对应哪些 CUDA kernel:

┌─────────────────────────────────────────────────────────────────────┐
│  PyTorch 操作              →  CUDA Kernel                           │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  nn.Embedding(token_ids)   →  index_select_cuda                    │
│    查 embedding 表             (随机内存读取, memory-bound)          │
│                                                                     │
│  RMSNorm(x)                →  rmsnorm_kernel (或 vectorized)       │
│    x / sqrt(mean(x²)+ε) * γ   (reduction + elementwise)           │
│                                                                     │
│  nn.Linear(x) [Q,K,V投影]  →  cublas[Hg]emm / cutlass_gemm       │
│    x @ W^T                     (GEMM, 使用 Tensor Core)            │
│                                                                     │
│  RoPE(q, k)                →  fused_rope_kernel                    │
│    旋转位置编码                 (elementwise sin/cos + mul)         │
│                                                                     │
│  Attention(Q, K, V)        →  flash_attn_2_fwd / sdpa_kernel      │
│    softmax(QK^T/√d)V          (FlashAttention, 最复杂的 kernel)   │
│                                                                     │
│  SiLU(x) * y               →  fused_silu_mul_kernel               │
│    x * sigmoid(x) * y         (elementwise, 通常 fused)           │
│                                                                     │
│  Residual: x + y           →  add_kernel                           │
│                                (elementwise, bandwidth-bound)       │
│                                                                     │
│  LM Head: x @ W^T          →  cublas[Hg]emm                       │
│    投影到 vocab_size            (最大的一次 GEMM)                   │
│                                                                     │
│  Softmax(logits)           →  softmax_kernel                       │
│                                (reduction + elementwise)            │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 2. FlashAttention — 最重要的优化 kernel

作为 GPU 工程师, FlashAttention 是你最应该深入理解的:

```
传统 Attention 实现 (Naive):
──────────────────────
  S = Q @ K^T         ← GEMM: O(N² × d), 结果 S ∈ R^{N×N} 存 HBM
  S = S / sqrt(d)     ← elementwise
  P = softmax(S)      ← softmax, 需要读/写 O(N²) 的 S
  O = P @ V            ← GEMM
  
  HBM 读写: O(N² + N×d) 
  → N=2048 时, S 矩阵 = 2048² × 2 bytes = 8MB (还行)
  → N=128K 时, S 矩阵 = 128K² × 2 bytes = 32GB (爆了!)

FlashAttention 实现 (Tiling):
──────────────────────
  核心思想: 不把 N×N 的 attention matrix 存到 HBM!
  
  将 Q, K, V 分成小块 (tiles), 在 SRAM (shared memory) 中计算:
  
  for q_tile in tiles(Q):        ← 外循环: Q 的分块
    for kv_tile in tiles(K, V):  ← 内循环: KV 的分块
      ┌─────────────────────────────────────────┐
      │  在 Shared Memory 中:                    │
      │  1. 加载 q_tile, k_tile, v_tile         │
      │  2. 计算 S_tile = q_tile @ k_tile^T     │
      │  3. 在线更新 softmax (不需要完整的 S!)   │
      │  4. 累加 O_tile += P_tile @ v_tile      │
      │  只写最终结果 O 到 HBM                   │
      └─────────────────────────────────────────┘
  
  HBM 读写: O(N × d)  — 从 O(N²) 降到 O(N)!
  
  GPU 视角:
  ┌──────────────────────────────────────────────────────┐
  │  SM (Streaming Multiprocessor)                        │
  │  ┌──────────────────────┐                             │
  │  │  Shared Memory (SRAM) │ ← 192KB on RTX 4060 Ti   │
  │  │  ┌────┐ ┌────┐ ┌────┐│                             │
  │  │  │ Q  │ │ K  │ │ V  ││ ← tiles 放在这里           │
  │  │  │tile│ │tile│ │tile││                             │
  │  │  └────┘ └────┘ └────┘│                             │
  │  │  ┌────────────────┐  │                             │
  │  │  │ S_tile = QK^T  │  │ ← 中间结果不写回 HBM      │
  │  │  └────────────────┘  │                             │
  │  └──────────────────────┘                             │
  │  ┌──────────────────────┐                             │
  │  │  Registers            │ ← 在线 softmax 状态       │
  │  │  max_val, sum_exp     │                             │
  │  └──────────────────────┘                             │
  └──────────────────────────────────────────────────────┘
  
  这就是经典的 "计算换 I/O" 策略 — 你在硬件优化中一定用过类似思路!
```

---

## 3. GEMM 在 LLM 中的特点

```
LLM 推理中的 GEMM 和传统 GEMM 不同:

Prefill 阶段 (大矩阵):
  Q投影: (batch, seq_len, hidden) @ (hidden, hidden)
  = (1, 512, 2048) @ (2048, 2048)
  → M=512, N=2048, K=2048
  → 计算: 512 × 2048 × 2048 × 2 = 4.3 GFLOP
  → Tensor Core 效率高!

Decode 阶段 (窄矩阵 = GEMV):
  Q投影: (batch, 1, hidden) @ (hidden, hidden)  
  = (1, 1, 2048) @ (2048, 2048)
  → M=1, N=2048, K=2048
  → 计算: 1 × 2048 × 2048 × 2 = 8.4 MFLOP
  → 但要读 2048 × 2048 × 2 bytes = 8MB 权重!
  → 典型的 memory-bound 场景

  RTX 4060 Ti:
    FP16 TFLOPS: ~22 TFLOPS (Tensor Core)
    HBM Bandwidth: 288 GB/s
    
    Arithmetic Intensity (FLOP/byte):
    Prefill: 4.3G / 8M = 537 → Compute-bound ✓
    Decode:  8.4M / 8M = 1.05 → Memory-bound ✓
    
  这就是 Roofline Model 在 LLM 中的应用!
```

---

## 4. Kernel Fusion 优化

```
为什么 Kernel Fusion 在 LLM 中如此重要?

未融合 (每个操作一个 kernel):
  kernel 1: RMSNorm          → 读 HBM, 写 HBM
  kernel 2: Q = Linear(x)    → 读 HBM, 写 HBM
  kernel 3: K = Linear(x)    → 读 HBM, 写 HBM
  kernel 4: RoPE(Q)          → 读 HBM, 写 HBM
  kernel 5: RoPE(K)          → 读 HBM, 写 HBM
  → 每个 kernel 都要读写 HBM, 大量带宽浪费!

融合后:
  kernel 1: RMSNorm + QKV Linear + RoPE  → 读一次, 写一次
  → 减少 4 次 HBM 读写 → 推理更快!

常见的 fusion pattern:
  ┌─────────────────────────────────────────────────┐
  │ RMSNorm + Linear           → 一个 kernel         │
  │ Linear + SiLU + Mul        → 一个 kernel (SwiGLU) │
  │ Linear + Add (residual)    → 一个 kernel         │
  │ QKV Linear → 一个大 GEMM    → splitQKV           │
  │ FlashAttention = QK+Softmax+AV fused             │
  └─────────────────────────────────────────────────┘
```

---

## 5. Tensor Core 使用分析

```
RTX 4060 Ti (Ada Lovelace / SM89):
  FP16 Tensor Core: 最高 ~22 TFLOPS
  FP32 CUDA Core:   ~11 TFLOPS
  INT8 Tensor Core:  ~44 TOPS

LLaMA 3 FP16 推理中 Tensor Core 的使用:
  ✅ 使用 TC: nn.Linear (GEMM) — 所有权重矩阵乘法
  ✅ 使用 TC: FlashAttention 中的 QK^T 和 PV
  ❌ 不用 TC: RMSNorm (reduction + elementwise)
  ❌ 不用 TC: RoPE (elementwise)
  ❌ 不用 TC: SiLU (elementwise)
  ❌ 不用 TC: Softmax (reduction)
  ❌ 不用 TC: Residual Add (elementwise)

→ 只有 GEMM 相关的操作使用 Tensor Core
→ 其他操作都是普通 CUDA Core + memory bandwidth
→ Decode 阶段: GEMM 太小, Tensor Core 利用率低
```

---

## 6. 参考链接

- [FlashAttention 论文](https://arxiv.org/abs/2205.14135)
- [FlashAttention-2 论文](https://arxiv.org/abs/2307.08691)
- [CUTLASS GitHub](https://github.com/NVIDIA/cutlass) — NVIDIA 的 GEMM 模板库
- [Nsight Compute 文档](https://docs.nvidia.com/nsight-compute/) — CUDA kernel profiling
- [PyTorch Profiler 教程](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)
- [Roofline Model 介绍](https://en.wikipedia.org/wiki/Roofline_model)
- [CUDA C Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)

---

## 📝 下一步

```bash
# 用 PyTorch Profiler 分析实际推理
python3 profile_inference.py

# 追踪每个 CUDA kernel
python3 trace_cuda_ops.py
```
