# 🔬 Phase 8: 进阶专题 — 从 LLM 回到 GPU 硬件

> 🎯 目标: 连接 LLM 和你的 GPU 硬件知识, 探索前沿优化
> ⏱️ 预计学习时间: 2-3 小时
> 📝 配套脚本: `kv_cache_analysis.py`

---

## 1. KV Cache 管理 — 对标你的 BO 管理经验

```
KV Cache 在推理中不断增长, 管理策略和 KMD 的 BO 管理高度类似:

传统方案 (连续内存):
  分配一块连续的大 buffer, 固定最大长度
  ┌──────────────────────────────────────┐
  │ KV Cache: [████████░░░░░░░░░░░░░░░░]│ ← 预分配 max_seq_len
  │           已用     浪费              │
  └──────────────────────────────────────┘
  
  问题: 
  - 预分配太大 → 浪费显存
  - 预分配太小 → 不够用
  - 多个请求长度不同 → 碎片化
  
  类比: 就像固定大小的 BO 分配, 你在 KMD 中一定处理过这个问题!

PagedAttention (vLLM 的方案):
  把 KV Cache 分成固定大小的 "pages" (通常 16 tokens)
  用页表映射 logical → physical
  
  ┌──────────────────────────────────────────────────┐
  │  Logical KV Cache:                                │
  │  Request 1: [Page0] [Page1] [Page2]              │
  │  Request 2: [Page3] [Page4]                      │
  │                                                   │
  │  Physical Pages (GPU Memory):                     │
  │  ┌────┐ ┌────┐ ┌────┐ ┌────┐ ┌────┐ ┌────┐     │
  │  │ P0 │ │ P3 │ │ P1 │ │ P4 │ │ P2 │ │free│     │
  │  └────┘ └────┘ └────┘ └────┘ └────┘ └────┘     │
  │                                                   │
  │  Page Table:                                      │
  │  Req1: [0→P0, 1→P2, 2→P4]                       │
  │  Req2: [0→P1, 1→P3]                              │
  │                                                   │
  │  → 无碎片! 无浪费! 动态分配!                     │
  │  → 完全就是虚拟内存管理! (你在 KMD 中天天做的!)  │
  └──────────────────────────────────────────────────┘
```

---

## 2. vLLM — 高性能 LLM 服务引擎

```
vLLM 是目前最流行的 LLM serving 框架, 融合了多项 GPU 优化:

┌────────────────────────────────────────────────────────────────┐
│  vLLM 架构                                                      │
│                                                                  │
│  ┌────────────────────┐                                         │
│  │  API Server         │  HTTP/gRPC 接口                        │
│  └────────┬───────────┘                                         │
│           │                                                      │
│  ┌────────▼───────────┐                                         │
│  │  Scheduler          │  请求调度, Continuous Batching         │
│  │  (核心调度器)        │  类似 GPU 的 warp scheduler!          │
│  └────────┬───────────┘                                         │
│           │                                                      │
│  ┌────────▼───────────┐                                         │
│  │  PagedAttention     │  分页 KV Cache 管理                    │
│  │  (内存管理)          │  类似你做的 BO/页表管理!              │
│  └────────┬───────────┘                                         │
│           │                                                      │
│  ┌────────▼───────────┐                                         │
│  │  CUDA Kernels       │  FlashAttention + PagedAttn kernel     │
│  │  (计算引擎)          │  自定义 CUDA kernel                    │
│  └────────┬───────────┘                                         │
│           │                                                      │
│  ┌────────▼───────────┐                                         │
│  │  GPU Hardware        │  RTX 4060 Ti                           │
│  └─────────────────────┘                                         │
└────────────────────────────────────────────────────────────────┘

Continuous Batching:
  传统 batching: 等所有请求生成完才处理下一批
  Continuous:    有请求完成就立即插入新请求
  
  类比: 就像 GPU 的 warp 调度 — 有 warp stall 就切换执行其他 warp
```

> 🔗 [vLLM GitHub](https://github.com/vllm-project/vllm)  
> 🔗 [vLLM Paper](https://arxiv.org/abs/2309.06180)

---

## 3. CUDA Graph — 减少 Kernel Launch 开销

```
你在 02 中看到 kernel launch overhead 在 decode 阶段很显著。
CUDA Graph 是解决方案:

普通执行:
  for each token:
    CPU: prepare args → launch kernel 1 → prepare → launch kernel 2 → ...
    GPU: ----[idle]----[compute]----[idle]----[compute]----
    
    CPU-GPU 交互很多次, launch overhead 累积

CUDA Graph:
  Step 1 (录制): 
    执行一次完整的 decode step, 录制所有 kernel
    graph = torch.cuda.CUDAGraph()
    
  Step 2 (回放):
    for each token:
      graph.replay()  ← 一次性提交所有 kernel, 几乎零 overhead
    
    CPU: replay ────────────────────────────────────────
    GPU: [k1][k2][k3][k4][k5]...  连续执行, 无间隔!

类比:
  普通执行 = CPU 逐条发 GPU 命令 (像单条 ioctl)
  CUDA Graph = 预录制整个命令序列, 一次提交 (像 command buffer batch)
  → 你在 UMD/KMD 中一定见过类似的 batched submission!

适用条件:
  ✅ 计算图结构不变 (相同的 kernel 序列)
  ✅ tensor shape 不变 (decode 阶段 batch/seq 固定时)
  ❌ 动态 shape 不行 (prefill 阶段序列长度变化)
```

---

## 4. Speculative Decoding — 投机解码

```
Decode 阶段逐 token 生成, GPU 利用率低。
投机解码的思路: 用小模型猜测, 大模型验证

┌────────────────────────────────────────────────────────────┐
│  Speculative Decoding                                       │
│                                                             │
│  Draft Model (小模型, 如 1B):                               │
│    快速生成 K 个候选 token: [t1, t2, t3, t4]               │
│                                                             │
│  Target Model (大模型, 如 8B):                              │
│    一次性验证所有候选 (并行!):                              │
│    [t1✓, t2✓, t3✗, ...]                                    │
│    → 接受前 2 个, 从 t3 开始重新生成                        │
│                                                             │
│  效果:                                                      │
│    如果命中率 ~70%, 等效速度提升 2-3x                       │
│    因为验证 K 个 token 和验证 1 个一样快 (并行)!           │
│                                                             │
│  类比:                                                      │
│    就像 CPU 的分支预测:                                     │
│    - Draft model = 分支预测器                               │
│    - Target model = 实际执行单元                            │
│    - 命中: 省时间  / 未命中: 回滚, 不影响正确性           │
└────────────────────────────────────────────────────────────┘
```

---

## 5. 自定义 CUDA Kernel 开发方向

作为 GPU 驱动工程师, 你有能力深入到 CUDA kernel 开发:

```
值得探索的方向:

1. 自定义 RMSNorm Kernel:
   - 简单的 reduction + elementwise
   - 好的入门项目!
   - 可以用 Triton 写 (比 raw CUDA 简单)

2. Fused SwiGLU Kernel:
   - gate_proj + up_proj + SiLU + multiply → 一个 kernel
   - 减少 2 次 HBM 读写

3. 量化 GEMM Kernel:
   - INT4 dequant + FP16 GEMM 融合
   - 看 bitsandbytes/CUTLASS 源码

4. PagedAttention Kernel:
   - 支持非连续 KV Cache 的 attention kernel
   - 看 vLLM 源码: csrc/attention/

工具链:
  - NVIDIA Nsight Compute: kernel-level profiling
  - NVIDIA Nsight Systems: system-level tracing
  - Triton: Python → CUDA kernel compiler (推荐入门!)
  - CUTLASS: C++ template GEMM 库
```

> 🔗 [Triton GitHub](https://github.com/triton-lang/triton) — Python CUDA kernel 编程  
> 🔗 [CUTLASS](https://github.com/NVIDIA/cutlass) — NVIDIA GEMM 模板库  
> 🔗 [vLLM CUDA Kernels](https://github.com/vllm-project/vllm/tree/main/csrc)

---

## 6. 推荐的深入学习路径

```
根据你的背景, 推荐以下进阶路线:

路线 A: 系统级优化 (和你的 KMD 经验最相关)
  1. 学习 vLLM 源码 → PagedAttention
  2. 学习 CUDA Graph 在推理中的应用
  3. 学习多 GPU 推理 (Tensor Parallel / Pipeline Parallel)
  4. 学习 NVLink / GPU Direct 通信

路线 B: Kernel 级优化 (利用你的 CUDA 经验)
  1. 用 Triton 写自定义 kernel
  2. 学习 FlashAttention 源码
  3. 学习 CUTLASS GEMM 模板
  4. 开发量化 GEMM kernel

路线 C: 模型级优化 (拓展 AI 知识)
  1. 学习模型蒸馏 (Knowledge Distillation)
  2. 学习模型剪枝 (Pruning)
  3. 学习混合专家模型 (MoE)
  4. 学习多模态模型 (LLaVA / Pixtral)
```

---

## 7. 参考链接

### 系统优化
- [vLLM Paper](https://arxiv.org/abs/2309.06180) — PagedAttention
- [Orca Paper](https://www.usenix.org/conference/osdi22/presentation/yu) — Continuous Batching
- [CUDA Graphs Guide](https://developer.nvidia.com/blog/cuda-graphs/) — NVIDIA 官方
- [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) — NVIDIA 的 LLM 推理引擎

### Kernel 开发
- [Triton Tutorials](https://triton-lang.org/main/getting-started/tutorials/) — Triton 教程
- [FlashAttention Source](https://github.com/Dao-AILab/flash-attention/tree/main/csrc)
- [CUTLASS Examples](https://github.com/NVIDIA/cutlass/tree/main/examples)

### 前沿研究
- [Speculative Decoding](https://arxiv.org/abs/2211.17192)
- [Ring Attention](https://arxiv.org/abs/2310.01889) — 超长序列
- [Mixture of Experts](https://arxiv.org/abs/2401.04088) — DeepSeek MoE

---

## 📝 最后

```bash
python3 kv_cache_analysis.py
```

完成所有 8 个 Phase 后, 你已经具备了:
1. ✅ 理解 LLM (LLaMA 3) 的完整架构
2. ✅ 理解从 Python 到 GPU 硬件的完整软件栈
3. ✅ 能够进行模型推理和基础微调
4. ✅ 能够分析 CUDA kernel 级别的性能
5. ✅ 知道如何连接你的 GPU 驱动知识和 LLM 优化

恭喜! 🎉
