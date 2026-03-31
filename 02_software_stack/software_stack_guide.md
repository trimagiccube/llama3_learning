# 🏗️ Phase 2: LLM 软件栈层次分析 — 从 Python 到 GPU 寄存器

> 🎯 目标: 理解一次 LLM 推理调用如何从 Python 一路穿透到 GPU 硬件
> ⏱️ 预计学习时间: 2-3 小时
> 📝 配套脚本: `trace_call_stack.py`
> 🔗 你的背景: KMD/UMD/FW 工程师, 对底层很熟悉, 这里帮你建立和上层的连接

---

## 1. 全景图: 从 `model.generate()` 到 GPU 执行

这张图展示了一次 LLM 推理的完整调用链。**左侧**是你已经熟悉的部分, **右侧**是你需要学习的部分:

```
┌─────────────────────────────────────────────────────────────────────────┐
│                                                                         │
│  你需要学习的                                你已经熟悉的                  │
│  ─────────────                              ────────────                 │
│                                                                         │
│  ┌──────────────────────┐                                               │
│  │ Application Layer     │  model.generate("Hello")                     │
│  │ (Python 用户代码)     │  ← 你写的推理脚本                              │
│  └──────────┬───────────┘                                               │
│             │ 调用                                                       │
│  ┌──────────▼───────────┐                                               │
│  │ Hugging Face          │  AutoModelForCausalLM                        │
│  │ Transformers          │  ← 模型加载/tokenize/generate 循环            │
│  └──────────┬───────────┘                                               │
│             │ 调用                                                       │
│  ┌──────────▼───────────┐                                               │
│  │ PyTorch (torch)       │  nn.Linear, F.scaled_dot_product_attention   │
│  │ Python Frontend       │  ← 动态计算图 / Eager Mode                    │
│  └──────────┬───────────┘                                               │
│             │ dispatch                                                   │
│  ┌──────────▼───────────┐                                               │
│  │ PyTorch C++ Backend   │  ATen (tensor 库) / torch::autograd           │
│  │ (libtorch)            │  ← 算子调度 / 内存管理                         │
│  └──────────┬───────────┘                                               │
│             │ 调用                                                       │
│  ┌──────────▼───────────┐                                               │
│  │ cuBLAS / cuDNN /      │  GEMM 用 cuBLAS                              │
│  │ FlashAttention /      │  Attention 用 FlashAttention                  │
│  │ CUTLASS              │  ← 高性能 CUDA 库                              │
│  └──────────┬───────────┘                                               │
│             │ launch kernel                                              │
│  ╔══════════▼═══════════╗ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ┐              │
│  ║ CUDA Runtime API     ║  cudaLaunchKernel()                            │
│  ║                      ║  cudaMalloc() / cudaMemcpy()   │              │
│  ╚══════════╤═══════════╝                                               │
│             │ ioctl                                       │              │
│  ╔══════════▼═══════════╗                                               │
│  ║ CUDA Driver (UMD)    ║  命令打包 → Push Buffer         │  ← 你熟悉!  │
│  ║ libcuda.so           ║  GPU 上下文管理                                │
│  ╚══════════╤═══════════╝                                │              │
│             │ ioctl (到 KMD)                                             │
│  ╔══════════▼═══════════╗                                │              │
│  ║ Kernel Mode Driver   ║  GPU 内存管理 (BO/VA)                         │
│  ║ (nvidia.ko / KMD)    ║  命令提交 / 中断处理            │  ← 你的工作! │
│  ╚══════════╤═══════════╝                                               │
│             │ MMIO / DMA                                  │              │
│  ╔══════════▼═══════════╗                                               │
│  ║ GPU Hardware          ║  SM / Warp / CUDA Core         │              │
│  ║ (RTX 4060 Ti)        ║  L1/L2 Cache / HBM                           │
│  ╚══════════════════════╝ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ┘              │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 2. 每层详解

### Layer 1: Application (Python 用户代码)

```python
# 这是你写的代码, 最上层
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-1B-Instruct")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B-Instruct")

# 这一行调用触发了整个调用链!
output = model.generate(
    tokenizer("Hello", return_tensors="pt").input_ids.cuda(),
    max_new_tokens=50
)
```

### Layer 2: Hugging Face Transformers

```
model.generate() 做了什么?

generate()
  ├─ 准备输入 (padding, attention_mask)
  ├─ 选择生成策略 (greedy / sampling / beam search)
  └─ 循环生成:
      while not done:
          ├─ model.forward(input_ids, past_key_values)  ← 一次前向传播
          │   ├─ embed_tokens(input_ids)
          │   ├─ for layer in self.layers:
          │   │   ├─ layer.self_attn(hidden_states, kv_cache)
          │   │   └─ layer.mlp(hidden_states)
          │   └─ lm_head(hidden_states)  → logits
          ├─ next_token = sample(logits)  ← 从概率分布采样
          └─ 更新 KV Cache, 追加 token
```

> 📁 源码位置: `transformers/models/llama/modeling_llama.py`  
> 🔗 [GitHub 源码](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py)

### Layer 3: PyTorch Frontend

```
Transformers 调用 PyTorch 的操作:

nn.Linear(x)                    → torch.mm(x, weight.T)
F.scaled_dot_product_attention() → FlashAttention / Math fallback
F.silu(x)                       → x * torch.sigmoid(x)
torch.rsqrt(mean)               → RMSNorm 的核心计算
```

### Layer 4: PyTorch C++ Backend (ATen)

```
torch.mm(a, b) 在 C++ 层的调度:

torch.mm()
  → at::mm()                          # ATen C++ 接口
    → at::native::mm()                # native 实现
      → at::cuda::blas::gemm()        # CUDA BLAS wrapper
        → cublasSgemm() / cublasHgemm() # cuBLAS 调用!
```

> 📁 PyTorch 源码: `aten/src/ATen/native/cuda/Blas.cpp`  
> 🔗 [PyTorch ATen 源码](https://github.com/pytorch/pytorch/tree/main/aten/src/ATen/native/cuda)

### Layer 5: cuBLAS / cuDNN / FlashAttention

```
┌──────────────────────────────────────────────────────┐
│  LLaMA 3 推理中使用的主要 CUDA 库:                      │
│                                                       │
│  cuBLAS:                                              │
│  ├─ 所有 nn.Linear → GEMM (矩阵乘法)                  │
│  ├─ FP16: cublasHgemm()                              │
│  └─ INT8: cublasLtMatmul()                           │
│                                                       │
│  FlashAttention:                                      │
│  ├─ Self-Attention 的融合实现                          │
│  ├─ 将 QK^T, Softmax, Score×V 融合到一个 kernel       │
│  ├─ 使用 tiling 避免 O(N²) 的 attention matrix        │
│  └─ 大幅减少 HBM 访问 (你理解的 memory bandwidth!)     │
│                                                       │
│  自定义 CUDA Kernels:                                  │
│  ├─ RMSNorm kernel                                    │
│  ├─ RoPE kernel                                       │
│  ├─ SiLU + element-wise multiply (fused)              │
│  └─ Embedding lookup                                  │
└──────────────────────────────────────────────────────┘
```

### Layer 6-8: CUDA Runtime → UMD → KMD → GPU (你的领域!)

```
以一个 GEMM kernel launch 为例:

cuBLAS: cublasHgemm(handle, ...)
  │
  ├─ CUDA Runtime: cudaLaunchKernel(kernel_func, grid, block, args, ...)
  │     │
  │     ├─ 分配 shared memory
  │     ├─ 设置 grid/block 维度
  │     └─ 提交到 CUDA Stream
  │
  ├─ CUDA Driver (UMD - libcuda.so):
  │     │
  │     ├─ 将 kernel 参数打包到 Push Buffer / Command Buffer
  │     ├─ 设置 GPU 虚拟地址映射
  │     ├─ ioctl(fd, DRM_IOCTL_NVIDIA_..., &cmd)  ← 你太熟悉了!
  │     └─ 提交命令到 GPU Channel
  │
  ├─ KMD (nvidia.ko / 你的 KMD):
  │     │
  │     ├─ 验证命令合法性
  │     ├─ 管理 GPU BO (Buffer Object) / 页表
  │     ├─ 写 GPU doorbell / MMIO 通知 GPU 有新命令
  │     └─ 中断处理: GPU 完成后通知 CPU
  │
  └─ GPU Hardware:
        │
        ├─ Command Processor 读取命令
        ├─ Warp Scheduler 分配 SM
        ├─ CUDA Core 执行 FMA (Fused Multiply-Add)
        ├─ Tensor Core 执行矩阵乘 (如果是 FP16/INT8)
        └─ 结果写回 L2 Cache → HBM
```

---

## 3. 数据流追踪: 一个 token 的旅程

```
"Hello" 这个词从输入到输出的完整数据流:

CPU (Host Memory)                    GPU (Device Memory / HBM)
─────────────────                    ─────────────────────────

"Hello"
    │
    ▼
tokenizer.encode()
→ [15339]  (token ID)
    │
    ▼
input_ids tensor (CPU)
    │ ──── cudaMemcpyH2D ──── → input_ids tensor (GPU)
                                    │
                                    ▼
                              embed_tokens: LUT[15339]
                              → [0.12, -0.34, ...] (dim=2048)
                                    │
                                    ▼ (全在 GPU 上)
                              ┌─ RMSNorm (element-wise kernel)
                              ├─ Q,K,V Projection (cuBLAS GEMM)
                              ├─ RoPE (element-wise kernel)
                              ├─ FlashAttention (fused kernel)
                              ├─ Output Projection (cuBLAS GEMM)
                              ├─ Residual Add (element-wise kernel)
                              ├─ RMSNorm (element-wise kernel)
                              ├─ Gate+Up Projection (cuBLAS GEMM ×2)
                              ├─ SiLU + Multiply (fused kernel)
                              ├─ Down Projection (cuBLAS GEMM)
                              └─ Residual Add (element-wise kernel)
                                    │
                                    │ × 16 layers (1B model)
                                    ▼
                              Final RMSNorm
                                    │
                                    ▼
                              LM Head (cuBLAS GEMM)
                              → logits [128256] (vocab size)
                                    │
    ◄ ──── cudaMemcpyD2H ──── ─────┘
    │
    ▼
logits tensor (CPU)
    │
    ▼
torch.argmax() or sample()
→ next_token_id = 2983
    │
    ▼
tokenizer.decode()
→ "World"
```

---

## 4. 内存管理对比: KMD ↔ LLM

你做 KMD 时管理 GPU 内存, LLM 推理中的内存管理和你的经验高度相关:

```
┌─────────────────────┬─────────────────────────────────────────┐
│ KMD 概念             │ LLM 推理中的对应                         │
├─────────────────────┼─────────────────────────────────────────┤
│ Buffer Object (BO)  │ PyTorch Tensor (底层就是 cudaMalloc)     │
│ GPU Virtual Address │ CUDA Unified Virtual Addressing          │
│ 页表映射             │ cudaMalloc → BO → 页表 → 物理显存       │
│ 显存碎片             │ KV Cache 增长导致碎片 → PagedAttention  │
│ OOM (Out of Memory) │ 模型太大/batch太大 → torch.cuda.OOM      │
│ DMA 传输            │ cudaMemcpy (H2D / D2H)                  │
│ Pinned Memory       │ torch.cuda.pin_memory() → 加速传输       │
│ Memory Pool         │ PyTorch CUDA Caching Allocator           │
└─────────────────────┴─────────────────────────────────────────┘
```

---

## 5. PyTorch CUDA 内存分配器

```
PyTorch 的 CUDA 内存管理 (你理解底层, 这里讲上层):

┌─────────────────────────────────────────────────────────┐
│  PyTorch CUDA Caching Allocator                          │
│                                                          │
│  torch.cuda.memory_allocated()  ← 应用实际使用的显存     │
│  torch.cuda.memory_reserved()   ← PyTorch 缓存池总大小   │
│                                                          │
│  ┌──────────────────────────────────┐                    │
│  │  Small Pool  (≤1MB blocks)       │                    │
│  │  ┌───┐ ┌───┐ ┌───┐ ┌───┐       │                    │
│  │  │512│ │1K │ │4K │ │1M │       │                    │
│  │  │ B │ │   │ │   │ │   │       │                    │
│  │  └───┘ └───┘ └───┘ └───┘       │                    │
│  └──────────────────────────────────┘                    │
│  ┌──────────────────────────────────┐                    │
│  │  Large Pool  (>1MB blocks)       │                    │
│  │  ┌────────┐ ┌────────┐          │                    │
│  │  │ 2MB    │ │ 20MB   │ ...      │                    │
│  │  └────────┘ └────────┘          │                    │
│  └──────────────────────────────────┘                    │
│                                                          │
│  策略: 只 cudaMalloc 不 cudaFree (除非OOM)              │
│  原因: cudaMalloc/cudaFree 很慢(要走KMD ioctl)          │
│  → 这就是为什么 memory_reserved > memory_allocated       │
└─────────────────────────────────────────────────────────┘
```

---

## 6. 关键性能瓶颈分析

```
LLM 推理的两个阶段和性能特征:

┌──────────────────────────────────────────────────────┐
│  Prefill 阶段 (处理完整 prompt)                        │
│                                                       │
│  特征: 大 batch, 长序列, 大矩阵                        │
│  瓶颈: Compute-bound (GPU 算力)                       │
│  关键 kernel: GEMM (cuBLAS)                           │
│  利用率: GPU SM 高, Tensor Core 高                    │
│                                                       │
│  类比: 就像 GPU 做图形渲染时的大 draw call             │
│        一次处理大量数据, 计算密集                       │
└──────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────┐
│  Decode 阶段 (逐 token 生成)                           │
│                                                       │
│  特征: batch=1, 每次只处理 1 个 token                  │
│  瓶颈: Memory-bound (显存带宽)                         │
│  关键操作: 读取所有权重 + KV Cache                     │
│  利用率: GPU SM 低, 大部分时间在等内存                  │
│                                                       │
│  类比: 就像 GPU 做光线追踪时的 incoherent 访存         │
│        每次只用一小部分数据, 但要读大量内存             │
│                                                       │
│  重要公式:                                             │
│  Decode 延迟 ≈ 模型大小(bytes) / 显存带宽(GB/s)       │
│  RTX 4060 Ti: 288 GB/s bandwidth                     │
│  1B FP16 模型: ~2.5GB → 每 token ~8.7ms              │
│  8B FP16 模型: ~16GB → 超过显存! 需要量化             │
└──────────────────────────────────────────────────────┘
```

---

## 7. 参考链接

- [PyTorch Internals](http://blog.ezyang.com/2019/05/pytorch-internals/) — PyTorch 内部实现详解
- [PyTorch CUDA Caching Allocator](https://pytorch.org/docs/stable/notes/cuda.html#memory-management) — 内存分配器文档
- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/) — CUDA 编程指南
- [cuBLAS Documentation](https://docs.nvidia.com/cuda/cublas/) — cuBLAS 文档
- [FlashAttention GitHub](https://github.com/Dao-AILab/flash-attention) — FlashAttention 源码
- [Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/) — 推理计算量分析

---

## 📝 下一步

运行配套脚本来实际追踪调用链:
```bash
python3 trace_call_stack.py
```
然后进入 `03_tokenizer/` 学习 Tokenizer。
