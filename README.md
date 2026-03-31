# 🦙 LLaMA 3 深度学习指南 — 从 GPU 驱动工程师视角

> 📅 创建日期: 2026-03-23  
> 🎯 目标读者: 熟悉 GPU 体系结构/KMD/UMD/FW/CUDA 算子的工程师  
> 🖥️ 环境: Ubuntu 22.04 | RTX 4060 Ti (8GB) | CUDA 12.4 | PyTorch 2.5.1

---

## 📋 你的环境信息

| 项目 | 值 |
|------|------|
| GPU | NVIDIA GeForce RTX 4060 Ti (8GB VRAM) |
| Driver | 550.127.05 |
| CUDA (Driver) | 12.4 |
| CUDA (Toolkit) | 12.6 |
| PyTorch | 2.5.1+cu121 |
| Python | 3.10.12 |
| RAM | 125GB |
| OS | Ubuntu 22.04.5 LTS |
| ⚠️ 磁盘剩余 | ~25GB (使用小模型优先) |

---

## 🗺️ 学习路线图

下面这张图展示了从环境搭建到高级优化的完整学习路径，以及每个阶段你作为 KMD 工程师已有的知识如何映射：

```
┌─────────────────────────────────────────────────────────────────────┐
│                    LLaMA 3 学习路线图                                 │
│                                                                     │
│  你的已有知识                    学习目标                              │
│  ┌──────────────┐              ┌──────────────┐                     │
│  │ GPU 体系结构  │─────────────▶│ Transformer  │                     │
│  │ KMD/UMD/FW   │              │ 注意力机制    │                     │
│  │ CUDA 算子    │              │ 模型推理      │                     │
│  └──────────────┘              └──────┬───────┘                     │
│                                       │                             │
│  ════════════════════════════════════════════════════════════        │
│                                       │                             │
│  Phase 0: 环境搭建 ──────────────────▶ 00_setup/                    │
│      │    安装依赖, 下载模型, 验证环境                                │
│      ▼                                                              │
│  Phase 1: 模型架构 ──────────────────▶ 01_architecture/             │
│      │    Transformer, RoPE, GQA, RMSNorm                          │
│      ▼                                                              │
│  Phase 2: 软件栈层次 ────────────────▶ 02_software_stack/           │
│      │    Python → PyTorch → cuDNN → CUDA Kernel → GPU HW          │
│      ▼                                                              │
│  Phase 3: Tokenizer ─────────────────▶ 03_tokenizer/               │
│      │    BPE, tiktoken, 文本→Token→ID                              │
│      ▼                                                              │
│  Phase 4: 推理实践 ──────────────────▶ 04_inference/                │
│      │    管线式推理, 手动逐层推理, KV Cache                          │
│      ▼                                                              │
│  Phase 5: CUDA算子映射 ──────────────▶ 05_cuda_kernels/             │
│      │    Profiling, 算子追踪, FlashAttention                       │
│      ▼                                                              │
│  Phase 6: 量化技术 ──────────────────▶ 06_quantization/             │
│      │    INT8/INT4, GPTQ, AWQ, bitsandbytes                       │
│      ▼                                                              │
│  Phase 7: 微调实践 ──────────────────▶ 07_finetuning/               │
│      │    LoRA, QLoRA, PEFT                                         │
│      ▼                                                              │
│  Phase 8: 进阶专题 ──────────────────▶ 08_advanced/                 │
│          KV Cache优化, PagedAttention, vLLM, 自定义CUDA kernel      │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🔗 你已有知识 → LLM 概念映射

作为 KMD 驱动工程师，你的知识和 LLM 世界有很多对应关系：

```
┌─────────────────────────────────────────────────────────────────────┐
│                   知识映射: 你的世界 ↔ LLM 世界                       │
├──────────────────────┬──────────────────────────────────────────────┤
│   你已有的知识         │   LLM 中的对应概念                           │
├──────────────────────┼──────────────────────────────────────────────┤
│ GPU SM/Warp          │ Transformer 并行: 多头注意力各 head 并行计算   │
│ Shared Memory        │ KV Cache: 存储历史 key/value 避免重复计算     │
│ Memory Bandwidth     │ Memory-bound inference: 推理瓶颈在显存带宽   │
│ Kernel Launch        │ 每个 nn.Linear/Attention 都会 launch kernel  │
│ DMA/Ring Buffer      │ KV Cache 的 Paged Attention 类似分页管理     │
│ FW Command Queue     │ CUDA Stream & Event 调度                     │
│ UMD → KMD ioctl      │ PyTorch → CUDA Runtime → Driver 调用链       │
│ Power Management     │ 量化(INT4/INT8)降低功耗和显存占用              │
│ 中断处理              │ CUDA Event/Sync 同步机制                     │
│ MMIO 寄存器           │ GPU 性能计数器 (用于 Profiling)              │
└──────────────────────┴──────────────────────────────────────────────┘
```

---

## 📂 目录结构

```
llama3/
├── README.md                          ← 你正在看的文件
├── 00_setup/
│   ├── setup_env.sh                   # 环境搭建脚本
│   └── verify_env.py                  # 环境验证脚本
├── 01_architecture/
│   ├── architecture_guide.md          # LLaMA3 架构详解(含图)
│   └── explore_model_structure.py     # 交互式模型结构探索
├── 02_software_stack/
│   ├── software_stack_guide.md        # 软件栈层次分析
│   └── trace_call_stack.py            # 调用栈追踪脚本
├── 03_tokenizer/
│   ├── tokenizer_guide.md             # Tokenizer 详解
│   └── tokenizer_explore.py           # Tokenizer 实践
├── 04_inference/
│   ├── inference_guide.md             # 推理流程详解
│   ├── basic_inference.py             # 一键推理(最简用法)
│   └── manual_inference.py            # 手动逐层推理(深度理解)
├── 05_cuda_kernels/
│   ├── cuda_kernels_guide.md          # CUDA 算子映射分析
│   ├── profile_inference.py           # PyTorch Profiler 性能分析
│   └── trace_cuda_ops.py             # CUDA 算子追踪
├── 06_quantization/
│   ├── quantization_guide.md          # 量化技术详解
│   └── quantize_and_infer.py          # 量化推理实践
├── 07_finetuning/
│   ├── finetuning_guide.md            # 微调指南
│   └── lora_finetune.py              # LoRA 微调实践
└── 08_advanced/
    ├── advanced_guide.md              # 进阶主题
    └── kv_cache_analysis.py           # KV Cache 深度分析
```

---

## 🚀 快速开始

```bash
# Step 1: 环境搭建
cd /home/yanxw/llama3/00_setup
bash setup_env.sh

# Step 2: 验证环境
python3 verify_env.py

# Step 3: 按顺序学习每个模块
# 先读 XX_xxx/xxx_guide.md, 再运行对应的 .py 脚本
```

---

## 📚 推荐参考资源

### 官方资源
- [LLaMA 3 官方 GitHub](https://github.com/meta-llama/llama3)
- [Meta LLaMA 3 模型卡](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct)
- [LLaMA 3 论文](https://arxiv.org/abs/2407.21783)
- [Hugging Face Transformers 文档](https://huggingface.co/docs/transformers)

### Transformer 基础
- [Attention Is All You Need (原论文)](https://arxiv.org/abs/1706.03762)
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)
- [Andrej Karpathy: Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY)

### GPU/CUDA 相关 (你会感兴趣的)
- [FlashAttention 论文](https://arxiv.org/abs/2205.14135)
- [FlashAttention-2](https://arxiv.org/abs/2307.08691)
- [PagedAttention (vLLM)](https://arxiv.org/abs/2309.06180)
- [CUDA Mode 讲座系列](https://github.com/cuda-mode/lectures)

### 量化与优化
- [GPTQ 论文](https://arxiv.org/abs/2210.17323)
- [QLoRA 论文](https://arxiv.org/abs/2305.14314)
- [bitsandbytes GitHub](https://github.com/TimDettmers/bitsandbytes)
- [vLLM 项目](https://github.com/vllm-project/vllm)

---

## ⚠️ 注意事项

1. **磁盘空间紧张** (~25GB 剩余): 我们优先使用 LLaMA 3.2-1B-Instruct (~2.5GB)
2. **8GB VRAM 限制**: 8B 模型需要 4-bit 量化才能放入显存
3. **HuggingFace Token**: 部分模型需要申请访问权限, 脚本中有说明
4. **学习建议**: 按 00 → 08 顺序, 先读 guide.md 再跑脚本

---

*Happy Learning! 🚀*
