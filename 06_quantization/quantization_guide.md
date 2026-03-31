# 📉 Phase 6: 量化技术详解 — 用更少的 bit 跑更大的模型

> 🎯 目标: 理解 LLM 量化技术, 在 8GB 显存上运行更大的模型
> ⏱️ 预计学习时间: 2 小时
> 📝 配套脚本: `quantize_and_infer.py`
> 🔗 你的背景: 对数据精度和 GPU 计算很了解, 量化对你来说很容易理解

---

## 1. 为什么需要量化?

```
问题: RTX 4060 Ti 只有 8GB 显存

LLaMA 3.1-8B 模型大小:
  FP32: 8B × 4 bytes = 32 GB    ← 放不下
  FP16: 8B × 2 bytes = 16 GB    ← 放不下
  INT8: 8B × 1 byte  = 8 GB     ← 勉强放下
  INT4: 8B × 0.5 byte = 4 GB    ← 轻松放下!

量化 = 用更低精度的数据类型存储权重
  FP16 (半精度):    sign(1) + exp(5) + mantissa(10) = 16 bits
  INT8 (8位整数):   [-128, 127] = 8 bits  → 2x 压缩
  INT4 (4位整数):   [-8, 7] = 4 bits      → 4x 压缩
  NF4 (NormalFloat4): QLoRA 用的格式        → 4x 压缩, 更好的分布

类比你的领域:
  就像 GPU 纹理压缩 (ASTC/BCn):
  - 原始数据太大放不进显存
  - 压缩后质量略有下降但可接受
  - 硬件支持的格式可以直接计算 (INT8 Tensor Core)
```

---

## 2. 量化方法总览

```
┌─────────────────────────────────────────────────────────────────────┐
│                     LLM 量化方法                                     │
│                                                                     │
│  按时机分:                                                           │
│  ┌─────────────────────┐  ┌─────────────────────┐                   │
│  │ PTQ (训练后量化)      │  │ QAT (训练时量化)     │                   │
│  │ Post-Training Quant  │  │ Quant-Aware Training│                   │
│  │                      │  │                      │                   │
│  │ 不需要重新训练       │  │ 训练时模拟量化误差   │                   │
│  │ 快速, 方便           │  │ 精度更好, 但成本高   │                   │
│  │                      │  │                      │                   │
│  │ 代表: GPTQ, AWQ      │  │ 代表: LLM-QAT       │                   │
│  │       bitsandbytes   │  │                      │                   │
│  └─────────────────────┘  └─────────────────────┘                   │
│                                                                     │
│  按粒度分:                                                           │
│  ┌─────────────────────────────────────────────────┐                │
│  │ Per-tensor: 整个 tensor 一个 scale/zero_point   │                │
│  │ Per-channel: 每个输出通道一组参数               │                │
│  │ Per-group:  每 g 个元素一组 (g=128 常见)        │ ← 最常用       │
│  │ Per-token:  推理时动态量化                       │                │
│  └─────────────────────────────────────────────────┘                │
│                                                                     │
│  量化公式:                                                           │
│  对称量化: x_q = round(x / scale)                                   │
│  反量化:   x ≈ x_q × scale                                         │
│                                                                     │
│  非对称量化: x_q = round(x / scale) + zero_point                    │
│  反量化:   x ≈ (x_q - zero_point) × scale                          │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 3. bitsandbytes (NF4 量化) — 最方便

```
bitsandbytes 是最简单的量化方案, Hugging Face 原生支持:

# 一行代码 4-bit 量化加载 8B 模型!
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B-Instruct",
    load_in_4bit=True,                    # ← 4-bit 量化
    bnb_4bit_compute_dtype=torch.float16, # ← 计算时用 FP16
    bnb_4bit_quant_type="nf4",            # ← NormalFloat4
    bnb_4bit_use_double_quant=True,       # ← 双重量化 (更省)
)

NF4 (NormalFloat4) 的特殊之处:
  普通 INT4: 均匀分布在 [-8, 7]
  NF4: 分布匹配正态分布的分位数
  → 因为权重近似正态分布, NF4 的量化误差更小!

显存对比:
  FP16:   8B × 2 bytes = 16 GB
  NF4:    8B × 0.5 bytes + metadata ≈ 5 GB
  NF4+DQ: 8B × 0.5 bytes + 压缩metadata ≈ 4.5 GB ← 你的 8GB 卡能跑!
```

---

## 4. GPTQ (更高效的 PTQ)

```
GPTQ 使用校准数据做更精确的量化:

原理:
  1. 准备一小批校准数据 (128 条文本)
  2. 逐层量化:
     for each layer:
       - 用校准数据跑一次前向传播
       - 找到使输出误差最小的量化参数
       - 使用 Hessian 信息做最优量化
  3. 结果: 预量化的模型文件, 推理时直接加载

优势:
  - 量化质量比 naive 方法好
  - 推理速度快 (权重已经是 INT4)
  - 支持 GPU INT4 矩阵乘 (cuBLAS INT4)

工具:
  - auto-gptq: Python 库
  - 预量化模型: TheBloke 在 HuggingFace 上有很多

代码:
  from transformers import AutoModelForCausalLM
  model = AutoModelForCausalLM.from_pretrained(
      "TheBloke/Llama-3-8B-GPTQ",
      device_map="auto",
  )
```

---

## 5. 量化对精度的影响

```
┌────────────────────────────────────────────────────────────────┐
│  精度 vs 性能 trade-off                                         │
│                                                                 │
│  精度  ████████████████████████████ FP32 (基准)                │
│  (PPL) ███████████████████████████░ FP16 (-0.1%)               │
│        ██████████████████████████░░ INT8 (-0.5%)               │
│        ████████████████████████░░░░ INT4-GPTQ (-1-2%)          │
│        ███████████████████████░░░░░ INT4-RTN (-2-5%)           │
│                                                                 │
│  速度  ████░░░░░░░░░░░░░░░░░░░░░░ FP32 (基准)                 │
│  (tok/ ████████░░░░░░░░░░░░░░░░░░ FP16 (2x)                   │
│   sec) ████████████░░░░░░░░░░░░░░ INT8 (2-3x)                 │
│        ████████████████░░░░░░░░░░ INT4 (3-4x)                 │
│                                                                 │
│  显存  ████████████████████████████ FP32 (32GB for 8B)         │
│  使用  ████████████████░░░░░░░░░░░ FP16 (16GB)                │
│        ████████░░░░░░░░░░░░░░░░░░ INT8 (8GB)                  │
│        ████░░░░░░░░░░░░░░░░░░░░░░ INT4 (4-5GB)               │
│                                                                 │
└────────────────────────────────────────────────────────────────┘
```

---

## 6. GPU 硬件视角的量化

```
RTX 4060 Ti (Ada Lovelace / SM89) 的量化支持:

┌──────────────┬──────────────┬──────────────────────────────────┐
│ 数据类型      │ Tensor Core  │ 说明                             │
├──────────────┼──────────────┼──────────────────────────────────┤
│ FP32         │ ❌           │ CUDA Core 计算                   │
│ TF32         │ ✅           │ 自动启用, 19bit 精度              │
│ FP16         │ ✅           │ 主流推理精度                      │
│ BF16         │ ✅           │ 训练常用                          │
│ INT8         │ ✅           │ cublasLtMatmul, 2x 吞吐          │
│ FP8 (E4M3)  │ ✅           │ Ada 新增, 最高效                  │
│ INT4         │ 部分          │ 通过 CUTLASS/bitsandbytes 支持    │
└──────────────┴──────────────┴──────────────────────────────────┘

INT4 推理的实际计算流程:
  权重存储: INT4 (省显存)
  计算时:   INT4 权重 → dequant → FP16 → GEMM (Tensor Core)
  
  这个 dequant 步骤:
  - bitsandbytes: 在 GEMM kernel 里 fused 做
  - GPTQ: 单独的 dequant kernel + FP16 GEMM
  - CUTLASS: 可以做 INT4 到 FP16 的 mixed-precision GEMM
```

---

## 7. 参考链接

- [bitsandbytes GitHub](https://github.com/TimDettmers/bitsandbytes)
- [GPTQ 论文](https://arxiv.org/abs/2210.17323)
- [AWQ 论文](https://arxiv.org/abs/2306.00978)
- [QLoRA 论文](https://arxiv.org/abs/2305.14314)
- [LLM.int8() 论文](https://arxiv.org/abs/2208.07339) — INT8 量化
- [NVIDIA INT4 支持](https://developer.nvidia.com/blog/accelerating-inference-with-nvidia-tensorrt/)
- [Hugging Face 量化文档](https://huggingface.co/docs/transformers/main/en/quantization)

---

## 📝 下一步

```bash
python3 quantize_and_infer.py
```
