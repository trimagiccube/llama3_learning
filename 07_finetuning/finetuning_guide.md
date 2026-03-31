# 🔧 Phase 7: LoRA 微调实践

> 🎯 目标: 用 LoRA 在你的 GPU 上微调 LLaMA 3
> ⏱️ 预计学习时间: 2-3 小时
> 📝 配套脚本: `lora_finetune.py`
> ⚠️ 磁盘空间有限, 本示例使用小数据集和小模型

---

## 1. 为什么需要微调?

```
预训练模型 (base model):
  - 在互联网规模数据上训练, 通用知识丰富
  - 但不了解你的特定领域/任务/风格

微调 (Fine-tuning):
  - 在特定数据上继续训练
  - 让模型学习特定任务 (代码补全、客服、翻译等)

类比你的领域:
  预训练 = GPU 的通用 firmware
  微调   = 针对特定 workload 的 firmware 优化
```

---

## 2. 全量微调 vs LoRA

```
全量微调 (Full Fine-tuning):
  - 更新模型所有参数
  - LLaMA 3-8B: 需要 ~80GB 显存 (梯度+优化器)
  - ❌ 你的 8GB GPU 完全不可能

LoRA (Low-Rank Adaptation):
  - 只训练很小的"适配器"参数
  - 冻结原始权重, 只更新 ∆W = A × B
  
  ┌─────────────────────────────────────────────────────┐
  │                                                     │
  │  原始权重 W (frozen):  [2048 × 2048] = 4M 参数      │
  │                                                     │
  │  LoRA 适配器:                                       │
  │    A: [2048 × r]  +  B: [r × 2048]                 │
  │    其中 r = 16 (rank, 通常 8~64)                    │
  │                                                     │
  │    LoRA 参数: 2048×16 + 16×2048 = 65K 参数          │
  │    压缩比: 65K / 4M = 1.6%                          │
  │                                                     │
  │  前向传播:                                           │
  │    y = W × x + (A × B) × x × α/r                   │
  │        ↑固定    ↑可训练      ↑缩放因子              │
  │                                                     │
  │  训练时:                                             │
  │    只需要 A 和 B 的梯度 → 显存大幅减少!            │
  │                                                     │
  └─────────────────────────────────────────────────────┘

  显存对比 (LLaMA 3.2-1B):
    全量微调: ~10 GB (权重+梯度+优化器)
    LoRA:     ~3 GB  
    QLoRA:    ~2 GB  (量化+LoRA) ← 你的 GPU 能跑!
```

---

## 3. QLoRA — 量化 + LoRA

```
QLoRA = 4bit 量化的模型 + LoRA 适配器

┌──────────────────────────────────────────────────────────────┐
│  QLoRA 工作原理:                                              │
│                                                               │
│  1. 模型权重 W: NF4 量化 (4-bit, 冻结)                       │
│  2. LoRA 适配器 A, B: FP16/BF16 (可训练)                     │
│  3. 计算时:                                                   │
│     W_fp16 = dequant(W_nf4)           ← NF4→FP16 反量化      │
│     output = W_fp16 @ x + (A @ B) @ x ← 正常计算+LoRA       │
│  4. 反向传播:                                                 │
│     只计算 A, B 的梯度                 ← 不需要 W 的梯度!    │
│                                                               │
│  显存分析:                                                     │
│  ┌──────────────────────────────────────┐                     │
│  │ 模型权重 (NF4):      ~0.6 GB (1B)   │ ← 4x 压缩          │
│  │ LoRA 参数 (FP16):    ~0.02 GB        │ ← 很小             │
│  │ 优化器状态:           ~0.04 GB        │ ← 只针对 LoRA 参数 │
│  │ 梯度:                ~0.02 GB        │ ← 只针对 LoRA 参数 │
│  │ 激活值缓存:          ~1-2 GB         │ ← 取决于 batch     │
│  │ 总计:                ~2 GB           │ ← 8GB 卡轻松!     │
│  └──────────────────────────────────────┘                     │
└──────────────────────────────────────────────────────────────┘
```

---

## 4. LoRA 应用到哪些层?

```
LLaMA 3 中通常给这些层加 LoRA:

Transformer Block:
  Self-Attention:
    ✅ q_proj (W_Q)  ← 通常加 LoRA
    ✅ k_proj (W_K)  ← 通常加 LoRA  
    ✅ v_proj (W_V)  ← 通常加 LoRA
    ✅ o_proj (W_O)  ← 通常加 LoRA
  
  FFN:
    ⚡ gate_proj      ← 可选 (加了效果更好, 但更费显存)
    ⚡ up_proj        ← 可选
    ⚡ down_proj      ← 可选
  
  Normalization:
    ❌ RMSNorm        ← 不加 (参数太少, LoRA 没意义)
  
  其他:
    ❌ embed_tokens   ← 通常不加
    ❌ lm_head        ← 通常不加

推荐配置:
  - 基础: target_modules = ["q_proj", "v_proj"]         (最少参数)
  - 标准: target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"] 
  - 完整: 所有 Linear 层
```

---

## 5. 参考链接

- [LoRA 论文](https://arxiv.org/abs/2106.09685)
- [QLoRA 论文](https://arxiv.org/abs/2305.14314)
- [PEFT GitHub](https://github.com/huggingface/peft) — Hugging Face 的 LoRA 实现
- [Hugging Face PEFT 文档](https://huggingface.co/docs/peft)
- [Hugging Face TRL](https://huggingface.co/docs/trl) — 训练框架

---

## 📝 下一步

```bash
python3 lora_finetune.py
```
