#!/usr/bin/env python3
"""
LoRA / QLoRA 微调实践
============================================================================
目的: 在 RTX 4060 Ti (8GB) 上微调 LLaMA 3, 体验完整的训练流程
      使用 QLoRA (量化 + LoRA) 来适配有限的 GPU 显存
      
用法: python3 lora_finetune.py
注意: 这是一个学习示例, 使用很小的数据集和少量训练步数
============================================================================
"""

import torch
import os
import time
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
from datasets import Dataset


def section(title):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}\n")


def create_sample_dataset(tokenizer):
    """创建一个小的示例数据集 — GPU 架构知识问答"""
    
    # 示例训练数据: GPU 相关的知识 (你的领域!)
    examples = [
        {
            "instruction": "What is a GPU SM (Streaming Multiprocessor)?",
            "response": "A Streaming Multiprocessor (SM) is the fundamental processing unit of an NVIDIA GPU. Each SM contains multiple CUDA cores, Tensor Cores, register files, shared memory, and L1 cache. The SM schedules and executes warps (groups of 32 threads) in a SIMT fashion."
        },
        {
            "instruction": "Explain KMD and UMD in GPU drivers.",
            "response": "KMD (Kernel Mode Driver) runs in kernel space and manages hardware resources: GPU memory allocation, page table management, command submission via MMIO/DMA, and interrupt handling. UMD (User Mode Driver) runs in user space, handles API translation, command buffer building, and communicates with KMD via ioctls."
        },
        {
            "instruction": "What is CUDA Warp and why is it 32 threads?",
            "response": "A CUDA warp is a group of 32 threads that execute instructions in lockstep on an SM. The size of 32 is a hardware design choice that balances execution efficiency, register file utilization, and memory coalescing. Warp divergence occurs when threads in a warp take different branches."
        },
        {
            "instruction": "How does GPU memory hierarchy work?",
            "response": "GPU memory hierarchy from fastest to slowest: Registers (per-thread, ~256KB/SM), Shared Memory/L1 Cache (per-SM, ~128-192KB), L2 Cache (shared, 4-48MB), and Global Memory/HBM (several GB, highest bandwidth but highest latency). Effective use of this hierarchy is key to kernel optimization."
        },
        {
            "instruction": "What are Tensor Cores and how do they differ from CUDA Cores?",
            "response": "Tensor Cores are specialized matrix multiply-accumulate units that compute D = A×B+C for small matrices (e.g., 4x4) in a single clock cycle. Unlike CUDA Cores that do scalar FMA, Tensor Cores handle matrix operations natively, providing 4-8x throughput for FP16/INT8 matrix operations used in deep learning."
        },
        {
            "instruction": "Explain PCIe BAR and GPU MMIO.",
            "response": "PCIe BARs (Base Address Registers) map GPU resources into the CPU's physical address space. BAR0 typically maps GPU registers (MMIO), BAR1 maps framebuffer/VRAM. The CPU accesses GPU hardware by reading/writing to these MMIO regions. The KMD uses MMIO to configure GPU state, submit commands, and handle interrupts."
        },
        {
            "instruction": "What is GPU command submission flow?",
            "response": "Command submission: 1) UMD builds command buffer with GPU instructions, 2) UMD calls ioctl to submit to KMD, 3) KMD validates commands and maps buffers, 4) KMD writes to GPU doorbell/ring buffer via MMIO, 5) GPU command processor fetches and executes commands, 6) GPU raises interrupt on completion, 7) KMD handles interrupt and notifies UMD."
        },
        {
            "instruction": "What is FlashAttention and why is it important?",
            "response": "FlashAttention is an IO-aware attention algorithm that tiles the Q, K, V matrices to compute attention in SRAM (shared memory) without materializing the full NxN attention matrix in HBM. This reduces memory access from O(N²) to O(N), enabling longer sequence lengths and faster inference. It uses online softmax to process tiles incrementally."
        },
    ]
    
    # 格式化为训练数据
    formatted = []
    for ex in examples:
        # 简单的 instruction-following 格式
        text = f"### Instruction:\n{ex['instruction']}\n\n### Response:\n{ex['response']}"
        formatted.append({"text": text})
    
    # 复制数据来增加训练集大小 (实际项目需要更多数据!)
    formatted = formatted * 5  # 40 条
    
    return Dataset.from_list(formatted)


def main():
    print("=" * 70)
    print("  QLoRA 微调 LLaMA 3 — 在 8GB GPU 上训练!")
    print("=" * 70)
    
    if not torch.cuda.is_available():
        print("❌ 需要 GPU!")
        return
    
    device_name = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_mem / 1024**3
    print(f"\n  GPU: {device_name} ({vram:.1f} GB)")
    
    model_id = "meta-llama/Llama-3.2-1B-Instruct"
    fallback_id = "Qwen/Qwen2.5-0.5B-Instruct"
    
    # --------------------------------------------------
    # 1. 加载量化模型
    # --------------------------------------------------
    section("1. 加载 4-bit 量化模型")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        used_model = model_id
    except:
        tokenizer = AutoTokenizer.from_pretrained(fallback_id)
        used_model = fallback_id
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # QLoRA 量化配置
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    
    print(f"  模型: {used_model}")
    print(f"  量化: NF4 + 双重量化")
    
    model = AutoModelForCausalLM.from_pretrained(
        used_model,
        quantization_config=bnb_config,
        device_map="auto",
    )
    
    # 准备模型进行 k-bit 训练
    model = prepare_model_for_kbit_training(model)
    
    print(f"  ✅ 模型加载完成")
    print(f"  显存使用: {torch.cuda.memory_allocated()/1024**3:.2f} GB")
    
    # --------------------------------------------------
    # 2. 配置 LoRA
    # --------------------------------------------------
    section("2. 配置 LoRA 适配器")
    
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,                          # LoRA rank
        lora_alpha=32,                 # 缩放因子
        lora_dropout=0.05,             # Dropout
        target_modules=[               # 给哪些层加 LoRA
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        bias="none",
    )
    
    model = get_peft_model(model, lora_config)
    
    # 打印可训练参数
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    
    print(f"  LoRA 配置:")
    print(f"    rank (r): {lora_config.r}")
    print(f"    alpha: {lora_config.lora_alpha}")
    print(f"    目标层: {lora_config.target_modules}")
    print(f"    dropout: {lora_config.lora_dropout}")
    print()
    print(f"  参数统计:")
    print(f"    总参数: {total_params:,}")
    print(f"    可训练参数: {trainable_params:,}")
    print(f"    可训练占比: {trainable_params/total_params*100:.2f}%")
    print(f"    → 只训练 {trainable_params/total_params*100:.2f}% 的参数!")
    
    # --------------------------------------------------
    # 3. 准备数据集
    # --------------------------------------------------
    section("3. 准备训练数据集")
    
    dataset = create_sample_dataset(tokenizer)
    print(f"  数据集大小: {len(dataset)} 条")
    print(f"  示例数据:")
    print(f"    {dataset[0]['text'][:200]}...")
    
    # Tokenize
    def tokenize_function(examples):
        result = tokenizer(
            examples["text"],
            truncation=True,
            max_length=256,
            padding="max_length",
        )
        result["labels"] = result["input_ids"].copy()
        return result
    
    tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    print(f"  Tokenize 后: {len(tokenized_dataset)} 条, max_length=256")
    
    # --------------------------------------------------
    # 4. 训练!
    # --------------------------------------------------
    section("4. 开始 QLoRA 训练!")
    
    output_dir = "/home/yanxw/llama3/07_finetuning/output"
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        weight_decay=0.01,
        warmup_steps=10,
        logging_steps=5,
        save_steps=50,
        fp16=True,
        optim="paged_adamw_8bit",       # 8-bit 优化器, 省显存
        max_grad_norm=0.3,
        report_to="none",               # 不上传到 wandb
        remove_unused_columns=False,
    )
    
    print(f"  训练参数:")
    print(f"    Epochs: {training_args.num_train_epochs}")
    print(f"    Batch size: {training_args.per_device_train_batch_size}")
    print(f"    Gradient accumulation: {training_args.gradient_accumulation_steps}")
    print(f"    Effective batch: {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")
    print(f"    Learning rate: {training_args.learning_rate}")
    print(f"    优化器: paged_adamw_8bit (8-bit Adam, 省显存)")
    print()
    
    from transformers import Trainer, DataCollatorForLanguageModeling
    
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
    )
    
    print("  🚀 开始训练...")
    print(f"  显存 (训练前): {torch.cuda.memory_allocated()/1024**3:.2f} GB")
    
    start_time = time.perf_counter()
    train_result = trainer.train()
    elapsed = time.perf_counter() - start_time
    
    print(f"\n  ✅ 训练完成!")
    print(f"  训练时间: {elapsed:.1f}s")
    print(f"  训练 loss: {train_result.training_loss:.4f}")
    print(f"  峰值显存: {torch.cuda.max_memory_allocated()/1024**3:.2f} GB")
    
    # --------------------------------------------------
    # 5. 保存 LoRA 适配器
    # --------------------------------------------------
    section("5. 保存 LoRA 适配器")
    
    adapter_dir = os.path.join(output_dir, "lora_adapter")
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    
    # 检查保存的文件大小
    adapter_size = sum(
        os.path.getsize(os.path.join(adapter_dir, f))
        for f in os.listdir(adapter_dir)
        if os.path.isfile(os.path.join(adapter_dir, f))
    ) / 1024**2
    
    print(f"  LoRA 适配器保存到: {adapter_dir}")
    print(f"  适配器大小: {adapter_size:.1f} MB")
    print(f"  (对比完整模型: {total_params * 2 / 1024**3:.1f} GB)")
    print(f"  → 只保存了 {adapter_size / (total_params * 2 / 1024**2) * 100:.2f}% 的数据!")
    
    # --------------------------------------------------
    # 6. 测试微调效果
    # --------------------------------------------------
    section("6. 测试微调效果")
    
    model.eval()
    
    test_prompts = [
        "### Instruction:\nWhat is a GPU warp?\n\n### Response:\n",
        "### Instruction:\nExplain GPU shared memory.\n\n### Response:\n",
        "### Instruction:\nWhat is the role of KMD in GPU?\n\n### Response:\n",
    ]
    
    for prompt in test_prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=100,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # 提取 Response 部分
        if "### Response:" in response:
            answer = response.split("### Response:")[-1].strip()
        else:
            answer = response[len(prompt):].strip()
        
        question = prompt.split("### Instruction:\n")[1].split("\n")[0]
        print(f"  Q: {question}")
        print(f"  A: {answer[:200]}")
        print()
    
    # 清理
    del model, trainer
    torch.cuda.empty_cache()
    
    print("✅ LoRA 微调完成!")
    print()
    print("📝 总结:")
    print(f"  - 使用 QLoRA (4-bit量化 + LoRA) 在 8GB GPU 上训练")
    print(f"  - 只训练了 {trainable_params/total_params*100:.2f}% 的参数")
    print(f"  - 适配器大小仅 {adapter_size:.1f} MB")
    print(f"  - 可以方便地保存/分享/切换不同的 LoRA 适配器")
    print()
    print("📝 下一步: 阅读 08_advanced/advanced_guide.md")


if __name__ == "__main__":
    main()
