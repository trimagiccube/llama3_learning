#!/usr/bin/env python3
"""
LLaMA 3 基础推理 — 最简用法
============================================================================
目的: 最简单的方式运行 LLaMA 3, 先跑起来再说
用法: python3 basic_inference.py
============================================================================
"""

import torch
import time
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    print("=" * 60)
    print("  LLaMA 3 基础推理")
    print("=" * 60)
    
    # --------------------------------------------------
    # 1. 加载模型和 Tokenizer
    # --------------------------------------------------
    model_id = "meta-llama/Llama-3.2-1B-Instruct"
    fallback_id = "Qwen/Qwen2.5-0.5B-Instruct"
    
    print("\n[1] 加载模型...")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,  # FP16 推理, 省一半显存
            device_map="auto",          # 自动放到 GPU
        )
        used_model = model_id
    except Exception as e:
        print(f"  ⚠️  {model_id} 加载失败: {e}")
        print(f"  使用替代模型: {fallback_id}")
        tokenizer = AutoTokenizer.from_pretrained(fallback_id)
        model = AutoModelForCausalLM.from_pretrained(
            fallback_id,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        used_model = fallback_id
    
    model.eval()
    print(f"  ✅ 模型已加载: {used_model}")
    print(f"  设备: {next(model.parameters()).device}")
    
    if torch.cuda.is_available():
        print(f"  GPU 显存使用: {torch.cuda.memory_allocated()/1024**3:.2f} GB")
    
    # --------------------------------------------------
    # 2. 简单文本生成 (补全模式)
    # --------------------------------------------------
    print("\n[2] 文本补全模式")
    print("-" * 40)
    
    prompts = [
        "The GPU architecture consists of",
        "In deep learning, a transformer model",
        "CUDA kernels are executed on",
    ]
    
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        start = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=50,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
            )
        elapsed = time.perf_counter() - start
        
        generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
        num_new_tokens = outputs.shape[1] - inputs['input_ids'].shape[1]
        
        print(f"\n  Prompt: '{prompt}'")
        print(f"  输出: {generated}")
        print(f"  生成 {num_new_tokens} tokens, 耗时 {elapsed:.2f}s, "
              f"速度 {num_new_tokens/elapsed:.1f} tokens/s")
    
    # --------------------------------------------------
    # 3. 对话模式 (Chat)
    # --------------------------------------------------
    print(f"\n\n[3] 对话模式 (Chat)")
    print("-" * 40)
    
    conversations = [
        [
            {"role": "system", "content": "You are a helpful assistant who explains things simply."},
            {"role": "user", "content": "What is a GPU and why is it important for AI?"},
        ],
        [
            {"role": "system", "content": "You are a computer architecture expert."},
            {"role": "user", "content": "Explain the difference between CUDA cores and Tensor cores in one paragraph."},
        ],
    ]
    
    for messages in conversations:
        try:
            inputs = tokenizer.apply_chat_template(
                messages, 
                return_tensors="pt",
                add_generation_prompt=True,
            ).to(model.device)
        except Exception:
            # Fallback if chat template not available
            text = "\n".join(f"[{m['role']}]: {m['content']}" for m in messages) + "\n[assistant]: "
            inputs = tokenizer(text, return_tensors="pt")['input_ids'].to(model.device)
        
        start = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(
                inputs,
                max_new_tokens=150,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
            )
        elapsed = time.perf_counter() - start
        
        response = tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True)
        num_new_tokens = outputs.shape[1] - inputs.shape[1]
        
        print(f"\n  问: {messages[-1]['content']}")
        print(f"  答: {response[:300]}")
        print(f"  [{num_new_tokens} tokens, {elapsed:.2f}s, {num_new_tokens/elapsed:.1f} tok/s]")
    
    # --------------------------------------------------
    # 4. 性能基准测试
    # --------------------------------------------------
    print(f"\n\n[4] 性能基准测试")
    print("-" * 40)
    
    test_prompt = "Once upon a time"
    inputs = tokenizer(test_prompt, return_tensors="pt").to(model.device)
    
    # 预热
    with torch.no_grad():
        _ = model.generate(**inputs, max_new_tokens=10)
    torch.cuda.synchronize()
    
    # 测试不同生成长度
    for max_tokens in [10, 50, 100, 200]:
        torch.cuda.reset_peak_memory_stats()
        
        start = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,  # greedy for consistent results
            )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        
        actual_new = outputs.shape[1] - inputs['input_ids'].shape[1]
        peak_mem = torch.cuda.max_memory_allocated() / 1024**3
        
        print(f"  生成 {actual_new:>3} tokens: {elapsed:.3f}s "
              f"({actual_new/elapsed:.1f} tok/s) "
              f"峰值显存: {peak_mem:.2f} GB")
    
    # 清理
    del model
    torch.cuda.empty_cache()
    
    print()
    print("✅ 基础推理完成!")
    print("📝 下一步: python3 manual_inference.py (深入理解每一步)")


if __name__ == "__main__":
    main()
