#!/usr/bin/env python3
"""
量化推理实践 — 用 INT4 在 8GB 显存上跑大模型
============================================================================
目的: 实际体验量化, 对比 FP16 和 INT4 的速度/显存/质量
用法: python3 quantize_and_infer.py
============================================================================
"""

import torch
import time
import gc
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def section(title):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}\n")


def get_gpu_mem():
    """获取 GPU 显存使用"""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024**3
    return 0


def cleanup():
    """清理 GPU 显存"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def benchmark_model(model, tokenizer, label, num_runs=3):
    """基准测试一个模型"""
    device = next(model.parameters()).device
    prompt = "Explain the architecture of a modern GPU in three sentences."
    
    try:
        inputs = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            return_tensors="pt",
            add_generation_prompt=True,
        ).to(device)
    except:
        inputs = tokenizer(prompt, return_tensors="pt")['input_ids'].to(device)
    
    max_new_tokens = 100
    
    # 预热
    with torch.no_grad():
        _ = model.generate(inputs, max_new_tokens=10, do_sample=False)
    torch.cuda.synchronize()
    
    # 基准测试
    torch.cuda.reset_peak_memory_stats()
    
    times = []
    for _ in range(num_runs):
        start = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(
                inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    
    avg_time = sum(times) / len(times)
    num_new = outputs.shape[1] - inputs.shape[1] if len(inputs.shape) == 2 else outputs.shape[1] - inputs.shape[0]
    tokens_per_sec = num_new / avg_time
    peak_mem = torch.cuda.max_memory_allocated() / 1024**3
    model_mem = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024**3
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    return {
        'label': label,
        'tokens_per_sec': tokens_per_sec,
        'avg_time': avg_time,
        'peak_mem': peak_mem,
        'model_mem': model_mem,
        'response': response,
        'num_tokens': num_new,
    }


def main():
    print("=" * 70)
    print("  LLaMA 3 量化推理实践")
    print("=" * 70)
    
    if not torch.cuda.is_available():
        print("❌ 需要 GPU!")
        return
    
    model_id = "meta-llama/Llama-3.2-1B-Instruct"
    fallback_id = "Qwen/Qwen2.5-0.5B-Instruct"
    
    # 确定可用模型
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        used_model = model_id
    except:
        tokenizer = AutoTokenizer.from_pretrained(fallback_id)
        used_model = fallback_id
    
    print(f"\n  使用模型: {used_model}")
    print(f"  GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_mem/1024**3:.1f} GB)")
    
    results = []
    
    # --------------------------------------------------
    # 1. FP16 推理 (基准)
    # --------------------------------------------------
    section("1. FP16 推理 (基准)")
    cleanup()
    
    print("  加载 FP16 模型...")
    model_fp16 = AutoModelForCausalLM.from_pretrained(
        used_model,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model_fp16.eval()
    
    print(f"  模型显存: {get_gpu_mem():.2f} GB")
    result = benchmark_model(model_fp16, tokenizer, "FP16")
    results.append(result)
    
    print(f"  速度: {result['tokens_per_sec']:.1f} tokens/s")
    print(f"  峰值显存: {result['peak_mem']:.2f} GB")
    print(f"  输出: {result['response'][:150]}...")
    
    del model_fp16
    cleanup()
    
    # --------------------------------------------------
    # 2. INT8 量化推理
    # --------------------------------------------------
    section("2. INT8 量化推理 (bitsandbytes)")
    cleanup()
    
    print("  加载 INT8 量化模型...")
    try:
        quantization_config_8bit = BitsAndBytesConfig(
            load_in_8bit=True,
        )
        model_int8 = AutoModelForCausalLM.from_pretrained(
            used_model,
            quantization_config=quantization_config_8bit,
            device_map="auto",
        )
        model_int8.eval()
        
        print(f"  模型显存: {get_gpu_mem():.2f} GB")
        result = benchmark_model(model_int8, tokenizer, "INT8")
        results.append(result)
        
        print(f"  速度: {result['tokens_per_sec']:.1f} tokens/s")
        print(f"  峰值显存: {result['peak_mem']:.2f} GB")
        print(f"  输出: {result['response'][:150]}...")
        
        del model_int8
        cleanup()
    except Exception as e:
        print(f"  ⚠️  INT8 量化失败: {e}")
        print(f"  (可能 bitsandbytes 版本不支持, 跳过)")
    
    # --------------------------------------------------
    # 3. INT4 (NF4) 量化推理
    # --------------------------------------------------
    section("3. INT4 (NF4) 量化推理 (bitsandbytes)")
    cleanup()
    
    print("  加载 INT4 量化模型 (NF4 + 双重量化)...")
    try:
        quantization_config_4bit = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        model_int4 = AutoModelForCausalLM.from_pretrained(
            used_model,
            quantization_config=quantization_config_4bit,
            device_map="auto",
        )
        model_int4.eval()
        
        print(f"  模型显存: {get_gpu_mem():.2f} GB")
        result = benchmark_model(model_int4, tokenizer, "INT4-NF4")
        results.append(result)
        
        print(f"  速度: {result['tokens_per_sec']:.1f} tokens/s")
        print(f"  峰值显存: {result['peak_mem']:.2f} GB")
        print(f"  输出: {result['response'][:150]}...")
        
        del model_int4
        cleanup()
    except Exception as e:
        print(f"  ⚠️  INT4 量化失败: {e}")
    
    # --------------------------------------------------
    # 4. 对比总结
    # --------------------------------------------------
    section("4. 量化效果对比")
    
    if len(results) > 1:
        baseline = results[0]
        
        print(f"  ┌─────────┬───────────────┬───────────────┬──────────────┬──────────────┐")
        print(f"  │ 精度    │ 速度(tok/s)   │ 峰值显存(GB)  │ 模型大小(GB) │ 相对速度     │")
        print(f"  ├─────────┼───────────────┼───────────────┼──────────────┼──────────────┤")
        
        for r in results:
            rel_speed = r['tokens_per_sec'] / baseline['tokens_per_sec']
            print(f"  │ {r['label']:<7} │ {r['tokens_per_sec']:>11.1f}   │ {r['peak_mem']:>11.2f}   │ {r['model_mem']:>10.2f}   │ {rel_speed:>10.2f}x   │")
        
        print(f"  └─────────┴───────────────┴───────────────┴──────────────┴──────────────┘")
        
        print()
        print("  📊 分析:")
        for r in results[1:]:
            mem_save = (1 - r['peak_mem'] / baseline['peak_mem']) * 100
            speed_change = (r['tokens_per_sec'] / baseline['tokens_per_sec'] - 1) * 100
            print(f"    {r['label']}: 显存节省 {mem_save:.0f}%, 速度变化 {speed_change:+.0f}%")
    
    # --------------------------------------------------
    # 5. 量化层检查
    # --------------------------------------------------
    section("5. 量化层详细检查")
    
    cleanup()
    print("  加载 INT4 模型, 检查量化后的层结构...")
    
    try:
        model_check = AutoModelForCausalLM.from_pretrained(
            used_model,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
            ),
            device_map="auto",
        )
        
        print("  量化后的层:")
        for name, module in model_check.named_modules():
            module_type = type(module).__name__
            if 'Linear' in module_type or '4bit' in module_type.lower() or 'Bnb' in module_type:
                if hasattr(module, 'weight'):
                    w = module.weight
                    if hasattr(w, 'quant_state'):
                        print(f"    {name:<50} {module_type:<25} 量化 ✓")
                    else:
                        dtype_str = str(w.dtype)
                        print(f"    {name:<50} {module_type:<25} {dtype_str}")
        
        del model_check
        cleanup()
    except Exception as e:
        print(f"  ⚠️  {e}")
    
    print()
    print("✅ 量化实践完成!")
    print("📝 下一步: 阅读 07_finetuning/finetuning_guide.md")


if __name__ == "__main__":
    main()
