#!/usr/bin/env python3
"""
PyTorch Profiler 性能分析 — LLaMA 3 推理 Profiling
============================================================================
目的: 使用 PyTorch Profiler 详细分析 LLaMA 3 推理:
      - 每个 CUDA kernel 的执行时间
      - GPU 利用率
      - 内存使用
      - 生成可视化 trace (可以用 Chrome trace viewer 打开)
      
用法: python3 profile_inference.py
============================================================================
"""

import torch
from torch.profiler import profile, ProfilerActivity, schedule, tensorboard_trace_handler
import time
import os
from transformers import AutoModelForCausalLM, AutoTokenizer


def section(title):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}\n")


def profile_single_forward(model, tokenizer, device):
    """Profile 单次前向传播"""
    section("1. 单次前向传播 Profile")
    
    text = "What is a GPU and why is it important for deep learning?"
    inputs = tokenizer(text, return_tensors="pt").to(device)
    
    # 预热
    with torch.no_grad():
        for _ in range(3):
            _ = model(**inputs)
    torch.cuda.synchronize()
    
    # Profile
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
    ) as prof:
        with torch.no_grad():
            outputs = model(**inputs)
        torch.cuda.synchronize()
    
    # 打印 CUDA kernel 表
    print("  📊 CUDA Kernel 执行时间排行:")
    print(prof.key_averages().table(
        sort_by="cuda_time_total",
        row_limit=25,
        top_level_events_only=False,
    ))
    
    # 统计
    events = prof.key_averages()
    total_cuda = sum(e.cuda_time_total for e in events if e.cuda_time_total > 0)
    total_cpu = sum(e.cpu_time_total for e in events if e.cpu_time_total > 0)
    
    print(f"\n  📈 总 CUDA 时间: {total_cuda/1000:.2f} ms")
    print(f"  📈 总 CPU 时间:  {total_cpu/1000:.2f} ms")
    
    return prof


def profile_prefill_vs_decode(model, tokenizer, device):
    """对比 Prefill 和 Decode 阶段"""
    section("2. Prefill vs Decode 阶段对比")
    
    text = "Explain the architecture of a modern GPU in detail. A GPU consists of"
    inputs = tokenizer(text, return_tensors="pt").to(device)
    
    # 预热
    with torch.no_grad():
        _ = model.generate(**inputs, max_new_tokens=5)
    torch.cuda.synchronize()
    
    # Prefill Profile
    print("  [Prefill 阶段] 处理整个 prompt:")
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
    ) as prefill_prof:
        with torch.no_grad():
            outputs = model(**inputs, use_cache=True)
        torch.cuda.synchronize()
    
    prefill_events = prefill_prof.key_averages()
    prefill_cuda = sum(e.cuda_time_total for e in prefill_events if e.cuda_time_total > 0)
    
    # Decode Profile (single step)
    past_kv = outputs.past_key_values
    next_token = outputs.logits[:, -1:, :].argmax(dim=-1)
    
    print("  [Decode 阶段] 生成单个 token:")
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
    ) as decode_prof:
        with torch.no_grad():
            outputs2 = model(
                input_ids=next_token,
                past_key_values=past_kv,
                use_cache=True,
            )
        torch.cuda.synchronize()
    
    decode_events = decode_prof.key_averages()
    decode_cuda = sum(e.cuda_time_total for e in decode_events if e.cuda_time_total > 0)
    
    seq_len = inputs['input_ids'].shape[1]
    
    print(f"\n  ┌──────────────────────────────────────────────────┐")
    print(f"  │        Prefill vs Decode 性能对比                   │")
    print(f"  ├───────────────┬──────────────┬────────────────────┤")
    print(f"  │               │   Prefill    │    Decode          │")
    print(f"  ├───────────────┼──────────────┼────────────────────┤")
    print(f"  │ 处理 token 数  │   {seq_len:<10} │    1               │")
    print(f"  │ CUDA 总时间    │   {prefill_cuda/1000:>8.2f} ms │    {decode_cuda/1000:>8.2f} ms     │")
    print(f"  │ 每 token 时间  │   {prefill_cuda/1000/seq_len:>8.2f} ms │    {decode_cuda/1000:>8.2f} ms     │")
    print(f"  └───────────────┴──────────────┴────────────────────┘")
    print()
    print(f"  📊 分析:")
    print(f"  - Prefill: {seq_len} tokens 并行, 每 token {prefill_cuda/1000/seq_len:.2f}ms")
    print(f"  - Decode: 1 token, {decode_cuda/1000:.2f}ms")
    print(f"  - Prefill 每 token 更快, 因为大矩阵 GEMM 效率高 (Compute-bound)")
    print(f"  - Decode 慢, 因为矩阵太窄, 瓶颈在显存带宽 (Memory-bound)")
    
    # 对比各操作类型
    print(f"\n  📊 各操作类型在两个阶段的耗时占比:")
    categories = {
        "GEMM": ["gemm", "cublas", "Gemm", "cutlass", "mm"],
        "Attention": ["attention", "flash", "sdpa", "fmha"],
        "Norm": ["norm", "Norm"],
        "Elementwise": ["add", "mul", "silu", "copy", "cat"],
    }
    
    for phase_name, events in [("Prefill", prefill_events), ("Decode", decode_events)]:
        total = sum(e.cuda_time_total for e in events if e.cuda_time_total > 0)
        if total == 0:
            continue
        print(f"\n    {phase_name}:")
        for cat, keywords in categories.items():
            cat_time = sum(
                e.cuda_time_total for e in events
                if e.cuda_time_total > 0 and any(kw.lower() in e.key.lower() for kw in keywords)
            )
            pct = cat_time / total * 100
            bar = "█" * int(pct / 2)
            print(f"      {cat:<12} {cat_time/1000:>8.2f}ms ({pct:>5.1f}%) {bar}")


def profile_memory_usage(model, tokenizer, device):
    """分析 GPU 内存使用"""
    section("3. GPU 显存使用分析")
    
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    
    base_mem = torch.cuda.memory_allocated()
    print(f"  基础显存 (模型权重): {base_mem/1024**3:.2f} GB")
    
    # 测试不同序列长度的显存使用
    print(f"\n  不同生成长度的显存消耗:")
    print(f"  {'Max Tokens':<12} {'峰值显存(GB)':<14} {'KV Cache估计(MB)':<18} {'总 tokens'}")
    print("  " + "-" * 60)
    
    for max_tokens in [10, 50, 100, 200]:
        torch.cuda.reset_peak_memory_stats()
        
        text = "Once upon a time"
        inputs = tokenizer(text, return_tensors="pt").to(device)
        
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
        torch.cuda.synchronize()
        
        peak = torch.cuda.max_memory_allocated()
        kv_estimate = (peak - base_mem) / 1024**2  # 粗略估计
        total_tokens = outputs.shape[1]
        
        print(f"  {max_tokens:<12} {peak/1024**3:<14.3f} {kv_estimate:<18.1f} {total_tokens}")
    
    print()
    print("  💡 观察:")
    print("  - 显存随生成长度线性增长 (KV Cache)")
    print("  - 模型权重是固定开销, KV Cache 是变量")
    print("  - 这就是为什么长文本推理需要更多显存")


def export_trace(model, tokenizer, device):
    """导出 trace 文件"""
    section("4. 导出 Chrome Trace (可视化)")
    
    text = "Hello, I am a large language model"
    inputs = tokenizer(text, return_tensors="pt").to(device)
    
    # 预热
    with torch.no_grad():
        _ = model(**inputs)
    torch.cuda.synchronize()
    
    trace_dir = "/home/yanxw/llama3/05_cuda_kernels/traces"
    os.makedirs(trace_dir, exist_ok=True)
    
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,
    ) as prof:
        with torch.no_grad():
            _ = model(**inputs)
        torch.cuda.synchronize()
    
    # 导出 Chrome trace
    trace_file = os.path.join(trace_dir, "llama3_forward_trace.json")
    prof.export_chrome_trace(trace_file)
    print(f"  ✅ Chrome trace 已导出: {trace_file}")
    print(f"  📝 查看方法: ")
    print(f"     1. 打开 Chrome 浏览器")
    print(f"     2. 访问 chrome://tracing")
    print(f"     3. 加载 {trace_file}")
    print(f"     或: 使用 https://ui.perfetto.dev/ (推荐)")
    
    # 导出 stack trace
    stacks_file = os.path.join(trace_dir, "llama3_stacks.txt")
    prof.export_stacks(stacks_file, metric="self_cuda_time_total")
    print(f"  ✅ Stack trace 已导出: {stacks_file}")


def main():
    print("=" * 70)
    print("  LLaMA 3 推理性能 Profiling")
    print("=" * 70)
    
    if not torch.cuda.is_available():
        print("❌ 需要 GPU!")
        return
    
    # 加载模型
    model_id = "meta-llama/Llama-3.2-1B-Instruct"
    fallback_id = "Qwen/Qwen2.5-0.5B-Instruct"
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16, device_map="auto"
        )
        used_model = model_id
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(fallback_id)
        model = AutoModelForCausalLM.from_pretrained(
            fallback_id, torch_dtype=torch.float16, device_map="auto"
        )
        used_model = fallback_id
    
    model.eval()
    device = next(model.parameters()).device
    print(f"\n  模型: {used_model}")
    print(f"  设备: {device}")
    
    profile_single_forward(model, tokenizer, device)
    profile_prefill_vs_decode(model, tokenizer, device)
    profile_memory_usage(model, tokenizer, device)
    export_trace(model, tokenizer, device)
    
    # 清理
    del model
    torch.cuda.empty_cache()
    
    print()
    print("✅ Profiling 完成!")
    print("📝 下一步: python3 trace_cuda_ops.py")


if __name__ == "__main__":
    main()
