#!/usr/bin/env python3
"""
软件栈调用链追踪
============================================================================
目的: 追踪一次 LLM 推理从 Python → PyTorch → CUDA 的完整调用链
      让你看到每个层次做了什么, 调用了哪些 CUDA kernel
      
用法: python3 trace_call_stack.py
============================================================================
"""

import torch
import time
import sys


def section(title):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}\n")


def trace_pytorch_dispatch():
    """追踪 PyTorch 算子调度"""
    section("1. PyTorch 算子调度追踪 (ATen ops)")
    
    print("当执行 torch.mm(a, b) 时, PyTorch 内部调度链:")
    print()
    
    # 使用 torch.overrides 查看调度
    a = torch.randn(4, 8, device='cuda', dtype=torch.float16)
    b = torch.randn(8, 4, device='cuda', dtype=torch.float16)
    
    # 使用 torch profiler 追踪底层调用
    from torch.profiler import profile, ProfilerActivity
    
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        with_stack=True,
    ) as prof:
        c = torch.mm(a, b)
        torch.cuda.synchronize()
    
    print("  torch.mm(a, b) 触发的底层事件:")
    print("  " + "-" * 60)
    for event in prof.key_averages():
        if event.key != "ProfilerStep*":
            print(f"  {event.key:<40} CPU: {event.cpu_time_total:>8}us  CUDA: {event.cuda_time_total:>8}us")
    print()
    print("  解读:")
    print("  - aten::mm 是 PyTorch C++ 层的算子名")
    print("  - 它最终调用 cuBLAS 的 GEMM kernel")
    print("  - CPU 时间包括: 参数检查 + kernel launch 开销")
    print("  - CUDA 时间是: GPU 实际执行时间")


def trace_llm_forward():
    """追踪 LLM 完整前向传播"""
    section("2. LLM 前向传播 CUDA Kernel 追踪")
    
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    model_id = "meta-llama/Llama-3.2-1B-Instruct"
    fallback_id = "Qwen/Qwen2.5-0.5B-Instruct"
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16, device_map="auto"
        )
        used_model = model_id
    except Exception:
        print(f"  ⚠️  使用替代模型 {fallback_id}")
        tokenizer = AutoTokenizer.from_pretrained(fallback_id)
        model = AutoModelForCausalLM.from_pretrained(
            fallback_id, torch_dtype=torch.float16, device_map="auto"
        )
        used_model = fallback_id
    
    model.eval()
    
    text = "What is GPU?"
    inputs = tokenizer(text, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # 预热
    with torch.no_grad():
        _ = model(**inputs)
    torch.cuda.synchronize()
    
    # Profiling 一次前向传播
    from torch.profiler import profile, ProfilerActivity
    
    print(f"  模型: {used_model}")
    print(f"  输入: '{text}' → {inputs['input_ids'].shape}")
    print()
    
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
    ) as prof:
        with torch.no_grad():
            outputs = model(**inputs)
        torch.cuda.synchronize()
    
    # 统计 CUDA kernel 类型
    events = prof.key_averages()
    cuda_events = [(e.key, e.cuda_time_total, e.count) for e in events if e.cuda_time_total > 0]
    cuda_events.sort(key=lambda x: -x[1])
    
    total_cuda_time = sum(e[1] for e in cuda_events)
    
    print("  ┌─────────────────────────────────────────────────────────────┐")
    print("  │  CUDA Kernel 统计 (按时间排序)                                │")
    print("  ├────────────────────────────────────┬────────┬───────┬──────┤")
    print(f"  │ {'Kernel 名称':<36}│ {'时间(us)':>6} │ {'占比':>5} │ {'次数':>4} │")
    print("  ├────────────────────────────────────┼────────┼───────┼──────┤")
    
    for name, cuda_time, count in cuda_events[:20]:
        pct = cuda_time / total_cuda_time * 100 if total_cuda_time > 0 else 0
        short_name = name[:36]
        print(f"  │ {short_name:<36}│ {cuda_time:>6} │ {pct:>4.1f}% │ {count:>4} │")
    
    print("  └────────────────────────────────────┴────────┴───────┴──────┘")
    print(f"  总 CUDA 时间: {total_cuda_time} us")
    print()
    
    # 分类统计
    print("  📊 按操作类型分类:")
    categories = {
        "GEMM (矩阵乘法)": ["gemm", "cublas", "Gemm", "cutlass"],
        "Attention": ["attention", "flash", "sdpa", "fmha"],
        "Normalization": ["norm", "Norm", "layer_norm", "rms"],
        "Activation": ["silu", "gelu", "relu", "sigmoid"],
        "Element-wise": ["elementwise", "add", "mul", "copy"],
        "Softmax": ["softmax", "Softmax"],
        "Embedding": ["embedding", "index", "gather"],
    }
    
    for cat_name, keywords in categories.items():
        cat_time = sum(t for n, t, _ in cuda_events 
                      if any(kw.lower() in n.lower() for kw in keywords))
        if cat_time > 0:
            pct = cat_time / total_cuda_time * 100
            bar = "█" * int(pct / 2)
            print(f"    {cat_name:<20} {cat_time:>8} us ({pct:>5.1f}%) {bar}")
    
    # 清理
    del model
    torch.cuda.empty_cache()


def trace_memory_allocations():
    """追踪 GPU 显存分配"""
    section("3. GPU 显存分配追踪")
    
    print("  PyTorch CUDA 内存分配器行为:")
    print()
    
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    
    initial = torch.cuda.memory_allocated()
    print(f"  初始显存占用: {initial / 1024**2:.1f} MB")
    
    # 分配一个 tensor
    a = torch.randn(1000, 1000, device='cuda')
    after_alloc = torch.cuda.memory_allocated()
    reserved = torch.cuda.memory_reserved()
    print(f"  分配 1000x1000 float32 tensor ({a.numel() * 4 / 1024**2:.1f} MB):")
    print(f"    memory_allocated: {after_alloc / 1024**2:.1f} MB (实际使用)")
    print(f"    memory_reserved:  {reserved / 1024**2:.1f} MB (缓存池)")
    print(f"    → 缓存池 > 实际使用, 因为 PyTorch 预分配了更大的 block")
    
    # 释放 tensor
    del a
    torch.cuda.empty_cache()
    after_free = torch.cuda.memory_allocated()
    reserved_after = torch.cuda.memory_reserved()
    print(f"  释放 tensor + empty_cache():")
    print(f"    memory_allocated: {after_free / 1024**2:.1f} MB")
    print(f"    memory_reserved:  {reserved_after / 1024**2:.1f} MB")
    print()
    
    print("  💡 关键观察:")
    print("  - memory_reserved 可能不回零: PyTorch 保留了 CUDA context")
    print("  - 这就是为什么 nvidia-smi 显示的显存比实际用的多")
    print("  - 底层: cudaMalloc → ioctl → KMD 分配 BO → 映射页表")
    print("  - PyTorch 会 batch 这些调用, 减少 ioctl 开销 (你懂的!)")


def trace_cuda_stream():
    """追踪 CUDA Stream 行为"""
    section("4. CUDA Stream & Event 追踪")
    
    print("  CUDA Stream 是 GPU 的命令队列 (类比你做的 GPU Ring Buffer)")
    print()
    
    # 默认 stream
    default_stream = torch.cuda.current_stream()
    print(f"  默认 Stream: {default_stream}")
    
    # 创建自定义 stream
    stream1 = torch.cuda.Stream()
    stream2 = torch.cuda.Stream()
    print(f"  Stream 1: {stream1}")
    print(f"  Stream 2: {stream2}")
    print()
    
    # 演示 stream 并行
    a = torch.randn(2000, 2000, device='cuda')
    b = torch.randn(2000, 2000, device='cuda')
    
    # 在不同 stream 上执行
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    
    # 串行执行
    torch.cuda.synchronize()
    start_event.record()
    c1 = torch.mm(a, b)
    c2 = torch.mm(a, b)
    end_event.record()
    torch.cuda.synchronize()
    serial_time = start_event.elapsed_time(end_event)
    
    print(f"  串行执行两个 GEMM: {serial_time:.2f} ms")
    
    # 并行执行 (不同 stream)
    start_event.record()
    with torch.cuda.stream(stream1):
        c1 = torch.mm(a, b)
    with torch.cuda.stream(stream2):
        c2 = torch.mm(a, b)
    end_event.record()
    torch.cuda.synchronize()
    parallel_time = start_event.elapsed_time(end_event)
    
    print(f"  并行执行两个 GEMM (2 streams): {parallel_time:.2f} ms")
    print(f"  加速比: {serial_time/parallel_time:.2f}x")
    print()
    print("  💡 LLM 推理中 Stream 的使用:")
    print("  - 默认所有操作在 default stream 上串行执行")
    print("  - 优化: prefetch 下一层的权重到 L2 cache (不同 stream)")
    print("  - vLLM 等框架用多 stream 实现 batched inference pipeline")


def trace_kernel_launch():
    """追踪 CUDA kernel launch 开销"""
    section("5. CUDA Kernel Launch 开销分析")
    
    print("  每次 CUDA kernel launch 都需要: CPU准备参数 → ioctl → GPU执行")
    print("  这个开销对你来说很熟悉 (UMD → KMD 的 ioctl 路径)")
    print()
    
    sizes = [16, 64, 256, 1024, 4096]
    
    print(f"  {'矩阵大小':<12} {'GPU时间(us)':<14} {'CPU时间(us)':<14} {'Launch开销占比'}")
    print("  " + "-" * 58)
    
    from torch.profiler import profile, ProfilerActivity
    
    for size in sizes:
        a = torch.randn(size, size, device='cuda', dtype=torch.float16)
        b = torch.randn(size, size, device='cuda', dtype=torch.float16)
        
        # 预热
        torch.mm(a, b)
        torch.cuda.synchronize()
        
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(10):
                torch.mm(a, b)
            torch.cuda.synchronize()
        
        for e in prof.key_averages():
            if "mm" in e.key.lower() or "gemm" in e.key.lower():
                cpu_time = e.cpu_time_total / e.count
                cuda_time = e.cuda_time_total / e.count
                if cuda_time > 0:
                    overhead = max(0, cpu_time - cuda_time) / cpu_time * 100
                else:
                    overhead = 100
                print(f"  {size:<12} {cuda_time:<14.1f} {cpu_time:<14.1f} {overhead:.1f}%")
                break
        
        del a, b
    
    print()
    print("  💡 关键观察:")
    print("  - 小矩阵: launch overhead 占比很大 (kernel launch 有固定开销)")
    print("  - 大矩阵: GPU 计算时间远大于 launch 开销")
    print("  - LLM decode 阶段: batch=1 时矩阵小, launch overhead 是瓶颈!")
    print("  - 优化方向: kernel fusion (减少 launch 次数), CUDA Graph (录制重放)")


def main():
    print("=" * 70)
    print("  LLM 软件栈调用链追踪")
    print("  目的: 看清从 Python 到 GPU 的完整数据通路")
    print("=" * 70)
    
    if not torch.cuda.is_available():
        print("❌ CUDA 不可用, 需要 GPU!")
        sys.exit(1)
    
    print(f"\n  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  CUDA: {torch.version.cuda}")
    print(f"  PyTorch: {torch.__version__}")
    
    trace_pytorch_dispatch()
    trace_llm_forward()
    trace_memory_allocations()
    trace_cuda_stream()
    trace_kernel_launch()
    
    section("总结")
    print("  你已经看到了完整的调用链:")
    print("  Python → Transformers → PyTorch → ATen → cuBLAS/FlashAttn → CUDA → GPU")
    print()
    print("  关键 takeaway:")
    print("  1. GEMM (矩阵乘) 占了大部分 GPU 时间")
    print("  2. Decode 阶段是 memory-bound (对你来说就是带宽问题)")
    print("  3. Kernel launch overhead 在小 batch 时很显著")
    print("  4. PyTorch 的内存管理和你做的 BO 管理类似")
    print()
    print("  📝 下一步: 阅读 03_tokenizer/tokenizer_guide.md")


if __name__ == "__main__":
    main()
