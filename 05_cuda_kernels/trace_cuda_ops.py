#!/usr/bin/env python3
"""
CUDA 算子追踪 — 追踪每个 CUDA kernel 的详细信息
============================================================================
目的: 深入到 CUDA kernel 级别, 看每个 kernel 的:
      - 名称 (对应什么操作)
      - Grid/Block 维度 (调度配置)
      - 执行时间
      - 内存访问模式
      
用法: python3 trace_cuda_ops.py
============================================================================
"""

import torch
import torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity
from transformers import AutoModelForCausalLM, AutoTokenizer


def section(title):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}\n")


def analyze_gemm_kernels():
    """分析 GEMM kernel 特征"""
    section("1. GEMM Kernel 分析 — LLM 推理的主要计算")
    
    print("  不同矩阵大小下 GEMM 的性能特征:")
    print("  (模拟 LLM 不同场景)")
    print()
    
    # 模拟不同场景的 GEMM
    scenarios = [
        # (M, N, K, 描述)
        (1, 2048, 2048, "Decode: 单 token Q投影"),
        (1, 8192, 2048, "Decode: 单 token Gate投影"),
        (16, 2048, 2048, "Decode: batch=16 Q投影"),
        (128, 2048, 2048, "Prefill: seq=128 Q投影"),
        (512, 2048, 2048, "Prefill: seq=512 Q投影"),
        (512, 8192, 2048, "Prefill: seq=512 Gate投影"),
    ]
    
    print(f"  {'场景':<30} {'M×N×K':<20} {'CUDA(us)':<10} {'GFLOPS':<10} {'效率'}")
    print("  " + "-" * 85)
    
    for M, N, K, desc in scenarios:
        a = torch.randn(M, K, device='cuda', dtype=torch.float16)
        b = torch.randn(K, N, device='cuda', dtype=torch.float16)
        
        # 预热
        for _ in range(5):
            torch.mm(a, b)
        torch.cuda.synchronize()
        
        # Profile
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(10):
                torch.mm(a, b)
            torch.cuda.synchronize()
        
        cuda_time = 0
        for e in prof.key_averages():
            if e.cuda_time_total > 0:
                cuda_time = e.cuda_time_total / e.count
                break
        
        # 计算 GFLOPS
        flops = 2 * M * N * K  # GEMM FLOPs
        gflops = flops / (cuda_time / 1e6) / 1e9 if cuda_time > 0 else 0
        
        # RTX 4060 Ti FP16 Tensor Core peak: ~22 TFLOPS
        efficiency = gflops / 22000 * 100
        
        dim_str = f"{M}×{N}×{K}"
        print(f"  {desc:<30} {dim_str:<20} {cuda_time:<10.1f} {gflops:<10.0f} {efficiency:.1f}%")
        
        del a, b
    
    print()
    print("  💡 关键观察:")
    print("  - M=1 (decode) 时效率极低: 矩阵太窄, Tensor Core 利用不充分")
    print("  - M 增大后效率显著提升: 更好的并行度")
    print("  - 这就是为什么 batch inference 和 prefill 阶段 GPU 利用率高")
    print("  - 对于 decode, 增大 batch size 是最有效的优化手段")


def analyze_attention_kernel():
    """分析 Attention kernel"""
    section("2. Attention Kernel 分析")
    
    batch = 1
    num_heads = 32
    head_dim = 64
    
    # 模拟不同序列长度
    seq_lens = [32, 128, 512, 1024, 2048]
    
    print(f"  不同序列长度下 Scaled Dot-Product Attention 的性能:")
    print(f"  (batch={batch}, heads={num_heads}, head_dim={head_dim})")
    print()
    print(f"  {'seq_len':<10} {'CUDA时间(us)':<14} {'使用的backend'}")
    print("  " + "-" * 50)
    
    for seq_len in seq_lens:
        q = torch.randn(batch, num_heads, seq_len, head_dim, device='cuda', dtype=torch.float16)
        k = torch.randn(batch, num_heads, seq_len, head_dim, device='cuda', dtype=torch.float16)
        v = torch.randn(batch, num_heads, seq_len, head_dim, device='cuda', dtype=torch.float16)
        
        # 预热
        for _ in range(3):
            F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.cuda.synchronize()
        
        # Profile
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(5):
                F.scaled_dot_product_attention(q, k, v, is_causal=True)
            torch.cuda.synchronize()
        
        cuda_time = 0
        backend = "unknown"
        for e in prof.key_averages():
            if e.cuda_time_total > 0 and "attention" not in e.key.lower():
                continue
            if e.cuda_time_total > cuda_time:
                cuda_time = e.cuda_time_total / max(e.count, 1)
                if "flash" in e.key.lower():
                    backend = "FlashAttention"
                elif "efficient" in e.key.lower():
                    backend = "MemEfficient"
                elif "math" in e.key.lower():
                    backend = "Math (naive)"
                else:
                    backend = e.key[:30]
        
        if cuda_time == 0:
            # 取总时间
            cuda_time = sum(e.cuda_time_total for e in prof.key_averages() if e.cuda_time_total > 0) / 5
            backend = "(aggregated)"
        
        print(f"  {seq_len:<10} {cuda_time:<14.1f} {backend}")
        
        del q, k, v
    
    print()
    print("  💡 PyTorch SDPA 会自动选择最优后端:")
    print("  - FlashAttention: O(N) 内存, 最快")
    print("  - Memory Efficient Attention: 适用于更多场景")
    print("  - Math: 朴素实现, 作为 fallback")


def analyze_elementwise_kernels():
    """分析 elementwise kernel"""
    section("3. Elementwise Kernel 分析 (RMSNorm, SiLU, Add)")
    
    hidden_dim = 2048
    
    print(f"  Elementwise 操作的性能 (hidden_dim={hidden_dim}):")
    print()
    
    operations = {
        "RMSNorm": lambda x: x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt(),
        "SiLU": lambda x: F.silu(x),
        "SiLU * y (fused)": lambda x: F.silu(x) * x,
        "Residual Add": lambda x: x + x,
        "Softmax": lambda x: F.softmax(x, dim=-1),
    }
    
    for seq_len in [1, 128, 512]:
        print(f"  seq_len={seq_len}:")
        x = torch.randn(1, seq_len, hidden_dim, device='cuda', dtype=torch.float16)
        
        for name, op in operations.items():
            # 预热
            for _ in range(5):
                _ = op(x)
            torch.cuda.synchronize()
            
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for _ in range(20):
                    _ = op(x)
                torch.cuda.synchronize()
            
            total_cuda = sum(e.cuda_time_total for e in prof.key_averages() if e.cuda_time_total > 0) / 20
            
            # 计算带宽利用率
            data_moved = x.numel() * x.element_size() * 2  # read + write
            bandwidth_gb = data_moved / (total_cuda / 1e6) / 1e9 if total_cuda > 0 else 0
            # RTX 4060 Ti: 288 GB/s
            bw_util = bandwidth_gb / 288 * 100
            
            print(f"    {name:<20} {total_cuda:>8.1f} us  "
                  f"带宽: {bandwidth_gb:>6.1f} GB/s ({bw_util:>5.1f}% of peak)")
        
        print()
        del x
    
    print("  💡 关键观察:")
    print("  - Elementwise 操作都是 memory-bound")
    print("  - 带宽利用率反映了 kernel 效率")
    print("  - seq_len=1 时 kernel 太小, overhead 占比高")


def trace_full_layer():
    """追踪单层 Transformer 的所有 kernel"""
    section("4. 单层 Transformer Block 的完整 Kernel 追踪")
    
    model_id = "meta-llama/Llama-3.2-1B-Instruct"
    fallback_id = "Qwen/Qwen2.5-0.5B-Instruct"
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16, device_map="auto"
        )
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(fallback_id)
        model = AutoModelForCausalLM.from_pretrained(
            fallback_id, torch_dtype=torch.float16, device_map="auto"
        )
    
    model.eval()
    device = next(model.parameters()).device
    
    # 只看第一层
    layer0 = model.model.layers[0] if hasattr(model.model, 'layers') else list(model.model.children())[1][0]
    
    text = "Hello, I am a GPU architect"
    inputs = tokenizer(text, return_tensors="pt").to(device)
    
    # 获取 embedding
    with torch.no_grad():
        if hasattr(model.model, 'embed_tokens'):
            hidden = model.model.embed_tokens(inputs['input_ids'])
        else:
            hidden = model.model.get_input_embeddings()(inputs['input_ids'])
    
    # 预热
    with torch.no_grad():
        try:
            _ = layer0(hidden, position_ids=torch.arange(hidden.shape[1], device=device).unsqueeze(0))
        except:
            _ = layer0(hidden)
    torch.cuda.synchronize()
    
    # Profile 单层
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
    ) as prof:
        with torch.no_grad():
            try:
                _ = layer0(hidden, position_ids=torch.arange(hidden.shape[1], device=device).unsqueeze(0))
            except:
                _ = layer0(hidden)
        torch.cuda.synchronize()
    
    print(f"  单层 Transformer Block 中的所有 CUDA kernel:")
    print(f"  (seq_len={hidden.shape[1]})")
    print()
    
    events = [(e.key, e.cuda_time_total, e.count, e.input_shapes) 
              for e in prof.key_averages() if e.cuda_time_total > 0]
    events.sort(key=lambda x: -x[1])
    
    total = sum(e[1] for e in events)
    
    print(f"  {'#':<3} {'Kernel':<45} {'CUDA(us)':<10} {'占比':<8} {'次数'}")
    print("  " + "-" * 75)
    
    for i, (name, cuda_time, count, shapes) in enumerate(events):
        pct = cuda_time / total * 100 if total > 0 else 0
        bar = "█" * int(pct / 2)
        print(f"  {i+1:<3} {name[:44]:<45} {cuda_time:<10} {pct:>5.1f}% {count:>3}  {bar}")
    
    print(f"\n  总计: {total} us")
    
    del model
    torch.cuda.empty_cache()


def main():
    print("=" * 70)
    print("  CUDA 算子追踪与分析")
    print("=" * 70)
    
    if not torch.cuda.is_available():
        print("❌ 需要 GPU!")
        return
    
    print(f"\n  GPU: {torch.cuda.get_device_name(0)}")
    
    analyze_gemm_kernels()
    analyze_attention_kernel()
    analyze_elementwise_kernels()
    trace_full_layer()
    
    section("总结")
    print("  你现在知道了 LLaMA 3 推理中每个 CUDA kernel 在做什么!")
    print()
    print("  关键 takeaway:")
    print("  1. GEMM 占主导, 但 decode 时效率低 (M=1)")
    print("  2. FlashAttention 是最复杂也最关键的优化 kernel")
    print("  3. Elementwise 操作看似简单, 但都是 memory-bound")
    print("  4. kernel fusion 可以显著减少 HBM 访问")
    print()
    print("  📝 下一步: 阅读 06_quantization/quantization_guide.md")


if __name__ == "__main__":
    main()
