#!/usr/bin/env python3
"""
KV Cache 深度分析
============================================================================
目的: 深入分析 KV Cache 的大小、增长、对性能和显存的影响
      帮助你理解为什么 KV Cache 管理是 LLM 推理的核心问题
      
用法: python3 kv_cache_analysis.py
============================================================================
"""

import torch
import time
import gc
from transformers import AutoModelForCausalLM, AutoTokenizer


def section(title):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}\n")


def cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    print("=" * 70)
    print("  KV Cache 深度分析")
    print("=" * 70)
    
    if not torch.cuda.is_available():
        print("❌ 需要 GPU!")
        return
    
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
    config = model.config
    
    print(f"\n  模型: {used_model}")
    print(f"  设备: {device}")
    
    # --------------------------------------------------
    # 1. KV Cache 理论大小计算
    # --------------------------------------------------
    section("1. KV Cache 理论大小计算")
    
    num_layers = config.num_hidden_layers
    num_kv_heads = getattr(config, 'num_key_value_heads', config.num_attention_heads)
    head_dim = getattr(config, 'head_dim', config.hidden_size // config.num_attention_heads)
    dtype_size = 2  # FP16
    
    print(f"  模型参数:")
    print(f"    层数: {num_layers}")
    print(f"    KV 头数: {num_kv_heads}")
    print(f"    每头维度: {head_dim}")
    print(f"    数据类型: FP16 ({dtype_size} bytes)")
    print()
    
    # 每 token 的 KV Cache 大小
    per_token_kv = 2 * num_layers * num_kv_heads * head_dim * dtype_size
    print(f"  每 token 的 KV Cache 大小:")
    print(f"    = 2(K+V) × {num_layers}层 × {num_kv_heads}头 × {head_dim}维 × {dtype_size}bytes")
    print(f"    = {per_token_kv:,} bytes = {per_token_kv/1024:.1f} KB")
    print()
    
    # 不同序列长度的 KV Cache
    print(f"  不同序列长度的 KV Cache 总大小:")
    print(f"  {'序列长度':<12} {'KV Cache':<14} {'对比模型大小'}")
    print("  " + "-" * 45)
    
    model_size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024**2
    
    for seq_len in [128, 512, 1024, 2048, 4096, 8192, 32768, 131072]:
        kv_size = per_token_kv * seq_len
        kv_mb = kv_size / 1024**2
        ratio = kv_mb / model_size_mb * 100
        
        if kv_mb < 1024:
            size_str = f"{kv_mb:.1f} MB"
        else:
            size_str = f"{kv_mb/1024:.2f} GB"
        
        print(f"  {seq_len:<12} {size_str:<14} {ratio:.1f}% of model")
    
    print()
    print("  💡 关键观察:")
    print("  - 短序列: KV Cache 很小, 可以忽略")
    print("  - 128K 序列: KV Cache 可能超过模型本身!")
    print("  - 这就是为什么长文本推理需要更多显存")
    
    # --------------------------------------------------
    # 2. 实际 KV Cache 增长测量
    # --------------------------------------------------
    section("2. 实际 KV Cache 增长测量")
    
    prompt = "Once upon a time in a land far away"
    input_ids = tokenizer(prompt, return_tensors="pt")['input_ids'].to(device)
    
    print(f"  Prompt: '{prompt}' ({input_ids.shape[1]} tokens)")
    print()
    print(f"  {'Step':<6} {'总Token':<8} {'KV Cache(MB)':<14} {'增量(KB)':<12} {'Decode(ms)':<12}")
    print("  " + "-" * 58)
    
    past_kv = None
    current_ids = input_ids
    
    for step in range(20):
        torch.cuda.synchronize()
        start = time.perf_counter()
        
        with torch.no_grad():
            if past_kv is None:
                outputs = model(input_ids=current_ids, use_cache=True)
            else:
                outputs = model(input_ids=current_ids[:, -1:], past_key_values=past_kv, use_cache=True)
        
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        
        past_kv = outputs.past_key_values
        next_token = outputs.logits[:, -1:, :].argmax(dim=-1)
        current_ids = torch.cat([current_ids, next_token], dim=1)
        
        # 计算 KV Cache 大小
        kv_size = sum(
            k.numel() * k.element_size() + v.numel() * v.element_size()
            for k, v in past_kv
        )
        kv_mb = kv_size / 1024**2
        increment_kb = per_token_kv / 1024
        
        total_tokens = current_ids.shape[1]
        
        if step < 5 or step >= 18:
            print(f"  {step:<6} {total_tokens:<8} {kv_mb:<14.3f} {increment_kb:<12.1f} {elapsed:<12.2f}")
        elif step == 5:
            print(f"  ...    ...     ...           ...          ...")
    
    print()
    
    # 打印 KV Cache 的实际结构
    k0, v0 = past_kv[0]
    print(f"  KV Cache 结构:")
    print(f"    层数: {len(past_kv)}")
    print(f"    K shape (per layer): {k0.shape}")
    print(f"    V shape (per layer): {v0.shape}")
    print(f"    → (batch, num_kv_heads, seq_len, head_dim)")
    print(f"    总序列长度: {k0.shape[2]}")
    
    # --------------------------------------------------
    # 3. KV Cache 对推理速度的影响
    # --------------------------------------------------
    section("3. KV Cache 大小对推理速度的影响")
    
    del past_kv
    cleanup()
    
    print("  测试不同上下文长度下的每 token 生成时间:")
    print(f"  {'Context长度':<14} {'Decode(ms/tok)':<16} {'吞吐(tok/s)':<14} {'KV Cache(MB)'}")
    print("  " + "-" * 62)
    
    # 用不同长度的 prompt
    base_text = "The quick brown fox jumps over the lazy dog. " * 20  # 长文本
    
    for target_len in [32, 64, 128, 256, 512]:
        cleanup()
        
        tokens = tokenizer.encode(base_text)[:target_len]
        input_ids = torch.tensor([tokens], device=device)
        
        # Prefill
        with torch.no_grad():
            outputs = model(input_ids=input_ids, use_cache=True)
        
        past_kv = outputs.past_key_values
        next_token = outputs.logits[:, -1:, :].argmax(dim=-1)
        
        # 测量 decode 速度
        times = []
        for _ in range(10):
            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.no_grad():
                outputs = model(
                    input_ids=next_token,
                    past_key_values=past_kv,
                    use_cache=True,
                )
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
            
            past_kv = outputs.past_key_values
            next_token = outputs.logits[:, -1:, :].argmax(dim=-1)
        
        avg_ms = sum(times) / len(times) * 1000
        tps = 1000 / avg_ms
        
        kv_size = sum(
            k.numel() * k.element_size() + v.numel() * v.element_size()
            for k, v in past_kv
        ) / 1024**2
        
        print(f"  {target_len:<14} {avg_ms:<16.2f} {tps:<14.1f} {kv_size:.2f}")
        
        del past_kv
    
    print()
    print("  💡 观察:")
    print("  - 上下文越长, decode 越慢 (attention 要读更多 KV Cache)")
    print("  - 这就是 attention 的 O(N) 复杂度 (N = context length)")
    print("  - FlashAttention 不能消除这个, 它只是减少了常数因子")
    
    # --------------------------------------------------
    # 4. GQA vs MHA 的 KV Cache 对比
    # --------------------------------------------------
    section("4. GQA vs MHA KV Cache 大小对比")
    
    num_q_heads = config.num_attention_heads
    
    print(f"  模型配置:")
    print(f"    Q heads: {num_q_heads}")
    print(f"    KV heads: {num_kv_heads} (GQA)")
    print(f"    Group size: {num_q_heads // num_kv_heads}")
    print()
    
    for seq_len in [1024, 4096, 16384, 131072]:
        mha_size = 2 * num_layers * num_q_heads * head_dim * dtype_size * seq_len / 1024**2
        gqa_size = 2 * num_layers * num_kv_heads * head_dim * dtype_size * seq_len / 1024**2
        savings = (1 - gqa_size / mha_size) * 100
        
        print(f"  seq_len={seq_len:<8}: MHA={mha_size:>8.1f} MB, GQA={gqa_size:>8.1f} MB, 节省 {savings:.0f}%")
    
    print()
    print(f"  GQA 将 KV Cache 减少到 MHA 的 {num_kv_heads/num_q_heads*100:.0f}%!")
    print(f"  → 这就是 LLaMA 3 使用 GQA 的核心原因: 省显存, 尤其在长序列时")
    
    # --------------------------------------------------
    # 5. 显存预算分析
    # --------------------------------------------------
    section("5. 显存预算分析 (RTX 4060 Ti)")
    
    total_vram_gb = 8.0
    model_size_gb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024**3
    cuda_overhead_gb = 0.5  # CUDA context + PyTorch overhead
    
    available_for_kv = total_vram_gb - model_size_gb - cuda_overhead_gb
    max_tokens = int(available_for_kv * 1024**3 / per_token_kv)
    
    print(f"  总显存: {total_vram_gb:.1f} GB")
    print(f"  模型权重: {model_size_gb:.2f} GB")
    print(f"  CUDA 开销: {cuda_overhead_gb:.1f} GB")
    print(f"  可用于 KV Cache: {available_for_kv:.2f} GB")
    print(f"  最大 tokens (估计): {max_tokens:,}")
    print()
    
    # 如果用量化
    model_4bit_gb = model_size_gb / 4
    available_4bit = total_vram_gb - model_4bit_gb - cuda_overhead_gb
    max_tokens_4bit = int(available_4bit * 1024**3 / per_token_kv)
    
    print(f"  如果用 INT4 量化:")
    print(f"    模型权重: {model_4bit_gb:.2f} GB")
    print(f"    可用于 KV Cache: {available_4bit:.2f} GB")
    print(f"    最大 tokens: {max_tokens_4bit:,}")
    
    # 清理
    del model
    cleanup()
    
    section("总结")
    print("  KV Cache 分析完成! 关键要点:")
    print()
    print("  1. KV Cache 每 token 消耗固定的显存")
    print("  2. 长序列时 KV Cache 可能超过模型本身")
    print("  3. GQA 大幅减少 KV Cache 大小")
    print("  4. 显存预算 = 模型权重 + KV Cache + CUDA 开销")
    print("  5. PagedAttention (vLLM) 解决 KV Cache 碎片问题")
    print()
    print("  从你的 KMD 经验出发:")
    print("  - KV Cache 管理 ↔ GPU Buffer Object 管理")
    print("  - PagedAttention ↔ 虚拟内存分页")
    print("  - KV Cache 增长 ↔ 动态 BO 分配")
    print("  - OOM 处理 ↔ 你在 KMD 中处理的 OOM 情况")
    print()
    print("🎉 恭喜! 你已经完成了所有 8 个学习阶段!")
    print("📝 回到 README.md 查看进阶学习路径建议")


if __name__ == "__main__":
    main()
