#!/usr/bin/env python3
"""
手动逐层推理 — 深度理解 LLaMA 3 的每一步
============================================================================
目的: 不使用 model.generate(), 而是手动执行每一步:
      Tokenize → Embed → Attention → FFN → Sample
      让你看清楚 tensor 是如何流过模型的每一层的
      
用法: python3 manual_inference.py
============================================================================
"""

import torch
import torch.nn.functional as F
import time
from transformers import AutoModelForCausalLM, AutoTokenizer


def section(title):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}\n")


def main():
    print("=" * 70)
    print("  手动逐层推理 — 拆解 LLaMA 3 的每一步")
    print("=" * 70)
    
    # --------------------------------------------------
    # 0. 加载模型
    # --------------------------------------------------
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
    print(f"  模型: {used_model}")
    print(f"  设备: {device}")
    
    # --------------------------------------------------
    # 1. Step 1: Tokenize
    # --------------------------------------------------
    section("Step 1: Tokenize — 文本转数字")
    
    prompt = "The GPU is"
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    
    print(f"  输入文本: '{prompt}'")
    print(f"  Token IDs: {input_ids.tolist()}")
    print(f"  Shape: {input_ids.shape}  (batch_size={input_ids.shape[0]}, seq_len={input_ids.shape[1]})")
    print(f"  每个 Token:")
    for i, tid in enumerate(input_ids[0]):
        print(f"    位置 {i}: ID={tid.item()} → '{tokenizer.decode([tid.item()])}'")
    
    # --------------------------------------------------
    # 2. Step 2: Embedding
    # --------------------------------------------------
    section("Step 2: Embedding — 数字转向量")
    
    # 获取 embedding 层
    if hasattr(model.model, 'embed_tokens'):
        embed_layer = model.model.embed_tokens
    elif hasattr(model.model, 'embed_tokens'):
        embed_layer = model.model.embed_tokens
    else:
        # Generic fallback
        for name, module in model.named_modules():
            if 'embed' in name.lower() and 'token' in name.lower():
                embed_layer = module
                break
    
    with torch.no_grad():
        hidden_states = embed_layer(input_ids)
    
    print(f"  Embedding 层权重 shape: {embed_layer.weight.shape}")
    print(f"    → (vocab_size={embed_layer.weight.shape[0]}, hidden_dim={embed_layer.weight.shape[1]})")
    print(f"  输出 hidden_states shape: {hidden_states.shape}")
    print(f"    → (batch={hidden_states.shape[0]}, seq_len={hidden_states.shape[1]}, hidden_dim={hidden_states.shape[2]})")
    print(f"  第一个 token 的向量 (前 10 个值): {hidden_states[0, 0, :10].tolist()}")
    print(f"  向量 L2 范数: {hidden_states[0, 0].norm().item():.4f}")
    
    # --------------------------------------------------
    # 3. Step 3: 逐层 Transformer
    # --------------------------------------------------
    section("Step 3: Transformer Layers — 逐层处理")
    
    # 获取 transformer 层
    if hasattr(model.model, 'layers'):
        layers = model.model.layers
    elif hasattr(model.model, 'h'):
        layers = model.model.h
    else:
        layers = []
        for name, module in model.model.named_children():
            if 'layer' in name.lower() or name == 'h':
                layers = module
                break
    
    num_layers = len(layers)
    print(f"  总层数: {num_layers}")
    print(f"  逐层处理 hidden_states (观察 shape 和数值变化):")
    print()
    
    # 准备 attention mask 和 position ids
    seq_len = input_ids.shape[1]
    attention_mask = torch.ones(1, seq_len, device=device, dtype=torch.long)
    position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    
    # 创建 causal mask
    # 不同模型可能需要不同的 mask 格式, 这里用通用方式
    
    current_hidden = hidden_states
    
    for i, layer in enumerate(layers):
        before_norm = current_hidden[0, -1, :5].tolist()
        
        with torch.no_grad():
            try:
                # 大部分 LLaMA-like 模型
                layer_output = layer(
                    current_hidden,
                    position_ids=position_ids,
                )
            except Exception:
                try:
                    layer_output = layer(current_hidden)
                except Exception as e:
                    print(f"  Layer {i} 执行失败: {e}")
                    break
            
            if isinstance(layer_output, tuple):
                current_hidden = layer_output[0]
            else:
                current_hidden = layer_output
        
        after_vals = current_hidden[0, -1, :5].tolist()
        delta = (current_hidden - hidden_states if i == 0 else current_hidden).norm().item()
        
        if i < 3 or i == num_layers - 1:  # 只打印前3层和最后1层
            print(f"  Layer {i:>2}: shape={current_hidden.shape}, "
                  f"last_token[:5]=[{', '.join(f'{v:.3f}' for v in after_vals)}], "
                  f"norm={current_hidden[0, -1].norm().item():.2f}")
        elif i == 3:
            print(f"  ... (中间 {num_layers - 4} 层省略, 结构相同) ...")
    
    print()
    print(f"  📊 经过 {num_layers} 层后:")
    print(f"  hidden_states shape: {current_hidden.shape}")
    print(f"  最后一个 token 的向量 (前 10 值): {current_hidden[0, -1, :10].tolist()}")
    
    # --------------------------------------------------
    # 4. Step 4: Final Norm + LM Head
    # --------------------------------------------------
    section("Step 4: Final Norm + LM Head — 向量转概率")
    
    # Final normalization
    if hasattr(model.model, 'norm'):
        final_norm = model.model.norm
    elif hasattr(model.model, 'ln_f'):
        final_norm = model.model.ln_f
    else:
        final_norm = None
    
    if final_norm is not None:
        with torch.no_grad():
            normed = final_norm(current_hidden)
        print(f"  Final Norm 后 shape: {normed.shape}")
    else:
        normed = current_hidden
    
    # LM Head
    lm_head = model.lm_head
    print(f"  LM Head 权重 shape: {lm_head.weight.shape}")
    print(f"    → (vocab_size={lm_head.weight.shape[0]}, hidden_dim={lm_head.weight.shape[1]})")
    
    with torch.no_grad():
        logits = lm_head(normed)
    
    print(f"  Logits shape: {logits.shape}")
    print(f"    → (batch={logits.shape[0]}, seq_len={logits.shape[1]}, vocab_size={logits.shape[2]})")
    
    # 只看最后一个位置的 logits (预测下一个 token)
    last_logits = logits[0, -1, :]
    print(f"  最后位置的 logits: min={last_logits.min().item():.2f}, max={last_logits.max().item():.2f}, mean={last_logits.float().mean().item():.2f}")
    
    # --------------------------------------------------
    # 5. Step 5: 采样
    # --------------------------------------------------
    section("Step 5: Sampling — 选择下一个 token")
    
    # Temperature
    temperature = 0.7
    scaled_logits = last_logits.float() / temperature
    
    # Softmax → 概率分布
    probs = F.softmax(scaled_logits, dim=-1)
    
    print(f"  Temperature: {temperature}")
    print(f"  概率分布统计:")
    print(f"    最大概率: {probs.max().item():.4f} (token: '{tokenizer.decode([probs.argmax().item()])}')")
    print(f"    最小概率: {probs.min().item():.8f}")
    print(f"    概率之和: {probs.sum().item():.6f}")
    
    # Top-10 候选
    top_k = 10
    top_probs, top_indices = probs.topk(top_k)
    
    print(f"\n  Top-{top_k} 候选 token:")
    for i, (p, idx) in enumerate(zip(top_probs, top_indices)):
        token_str = tokenizer.decode([idx.item()])
        bar = "█" * int(p.item() * 100)
        print(f"    {i+1:>2}. '{token_str}' (ID={idx.item()}) P={p.item():.4f} {bar}")
    
    # Greedy
    greedy_token = probs.argmax()
    print(f"\n  Greedy 选择: '{tokenizer.decode([greedy_token.item()])}'")
    
    # Sampling
    sampled_token = torch.multinomial(probs, num_samples=1)
    print(f"  Random Sampling: '{tokenizer.decode([sampled_token.item()])}'")
    
    # --------------------------------------------------
    # 6. 完整的手动 autoregressive 生成
    # --------------------------------------------------
    section("Step 6: 手动 Autoregressive 生成 (完整循环)")
    
    prompt = "The GPU is"
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    max_new_tokens = 30
    
    print(f"  Prompt: '{prompt}'")
    print(f"  Max new tokens: {max_new_tokens}")
    print()
    print("  生成过程 (逐 token):")
    
    generated_ids = input_ids.clone()
    past_key_values = None  # KV Cache
    
    start = time.perf_counter()
    
    for step in range(max_new_tokens):
        with torch.no_grad():
            if past_key_values is None:
                # Prefill: 第一次, 处理完整 prompt
                outputs = model(
                    input_ids=generated_ids,
                    use_cache=True,
                )
                timing_label = "prefill"
            else:
                # Decode: 后续, 只处理最新的 1 个 token
                outputs = model(
                    input_ids=generated_ids[:, -1:],
                    past_key_values=past_key_values,
                    use_cache=True,
                )
                timing_label = "decode"
        
        past_key_values = outputs.past_key_values
        next_logits = outputs.logits[:, -1, :].float()
        
        # 采样
        probs = F.softmax(next_logits / 0.7, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        
        generated_ids = torch.cat([generated_ids, next_token], dim=1)
        
        token_str = tokenizer.decode(next_token[0])
        top_prob = probs.max().item()
        
        # 检查停止条件
        if next_token.item() == tokenizer.eos_token_id:
            print(f"    Step {step+1:>3} [{timing_label}]: <EOS> (停止)")
            break
        
        if step < 10 or step == max_new_tokens - 1:
            # KV Cache 大小
            if past_key_values is not None:
                kv_size = sum(
                    k.numel() * k.element_size() + v.numel() * v.element_size()
                    for k, v in past_key_values
                ) / 1024**2
            else:
                kv_size = 0
            
            print(f"    Step {step+1:>3} [{timing_label:>7}]: '{token_str}' "
                  f"(P={top_prob:.3f}, KV Cache={kv_size:.1f}MB)")
        elif step == 10:
            print(f"    ... (后续步骤省略) ...")
    
    elapsed = time.perf_counter() - start
    full_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    num_new = generated_ids.shape[1] - input_ids.shape[1]
    
    print()
    print(f"  ✅ 生成完成!")
    print(f"  完整输出: '{full_text}'")
    print(f"  新 token 数: {num_new}")
    print(f"  总耗时: {elapsed:.2f}s ({num_new/elapsed:.1f} tokens/s)")
    
    # KV Cache 最终大小
    if past_key_values is not None:
        total_kv = sum(
            k.numel() * k.element_size() + v.numel() * v.element_size()
            for k, v in past_key_values
        )
        print(f"  最终 KV Cache 大小: {total_kv/1024**2:.2f} MB")
        print(f"  KV Cache 结构: {len(past_key_values)} layers × (K, V)")
        k0, v0 = past_key_values[0]
        print(f"  单层 K shape: {k0.shape}")
        print(f"  单层 V shape: {v0.shape}")
        print(f"    → (batch, num_kv_heads, seq_len, head_dim)")
    
    # 清理
    del model
    torch.cuda.empty_cache()
    
    print()
    print("✅ 手动推理完成! 你现在理解了 LLM 推理的每一步")
    print("📝 下一步: 阅读 05_cuda_kernels/cuda_kernels_guide.md")


if __name__ == "__main__":
    main()
