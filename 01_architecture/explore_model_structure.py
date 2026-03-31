#!/usr/bin/env python3
"""
LLaMA 3 模型结构交互式探索
============================================================================
目的: 加载 LLaMA 3 模型, 打印每一层的结构、参数量、tensor shape
      帮助你建立对模型"长什么样"的直观理解
      
用法: python3 explore_model_structure.py
============================================================================
"""

import torch
import sys
import os
import glob

def format_num(n):
    """格式化大数字"""
    if n >= 1e9:
        return f"{n/1e9:.2f}B"
    elif n >= 1e6:
        return f"{n/1e6:.2f}M"
    elif n >= 1e3:
        return f"{n/1e3:.2f}K"
    return str(n)

def explore_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
    from safetensors import safe_open
    
    # --------------------------------------------------
    # 1. 加载配置 (不加载权重, 快速查看结构)
    # --------------------------------------------------
    #model_id = "meta-llama/Llama-3-8B-Instruct"
    model_id = "/home/yanxw/.cache/modelscope/hub/models/LLM-Research/Meta-Llama-3-8B-Instruct"
    fallback_id = "Qwen/Qwen2.5-0.5B-Instruct"
    
#    shard_path = os.path.join(model_id, "model-00001-of-00004.safetensors")
    shard_files = sorted(glob.glob(os.path.join(model_id, "model-*.safetensors")))
    print("=" * 70)
    print("  LLaMA 3 模型结构探索")
    print("=" * 70)
    print()
    
    # 尝试加载配置
    try:
        config = AutoConfig.from_pretrained(model_id)
        used_model = model_id
    except Exception:
        print(f"⚠️  无法加载 {model_id}, 使用替代模型 {fallback_id}")
        config = AutoConfig.from_pretrained(fallback_id)
        used_model = fallback_id
    
    print(f"📦 模型: {used_model}")
    print(f"📋 架构类型: {config.model_type}")
    print()
    
    # --------------------------------------------------
    # 2. 打印模型配置
    # --------------------------------------------------
    print("┌─────────────────────────────────────────────────┐")
    print("│            模型配置 (Config)                      │")
    print("├───────────────────────┬─────────────────────────┤")
    
    config_items = [
        ("hidden_size", "隐藏维度"),
        ("intermediate_size", "FFN中间维度"),
        ("num_hidden_layers", "Transformer层数"),
        ("num_attention_heads", "注意力头数(Q)"),
        ("num_key_value_heads", "KV头数(GQA)"),
        ("head_dim", "每头维度"),
        ("vocab_size", "词表大小"),
        ("max_position_embeddings", "最大位置"),
        ("rms_norm_eps", "RMSNorm epsilon"),
        ("rope_theta", "RoPE theta"),
        ("torch_dtype", "数据类型"),
    ]
    
    for attr, desc in config_items:
        val = getattr(config, attr, "N/A")
        print(f"│ {desc:<20} │ {str(val):<23} │")
    
    print("└───────────────────────┴─────────────────────────┘")
    print()
    
    # --------------------------------------------------
    # 3. 加载完整模型
    # --------------------------------------------------
    print("🔄 加载完整模型到 GPU (float16)...")
    
    try:
        model = AutoModelForCausalLM.from_pretrained(
            used_model,
            torch_dtype=torch.float16,
            device_map="auto",
        )
    except Exception as e:
        print(f"GPU加载失败 ({e}), 尝试CPU...")
        model = AutoModelForCausalLM.from_pretrained(
            used_model,
            torch_dtype=torch.float32,
        )
    
    print(f"✅ 模型加载完成!")
    print()
    
    # --------------------------------------------------
    # 4. 打印模型结构树
    # --------------------------------------------------
    print("┌─────────────────────────────────────────────────────────────────┐")
    print("│                    模型结构树                                     │")
    print("└─────────────────────────────────────────────────────────────────┘")
    print()
    
    total_params = 0
    layer_params = {}
    
    for name, param in model.named_parameters():
        total_params += param.numel()
        # 按层分组
        parts = name.split('.')
        if len(parts) > 2 and parts[1] == 'layers':
            layer_key = f"layers.{parts[2]}"
        else:
            layer_key = parts[0] if len(parts) > 0 else name
        
        if layer_key not in layer_params:
            layer_params[layer_key] = 0
        layer_params[layer_key] += param.numel()
    
    print(f"📊 总参数量: {format_num(total_params)} ({total_params:,})")
    print(f"📊 模型大小 (FP16): {total_params * 2 / 1024**3:.2f} GB")
    print(f"📊 模型大小 (FP32): {total_params * 4 / 1024**3:.2f} GB")
    print(f"📊 模型大小 (INT4): {total_params * 0.5 / 1024**3:.2f} GB")
    print()
    print("=" * 80)
    print("检查所有模型分片")
    print("=" * 80)

    total_tensors = 0
    total_size = 0
    for shard_file in shard_files:
        file_size = os.path.getsize(shard_file) / 1024**3
        total_size += file_size

        with safe_open(shard_file, framework="pt") as f:
            keys = f.keys()
            print(f"分片1包含 {len(keys)} 个张量")
            print("前10个张量:")
            for key in list(keys)[:10]:
                tensor = f.get_tensor(key)
                print(f"  {key}: {tensor.shape}")

    for shard_file in shard_files:
        file_size = os.path.getsize(shard_file) / 1024**3
        total_size += file_size
    
        with safe_open(shard_file, framework="pt") as f:
            keys = f.keys()
            num_tensors = len(keys)
            total_tensors += num_tensors
    
            print(f"\n📦 {os.path.basename(shard_file)}")
            print(f"   大小: {file_size:.2f} GB")
            print(f"   张量数: {num_tensors}")
            print(f"   前5个张量:")
            for i, key in enumerate(list(keys)[:5]):
                tensor = f.get_tensor(key)
                print(f"     {key[:50]:50s} {list(tensor.shape)}")
    
    print("\n" + "=" * 80)
    print(f"总计:")
    print(f"  文件数: {len(shard_files)}")
    print(f"  总大小: {total_size:.2f} GB")
    print(f"  总张量数: {total_tensors}")
    print("=" * 80)

    # --------------------------------------------------
    # 5. 逐层详细结构
    # --------------------------------------------------
    print("📋 逐层参数详情:")
    print("-" * 80)
    print(f"{'层名称':<50} {'Shape':<25} {'参数量':<12} {'大小(FP16)'}")
    print("-" * 80)
    
    for name, param in model.named_parameters():
        shape_str = str(list(param.shape))
        num = param.numel()
        size_mb = num * 2 / 1024**2  # FP16
        print(f"  {name:<48} {shape_str:<25} {format_num(num):<12} {size_mb:.2f} MB")
    
    print("-" * 80)
    print()
    
    # --------------------------------------------------
    # 6. 分析单层 Transformer Block
    # --------------------------------------------------
    print("🔍 单层 Transformer Block 详细分析 (Layer 0):")
    print("=" * 60)
    
    layer0_params = {}
    for name, param in model.named_parameters():
        if 'layers.0.' in name:
            short_name = name.split('layers.0.')[-1]
            layer0_params[short_name] = param
            
    # 按类别分组
    categories = {
        "Self-Attention (输入投影)": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
        "Self-Attention (输出投影)": ["self_attn.o_proj"],
        "FFN (SwiGLU)": ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"],
        "Normalization": ["input_layernorm", "post_attention_layernorm"],
    }
    
    for cat_name, prefixes in categories.items():
        cat_total = 0
        print(f"\n  📂 {cat_name}:")
        for prefix in prefixes:
            for pname, param in layer0_params.items():
                if pname.startswith(prefix):
                    shape_str = str(list(param.shape))
                    num = param.numel()
                    cat_total += num
                    print(f"    {pname:<40} {shape_str:<20} {format_num(num)}")
        print(f"    {'小计:':<40} {'':20} {format_num(cat_total)}")
    
    print()
    
    # --------------------------------------------------
    # 7. GQA 可视化
    # --------------------------------------------------
    num_heads = config.num_attention_heads
    num_kv_heads = getattr(config, 'num_key_value_heads', num_heads)
    group_size = num_heads // num_kv_heads
    
    print("🔍 GQA (Grouped Query Attention) 可视化:")
    print(f"  Q heads: {num_heads}, KV heads: {num_kv_heads}, Group size: {group_size}")
    print()
    
    if group_size > 1:
        print("  Q heads:  ", end="")
        for i in range(min(num_heads, 16)):
            if i > 0 and i % group_size == 0:
                print("│", end="")
            print(f"Q{i:02d} ", end="")
        if num_heads > 16:
            print("...")
        print()
        
        print("            ", end="")
        for i in range(min(num_heads, 16)):
            if i > 0 and i % group_size == 0:
                print("│", end="")
            if i % group_size == group_size // 2:
                print(" ↓  ", end="")
            else:
                print("    ", end="")
        print()
        
        print("  KV heads: ", end="")
        for i in range(min(num_kv_heads, 16)):
            print(f" KV{i:02d}" + " " * (group_size * 4 - 5), end="│")
        print()
    
    print()
    
    # --------------------------------------------------
    # 8. 做一次前向传播, 观察中间 tensor
    # --------------------------------------------------
    print("🔄 执行一次前向传播, 观察中间 tensor shapes:")
    print("=" * 60)
    
    tokenizer = AutoTokenizer.from_pretrained(used_model)
    text = "Hello, I am a large language model"
    inputs = tokenizer(text, return_tensors="pt")
    
    print(f"  输入文本: '{text}'")
    print(f"  Token IDs: {inputs['input_ids'].tolist()}")
    print(f"  Token IDs shape: {inputs['input_ids'].shape}")
    print()
    
    # Move to model device
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # 注册 hooks 捕获中间 tensor
    intermediate = {}
    hooks = []
    
    def make_hook(name):
        def hook(module, input, output):
            if isinstance(output, tuple):
                intermediate[name] = output[0].shape
            elif isinstance(output, torch.Tensor):
                intermediate[name] = output.shape
        return hook
    
    # 注册到关键层
    for name, module in model.named_modules():
        if any(key in name for key in ['embed', 'layers.0.self_attn', 'layers.0.mlp', 
                                        'layers.0.input_layernorm', 'norm', 'lm_head']):
            hooks.append(module.register_forward_hook(make_hook(name)))
    
    # 前向传播
    with torch.no_grad():
        outputs = model(**inputs)
    
    # 打印中间结果
    print("  中间 Tensor Shapes:")
    print(f"  {'层名称':<50} {'Shape'}")
    print("  " + "-" * 70)
    for name, shape in intermediate.items():
        print(f"  {name:<50} {shape}")
    
    print(f"\n  最终 logits shape: {outputs.logits.shape}")
    print(f"  (batch_size, seq_len, vocab_size) = {tuple(outputs.logits.shape)}")
    
    # 清理 hooks
    for h in hooks:
        h.remove()
    
    # --------------------------------------------------
    # 9. 显存使用统计
    # --------------------------------------------------
    if torch.cuda.is_available():
        print()
        print("📊 GPU 显存使用统计:")
        print(f"  已分配: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
        print(f"  已缓存: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
        print(f"  峰值:   {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")
    
    # 清理
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    print()
    print("✅ 模型结构探索完成!")
    print("📝 下一步: 阅读 02_software_stack/software_stack_guide.md")

if __name__ == "__main__":
    explore_model()
