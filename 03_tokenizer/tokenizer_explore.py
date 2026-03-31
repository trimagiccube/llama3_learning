#!/usr/bin/env python3
"""
Tokenizer 实践探索
============================================================================
目的: 实际操作 LLaMA 3 的 Tokenizer, 理解文本→数字→文本的过程
用法: python3 tokenizer_explore.py
============================================================================
"""

from transformers import AutoTokenizer


def section(title):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}\n")


def main():
    # 加载 tokenizer
    model_id = "meta-llama/Llama-3.2-1B-Instruct"
    fallback_id = "Qwen/Qwen2.5-0.5B-Instruct"
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        used_model = model_id
    except Exception:
        print(f"⚠️  使用替代 tokenizer: {fallback_id}")
        tokenizer = AutoTokenizer.from_pretrained(fallback_id)
        used_model = fallback_id
    
    print(f"📦 Tokenizer: {used_model}")
    print(f"📋 词表大小: {tokenizer.vocab_size}")
    print(f"📋 类型: {type(tokenizer).__name__}")
    
    # --------------------------------------------------
    # 1. 基础编码/解码
    # --------------------------------------------------
    section("1. 基础编码/解码")
    
    texts = [
        "Hello, world!",
        "你好世界",
        "GPU is great for matrix multiplication",
        "CUDA kernel launch overhead",
        "The quick brown fox jumps over the lazy dog",
    ]
    
    for text in texts:
        tokens = tokenizer.encode(text)
        decoded = tokenizer.decode(tokens)
        token_strs = [tokenizer.decode([t]) for t in tokens]
        
        print(f"  文本: '{text}'")
        print(f"  Token IDs: {tokens}")
        print(f"  Token 数量: {len(tokens)}")
        print(f"  各 Token: {token_strs}")
        print(f"  解码回: '{decoded}'")
        
        # 计算压缩率
        ratio = len(text) / len(tokens) if tokens else 0
        print(f"  压缩率: {ratio:.1f} 字符/token")
        print()
    
    # --------------------------------------------------
    # 2. 特殊 Token
    # --------------------------------------------------
    section("2. 特殊 Token")
    
    print("  特殊 Token 列表:")
    special_tokens = tokenizer.all_special_tokens
    special_ids = tokenizer.all_special_ids
    
    for token, tid in zip(special_tokens[:20], special_ids[:20]):
        print(f"    {token:<40} → ID: {tid}")
    
    print(f"\n  BOS (Begin of Sequence): {tokenizer.bos_token} → {tokenizer.bos_token_id}")
    print(f"  EOS (End of Sequence):   {tokenizer.eos_token} → {tokenizer.eos_token_id}")
    
    pad_token = tokenizer.pad_token
    print(f"  PAD:                     {pad_token} → {tokenizer.pad_token_id}")
    
    # --------------------------------------------------
    # 3. 对话模板
    # --------------------------------------------------
    section("3. 对话模板 (Chat Template)")
    
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is a GPU?"},
    ]
    
    try:
        formatted = tokenizer.apply_chat_template(messages, tokenize=False)
        print("  对话消息:")
        for msg in messages:
            print(f"    [{msg['role']}]: {msg['content']}")
        print()
        print("  格式化后的文本:")
        print(f"  {repr(formatted[:200])}")
        print()
        
        tokens = tokenizer.apply_chat_template(messages, tokenize=True)
        print(f"  Token 数量: {len(tokens)}")
        print(f"  前 20 个 Token: {tokens[:20]}")
    except Exception as e:
        print(f"  ⚠️  Chat template 不可用: {e}")
    
    # --------------------------------------------------
    # 4. 编码效率对比
    # --------------------------------------------------
    section("4. 不同类型文本的编码效率")
    
    test_texts = {
        "英文普通文本": "The transformer architecture has revolutionized natural language processing.",
        "英文代码": "def forward(self, x): return self.linear(self.relu(x))",
        "中文文本": "大语言模型是基于Transformer架构的深度学习模型。",
        "数字序列": "3.14159265358979323846264338327950288",
        "特殊字符": "!@#$%^&*()_+-=[]{}|;':\",./<>?",
        "重复文本": "ha " * 20,
        "GPU 术语": "NVIDIA RTX 4060 Ti supports CUDA 12.4 with 8GB GDDR6X VRAM",
    }
    
    print(f"  {'文本类型':<16} {'字符数':<8} {'Token数':<8} {'字符/Token':<10}")
    print("  " + "-" * 46)
    
    for desc, text in test_texts.items():
        tokens = tokenizer.encode(text)
        ratio = len(text) / len(tokens) if tokens else 0
        print(f"  {desc:<16} {len(text):<8} {len(tokens):<8} {ratio:<10.2f}")
    
    # --------------------------------------------------
    # 5. 子词分析
    # --------------------------------------------------
    section("5. 子词 (Subword) 分析")
    
    print("  观察长词如何被拆分成子词:")
    print()
    
    long_words = [
        "antidisestablishmentarianism",
        "supercalifragilisticexpialidocious",
        "Transformer",
        "backpropagation",
        "GPU",
        "NVIDIA",
        "CUDA",
        "矩阵乘法",
    ]
    
    for word in long_words:
        tokens = tokenizer.encode(word, add_special_tokens=False)
        parts = [tokenizer.decode([t]) for t in tokens]
        print(f"  '{word}'")
        print(f"    → {len(tokens)} tokens: {parts}")
        print()
    
    # --------------------------------------------------
    # 6. 位置和 ID 映射
    # --------------------------------------------------
    section("6. Token ID 空间探索")
    
    print("  词表前 20 个 token:")
    for i in range(20):
        token_str = tokenizer.decode([i])
        print(f"    ID {i:>6} → {repr(token_str)}")
    
    print(f"\n  词表后 10 个 token (ID {tokenizer.vocab_size-10} to {tokenizer.vocab_size-1}):")
    for i in range(max(0, tokenizer.vocab_size - 10), tokenizer.vocab_size):
        try:
            token_str = tokenizer.decode([i])
            print(f"    ID {i:>6} → {repr(token_str)}")
        except:
            print(f"    ID {i:>6} → (无法解码)")
    
    # --------------------------------------------------
    # 7. GPU 相关: Tokenizer 的性能
    # --------------------------------------------------
    section("7. Tokenizer 性能测试")
    
    import time
    
    # 准备测试文本
    test_text = "The transformer architecture " * 100  # ~3000 字符
    
    # 编码性能
    start = time.perf_counter()
    for _ in range(100):
        _ = tokenizer.encode(test_text)
    encode_time = (time.perf_counter() - start) / 100
    
    tokens = tokenizer.encode(test_text)
    
    # 解码性能
    start = time.perf_counter()
    for _ in range(100):
        _ = tokenizer.decode(tokens)
    decode_time = (time.perf_counter() - start) / 100
    
    print(f"  文本长度: {len(test_text)} 字符")
    print(f"  Token 数量: {len(tokens)}")
    print(f"  编码时间: {encode_time*1000:.2f} ms ({len(test_text)/encode_time/1e6:.1f} M chars/s)")
    print(f"  解码时间: {decode_time*1000:.2f} ms ({len(tokens)/decode_time/1e6:.1f} M tokens/s)")
    print()
    print("  💡 Tokenizer 运行在 CPU 上, 不使用 GPU")
    print("  💡 对于 LLM 推理, Tokenizer 时间远小于模型计算时间")
    print("  💡 但对于大批量处理, Tokenizer 可能成为预处理瓶颈")
    
    print()
    print("✅ Tokenizer 探索完成!")
    print("📝 下一步: 阅读 04_inference/inference_guide.md")


if __name__ == "__main__":
    main()
