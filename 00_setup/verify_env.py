#!/usr/bin/env python3
"""
环境验证脚本 — 确保所有组件正常工作
============================================================================
目的: 逐项验证 GPU、CUDA、PyTorch、模型加载等功能
用法: python3 verify_env.py
============================================================================
"""

import sys
import os

def check(name, func):
    """运行一个检查项"""
    try:
        result = func()
        print(f"  ✅ {name}: {result}")
        return True
    except Exception as e:
        print(f"  ❌ {name}: {e}")
        return False

def main():
    print("=" * 60)
    print("  LLaMA 3 学习环境 — 完整验证")
    print("=" * 60)
    print()
    
    all_ok = True
    
    # --------------------------------------------------
    # 1. GPU & CUDA 检查
    # --------------------------------------------------
    print("[1] GPU & CUDA 检查")
    print("-" * 40)
    
    all_ok &= check("PyTorch 版本", lambda: __import__('torch').__version__)
    
    import torch
    all_ok &= check("CUDA 可用", lambda: f"{torch.cuda.is_available()}")

    if torch.cuda.is_available():
        all_ok &= check("GPU 名称", lambda: torch.cuda.get_device_name(0))
        all_ok &= check("GPU 显存", lambda: f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        all_ok &= check("CUDA 版本", lambda: torch.version.cuda)
        all_ok &= check("cuDNN 版本", lambda: str(torch.backends.cudnn.version()))
        
        # 简单的 GPU 计算测试
        def gpu_compute_test():
            a = torch.randn(1000, 1000, device='cuda')
            b = torch.randn(1000, 1000, device='cuda')
            c = torch.mm(a, b)  # 矩阵乘法
            torch.cuda.synchronize()
            return f"1000x1000 矩阵乘法成功, 结果 shape={c.shape}"
        all_ok &= check("GPU 计算测试", gpu_compute_test)
        
        # 测试 float16 支持 (推理中常用)
        def fp16_test():
            a = torch.randn(100, 100, device='cuda', dtype=torch.float16)
            b = torch.randn(100, 100, device='cuda', dtype=torch.float16)
            c = torch.mm(a, b)
            return f"FP16 矩阵乘法成功"
        all_ok &= check("FP16 支持", fp16_test)
        
        # 测试 bfloat16 支持
        def bf16_test():
            if torch.cuda.is_bf16_supported():
                a = torch.randn(100, 100, device='cuda', dtype=torch.bfloat16)
                return "BF16 支持 ✓"
            else:
                return "BF16 不支持 (非必需)"
        all_ok &= check("BF16 支持", bf16_test)
    
    print()
    
    # --------------------------------------------------
    # 2. Python 包检查
    # --------------------------------------------------
    print("[2] Python 包检查")
    print("-" * 40)
    
    packages = [
        ("transformers", "Hugging Face Transformers"),
        ("modelscope", "ModelScope (模型下载)"),
        ("accelerate", "Accelerate (混合精度/多GPU)"),
        ("bitsandbytes", "bitsandbytes (量化)"),
        ("peft", "PEFT (LoRA微调)"),
        ("datasets", "Datasets (数据集)"),
        ("sentencepiece", "SentencePiece (Tokenizer)"),
        ("tiktoken", "tiktoken (Tokenizer)"),
        ("scipy", "SciPy (科学计算)"),
    ]
    
    for pkg_name, desc in packages:
        def make_check(p):
            def f():
                mod = __import__(p)
                ver = getattr(mod, '__version__', 'unknown')
                return ver
            return f
        all_ok &= check(f"{desc}", make_check(pkg_name))
    
    print()
    
    # --------------------------------------------------
    # 3. 模型加载测试
    # --------------------------------------------------
    print("[3] 模型加载测试")
    print("-" * 40)
    
    def test_model_load():
        from transformers import AutoTokenizer, AutoModelForCausalLM
        
        # 从 ModelScope 缓存中获取本地模型路径
        model_candidates = []
        
        # 优先使用 ModelScope 下载的 LLaMA 3 8B
        try:
            from modelscope import snapshot_download
            ms_model_id = "LLM-Research/Meta-Llama-3-8B-Instruct"
            print(f"    从 ModelScope 缓存查找: {ms_model_id}")
            local_dir = snapshot_download(ms_model_id)
            model_candidates.append(local_dir)
            print(f"    找到本地路径: {local_dir}")
        except Exception as e:
            print(f"    ⚠️  ModelScope 模型未找到: {e}")
        
        # Fallback: 也可以尝试 Hugging Face 模型 ID
        model_candidates.append("Qwen/Qwen2.5-0.5B-Instruct")
        
        for model_id in model_candidates:
            try:
                print(f"    尝试加载: {model_id}")
                tokenizer = AutoTokenizer.from_pretrained(
                    model_id, trust_remote_code=True
                )
                
                # 先尝试 GPU, 如果显存不够就用 CPU
                try:
                    model = AutoModelForCausalLM.from_pretrained(
                        model_id,
                        torch_dtype=torch.float16,
                        device_map="auto",
                        trust_remote_code=True,
                    )
                    device = "GPU"
                except Exception:
                    model = AutoModelForCausalLM.from_pretrained(
                        model_id,
                        torch_dtype=torch.float32,
                        trust_remote_code=True,
                    )
                    device = "CPU"
                
                # 简单推理测试
                inputs = tokenizer("Hello, I am", return_tensors="pt")
                if device == "GPU":
                    inputs = {k: v.to(model.device) for k, v in inputs.items()}
                
                with torch.no_grad():
                    outputs = model.generate(**inputs, max_new_tokens=20)
                
                text = tokenizer.decode(outputs[0], skip_special_tokens=True)
                
                # 清理 GPU 显存
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                return f"成功! [{device}] 模型={model_id}\n    生成文本: {text[:80]}..."
                
            except Exception as e:
                print(f"    ⚠️  {model_id} 加载失败: {str(e)[:60]}")
                continue
        
        return "所有候选模型都无法加载, 请检查网络/授权"
    
    all_ok &= check("模型加载与推理", test_model_load)
    
    print()
    
    # --------------------------------------------------
    # 4. CUDA Profiling 能力检查
    # --------------------------------------------------
    print("[4] Profiling 能力检查")
    print("-" * 40)
    
    def test_profiler():
        from torch.profiler import profile, ProfilerActivity
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=True,
        ) as prof:
            a = torch.randn(256, 256, device='cuda')
            b = torch.randn(256, 256, device='cuda')
            c = torch.mm(a, b)
            torch.cuda.synchronize()
        
        events = prof.key_averages()
        cuda_events = [e for e in events if getattr(e, 'device_time', 0) > 0 or getattr(e, 'cuda_time', 0) > 0]
        return f"捕获到 {len(cuda_events)} 个 CUDA 事件"
    
    if torch.cuda.is_available():
        all_ok &= check("PyTorch Profiler", test_profiler)
    
    print()
    
    # --------------------------------------------------
    # 结果总结
    # --------------------------------------------------
    print("=" * 60)
    if all_ok:
        print("  🎉 所有检查通过! 环境已就绪!")
        print("  下一步: 阅读 01_architecture/architecture_guide.md")
    else:
        print("  ⚠️  部分检查未通过, 请根据上面的提示修复")
    print("=" * 60)


if __name__ == "__main__":
    main()
