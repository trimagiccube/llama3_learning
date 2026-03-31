#!/bin/bash
# ============================================================================
# LLaMA 3 学习环境搭建脚本
# ============================================================================
# 目的: 安装所有必需的 Python 包并下载模型
# 环境: Ubuntu 22.04 | RTX 4060 Ti (8GB) | CUDA 12.4 | Python 3.10
# 
# 用法: bash setup_env.sh
# ============================================================================

set -e

echo "============================================"
echo "  LLaMA 3 学习环境搭建"
echo "============================================"
echo ""

# --------------------------------------------------
# 0. 检查基础环境
# --------------------------------------------------
echo "[0/5] 检查基础环境..."

# 检查 GPU
if ! command -v nvidia-smi &> /dev/null; then
    echo "❌ 未检测到 nvidia-smi, 请确保安装了 NVIDIA 驱动"
    exit 1
fi

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader | head -1)
echo "  ✅ GPU: $GPU_NAME ($GPU_MEM)"

# 检查 Python
PYTHON_VER=$(python3 --version 2>&1)
echo "  ✅ $PYTHON_VER"

# 检查磁盘空间
DISK_AVAIL=$(df -h /home/ | tail -1 | awk '{print $4}')
echo "  ⚠️  磁盘剩余空间: $DISK_AVAIL (建议至少 15GB)"
echo ""

# --------------------------------------------------
# 1. 安装/升级 Python 包
# --------------------------------------------------
echo "[1/5] 安装 Python 依赖包..."
echo "  这些包构成了 LLM 推理和训练的核心软件栈:"
echo "  - torch: PyTorch 深度学习框架 (你已有)"
echo "  - transformers: Hugging Face 模型库 (加载/运行 LLaMA)"
echo "  - modelscope: ModelScope 模型下载 (国内镜像)"
echo "  - accelerate: 多 GPU/混合精度加速"
echo "  - bitsandbytes: 量化支持 (INT8/INT4)"
echo "  - peft: 参数高效微调 (LoRA)"
echo "  - datasets: Hugging Face 数据集库"
echo "  - sentencepiece: Tokenizer 后端"
echo "  - protobuf: 序列化支持"
echo ""

pip3 install --upgrade \
    transformers \
    modelscope \
    accelerate \
    bitsandbytes \
    peft \
    datasets \
    sentencepiece \
    protobuf \
    tiktoken \
    scipy \
    2>&1 | tail -5

echo "  ✅ Python 包安装完成"
echo ""

# --------------------------------------------------
# 2. 安装 Profiling 工具
# --------------------------------------------------
echo "[2/5] 安装性能分析工具..."
echo "  - tensorboard: 可视化训练/推理指标"
echo "  - py-spy: Python 性能 profiler"
echo ""

pip3 install --upgrade \
    tensorboard \
    torch-tb-profiler \
    2>&1 | tail -3

echo "  ✅ Profiling 工具安装完成"
echo ""

# --------------------------------------------------
# 3. 配置 ModelScope (国内模型下载源)
# --------------------------------------------------
echo "[3/5] 配置 ModelScope..."
echo ""
echo "  LLaMA 3 模型从 ModelScope (https://modelscope.cn) 下载."
echo "  相比 Hugging Face, ModelScope 国内访问更快且无需授权."
echo "  模型页面: https://modelscope.cn/models/LLM-Research/Meta-Llama-3-8B-Instruct"
echo ""

# 检查 modelscope 是否可用
if python3 -c "import modelscope" 2>/dev/null; then
    echo "  ✅ ModelScope SDK 已安装"
else
    echo "  ⚠️  ModelScope SDK 未安装, 正在安装..."
    pip3 install modelscope 2>&1 | tail -3
fi
echo ""

# --------------------------------------------------
# 4. 从 ModelScope 下载模型
# --------------------------------------------------
echo "[4/5] 从 ModelScope 下载模型..."
echo ""
echo "  从 https://modelscope.cn 下载 LLaMA 3 模型."
echo "  模型: LLM-Research/Meta-Llama-3-8B-Instruct (~16GB)"
echo "  缓存目录: ~/.cache/modelscope/hub/"
echo ""
echo "  下载方式优先级:"
echo "    1. ModelScope SDK (snapshot_download)"
echo "    2. 命令行: modelscope download --model LLM-Research/Meta-Llama-3-8B-Instruct"
echo "    3. Git LFS: git clone https://www.modelscope.cn/LLM-Research/Meta-Llama-3-8B-Instruct.git"
echo ""

python3 << 'PYEOF'
import sys
import os

try:
    from modelscope import snapshot_download
    
    model_id = "LLM-Research/Meta-Llama-3-8B-Instruct"
    print(f"  正在从 ModelScope 下载 {model_id}...")
    print(f"  缓存目录: ~/.cache/modelscope/hub/")
    print(f"  (首次下载约 16GB, 请耐心等待)")
    
    try:
        model_dir = snapshot_download(model_id)
        print(f"  ✅ 模型下载成功: {model_dir}")
    except Exception as e:
        print(f"  ❌ 下载失败: {e}")
        print(f"  你也可以手动用命令行下载:")
        print(f"    modelscope download --model {model_id}")
        print(f"  或用 Git LFS 下载:")
        print(f"    git lfs install")
        print(f"    git clone https://www.modelscope.cn/{model_id}.git")
        sys.exit(1)
        
except ImportError:
    print("  ❌ modelscope 未安装, 请先运行: pip install modelscope")
    sys.exit(1)
PYEOF

echo ""

# --------------------------------------------------
# 5. 验证安装
# --------------------------------------------------
echo "[5/5] 验证安装..."
echo ""

python3 << 'PYEOF'
import sys

checks = []

# Check PyTorch
try:
    import torch
    gpu_ok = torch.cuda.is_available()
    checks.append(("PyTorch " + torch.__version__, gpu_ok, 
                   f"CUDA: {torch.cuda.get_device_name(0)}" if gpu_ok else "No CUDA"))
except:
    checks.append(("PyTorch", False, "Not installed"))

# Check Transformers
try:
    import transformers
    checks.append(("Transformers " + transformers.__version__, True, "OK"))
except:
    checks.append(("Transformers", False, "Not installed"))

# Check Accelerate
try:
    import accelerate
    checks.append(("Accelerate " + accelerate.__version__, True, "OK"))
except:
    checks.append(("Accelerate", False, "Not installed"))

# Check bitsandbytes
try:
    import bitsandbytes
    checks.append(("bitsandbytes " + bitsandbytes.__version__, True, "OK"))
except:
    checks.append(("bitsandbytes", False, "Not installed"))

# Check PEFT
try:
    import peft
    checks.append(("PEFT " + peft.__version__, True, "OK"))
except:
    checks.append(("PEFT", False, "Not installed"))

# Print results
print("  ┌─────────────────────────────────────────────┐")
print("  │          环境验证结果                          │")
print("  ├──────────────────┬────────┬─────────────────┤")
print("  │ 组件             │ 状态   │ 备注             │")
print("  ├──────────────────┼────────┼─────────────────┤")
for name, ok, note in checks:
    status = "✅" if ok else "❌"
    print(f"  │ {name:<16} │ {status}     │ {note:<15} │")
print("  └──────────────────┴────────┴─────────────────┘")

failed = [c for c in checks if not c[1]]
if failed:
    print(f"\n  ⚠️  {len(failed)} 个组件有问题, 请检查上面的输出")
    sys.exit(1)
else:
    print(f"\n  🎉 所有组件验证通过! 可以开始学习了!")
PYEOF

echo ""
echo "============================================"
echo "  环境搭建完成!"
echo "  下一步: python3 verify_env.py"
echo "============================================"
