#!/bin/bash
# PSALM 环境快速设置脚本
# 使用方法: source setup_env.sh

echo "正在设置 PSALM 环境..."

# 设置 CUDA 环境变量
export CUDA_HOME=/usr/local/cuda-11.8
export PATH=/usr/local/cuda-11.8/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:$LD_LIBRARY_PATH

# 激活 conda 环境
source ~/miniconda3/bin/activate
conda activate psalm

# 验证环境
echo ""
echo "=========================================="
echo "PSALM 环境已激活"
echo "=========================================="
echo "Python: $(python --version)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA 可用: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "Detectron2: $(python -c 'import detectron2; print(detectron2.__version__)' 2>/dev/null || echo '未安装')"
echo "=========================================="
echo ""
echo "使用提示:"
echo "  - 当前工作目录: $(pwd)"
echo "  - 训练模型: bash scripts/train.sh"
echo "  - 查看文档: cat docs/GETTING_STARTED.md"
echo ""
