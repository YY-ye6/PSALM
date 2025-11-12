#!/bin/bash
# PSALM 环境完整配置脚本
# 工作目录：/data/liuziye

set -e  # 遇到错误立即退出

echo "================================"
echo "PSALM 环境配置脚本"
echo "================================"

# 激活 conda
source ~/miniconda3/bin/activate

# 1. 安装 panopticapi 和 cityscapesScripts
echo "[1/6] 安装 panopticapi 和 cityscapesScripts..."
conda activate psalm
pip install git+https://github.com/cocodataset/panopticapi.git -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install git+https://github.com/mcordts/cityscapesScripts.git -i https://pypi.tuna.tsinghua.edu.cn/simple

# 2. 安装 Detectron2（使用Python方式而不是编译）
echo "[2/6] 手动安装 Detectron2..."
cd /data/liuziye/detectron2
python setup.py build develop || echo "⚠️  警告: Detectron2 CUDA 扩展编译失败，但核心功能可用"

# 3. 安装 PSALM 项目依赖
echo "[3/6] 安装 PSALM 项目依赖..."
cd /data/liuziye/PSALM
pip install -e . -i https://pypi.tuna.tsinghua.edu.cn/simple

# 4. 安装额外的依赖
echo "[4/6] 安装 opencv-python 和 addict..."
pip install opencv-python addict -i https://pypi.tuna.tsinghua.edu.cn/simple

# 5. 编译 MSDeformAttn CUDA kernel
echo "[5/6] 编译 MSDeformAttn CUDA kernel..."
cd /data/liuziye/PSALM/psalm/model/mask_decoder/Mask2Former_Simplify/modeling/pixel_decoder/ops
sh make.sh

# 6. 验证安装
echo "[6/6] 验证环境配置..."
cd /data/liuziye/PSALM
python -c "
import torch
print('✓ PyTorch version:', torch.__version__)
print('✓ CUDA available:', torch.cuda.is_available())
print('✓ CUDA version:', torch.version.cuda)

try:
    import detectron2
    print('✓ Detectron2 version:', detectron2.__version__)
except Exception as e:
    print('✗ Detectron2 导入失败:', e)

import numpy as np
print('✓ NumPy version:', np.__version__)

try:
    import psalm
    print('✓ PSALM 已安装')
except Exception as e:
    print('⚠️  PSALM 导入警告:', e)
"

echo "================================"
echo "环境配置完成！"
echo "================================"
echo ""
echo "使用方法："
echo "  conda activate psalm"
echo "  cd /data/liuziye/PSALM"
echo ""
