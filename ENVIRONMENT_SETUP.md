# PSALM 环境配置总结

## 📋 项目概述

**PSALM (Pixelwise SegmentAtion with Large Multi-Modal Model)** 是一个基于大型多模态模型的像素级分割系统。

- **论文**: [Arxiv](https://arxiv.org/abs/2403.14598)
- **仓库**: https://github.com/zamling/PSALM

## ✅ 环境配置完成

### 系统信息
- **工作目录**: `/data/liuziye/PSALM`
- **Conda 环境**: `psalm`
- **Python**: 3.10.19
- **CUDA**: 11.8
- **GPU**: 8x NVIDIA GeForce RTX 3090

### 核心依赖版本
```
Python: 3.10.19
PyTorch: 2.0.1 (CUDA 11.8)
torchvision: 0.15.2
NumPy: 1.26.4
Detectron2: 0.6
Transformers: 4.36.2
timm: 0.6.13
```

## 🔧 配置步骤回顾

### 1. 创建 Conda 环境
```bash
conda create --name psalm python=3.10 -y
conda activate psalm
```

### 2. 安装 PyTorch 2.0.1 + CUDA 11.8
```bash
conda install pytorch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 pytorch-cuda=11.8 -c pytorch -c nvidia -y
```

### 3. 修复 NumPy 版本
```bash
pip install "numpy==1.26.4" -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 4. 安装 Detectron2（关键步骤）

**重要**: 必须设置 CUDA 11.8 路径

```bash
export CUDA_HOME=/usr/local/cuda-11.8
export PATH=/usr/local/cuda-11.8/bin:$PATH

cd /data/liuziye/detectron2
python setup.py build

# 添加到 Python 路径
echo "/data/liuziye/detectron2" > ~/miniconda3/envs/psalm/lib/python3.10/site-packages/detectron2.pth
```

### 5. 安装额外依赖
```bash
pip install git+https://github.com/cocodataset/panopticapi.git -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install git+https://github.com/mcordts/cityscapesScripts.git -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 6. 安装 PSALM 项目依赖
```bash
cd /data/liuziye/PSALM
pip install -e . -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 7. 编译 MSDeformAttn CUDA kernel
```bash
export CUDA_HOME=/usr/local/cuda-11.8
export PATH=/usr/local/cuda-11.8/bin:$PATH

cd /data/liuziye/PSALM/psalm/model/mask_decoder/Mask2Former_Simplify/modeling/pixel_decoder/ops
bash make.sh
```

## 🚀 使用方法

### 激活环境
```bash
conda activate psalm
cd /data/liuziye/PSALM
```

### 验证环境
```bash
python -c "import torch; import detectron2; import psalm; print('Environment OK!')"
```

### 训练模型
根据 [GETTING_STARTED.md](docs/GETTING_STARTED.md) 的说明：

1. **下载预训练模型**:
   - Swin-B Mask2Former: https://dl.fbaipublicfiles.com/maskformer/mask2former/coco/panoptic/maskformer2_swin_base_IN21k_384_bs16_50ep/model_final_54b88a.pkl
   - Phi-1.5: https://huggingface.co/susnato/phi-1_5_dev

2. **第一阶段训练**: 特征对齐（可选，已有预训练权重）
   - 下载预训练 projector: https://huggingface.co/EnmingZhang/PSALM_stage1

3. **第二阶段训练**: 多任务联合训练
   ```bash
   bash scripts/train.sh
   ```
   注意：需要修改 `train.sh` 中的模型路径和数据集路径

## ⚠️ 重要注意事项

### CUDA 环境变量
每次使用涉及 CUDA 编译的操作时，需要设置：
```bash
export CUDA_HOME=/usr/local/cuda-11.8
export PATH=/usr/local/cuda-11.8/bin:$PATH
```

建议将其添加到 `~/.bashrc` 或项目的启动脚本中：
```bash
# 添加到 ~/.bashrc
echo 'export CUDA_HOME=/usr/local/cuda-11.8' >> ~/.bashrc
echo 'export PATH=/usr/local/cuda-11.8/bin:$PATH' >> ~/.bashrc
source ~/.bashrc
```

### NumPy 版本管理
某些包可能会自动升级 NumPy 到 2.x，如遇到兼容性问题，执行：
```bash
pip install "numpy==1.26.4" --force-reinstall --no-deps -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### Detectron2 路径
Detectron2 通过 `.pth` 文件添加到 Python 路径，确保该文件存在：
```bash
cat ~/miniconda3/envs/psalm/lib/python3.10/site-packages/detectron2.pth
# 应输出: /data/liuziye/detectron2
```

## 📚 数据集准备

详见 [DATASET.md](docs/DATASET.md)

训练需要的数据集：
- **COCO Panoptic**: 通用分割
- **RefCOCO/+/g**: 引用分割
- **COCO-Interactive**: 交互式分割
- **LLaVA-1.5 数据**: 视觉语言任务
- (可选) **LVIS**: 扩展训练

## 🔍 故障排除

### 1. CUDA 版本不匹配
**症状**: `RuntimeError: The detected CUDA version (10.1) mismatches...`

**解决**: 设置正确的 CUDA_HOME
```bash
export CUDA_HOME=/usr/local/cuda-11.8
export PATH=/usr/local/cuda-11.8/bin:$PATH
```

### 2. Detectron2 导入失败
**症状**: `ModuleNotFoundError: No module named 'detectron2'`

**解决**: 检查 `.pth` 文件
```bash
ls -l ~/miniconda3/envs/psalm/lib/python3.10/site-packages/detectron2.pth
```

### 3. NumPy 版本冲突
**症状**: `undefined symbol: iJIT_NotifyEvent`

**解决**: 降级 NumPy
```bash
pip install "numpy==1.26.4" --force-reinstall -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 📞 支持

- **GitHub Issues**: https://github.com/zamling/PSALM/issues
- **论文作者**: Zheng Zhang, Yeyao Ma, Enming Zhang, Xiang Bai

---

**配置完成时间**: 2025-11-03
**配置人员**: Claude Code AI Assistant
