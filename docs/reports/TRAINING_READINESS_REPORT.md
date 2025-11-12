# PSALM 训练准备情况分析报告

**生成时间**: 2025-11-03
**分析对象**: `/data/liuziye/PSALM/scripts/train.sh`
**环境**: `conda activate psalm`

---

## 📊 执行摘要

### ✅ 已完成配置
- ✓ Python 3.10.19 环境
- ✓ PyTorch 2.0.1 + CUDA 11.8
- ✓ Detectron2 编译安装
- ✓ PSALM 项目依赖安装
- ✓ MSDeformAttn CUDA kernel 编译
- ✓ 预训练模型已下载 (6.3GB)
- ✓ Stage1 权重已下载 (120MB)
- ✓ Mask2Former 权重已下载 (412MB)
- ✓ 部分数据集已准备

### ⚠️ 需要修复的问题
1. **Critical**: `region_json_path` 路径错误（需要更新）
2. **Important**: DeepSpeed 正在安装中（需要验证）
3. **Optional**: 可能需要 LLaVA 1.5 混合数据集

---

## 🔍 详细分析

### 1. 硬件环境

```
GPU 配置: 8x NVIDIA GeForce RTX 3090
每卡显存: 24GB
总显存: 192GB
CUDA 驱动: 525.116.04
CUDA 版本: 11.8
```

**评估**: ✅ **优秀**
- 8卡 RTX 3090 配置非常强大
- 显存充足，足够支持 batch_size=4 的训练
- 支持 DeepSpeed ZeRO-2 优化

### 2. 训练脚本配置 (`scripts/train.sh`)

#### 核心配置参数

| 参数 | 当前值 | 状态 | 说明 |
|------|--------|------|------|
| `model_name_or_path` | `./PSALM_model` | ✅ 存在 | Phi-1.5 基础模型 (6.3GB) |
| `vision_tower` | `./model_final_54b88a.pkl` | ✅ 存在 | Swin-B Mask2Former 权重 (412MB) |
| `pretrain_mm_mlp_adapter` | `./PSALM_stage1/mm_projector.bin` | ✅ 存在 | Stage1 预训练 projector (120MB) |
| `mmconv_path` | `./PSALM_stage1` | ✅ 存在 | Stage1 配置目录 |
| `panoptic_json_path` | `./datasets/coco` | ✅ 存在 | COCO 数据集路径 |
| `region_json_path` | `/path/to/coco_interactive_train_psalm.json` | ❌ **需修改** | 占位符路径 |

#### 数据集路径

**需要修改的路径**:
```bash
# 当前（错误）
--region_json_path "/path/to/coco_interactive_train_psalm.json"

# 应该改为
--region_json_path "./datasets/PSALM_data/coco_interactive_train_psalm.json"
```

**已正确配置的路径**:
```bash
--panoptic_json_path "./datasets/coco"                                    # ✓
--ref_coco_path "./datasets/PSALM_data/refcoco/refcoco_train.json"       # ✓
--ref_coco_plus_path "./datasets/PSALM_data/refcoco+/refcoco+_train.json" # ✓
--ref_coco_g_path "./datasets/PSALM_data/refcocog/refcocog_train.json"   # ✓
--image_folder "./datasets/coco/train2017"                                # ✓
--refcoco_image_folder "./datasets/coco/train2017"                        # ✓
```

### 3. DeepSpeed 配置

#### ZeRO-2 配置 (`scripts/zero2.json`)

```json
{
    "zero_optimization": {
        "stage": 2,
        "overlap_comm": true,
        "contiguous_gradients": true,
        "sub_group_size": 1e9,
        "reduce_bucket_size": "auto"
    }
}
```

**评估**: ✅ **合理配置**
- Stage 2: 优化器状态和梯度分片
- 适合 8x RTX 3090 配置
- `overlap_comm`: 通信与计算重叠，提高效率

**DeepSpeed 安装状态**: 🔄 **安装中**
- 版本: 0.9.5 (适配 PyTorch 2.0.1)
- 预计安装时间: 5-10分钟（需要编译 CUDA 扩展）

### 4. 训练超参数分析

| 参数 | 值 | 评估 |
|------|---|------|
| `num_train_epochs` | 10 | ✅ 标准 |
| `per_device_train_batch_size` | 4 | ✅ 适中 |
| `gradient_accumulation_steps` | 1 | ⚠️ 可能较小 |
| `learning_rate` | 6e-5 | ✅ 合理 |
| `save_steps` | 15000 | ✅ 合理 |
| `model_max_length` | 2048 | ✅ 标准 |

**有效 batch size**: `4 (per_device) × 8 (GPUs) × 1 (accum) = 32`

**建议**: 如果显存充足，可以考虑：
```bash
--per_device_train_batch_size 2
--gradient_accumulation_steps 2
# 保持有效 batch size = 32
```

### 5. 数据集完整性检查

#### ✅ 已准备的数据集

1. **COCO Panoptic** (通用分割)
   ```
   ✓ train2017/ (118,287 images)
   ✓ val2017/ (5,000 images)
   ✓ test2017/ (40,670 images)
   ✓ annotations/
   ```

2. **RefCOCO/+/g** (引用分割)
   ```
   ✓ refcoco/refcoco_train.json
   ✓ refcoco+/refcoco+_train.json
   ✓ refcocog/refcocog_train.json
   ```

3. **COCO Interactive** (交互式分割)
   ```
   ✓ coco_interactive_train_psalm.json (2.3GB)
   ✓ coco_interactive_val_psalm.json (99MB)
   ```

4. **其他数据文件**
   ```
   ✓ instance_train_psalm.json (1.3GB)
   ✓ instance_val_psalm.json (55MB)
   ✓ instruction_dataset_coco_format.json (21MB)
   ```

#### ❓ 可选数据集（未检查）

根据 `GETTING_STARTED.md`，Stage 2 训练还包括：
- **LLaVA-1.5 混合数据集** (llava_v1_5_mix665k.json)
  - GQA images/
  - OCR-VQA images/
  - TextVQA train_images/
  - Visual Genome VG_100K/

**状态**: 未在 `train.sh` 中明确指定，可能在代码中有默认处理

### 6. 环境依赖完整性

#### ✅ 已安装的核心依赖

```
Python: 3.10.19
PyTorch: 2.0.1 (CUDA 11.8)
torchvision: 0.15.2
NumPy: 1.26.4
Detectron2: 0.6
Transformers: 4.36.2
accelerate: 0.21.0
timm: 0.6.13
sentencepiece: 0.1.99
opencv-python: 4.11.0.86
peft: 0.4.0
scikit-learn: 1.2.2
gradio: 3.35.2
```

#### 🔄 正在安装

```
DeepSpeed: 0.9.5 (安装中)
```

#### ❓ 可能需要的额外依赖

根据 `pyproject.toml` 中的 `optional-dependencies`:
```bash
# 可选：安装加速训练依赖
pip install -e ".[accel]"
# 包含:
# - bitsandbytes==0.41.2 (量化训练)
# - deepspeed==0.9.5 (分布式训练)
```

### 7. 输出目录配置

```bash
--output_dir ./checkpoint/PSALM
```

**状态**: ⚠️ 目录不存在，将自动创建

**建议**: 预先创建并检查磁盘空间
```bash
mkdir -p ./checkpoint/PSALM
df -h .  # 检查可用空间
```

**预估空间需求**:
- 检查点文件: ~10-15GB per checkpoint
- 总计 (10 epochs): 预计 100-150GB

---

## 🛠️ 修复步骤

### 必须修复（Critical）

#### 1. 修改 `region_json_path`

```bash
# 编辑 scripts/train.sh
sed -i 's|/path/to/coco_interactive_train_psalm.json|./datasets/PSALM_data/coco_interactive_train_psalm.json|' scripts/train.sh
```

或手动编辑 `scripts/train.sh`，第6行改为:
```bash
--region_json_path "./datasets/PSALM_data/coco_interactive_train_psalm.json" \
```

#### 2. 等待 DeepSpeed 安装完成

```bash
# 检查 DeepSpeed 安装状态
source ~/miniconda3/bin/activate
conda activate psalm
python -c "import deepspeed; print('DeepSpeed OK')"
```

如果安装失败，手动安装:
```bash
pip install deepspeed==0.9.5 -i https://pypi.tuna.tsinghua.edu.cn/simple
```

#### 3. 创建输出目录

```bash
cd /data/liuziye/PSALM
mkdir -p checkpoint/PSALM
```

### 建议优化（Optional）

#### 1. 设置 CUDA 环境变量（添加到 train.sh 开头）

```bash
# 在 train.sh 开头添加
export CUDA_HOME=/usr/local/cuda-11.8
export PATH=/usr/local/cuda-11.8/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:$LD_LIBRARY_PATH
```

#### 2. 添加训练监控

```bash
# 修改 train.sh
--report_to wandb \  # 或 tensorboard
```

#### 3. 优化显存使用（如果遇到 OOM）

```bash
# 方案 1: 减小 batch size
--per_device_train_batch_size 2 \
--gradient_accumulation_steps 2 \

# 方案 2: 启用 gradient checkpointing (已启用)
--gradient_checkpointing True \

# 方案 3: 使用 fp16 混合精度 (已启用)
--fp16 True \
```

---

## ✅ 训练前检查清单

### 环境检查
- [x] Python 3.10 环境激活
- [x] PyTorch 2.0.1 + CUDA 11.8
- [x] Detectron2 安装
- [x] PSALM 依赖安装
- [ ] DeepSpeed 安装完成 ⏳

### 模型文件
- [x] PSALM_model/ (Phi-1.5) - 6.3GB
- [x] PSALM_stage1/mm_projector.bin - 120MB
- [x] model_final_54b88a.pkl (Mask2Former) - 412MB

### 数据集
- [x] COCO train2017/ images
- [x] COCO annotations
- [x] RefCOCO/+/g JSON files
- [x] COCO Interactive JSON (2.3GB)
- [ ] LLaVA 1.5 混合数据集（可选）

### 配置修改
- [ ] **必须**: 修改 `region_json_path` 路径 ❗
- [x] 检查其他路径配置
- [ ] 创建输出目录

---

## 🚀 启动训练命令

### 修复路径后

```bash
# 1. 激活环境
source ~/miniconda3/bin/activate
conda activate psalm

# 2. 设置 CUDA 环境变量（推荐）
export CUDA_HOME=/usr/local/cuda-11.8
export PATH=/usr/local/cuda-11.8/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:$LD_LIBRARY_PATH

# 3. 进入项目目录
cd /data/liuziye/PSALM

# 4. 创建输出目录
mkdir -p checkpoint/PSALM

# 5. 修复 train.sh 中的路径
sed -i 's|/path/to/coco_interactive_train_psalm.json|./datasets/PSALM_data/coco_interactive_train_psalm.json|' scripts/train.sh

# 6. 启动训练
bash scripts/train.sh
```

### 或使用快速启动脚本

```bash
source /data/liuziye/PSALM/setup_env.sh
cd /data/liuziye/PSALM
# 修复路径后
bash scripts/train.sh
```

---

## 📋 预期训练输出

### 训练过程
```
[2025-11-03 xx:xx:xx] [INFO] Loading PSALM model...
[2025-11-03 xx:xx:xx] [INFO] Loading Mask2Former vision tower...
[2025-11-03 xx:xx:xx] [INFO] Loading pretrained mm_projector...
[2025-11-03 xx:xx:xx] [INFO] Initializing DeepSpeed...
[2025-11-03 xx:xx:xx] [INFO] Training with 8 GPUs...
```

### 训练指标
- **Epoch**: 10 epochs
- **Steps per epoch**: ~数千步（取决于数据集大小）
- **Training time**: 预计数天
- **Checkpoints**: 每 15000 steps 保存一次

### 输出文件
```
checkpoint/PSALM/
├── checkpoint-15000/
├── checkpoint-30000/
├── ...
└── checkpoint-final/
```

---

## ⚠️ 常见问题排查

### 1. OOM (Out of Memory)
**症状**: `CUDA out of memory`

**解决方案**:
```bash
# 减小 batch size
--per_device_train_batch_size 2
--gradient_accumulation_steps 2
```

### 2. DeepSpeed 初始化失败
**症状**: `deepspeed: command not found`

**解决方案**:
```bash
which deepspeed
# 如果未找到，重新安装
pip install deepspeed==0.9.5
```

### 3. 数据加载错误
**症状**: `FileNotFoundError: [Errno 2] No such file or directory`

**解决方案**:
- 检查所有数据集路径是否正确
- 确认 JSON 文件存在
- 验证图像目录可访问

### 4. CUDA 版本不匹配
**症状**: `CUDA version mismatch`

**解决方案**:
```bash
# 设置正确的 CUDA 环境
export CUDA_HOME=/usr/local/cuda-11.8
export PATH=/usr/local/cuda-11.8/bin:$PATH
```

---

## 📞 技术支持

- **项目文档**: `/data/liuziye/PSALM/docs/`
- **环境配置**: `/data/liuziye/PSALM/ENVIRONMENT_SETUP.md`
- **GitHub Issues**: https://github.com/zamling/PSALM/issues

---

**报告结论**:

环境基本配置完成，**仅需修复 `region_json_path` 路径并等待 DeepSpeed 安装完成**即可开始训练。

硬件配置优秀（8x RTX 3090），数据集已准备充分，预计训练将顺利进行。

---

**最后更新**: 2025-11-03
**分析者**: Claude Code AI Assistant
