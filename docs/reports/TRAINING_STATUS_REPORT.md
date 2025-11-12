# PSALM 训练状态报告

**时间**: 2025-11-03 14:22
**状态**: 🟡 **需要下载 COCO Panoptic 数据集**

---

## ✅ 已解决的问题

### 1. 导入错误修复
- ✅ 修复 `from psalm.model.language_model.llava_phi import PSALM`
- ✅ 修复 `from psalm import conversation as conversation_lib`
- ✅ 修复 `from psalm.constants import IGNORE_INDEX`

### 2. 端口冲突问题
- ✅ 修改train.sh为单GPU配置，移除deepspeed
- ✅ 设置 `CUDA_VISIBLE_DEVICES=0` 使用GPU 0
- ✅ 调整batch size为1，gradient_accumulation_steps为8

### 3. 配置优化
- ✅ `per_device_train_batch_size`: 4 → 1
- ✅ `gradient_accumulation_steps`: 1 → 8  
- ✅ 移除deepspeed多GPU配置

---

## 🔴 当前错误

### 缺少 COCO Panoptic 标注文件

**错误信息**:
```
FileNotFoundError: [Errno 2] No such file or directory: 
'./datasets/coco/annotations/panoptic_train2017.json'
```

**原因**: COCO数据集只下载了实例分割标注，缺少Panoptic分割标注

---

## 📥 需要下载的数据

### COCO Panoptic 2017

下载链接：http://images.cocodataset.org/annotations/panoptic_annotations_trainval2017.zip

**下载命令**:
```bash
cd /data/liuziye/PSALM/datasets/coco

# 下载 panoptic 标注 (约 821MB)
wget http://images.cocodataset.org/annotations/panoptic_annotations_trainval2017.zip

# 解压
unzip panoptic_annotations_trainval2017.zip

# 验证文件
ls annotations/panoptic_train2017.json
ls annotations/panoptic_val2017.json
```

**预期文件结构**:
```
datasets/coco/
├── annotations/
│   ├── panoptic_train2017.json          # 需要下载
│   ├── panoptic_val2017.json            # 需要下载
│   ├── instances_train2017.json         # ✓ 已有
│   └── instances_val2017.json           # ✓ 已有
├── panoptic_train2017/                  # panoptic 图像
├── panoptic_val2017/                    # panoptic 图像
├── train2017/                           # ✓ 已有
└── val2017/                             # ✓ 已有
```

---

## 🎯 下载后继续训练

下载并解压panoptic标注后，直接运行：

```bash
cd /data/liuziye/PSALM
source ~/miniconda3/bin/activate
conda activate psalm
export CUDA_HOME=/usr/local/cuda-11.8
export PATH=/usr/local/cuda-11.8/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:$LD_LIBRARY_PATH

bash scripts/train.sh
```

---

## 📋 当前train.sh配置

```bash
export DISABLE_ADDMM_CUDA_LT=1
export CUDA_VISIBLE_DEVICES=0  # 使用GPU 0

python psalm/train/train.py \
    --model_name_or_path "./PSALM_model" \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --fp16 True \
    --gradient_checkpointing True \
    ...
```

**有效batch size**: 1 × 8 = 8 (相比原来的 4 × 8 = 32，速度会慢一些但可以在单GPU上运行)

---

## 💡 训练成功的标志

下载完panoptic数据后，训练应该能成功启动，看到类似输出：

```
Loading PSALM model...
Loading Mask2Former vision tower...
Loading pretrained mm_projector...
load mm_projector pth successfully
Loading COCO Panoptic dataset...
Training started...
{'loss': xxx, 'learning_rate': xxx, 'epoch': 0.xx}
```

---

**生成时间**: 2025-11-03 14:22
**下一步**: 下载COCO Panoptic标注后重新运行train.sh
