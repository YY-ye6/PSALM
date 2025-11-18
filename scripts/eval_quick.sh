#!/bin/bash

# ====================================================================
# PSALM RefCOCO 快速验证脚本（500样本）
# ====================================================================
# 使用方法:
#   bash scripts/eval_quick.sh checkpoint-65000
# ====================================================================

# 设置环境变量
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="${PYTHONPATH}:/data/liuziye/PSALM"

# 默认参数
CHECKPOINT_NAME=${1:-"checkpoint-65000"}
NUM_SAMPLES=${2:-500}

# 路径配置
CHECKPOINT_PATH="./checkpoint/PSALM_refcoco/${CHECKPOINT_NAME}"

echo "========================================"
echo "PSALM RefCOCO 快速验证"
echo "========================================"
echo "Checkpoint: ${CHECKPOINT_PATH}"
echo "样本数量: ${NUM_SAMPLES}"
echo "预计耗时: ~$(($NUM_SAMPLES * 5 / 60)) 分钟"
echo "========================================"
echo ""

# 检查checkpoint是否存在
if [ ! -d "${CHECKPOINT_PATH}" ]; then
    echo "❌ 错误: Checkpoint 不存在: ${CHECKPOINT_PATH}"
    exit 1
fi

# 运行快速验证
python vis/tools/visualize_refcoco_results.py \
    --checkpoint "${CHECKPOINT_PATH}" \
    --json_path "./datasets/PSALM_data/refcoco/refcoco_val.json" \
    --image_folder "./datasets/coco/train2017" \
    --mask_config "./psalm/mask_config/maskformer2_swin_base_384_bs16_50ep.yaml" \
    --output_dir "./vis/eval_quick_${CHECKPOINT_NAME}" \
    --num_samples ${NUM_SAMPLES} \
    --modes comparison \
    --show_text True \
    --version "llava_phi" \
    --seg_task "referring"

echo ""
echo "========================================"
echo "✅ 快速验证完成！"
echo "📊 指标文件: vis/eval_quick_${CHECKPOINT_NAME}/metrics.txt"
echo "🖼️  可视化: vis/eval_quick_${CHECKPOINT_NAME}/comparison/"
echo "========================================"

# 显示指标
if [ -f "vis/eval_quick_${CHECKPOINT_NAME}/metrics.txt" ]; then
    echo ""
    echo "评估结果："
    cat "vis/eval_quick_${CHECKPOINT_NAME}/metrics.txt"
fi
