#!/bin/bash

# ====================================================================
# PSALM 测试集样本可视化脚本
# ====================================================================
# 从 RefCOCO、RefCOCO+、RefCOCOg 测试集中各取一张图像进行可视化
# ====================================================================

export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="${PYTHONPATH}:/data/liuziye/PSALM"

CHECKPOINT="${1:-./checkpoint/PSALM_refcoco/checkpoint-70000}"
OUTPUT_DIR="${2:-./vis/output}"

echo "========================================"
echo "PSALM 测试集样本可视化"
echo "========================================"
echo "Checkpoint: ${CHECKPOINT}"
echo "输出目录: ${OUTPUT_DIR}"
echo "========================================"
echo ""

python vis/tools/visualize_test_samples.py \
    --checkpoint "${CHECKPOINT}" \
    --image_folder ./datasets/coco/train2017 \
    --output_dir "${OUTPUT_DIR}"

echo ""
echo "========================================"
echo "可视化完成！"
echo "结果保存在: ${OUTPUT_DIR}"
echo "========================================"
