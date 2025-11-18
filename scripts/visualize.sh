#!/bin/bash

# ====================================================================
# PSALM RefCOCO 快速可视化脚本
# ====================================================================
# 使用方法:
#   bash scripts/visualize.sh [checkpoint_name]
#
# 示例:
#   bash scripts/visualize.sh checkpoint-50000
#   bash scripts/visualize.sh checkpoint-54611
# ====================================================================

# 设置环境变量
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="${PYTHONPATH}:/data/liuziye/PSALM"

# 默认参数
CHECKPOINT_NAME=${1:-"checkpoint-65000"}

# 路径配置
CHECKPOINT_PATH="./checkpoint/PSALM_refcoco/${CHECKPOINT_NAME}"

# 显示配置信息
echo "========================================"
echo "PSALM RefCOCO 快速可视化"
echo "========================================"
echo "Checkpoint: ${CHECKPOINT_PATH}"
echo "生成数量: 3张对比图"
echo "输出目录: ./vis/output"
echo "========================================"
echo ""

# 检查checkpoint是否存在
if [ ! -d "${CHECKPOINT_PATH}" ]; then
    echo "❌ 错误: Checkpoint 不存在: ${CHECKPOINT_PATH}"
    echo ""
    echo "可用的 checkpoints:"
    ls -d ./checkpoint/PSALM_refcoco/checkpoint-* 2>/dev/null || echo "  未找到任何 checkpoint"
    exit 1
fi

# 运行可视化
python vis/tools/quick_visualize.py \
    --checkpoint "${CHECKPOINT_PATH}" \
    --json_path "./datasets/PSALM_data/refcoco/refcoco_val.json" \
    --image_folder "./datasets/coco/train2017" \
    --mask_config "./psalm/mask_config/maskformer2_swin_base_384_bs16_50ep.yaml" \
    --output_dir "./vis/output" \
    --version "llava_phi" \
    --seg_task "referring"

# 检查执行结果
if [ $? -eq 0 ]; then
    echo ""
    echo "========================================"
    echo "✅ 可视化完成！"
    echo "📁 结果目录: ./vis/output"
    echo "========================================"
else
    echo ""
    echo "❌ 可视化失败，请检查上方错误信息"
    exit 1
fi
