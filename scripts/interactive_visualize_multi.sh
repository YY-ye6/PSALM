#!/bin/bash

# ====================================================================
# PSALM Teeth 多目标（multi-instance）交互式可视化启动脚本
# ====================================================================
# 使用方法:
#   bash scripts/interactive_visualize_multi.sh [checkpoint_name]
#
# 示例:
#   bash scripts/interactive_visualize_multi.sh checkpoint-5000
#   bash scripts/interactive_visualize_multi.sh  # 使用默认 checkpoint
# ====================================================================

# 设置环境变量（按需修改）
export CUDA_VISIBLE_DEVICES=2
export PYTHONPATH="${PYTHONPATH}:/data/liuziye/PSALM"

# 默认参数
CHECKPOINT_NAME=${1:-"checkpoint-20000"}

# 路径配置（按需修改）
CHECKPOINT_PATH="./checkpoint/PSALM_teeth_refcoco_multi/${CHECKPOINT_NAME}"
JSON_PATH="./datasets/teeth_refcoco_multi/teeth_refcoco_multi_val.json"
IMAGE_FOLDER="/data/liuziye/tooth_datasets/2D/teeth-x-ray/COCO/val"
MASK_CONFIG="./psalm/mask_config/maskformer2_swin_base_384_bs16_50ep.yaml"
OUTPUT_DIR="./vis/output/teeth_multi"

echo "========================================"
echo "🦷 PSALM Teeth 多目标(一次推理，多实例输出) 可视化工具"
echo "========================================"
echo "Checkpoint: ${CHECKPOINT_PATH}"
echo "JSON:       ${JSON_PATH}"
echo "图像目录:   ${IMAGE_FOLDER}"
echo "输出目录:   ${OUTPUT_DIR}"
echo "========================================"
echo ""

if [ ! -d "${CHECKPOINT_PATH}" ]; then
    echo "❌ 错误: Checkpoint 不存在: ${CHECKPOINT_PATH}"
    echo ""
    echo "可用的 checkpoints:"
    ls -d ./checkpoint/PSALM_teeth_refcoco_multi/checkpoint-* 2>/dev/null || echo "  未找到任何 checkpoint"
    exit 1
fi

if [ ! -f "${JSON_PATH}" ]; then
    echo "❌ 错误: JSON 文件不存在: ${JSON_PATH}"
    exit 1
fi

if [ ! -d "${IMAGE_FOLDER}" ]; then
    echo "❌ 错误: 图像文件夹不存在: ${IMAGE_FOLDER}"
    exit 1
fi

python vis/interactive_visualize_multi.py \
    --checkpoint "${CHECKPOINT_PATH}" \
    --json_path "${JSON_PATH}" \
    --image_folder "${IMAGE_FOLDER}" \
    --mask_config "${MASK_CONFIG}" \
    --output_dir "${OUTPUT_DIR}" \
    --version "llava_phi" \
    --seg_task "referring" \
    --interactive
