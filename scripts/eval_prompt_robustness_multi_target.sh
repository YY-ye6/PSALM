#!/bin/bash
# PSALM Teeth 多目标提示词鲁棒性评估脚本
#
# 目标：
# - 固定测试集图像（默认 16.jpg）
# - 评估指定的多牙齿组合（如 tooth9, tooth15, tooth26, tooth27）
# - 对该组合的多种提示词格式分别推理，输出多牙齿 Pred vs GT 对比可视化
#
# 使用方法：
#   bash scripts/eval_prompt_robustness_multi_target.sh [checkpoint_path] [image_name] [tooth_set] [prompts]
#
# 示例：
#   bash scripts/eval_prompt_robustness_multi_target.sh
#   bash scripts/eval_prompt_robustness_multi_target.sh ./checkpoint/teeth_multi_lr2e5/checkpoint-20000 16.jpg "9,15,26,27"
#   bash scripts/eval_prompt_robustness_multi_target.sh ./checkpoint/teeth_multi_lr2e5/checkpoint-20000 16.jpg "-" "upper teeth|分割下牙|上颌牙齿"

set -euo pipefail

# 默认参数
CHECKPOINT=${1:-"./checkpoint/teeth_multi_lr2e5/checkpoint-20000"}
IMAGE_NAME=${2:-"16.jpg"}
TOOTH_SET=${3:-"9,15,26,27"}
PROMPTS=${4:-""}

# 数据集路径（多目标数据集）
JSON_PATH="./datasets/teeth_refcoco_multi_v2/teeth_refcoco_multi_test.json"
IMAGE_FOLDER="/data/liuziye/tooth_datasets/2D/teeth-x-ray/teeth_coco/test"
MASK_CONFIG="./psalm/mask_config/maskformer2_swin_base_384_bs16_50ep.yaml"
OUTPUT_DIR="./vis/output/prompt_robustness_multi_target"

# 设置GPU（按需改）
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

echo "=========================================="
echo "PSALM Teeth 多目标提示词鲁棒性评估"
echo "=========================================="
echo "Checkpoint: ${CHECKPOINT}"
echo "JSON: ${JSON_PATH}"
echo "Image folder: ${IMAGE_FOLDER}"
echo "Image name: ${IMAGE_NAME}"
if [[ -n "${PROMPTS}" ]]; then
    echo "Mode: prompts"
    echo "Prompts: ${PROMPTS}"
else
    echo "Mode: tooth_set"
    echo "Tooth set: ${TOOTH_SET}"
fi
echo "Output: ${OUTPUT_DIR}"
echo "=========================================="
echo ""

if [[ -n "${PROMPTS}" ]]; then
    python vis/evaluate_prompt_robustness_multi_target.py \
        --checkpoint "${CHECKPOINT}" \
        --json_path "${JSON_PATH}" \
        --image_folder "${IMAGE_FOLDER}" \
        --image_name "${IMAGE_NAME}" \
        --prompts "${PROMPTS}" \
        --mask_config "${MASK_CONFIG}" \
        --output_dir "${OUTPUT_DIR}" \
        --iou_threshold 0.5 \
        --save_visualization True \
        --export_csv True \
        --export_json True
else
    python vis/evaluate_prompt_robustness_multi_target.py \
        --checkpoint "${CHECKPOINT}" \
        --json_path "${JSON_PATH}" \
        --image_folder "${IMAGE_FOLDER}" \
        --image_name "${IMAGE_NAME}" \
        --tooth_set "${TOOTH_SET}" \
        --mask_config "${MASK_CONFIG}" \
        --output_dir "${OUTPUT_DIR}" \
        --iou_threshold 0.5 \
        --save_visualization True \
        --export_csv True \
        --export_json True
fi

echo ""
echo "=========================================="
