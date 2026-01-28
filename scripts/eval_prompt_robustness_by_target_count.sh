#!/bin/bash
# PSALM Teeth 按Target Count分组的提示词鲁棒性评估脚本
#
# 目标：
# - 遍历测试集中的所有多目标样本（combo + group）
# - 按 target_count 分组统计
# - 在每个 target_count 内，按提示词类型（combo的type1-8，group的group_key）分类统计
# - 输出详细结果和汇总统计
#
# 使用方法：
#   bash scripts/eval_prompt_robustness_by_target_count.sh [checkpoint_path] [max_samples_per_group] [sample_types]
#
# 示例：
#   bash scripts/eval_prompt_robustness_by_target_count.sh
#   bash scripts/eval_prompt_robustness_by_target_count.sh ./checkpoint/teeth_multi_lr2e5/checkpoint-15000 5 "combo,group"
#   bash scripts/eval_prompt_robustness_by_target_count.sh ./checkpoint/teeth_multi_lr2e5/checkpoint-15000 0 combo

set -euo pipefail

# 默认参数
CHECKPOINT=${1:-"./checkpoint/teeth_multi_lr2e5/checkpoint-15000"}
MAX_SAMPLES=${2:-5}
SAMPLE_TYPES=${3:-"combo,group"}

# 数据集路径（多目标数据集）
JSON_PATH="./datasets/teeth_refcoco_multi_v2/teeth_refcoco_multi_test.json"
IMAGE_FOLDER="/data/liuziye/tooth_datasets/2D/teeth-x-ray/teeth_coco/test"
MASK_CONFIG="./psalm/mask_config/maskformer2_swin_base_384_bs16_50ep.yaml"
OUTPUT_DIR="./vis/output/prompt_robustness_by_target_count"

# 设置GPU（按需改）
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-5}

echo "=========================================="
echo "PSALM Teeth 按Target Count分组评估"
echo "=========================================="
echo "Checkpoint: ${CHECKPOINT}"
echo "JSON: ${JSON_PATH}"
echo "Image folder: ${IMAGE_FOLDER}"
echo "Max samples per group: ${MAX_SAMPLES} (0=all)"
echo "Sample types: ${SAMPLE_TYPES}"
echo "Output: ${OUTPUT_DIR}"
echo "=========================================="
echo ""

python vis/evaluate_prompt_robustness_by_target_count.py \
    --checkpoint "${CHECKPOINT}" \
    --json_path "${JSON_PATH}" \
    --image_folder "${IMAGE_FOLDER}" \
    --mask_config "${MASK_CONFIG}" \
    --output_dir "${OUTPUT_DIR}" \
    --max_samples_per_group ${MAX_SAMPLES} \
    --sample_types "${SAMPLE_TYPES}" \
    --iou_threshold 0.5

echo ""
echo "=========================================="
echo "评估完成！结果保存在: ${OUTPUT_DIR}"
echo "=========================================="
