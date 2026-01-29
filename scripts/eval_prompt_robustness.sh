#!/bin/bash
# PSALM Teeth 提示词鲁棒性评估脚本（测试集可视化）
#
# 目标：
# - 固定测试集图像（默认 31.jpg/43.jpg）
# - 只评估指定牙位（默认 tooth11）
# - 对该目标的 5 种提示词分别推理，并输出 Pred vs GT 对比可视化
#
# 使用方法：
#   bash scripts/eval_prompt_robustness.sh [checkpoint_path] [target_tooth]
#
# 示例：
#   bash scripts/eval_prompt_robustness.sh
#   bash scripts/eval_prompt_robustness.sh ./checkpoint/PSALM_teeth_referring_fixed/checkpoint-20000 tooth11

set -euo pipefail

# 默认参数
CHECKPOINT=${1:-"./checkpoint/teeth_multi_lr2e5/checkpoint-20000"}
TARGET_TOOTH=${2:-"tooth11"}

# 数据集路径（测试集 .bak 版本）
JSON_PATH="./datasets/teeth_refcoco_multi_v2/teeth_refcoco_multi_test.json"
IMAGE_FOLDER="/data/liuziye/tooth_datasets/2D/teeth-x-ray/teeth_coco/test"
MASK_CONFIG="./psalm/mask_config/maskformer2_swin_base_384_bs16_50ep.yaml"
OUTPUT_DIR="./vis/output/prompt_robustness_test"

# 设置GPU（按需改）
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

# IMAGES=("16.jpg" "37.jpg")
IMAGES=("37.jpg")
echo "=========================================="
echo "PSALM Teeth 提示词鲁棒性评估（测试集可视化）"
echo "=========================================="
echo "Checkpoint: ${CHECKPOINT}"
echo "JSON: ${JSON_PATH}"
echo "Image folder: ${IMAGE_FOLDER}"
echo "Target tooth: ${TARGET_TOOTH}"
echo "Images: ${IMAGES[*]}"
echo "Output: ${OUTPUT_DIR}"
echo "=========================================="
echo ""

for IMAGE_NAME in "${IMAGES[@]}"; do
  echo "------------------------------------------"
  echo "Running image: ${IMAGE_NAME}"
  echo "------------------------------------------"
  python vis/evaluate_prompt_robustness.py \
      --checkpoint "${CHECKPOINT}" \
      --json_path "${JSON_PATH}" \
      --image_folder "${IMAGE_FOLDER}" \
      --image_name "${IMAGE_NAME}" \
      --target_tooth "${TARGET_TOOTH}" \
      --mask_config "${MASK_CONFIG}" \
      --output_dir "${OUTPUT_DIR}" \
      --iou_threshold 0.5 \
      --save_visualization True \
      --export_csv True \
      --export_json True
  echo ""
done

echo "=========================================="
echo "✅ 评估完成！"
echo "结果保存在: ${OUTPUT_DIR}"
echo "=========================================="
