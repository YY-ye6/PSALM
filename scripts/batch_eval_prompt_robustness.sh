#!/bin/bash
# 批量评估提示词鲁棒性脚本
#
# 功能：
# - 批量评估测试集中所有单目标图像
# - 每个牙齿测试5种提示词变体
# - 生成方差分析和汇总统计
#
# 使用方法：
#   bash scripts/batch_eval_prompt_robustness.sh [checkpoint_path] [max_images]
#
# 示例：
#   # 完整评估（所有119张图像，约2小时）
#   bash scripts/batch_eval_prompt_robustness.sh ./checkpoint/teeth_multi_lr2e5/checkpoint-15000
#
#   # 测试模式（只评估前10张图像）
#   bash scripts/batch_eval_prompt_robustness.sh ./checkpoint/teeth_multi_lr2e5/checkpoint-15000 10

set -euo pipefail

# 默认参数
CHECKPOINT=${1:-"./checkpoint/teeth_multi_lr2e5/checkpoint-15000"}
MAX_IMAGES=${2:-""}  # 空表示评估所有图像

# 数据集路径
JSON_PATH="./datasets/teeth_refcoco_multi_v2/teeth_refcoco_multi_test.json"
IMAGE_FOLDER="/data/liuziye/tooth_datasets/2D/teeth-x-ray/teeth_coco/test"
MASK_CONFIG="./psalm/mask_config/maskformer2_swin_base_384_bs16_50ep.yaml"
OUTPUT_DIR="./vis/output/batch_prompt_robustness"

# 设置GPU
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

echo "=========================================="
echo "批量评估提示词鲁棒性"
echo "=========================================="
echo "Checkpoint: ${CHECKPOINT}"
echo "JSON: ${JSON_PATH}"
echo "Image folder: ${IMAGE_FOLDER}"
echo "Output: ${OUTPUT_DIR}"
if [ -n "$MAX_IMAGES" ]; then
    echo "⚠️  测试模式：只评估前 ${MAX_IMAGES} 张图像"
fi
echo "=========================================="
echo ""

# 构建命令
CMD="python vis/evaluate_prompt_robustness.py \
    --checkpoint \"${CHECKPOINT}\" \
    --json_path \"${JSON_PATH}\" \
    --image_folder \"${IMAGE_FOLDER}\" \
    --mask_config \"${MASK_CONFIG}\" \
    --output_dir \"${OUTPUT_DIR}\" \
    --batch_mode True \
    --save_visualization False \
    --export_csv True \
    --export_json False"

# 添加可选参数
if [ -n "$MAX_IMAGES" ]; then
    CMD="$CMD --max_images ${MAX_IMAGES}"
fi

# 执行评估
echo "开始批量评估..."
eval $CMD

echo ""
echo "=========================================="
echo "✅ 评估完成！"
echo "结果保存在: ${OUTPUT_DIR}"
echo "  - batch_results.csv: 详细结果"
echo "  - variance_analysis.csv: 方差分析"
echo "  - summary_by_prompt_type.csv: 提示词类型汇总"
echo "=========================================="
