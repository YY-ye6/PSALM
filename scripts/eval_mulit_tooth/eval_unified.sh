#!/bin/bash
# 统一评估脚本 / Unified Evaluation Script
#
# 功能：
# - 使用匈牙利算法评估整个测试集（包括单目标和多目标）
# - 输出总体指标 + 按 target_count 分组 + 按 sample_type 分组
# - 支持筛选：只测试单目标、只测试多目标、或测试全部
#
# 使用方法：
#   bash scripts/eval_unified.sh [checkpoint_path] [filter_mode]
#
# filter_mode 选项：
#   - "single": 仅测试单目标样本 (target_count==1)
#   - "multi":  仅测试多目标样本 (target_count>1)
#   - "all":    测试全部样本（默认）
#
# 示例：
#   # 测试全部样本
#   bash scripts/eval_unified.sh
#
#   # 只测试单目标
#   bash scripts/eval_unified.sh ./checkpoint/teeth_multi_lr2e5/checkpoint-15000 single
#
#   # 只测试多目标
#   bash scripts/eval_unified.sh ./checkpoint/teeth_multi_lr2e5/checkpoint-15000 multi

set -euo pipefail

# 默认参数
CHECKPOINT=${1:-"./checkpoint/teeth_multi_lr2e5/checkpoint-15000"}
FILTER_MODE=${2:-"all"}
JSON_PATH="./datasets/teeth_refcoco_multi_v2/teeth_refcoco_multi_test.json"
IMAGE_FOLDER="/data/liuziye/tooth_datasets/2D/teeth-x-ray/teeth_coco"
MASK_CONFIG="./psalm/mask_config/maskformer2_swin_base_384_bs16_50ep.yaml"

# 设置GPU（按需改）
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-5}

# 验证 filter_mode
if [[ "${FILTER_MODE}" != "single" && "${FILTER_MODE}" != "multi" && "${FILTER_MODE}" != "all" ]]; then
    echo "错误: filter_mode 必须是 'single', 'multi', 或 'all'"
    echo "收到: ${FILTER_MODE}"
    exit 1
fi

# 设置筛选参数
if [[ "${FILTER_MODE}" == "all" ]]; then
    FILTER_ARG=""
    FILTER_DESC="全部样本"
else
    FILTER_ARG="--filter_by_target_count ${FILTER_MODE}"
    if [[ "${FILTER_MODE}" == "single" ]]; then
        FILTER_DESC="仅单目标样本"
    else
        FILTER_DESC="仅多目标样本"
    fi
fi

echo "=========================================="
echo "PSALM Teeth 统一评估（匈牙利算法）"
echo "=========================================="
echo "Checkpoint:   ${CHECKPOINT}"
echo "JSON:         ${JSON_PATH}"
echo "Image folder: ${IMAGE_FOLDER}"
echo "Mask config:  ${MASK_CONFIG}"
echo "Filter mode:  ${FILTER_MODE} (${FILTER_DESC})"
echo "GPU:          ${CUDA_VISIBLE_DEVICES}"
echo "=========================================="
echo ""

python psalm/eval/referring_segmentation_unified.py \
    --model_path "${CHECKPOINT}" \
    --json_path "${JSON_PATH}" \
    --image_folder "${IMAGE_FOLDER}" \
    --mask_config "${MASK_CONFIG}" \
    --version "llava_phi" \
    --seg_task "referring" \
    --eval_batch_size 1 \
    --dataloader_num_workers 4 \
    --topk_mode "gt" \
    --topk 16 \
    --score_thr 0.0 \
    --use_hungarian True \
    --iou_threshold 0.5 \
    --group_by_target_count True \
    --group_by_sample_type True \
    ${FILTER_ARG}

echo ""
echo "=========================================="
echo "评估完成！"
echo "=========================================="
