#!/usr/bin/env bash

# ====================================================================
# PSALM Teeth RefCOCO Multi（多目标 / multi-instance）测试集评估脚本
# ====================================================================
# 使用方法:
#   TEETH_IMAGE_FOLDER="/abs/path/to/COCO/test" \
#   bash scripts/mulit_tooth/eval_teeth_refcoco_multi_test.sh [checkpoint_name]
#
# 示例:
#   TEETH_IMAGE_FOLDER="/data/liuziye/tooth_datasets/2D/teeth-x-ray/COCO/test" \
#   bash scripts/mulit_tooth/eval_teeth_refcoco_multi_test.sh checkpoint-10000
#
# 可选环境变量:
#   CUDA_VISIBLE_DEVICES   使用的 GPU（默认: 0）
#   MASK_CONFIG            mask decoder 配置（默认: ./psalm/mask_config/maskformer2_swin_base_384_bs16_50ep.yaml）
#   JSON_PATH              测试集 JSON（默认: ./datasets/teeth_refcoco_multi_v2/teeth_refcoco_multi_test.json）
#   TOPK_MODE              Top-K 策略: gt/fixed/all（默认: fixed）
#   TOPK                   TOPK_MODE=fixed 时生效（默认: 30）
#   SCORE_THR              预测分数阈值（默认: 0.0）
#   GROUP_ORACLE_MAX       是否启用组内max聚合（默认: true）
#   GROUP_ORACLE_METRIC    组内max依据指标: union_iou/match_iou（默认: union_iou）
#   RESULTS_DIR            结果输出目录（默认: ./results/no-match）
#
# 输出:
#   ./results/no-match/teeth_refcoco_multi_test_<ckpt>.txt
# ====================================================================

set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"
export PYTHONUNBUFFERED=1

CHECKPOINT_NAME="${1:-checkpoint-10000}"

# 支持两种传参：
# 1) 直接给完整/相对路径（如 checkpoint/teeth_multi_lr2e5/checkpoint-15000）
# 2) 仅给 checkpoint 名称（兼容旧行为）
if [ -d "${CHECKPOINT_NAME}" ]; then
  CHECKPOINT_PATH="${CHECKPOINT_NAME}"
elif [ -d "./checkpoint/${CHECKPOINT_NAME}" ]; then
  CHECKPOINT_PATH="./checkpoint/${CHECKPOINT_NAME}"
else
  CHECKPOINT_PATH="./checkpoint/PSALM_teeth_refcoco_multi/${CHECKPOINT_NAME}"
fi

# 结果文件名标签（去掉路径分隔符）
CHECKPOINT_TAG="$(echo "${CHECKPOINT_NAME}" | sed 's#/#_#g')"
JSON_PATH="${JSON_PATH:-./datasets/teeth_refcoco_multi_v2/teeth_refcoco_multi_test.json}"
TEETH_IMAGE_FOLDER="${TEETH_IMAGE_FOLDER:-/data/liuziye/tooth_datasets/2D/teeth-x-ray/COCO/test}"
MASK_CONFIG="${MASK_CONFIG:-./psalm/mask_config/maskformer2_swin_base_384_bs16_50ep.yaml}"

TOPK_MODE="${TOPK_MODE:-fixed}"
TOPK="${TOPK:-30}"
SCORE_THR="${SCORE_THR:-0.0}"
GROUP_ORACLE_MAX="${GROUP_ORACLE_MAX:-true}"
GROUP_ORACLE_METRIC="${GROUP_ORACLE_METRIC:-union_iou}"
RESULTS_DIR="${RESULTS_DIR:-./results/no-match}"
mkdir -p "${RESULTS_DIR}"

echo "========================================"
echo "🦷 PSALM Teeth RefCOCO Multi 测试集评估"
echo "========================================"
echo "Checkpoint:         ${CHECKPOINT_PATH}"
echo "测试集 JSON:        ${JSON_PATH}"
echo "图像目录:           ${TEETH_IMAGE_FOLDER}"
echo "MASK_CONFIG:        ${MASK_CONFIG}"
echo "TOPK_MODE/TOPK:     ${TOPK_MODE}/${TOPK}"
echo "SCORE_THR:          ${SCORE_THR}"
echo "GROUP_ORACLE_MAX:   ${GROUP_ORACLE_MAX}"
echo "GROUP_ORACLE_METRIC:${GROUP_ORACLE_METRIC}"
echo "RESULTS_DIR:        ${RESULTS_DIR}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "开始时间:           $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"
echo ""

if [ ! -d "${CHECKPOINT_PATH}" ]; then
  echo "❌ 错误: Checkpoint 不存在: ${CHECKPOINT_PATH}"
  echo ""
  echo "可用的 checkpoints:"
  find ./checkpoint -maxdepth 3 -type d -name 'checkpoint-*' | sed 's#^\./##' | sort || echo "  未找到任何 checkpoint"
  exit 1
fi

if [ ! -f "${JSON_PATH}" ]; then
  echo "❌ 错误: 测试集 JSON 不存在: ${JSON_PATH}"
  exit 1
fi

if [ ! -d "${TEETH_IMAGE_FOLDER}" ]; then
  echo "❌ 错误: 图像目录不存在: ${TEETH_IMAGE_FOLDER}"
  echo "   请通过环境变量 TEETH_IMAGE_FOLDER 指定正确路径"
  exit 1
fi

python psalm/eval/referring_segmentation_multi_instance.py \
  --model_path "${CHECKPOINT_PATH}" \
  --json_path "${JSON_PATH}" \
  --image_folder "${TEETH_IMAGE_FOLDER}" \
  --mask_config "${MASK_CONFIG}" \
  --version "llava_phi" \
  --seg_task "referring" \
  --eval_batch_size 1 \
  --dataloader_num_workers 4 \
  --topk_mode "${TOPK_MODE}" \
  --topk "${TOPK}" \
  --score_thr "${SCORE_THR}" \
  --group_oracle_max "${GROUP_ORACLE_MAX}" \
  --group_oracle_metric "${GROUP_ORACLE_METRIC}" \
  --output_dir "${RESULTS_DIR}"

RESULT_FILE="${RESULTS_DIR}/pred_teeth_refcoco_multi_test.txt"
RESULT_COPY="${RESULTS_DIR}/teeth_refcoco_multi_test_${CHECKPOINT_TAG}.txt"

if [ -f "${RESULT_FILE}" ]; then
  echo ""
  echo "评估结果："
  cat "${RESULT_FILE}"
  echo ""

  mv -f "${RESULT_FILE}" "${RESULT_COPY}"
  echo "原始结果: ${RESULT_COPY}"
  echo "重命名结果: ${RESULT_COPY}"

  # 如果有预测的 pickle 文件也复制过去
  PRED_PKL="${RESULTS_DIR}/pred_teeth_refcoco_multi_test.pkl"
  if [ -f "${PRED_PKL}" ]; then
    mv -f "${PRED_PKL}" "${RESULTS_DIR}/teeth_refcoco_multi_test_${CHECKPOINT_TAG}.pkl"
    echo "预测文件: ${RESULTS_DIR}/teeth_refcoco_multi_test_${CHECKPOINT_TAG}.pkl"
  fi
else
  echo "⚠️  未找到结果文件: ${RESULT_FILE}"
fi

echo ""
echo "========================================"
echo "✅ 测试集评估完成！"
echo "结果文件: ${RESULT_COPY}"
echo "结束时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"
