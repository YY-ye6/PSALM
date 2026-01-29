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
#   TOPK_MODE              Top-K 策略: gt/fixed/all（默认: gt）
#   TOPK                   TOPK_MODE=fixed 时生效（默认: 16）
#   SCORE_THR              预测分数阈值（默认: 0.0）
#
# 输出:
#   checkpoint/PSALM_teeth_refcoco_multi/<ckpt>/pred_pkl/pred_teeth_refcoco_multi_test.txt
# ====================================================================

set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"
export PYTHONUNBUFFERED=1

CHECKPOINT_NAME="${1:-checkpoint-10000}"

CHECKPOINT_PATH="./checkpoint/PSALM_teeth_refcoco_multi/${CHECKPOINT_NAME}"
JSON_PATH="./datasets/teeth_refcoco_multi/teeth_refcoco_multi_test.json"
TEETH_IMAGE_FOLDER="${TEETH_IMAGE_FOLDER:-/data/liuziye/tooth_datasets/2D/teeth-x-ray/COCO/test}"
MASK_CONFIG="${MASK_CONFIG:-./psalm/mask_config/maskformer2_swin_base_384_bs16_50ep.yaml}"

TOPK_MODE="${TOPK_MODE:-gt}"
TOPK="${TOPK:-16}"
SCORE_THR="${SCORE_THR:-0.0}"

echo "========================================"
echo "🦷 PSALM Teeth RefCOCO Multi 测试集评估"
echo "========================================"
echo "Checkpoint:         ${CHECKPOINT_PATH}"
echo "测试集 JSON:        ${JSON_PATH}"
echo "图像目录:           ${TEETH_IMAGE_FOLDER}"
echo "MASK_CONFIG:        ${MASK_CONFIG}"
echo "TOPK_MODE/TOPK:     ${TOPK_MODE}/${TOPK}"
echo "SCORE_THR:          ${SCORE_THR}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "开始时间:           $(date '+%Y-%m-%d %H:%M:%S')"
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
  --score_thr "${SCORE_THR}"

# 创建 results 目录，并复制结果文件
RESULTS_DIR="./results"
mkdir -p "${RESULTS_DIR}"

RESULT_FILE="${CHECKPOINT_PATH}/pred_pkl/pred_teeth_refcoco_multi_test.txt"
RESULT_COPY="${RESULTS_DIR}/teeth_refcoco_multi_test_${CHECKPOINT_NAME}.txt"

if [ -f "${RESULT_FILE}" ]; then
  echo ""
  echo "评估结果："
  cat "${RESULT_FILE}"
  echo ""

  cp "${RESULT_FILE}" "${RESULT_COPY}"
  echo "原始结果: ${RESULT_FILE}"
  echo "复制结果: ${RESULT_COPY}"

  # 如果有预测的 pickle 文件也复制过去
  PRED_PKL="${CHECKPOINT_PATH}/pred_pkl/pred_teeth_refcoco_multi_test.pkl"
  if [ -f "${PRED_PKL}" ]; then
    cp "${PRED_PKL}" "${RESULTS_DIR}/teeth_refcoco_multi_test_${CHECKPOINT_NAME}.pkl"
    echo "预测文件: ${RESULTS_DIR}/teeth_refcoco_multi_test_${CHECKPOINT_NAME}.pkl"
  fi
else
  echo "⚠️  未找到结果文件: ${RESULT_FILE}"
fi

echo ""
echo "========================================"
echo "✅ 测试集评估完成！"
echo "结果文件: ${CHECKPOINT_PATH}/pred_pkl/pred_teeth_refcoco_multi_test.txt"
echo "结束时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"
