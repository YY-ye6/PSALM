#!/bin/bash

################################################################################
# 牙齿任务可视化脚本
# 功能：
# 1) 可视化 instance 分割预测（GT / Pred / Diff）
# 2) 可视化 interactive 分割预测（Prompt / GT / Pred / Diff）
################################################################################

set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

CHECKPOINT_PATH="${CHECKPOINT_PATH:-checkpoint/PSALM_teeth_all_tasks_lr1e4_gpu4/checkpoint-6000}"
IMAGE_FOLDER="${IMAGE_FOLDER:-/data/liuziye/tooth_datasets/2D/teeth-x-ray/teeth_coco/test}"
INSTANCE_JSON_PATH="${INSTANCE_JSON_PATH:-datasets/teeth_instance/instance_test_psalm_nonempty.json}"
INSTANCE_PRED_JSON="${INSTANCE_PRED_JSON:-results/all_tasks_results/teeth_instance/coco_instances_results.json}"
INTERACTIVE_JSON_PATH="${INTERACTIVE_JSON_PATH:-datasets/teeth_interactive/interactive_test_psalm.json}"
OUTPUT_DIR="${OUTPUT_DIR:-vis/output/all_tasks}"
MODE="${MODE:-all}"                               # all | instance | interactive
PROMPTS="${PROMPTS:-point,mask,box,scribble}"     # comma separated
MAX_IMAGES="${MAX_IMAGES:-10}"
SEED="${SEED:-42}"
INSTANCE_SCORE_THR="${INSTANCE_SCORE_THR:-0.2}"
INSTANCE_TOPK="${INSTANCE_TOPK:-64}"
AUTO_RUN_INTERACTIVE_EVAL="${AUTO_RUN_INTERACTIVE_EVAL:-0}"  # 1: 自动补跑interactive评估
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-4}"

echo "============================================"
echo "Teeth 可视化配置"
echo "============================================"
echo "CHECKPOINT_PATH:           ${CHECKPOINT_PATH}"
echo "IMAGE_FOLDER:              ${IMAGE_FOLDER}"
echo "INSTANCE_JSON_PATH:        ${INSTANCE_JSON_PATH}"
echo "INSTANCE_PRED_JSON:        ${INSTANCE_PRED_JSON}"
echo "INTERACTIVE_JSON_PATH:     ${INTERACTIVE_JSON_PATH}"
echo "OUTPUT_DIR:                ${OUTPUT_DIR}"
echo "MODE:                      ${MODE}"
echo "PROMPTS:                   ${PROMPTS}"
echo "MAX_IMAGES:                ${MAX_IMAGES}"
echo "INSTANCE_SCORE_THR:        ${INSTANCE_SCORE_THR}"
echo "INSTANCE_TOPK:             ${INSTANCE_TOPK}"
echo "AUTO_RUN_INTERACTIVE_EVAL: ${AUTO_RUN_INTERACTIVE_EVAL}"
echo "CUDA_VISIBLE_DEVICES:      ${CUDA_VISIBLE_DEVICES}"
echo "============================================"

EXTRA_ARGS=()
if [ "${AUTO_RUN_INTERACTIVE_EVAL}" = "1" ]; then
  EXTRA_ARGS+=(--auto_run_interactive_eval)
fi

python scripts/eval_all_tasks/visualize_teeth_results.py \
  --mode "${MODE}" \
  --checkpoint_path "${CHECKPOINT_PATH}" \
  --image_folder "${IMAGE_FOLDER}" \
  --instance_json_path "${INSTANCE_JSON_PATH}" \
  --instance_pred_json "${INSTANCE_PRED_JSON}" \
  --interactive_json_path "${INTERACTIVE_JSON_PATH}" \
  --prompts "${PROMPTS}" \
  --output_dir "${OUTPUT_DIR}" \
  --max_images "${MAX_IMAGES}" \
  --seed "${SEED}" \
  --instance_score_thr "${INSTANCE_SCORE_THR}" \
  --instance_topk "${INSTANCE_TOPK}" \
  --dataloader_num_workers "${DATALOADER_NUM_WORKERS}" \
  --cuda_visible_devices "${CUDA_VISIBLE_DEVICES}" \
  "${EXTRA_ARGS[@]}"

echo "============================================"
echo "可视化完成: ${OUTPUT_DIR}"
echo "============================================"
