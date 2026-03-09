#!/usr/bin/env bash
# ====================================================================
# PSALM Teeth 三任务联合训练脚本
# ====================================================================
# 任务：
# - Panoptic  : datasets/teeth_instance/instance_train_psalm.json
# - Region    : datasets/teeth_interactive/interactive_train_psalm.json
# - Referring : datasets/teeth_refcoco_multi_v2/teeth_refcoco_multi_train.json
#
# 用法示例：
#   CUDA_VISIBLE_DEVICES=0 \
#   MASTER_PORT=25001 \
#   TEETH_IMAGE_FOLDER="/data/liuziye/tooth_datasets/2D/teeth-x-ray/teeth_coco" \
#   OUTPUT_DIR="./checkpoint/PSALM_teeth_all_tasks" \
#   LEARNING_RATE="5e-5" \
#   nohup bash scripts/eval_mulit_tooth/train_teeth_all_tasks.sh \
#     > logs/train_teeth_all_tasks_$(date +%Y%m%d_%H%M%S).log 2>&1 &
# ====================================================================

set -euo pipefail

export DISABLE_ADDMM_CUDA_LT=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:64}"
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"

MASTER_PORT="${MASTER_PORT:-25001}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-./scripts/zero2_bf16_config.json}"

MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-./checkpoint/new_PSALM_teeth_refcoco_multi_lr1e4/checkpoint-8000}"
OUTPUT_DIR="${OUTPUT_DIR:-./checkpoint/PSALM_teeth_all_tasks}"
REPORT_TO="${REPORT_TO:-tensorboard}"
LOGGING_DIR="${LOGGING_DIR:-${OUTPUT_DIR}/runs}"

# 三任务数据路径
PANOPTIC_JSON_PATH="${PANOPTIC_JSON_PATH:-./datasets/teeth_instance/instance_train_psalm_nonempty.json}"
REGION_JSON_PATH="${REGION_JSON_PATH:-./datasets/teeth_interactive/interactive_train_psalm.json}"
REFCOCO_JSON_TRAIN="${REFCOCO_JSON_TRAIN:-./datasets/teeth_refcoco_multi_v2/teeth_refcoco_multi_train.json}"

DATA_RATIO="${DATA_RATIO:-1||1||1||0}"
SEG_TASK="${SEG_TASK:-panoptic}"

TEETH_IMAGE_FOLDER="${TEETH_IMAGE_FOLDER:-}"
if [ -z "${TEETH_IMAGE_FOLDER}" ]; then
  echo "❌ 错误: 未设置 TEETH_IMAGE_FOLDER（牙齿 COCO 根目录）"
  echo "   例：TEETH_IMAGE_FOLDER=\"/data/liuziye/tooth_datasets/2D/teeth-x-ray/teeth_coco\""
  exit 1
fi
if [ ! -d "${TEETH_IMAGE_FOLDER}" ]; then
  echo "❌ 错误: TEETH_IMAGE_FOLDER 不存在: ${TEETH_IMAGE_FOLDER}"
  exit 1
fi
if [ ! -d "${TEETH_IMAGE_FOLDER}/train" ]; then
  echo "❌ 错误: 期望存在 ${TEETH_IMAGE_FOLDER}/train"
  exit 1
fi

IMAGE_FOLDER="${IMAGE_FOLDER:-${TEETH_IMAGE_FOLDER}/train}"
REFCOCO_IMAGE_FOLDER="${REFCOCO_IMAGE_FOLDER:-${TEETH_IMAGE_FOLDER}}"
REFCOCO_CATEGORIES_JSON="${REFCOCO_CATEGORIES_JSON:-${TEETH_IMAGE_FOLDER}/annotations/train.json}"

if [ -d "${PANOPTIC_JSON_PATH}" ]; then
  if [ ! -f "${PANOPTIC_JSON_PATH}/annotations/panoptic_train2017.json" ]; then
    echo "❌ 错误: PANOPTIC_JSON_PATH 是目录，但缺少 annotations/panoptic_train2017.json"
    echo "   当前目录: ${PANOPTIC_JSON_PATH}"
    exit 1
  fi
elif [ -f "${PANOPTIC_JSON_PATH}" ]; then
  :
else
  echo "❌ 错误: PANOPTIC_JSON_PATH 不存在: ${PANOPTIC_JSON_PATH}"
  echo "   支持两种输入："
  echo "   1) COCO panoptic 根目录（包含 annotations/panoptic_train2017.json）"
  echo "   2) 实例分割 json（如 datasets/teeth_instance/instance_train_psalm.json）"
  exit 1
fi
if [ ! -f "${REGION_JSON_PATH}" ]; then
  echo "❌ 错误: REGION_JSON_PATH 文件不存在: ${REGION_JSON_PATH}"
  exit 1
fi
if [ ! -f "${REFCOCO_JSON_TRAIN}" ]; then
  echo "❌ 错误: REFCOCO_JSON_TRAIN 文件不存在: ${REFCOCO_JSON_TRAIN}"
  exit 1
fi
if [ ! -f "${REFCOCO_CATEGORIES_JSON}" ]; then
  echo "❌ 错误: REFCOCO_CATEGORIES_JSON 不存在: ${REFCOCO_CATEGORIES_JSON}"
  exit 1
fi
if [ ! -d "${IMAGE_FOLDER}" ]; then
  echo "❌ 错误: IMAGE_FOLDER 不存在: ${IMAGE_FOLDER}"
  exit 1
fi
if [ ! -d "${REFCOCO_IMAGE_FOLDER}" ]; then
  echo "❌ 错误: REFCOCO_IMAGE_FOLDER 不存在: ${REFCOCO_IMAGE_FOLDER}"
  exit 1
fi

if [ ! -f "${DEEPSPEED_CONFIG}" ]; then
  echo "❌ 错误: DeepSpeed 配置不存在: ${DEEPSPEED_CONFIG}"
  exit 1
fi
if [ ! -e "${MODEL_NAME_OR_PATH}" ]; then
  echo "❌ 错误: MODEL_NAME_OR_PATH 不存在: ${MODEL_NAME_OR_PATH}"
  exit 1
fi
if [ ! -f "./pretrained_models/model_final_54b88a.pkl" ]; then
  echo "❌ 错误: vision_tower 权重不存在: ./pretrained_models/model_final_54b88a.pkl"
  exit 1
fi
if [ ! -f "./PSALM_stage1/mm_projector.bin" ]; then
  echo "❌ 错误: 预训练投影头不存在: ./PSALM_stage1/mm_projector.bin"
  exit 1
fi

echo "========================================"
echo "PSALM Teeth 三任务联合训练"
echo "========================================"
echo "MODEL_NAME_OR_PATH: ${MODEL_NAME_OR_PATH}"
echo "OUTPUT_DIR:         ${OUTPUT_DIR}"
echo "SEG_TASK:           ${SEG_TASK}"
echo "DATA_RATIO:         ${DATA_RATIO}"
echo "PANOPTIC_JSON_PATH: ${PANOPTIC_JSON_PATH}"
echo "REGION_JSON_PATH:   ${REGION_JSON_PATH}"
echo "REFCOCO_JSON_TRAIN: ${REFCOCO_JSON_TRAIN}"
echo "IMAGE_FOLDER:       ${IMAGE_FOLDER}"
echo "REFCOCO_IMAGE_FOLDER: ${REFCOCO_IMAGE_FOLDER}"
echo "REFCOCO_CATEGORIES_JSON: ${REFCOCO_CATEGORIES_JSON}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "DEEPSPEED_CONFIG:   ${DEEPSPEED_CONFIG}"
echo "MASTER_PORT:        ${MASTER_PORT}"
echo "REPORT_TO:          ${REPORT_TO}"
echo "LOGGING_DIR:        ${LOGGING_DIR}"
echo "开始时间:           $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"

mkdir -p "${OUTPUT_DIR}"

deepspeed --master_port="${MASTER_PORT}" psalm/train/train.py \
  --deepspeed "${DEEPSPEED_CONFIG}" \
  --model_name_or_path "${MODEL_NAME_OR_PATH}" \
  --version "llava_phi" \
  --ref_coco_path "${REFCOCO_JSON_TRAIN}" \
  --ref_coco_plus_path "${REFCOCO_JSON_TRAIN}" \
  --ref_coco_g_path "${REFCOCO_JSON_TRAIN}" \
  --refcoco_image_folder "${REFCOCO_IMAGE_FOLDER}" \
  --refcoco_categories_json "${REFCOCO_CATEGORIES_JSON}" \
  --panoptic_json_path "${PANOPTIC_JSON_PATH}" \
  --region_json_path "${REGION_JSON_PATH}" \
  --image_folder "${IMAGE_FOLDER}" \
  --mmconv_path "./PSALM_stage1" \
  --vision_tower "./pretrained_models/model_final_54b88a.pkl" \
  --pretrain_mm_mlp_adapter "./PSALM_stage1/mm_projector.bin" \
  --mm_vision_select_layer -2 \
  --mm_use_im_start_end False \
  --mm_use_im_patch_token False \
  --bf16 True \
  --fp16 False \
  --output_dir "${OUTPUT_DIR}" \
  --num_train_epochs "${NUM_TRAIN_EPOCHS:-3}" \
  --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE:-1}" \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS:-8}" \
  --evaluation_strategy "no" \
  --save_strategy "steps" \
  --save_steps "${SAVE_STEPS:-2000}" \
  --save_total_limit "${SAVE_TOTAL_LIMIT:-4}" \
  --learning_rate "${LEARNING_RATE:-2e-5}" \
  --weight_decay "${WEIGHT_DECAY:-0.}" \
  --warmup_ratio "${WARMUP_RATIO:-0.03}" \
  --lr_scheduler_type "${LR_SCHEDULER_TYPE:-cosine}" \
  --logging_steps "${LOGGING_STEPS:-10}" \
  --max_grad_norm "${MAX_GRAD_NORM:-1.0}" \
  --tf32 False \
  --model_max_length 1024 \
  --gradient_checkpointing True \
  --dataloader_num_workers "${DATALOADER_NUM_WORKERS:-0}" \
  --lazy_preprocess True \
  --report_to "${REPORT_TO}" \
  --logging_dir "${LOGGING_DIR}" \
  --seg_task "${SEG_TASK}" \
  --data_ratio "${DATA_RATIO}"

echo ""
echo "========================================"
echo "✅ 训练结束"
echo "OUTPUT_DIR: ${OUTPUT_DIR}"
echo "结束时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"
