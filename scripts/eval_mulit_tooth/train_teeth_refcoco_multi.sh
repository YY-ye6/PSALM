#!/usr/bin/env bash
# ====================================================================
# PSALM Teeth RefCOCO Multi (多目标) 训练脚本
# ====================================================================
# 目标：训练“多目标指代分割（Referring Segmentation）”，例如：
#   - "tooth21 and tooth23 and tooth30"
#   - "upper teeth" / "上牙"（一组牙齿，target_count 可能为 8/16/更多）
#
# 用法（推荐 nohup 后台跑）：
#   TEETH_IMAGE_FOLDER="/data/liuziye/tooth_datasets/2D/teeth-x-ray/teeth_coco" \
#   nohup bash scripts/mulit_tooth/train_teeth_refcoco_multi.sh \
#     > logs/train_teeth_refcoco_multi_$(date +%Y%m%d_%H%M%S).log 2>&1 &
# CUDA_VISIBLE_DEVICES=3 MASTER_PORT=25001 OUTPUT_DIR=./checkpoint/teeth_multi_lr2e5 TEETH_IMAGE_FOLDER=/data/liuziye/tooth_datasets/2D/teeth-x-ray/teeth_coco nohup bash scripts/mulit_tooth/train_teeth_refcoco_multi.sh > logs/lr2e5.log 2>&1 &


# 可选参数（环境变量覆盖默认值）：
#   MODEL_NAME_OR_PATH   基座模型或断点（默认: ./PSALM_model）
#   OUTPUT_DIR           输出目录（默认: ./checkpoint/PSALM_teeth_refcoco_multi）
#   MASTER_PORT          deepspeed 端口（默认: 24999）
#   CUDA_VISIBLE_DEVICES 使用的GPU（默认: 0）
#   DEEPSPEED_CONFIG     deepspeed 配置（默认: ./scripts/zero2_bf16_config.json）
#   REPORT_TO            日志上报（默认: tensorboard；可设 none 关闭）
#   LOGGING_DIR          TensorBoard 日志目录（默认: ${OUTPUT_DIR}/runs）
#   REFCOCO_CATEGORIES_JSON  COCO categories JSON（默认: ${TEETH_IMAGE_FOLDER}/annotations/train.json）
#
# 注意：
# - 你必须设置 TEETH_IMAGE_FOLDER 指向牙齿 COCO 图像目录（包含 *.jpg）。
# - 本脚本只启用 referring 任务：--seg_task "referring" 且 --data_ratio "0||1||0||0"
# ====================================================================

set -euo pipefail

export DISABLE_ADDMM_CUDA_LT=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:64}"
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"

MASTER_PORT="${MASTER_PORT:-24999}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-./scripts/zero2_bf16_config.json}"

MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-./PSALM_model}"
OUTPUT_DIR="${OUTPUT_DIR:-./checkpoint/PSALM_teeth_refcoco_multi_lr2e5}"
REPORT_TO="${REPORT_TO:-tensorboard}"
LOGGING_DIR="${LOGGING_DIR:-${OUTPUT_DIR}/runs}"

TEETH_IMAGE_FOLDER="${TEETH_IMAGE_FOLDER:-}"
if [ -z "${TEETH_IMAGE_FOLDER}" ]; then
  echo "❌ 错误: 未设置 TEETH_IMAGE_FOLDER（牙齿 COCO 图像目录）"
  echo "   例：TEETH_IMAGE_FOLDER=\"/data/liuziye/tooth_datasets/2D/teeth-x-ray/teeth_coco\""
  exit 1
fi
if [ ! -d "${TEETH_IMAGE_FOLDER}" ]; then
  echo "❌ 错误: TEETH_IMAGE_FOLDER 不存在: ${TEETH_IMAGE_FOLDER}"
  exit 1
fi
if [ ! -d "${TEETH_IMAGE_FOLDER}/train" ]; then
  echo "❌ 错误: 期望存在 ${TEETH_IMAGE_FOLDER}/train （包含训练图片）"
  exit 1
fi

JSON_TRAIN="./datasets/teeth_refcoco_multi_v2/teeth_refcoco_multi_train.json"
if [ ! -f "${JSON_TRAIN}" ]; then
  echo "❌ 错误: 训练集 JSON 不存在: ${JSON_TRAIN}"
  exit 1
fi

REFCOCO_CATEGORIES_JSON="${REFCOCO_CATEGORIES_JSON:-${TEETH_IMAGE_FOLDER}/annotations/train.json}"
if [ ! -f "${REFCOCO_CATEGORIES_JSON}" ]; then
  echo "❌ 错误: categories JSON 不存在: ${REFCOCO_CATEGORIES_JSON}"
  echo "   你可以设置 REFCOCO_CATEGORIES_JSON 指向 COCO-format annotations json（包含 categories 字段）"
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
echo "PSALM Teeth RefCOCO Multi 训练（多目标）"
echo "========================================"
echo "MODEL_NAME_OR_PATH: ${MODEL_NAME_OR_PATH}"
echo "OUTPUT_DIR:         ${OUTPUT_DIR}"
echo "TEETH_IMAGE_FOLDER: ${TEETH_IMAGE_FOLDER}"
echo "JSON_TRAIN:         ${JSON_TRAIN}"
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
  --ref_coco_path "${JSON_TRAIN}" \
  --ref_coco_plus_path "${JSON_TRAIN}" \
  --ref_coco_g_path "${JSON_TRAIN}" \
  --refcoco_image_folder "${TEETH_IMAGE_FOLDER}" \
  --refcoco_categories_json "${REFCOCO_CATEGORIES_JSON}" \
  --panoptic_json_path "./datasets/coco" \
  --region_json_path "./datasets/PSALM_data/coco_interactive_train_psalm.json" \
  --image_folder "./datasets/coco/train2017" \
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
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS:-8}" \
  --evaluation_strategy "no" \
  --save_strategy "steps" \
  --save_steps "${SAVE_STEPS:-4000}" \
  --save_total_limit 3 \
  --learning_rate "${LEARNING_RATE:-1e-4}" \
  --weight_decay "${WEIGHT_DECAY:-0.}" \
  --warmup_ratio "${WARMUP_RATIO:-0.03}" \
  --lr_scheduler_type "${LR_SCHEDULER_TYPE:-cosine}" \
  --logging_steps 10 \
  --max_grad_norm "${MAX_GRAD_NORM:-1.0}" \
  --tf32 False \
  --model_max_length 1024 \
  --gradient_checkpointing True \
  --dataloader_num_workers 0 \
  --lazy_preprocess True \
  --report_to "${REPORT_TO}" \
  --logging_dir "${LOGGING_DIR}" \
  --seg_task "referring" \
  --data_ratio "0||1||0||0"

echo ""
echo "========================================"
echo "✅ 训练结束"
echo "OUTPUT_DIR: ${OUTPUT_DIR}"
echo "结束时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"
