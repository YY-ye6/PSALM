#!/usr/bin/env bash
# Training script for teeth-x-ray Referring Segmentation (fixed: LF + bf16 + grad clip)
#
# Usage:
#   nohup bash scripts/train_teeth_referring_fixed.sh \
#     > logs/train_teeth_referring_fixed_$(date +%Y%m%d_%H%M%S).log 2>&1 &

set -euo pipefail

export DISABLE_ADDMM_CUDA_LT=1
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64

deepspeed --master_port=24999 psalm/train/train.py \
  --deepspeed ./scripts/zero2_bf16_config.json \
  --model_name_or_path "./checkpoint/PSALM_teeth_referring/checkpoint-5000" \
  --version "llava_phi" \
  --ref_coco_path "./datasets/teeth_refcoco/teeth_refcoco_train.json" \
  --ref_coco_plus_path "./datasets/teeth_refcoco/teeth_refcoco_train.json" \
  --ref_coco_g_path "./datasets/teeth_refcoco/teeth_refcoco_train.json" \
  --refcoco_image_folder "/data/liuziye/tooth_datasets/2D/teeth-x-ray/teeth_coco" \
  --refcoco_categories_json "/data/liuziye/tooth_datasets/2D/teeth-x-ray/teeth_coco/annotations/train.json" \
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
  --output_dir ./checkpoint/PSALM_teeth_referring_fixed \
  --num_train_epochs 5 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --evaluation_strategy "no" \
  --save_strategy "steps" \
  --save_steps 5000 \
  --save_total_limit 3 \
  --learning_rate 2e-5 \
  --weight_decay 0. \
  --warmup_ratio 0.03 \
  --lr_scheduler_type "cosine" \
  --logging_steps 10 \
  --max_grad_norm 1.0 \
  --tf32 False \
  --model_max_length 1024 \
  --gradient_checkpointing True \
  --dataloader_num_workers 0 \
  --lazy_preprocess True \
  --report_to none \
  --seg_task "referring" \
  --data_ratio "0||1||0||0"
