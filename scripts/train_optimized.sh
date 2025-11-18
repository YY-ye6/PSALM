#!/bin/bash

# ====================================================================
# PSALM 训练脚本 - 内存优化版本（保守方案）
# ====================================================================
# 此脚本通过以下优化策略降低显存占用：
# 1. 使用DeepSpeed ZeRO Stage 2优化器状态分片
# 2. 减小学习率以配合更小的有效batch size
# 3. 保持原有的gradient checkpointing
# 4. 减小model_max_length以降低序列内存
# ====================================================================

# 激活conda环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate psalm

export DISABLE_ADDMM_CUDA_LT=1
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

# 使用DeepSpeed配置文件
deepspeed --master_port=24999 psalm/train/train.py \
    --deepspeed ./scripts/zero2_config.json \
    --model_name_or_path "./PSALM_model" \
    --version "llava_phi" \
    --region_json_path "./datasets/PSALM_data/coco_interactive_train_psalm.json" \
    --panoptic_json_path "./datasets/coco" \
    --ref_coco_path "./datasets/PSALM_data/refcoco/refcoco_train.json" \
    --ref_coco_plus_path "./datasets/PSALM_data/refcoco+/refcoco+_train.json" \
    --ref_coco_g_path "./datasets/PSALM_data/refcocog/refcocog_train.json" \
    --image_folder "./datasets/coco/train2017" \
    --refcoco_image_folder "./datasets/coco/train2017" \
    --mmconv_path "./PSALM_stage1" \
    --vision_tower "./model_final_54b88a.pkl" \
    --pretrain_mm_mlp_adapter "./PSALM_stage1/mm_projector.bin" \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --fp16 True \
    --output_dir ./checkpoint/PSALM \
    --num_train_epochs 10 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 15000 \
    --save_total_limit 1 \
    --learning_rate 5e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 False \
    --model_max_length 768 \
    --gradient_checkpointing True \
    --dataloader_num_workers 0 \
    --lazy_preprocess True \
    --report_to none \
    --seg_task 'panoptic' \
    --data_ratio '1||1||0||0'
