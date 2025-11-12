#!/bin/bash

# ====================================================================
# PSALM RefCOCO系列训练脚本 - 显存优化版本（使用DeepSpeed）
# ====================================================================
# 此脚本专门用于RefCOCO/RefCOCO+/RefCOCOg指代分割任务训练
# 通过以下优化策略降低显存占用：
# 1. 使用DeepSpeed ZeRO Stage 2优化器状态分片
# 2. 优化器状态卸载到CPU以节省GPU显存
# 3. 保持gradient checkpointing降低激活值显存
# 4. 使用较小的model_max_length (512)
# 5. 较大的gradient_accumulation_steps (8)
# ====================================================================

# 激活conda环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate psalm

# 环境变量设置
export DISABLE_ADDMM_CUDA_LT=1
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
export PYTHONPATH="${PYTHONPATH}:/data/liuziye/PSALM"

# 创建日志目录（如果不存在）
mkdir -p logs

# 使用DeepSpeed启动训练
deepspeed --master_port=24999 psalm/train/train.py \
    --deepspeed ./scripts/zero2_config.json \
    --model_name_or_path "./PSALM_model" \
    --version "llava_phi" \
    --ref_coco_path "./datasets/PSALM_data/refcoco/refcoco_train.json" \
    --ref_coco_plus_path "./datasets/PSALM_data/refcoco+/refcoco+_train.json" \
    --ref_coco_g_path "./datasets/PSALM_data/refcocog/refcocog_train.json" \
    --refcoco_image_folder "./datasets/coco/train2017" \
    --mmconv_path "./PSALM_stage1" \
    --vision_tower "./model_final_54b88a.pkl" \
    --pretrain_mm_mlp_adapter "./PSALM_stage1/mm_projector.bin" \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --fp16 True \
    --output_dir ./checkpoint/PSALM_refcoco \
    --num_train_epochs 5 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 5000 \
    --save_total_limit 2 \
    --learning_rate 3e-5 \
    --weight_decay 0.01 \
    --warmup_ratio 0.05 \
    --lr_scheduler_type "cosine" \
    --logging_steps 10 \
    --tf32 False \
    --model_max_length 512 \
    --gradient_checkpointing True \
    --dataloader_num_workers 0 \
    --lazy_preprocess True \
    --report_to none \
    --seg_task 'referring' \
    --data_ratio '0||1||0||0'
