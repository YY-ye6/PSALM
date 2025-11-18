#!/bin/bash

# ====================================================================
# PSALM 混合数据微调脚本 - 避免灾难性遗忘
# ====================================================================
# 从 checkpoint-70000 开始，使用混合数据进行微调
# 策略：RefCOCO:RefCOCO+:RefCOCOg = 1:2:1
# 目标：提升 RefCOCO+ 同时保持其他数据集性能
# ====================================================================

# 激活conda环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate psalm

# 环境变量设置
export DISABLE_ADDMM_CUDA_LT=1
export CUDA_VISIBLE_DEVICES=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
export PYTHONPATH="${PYTHONPATH}:/data/liuziye/PSALM"

# 创建日志和输出目录
mkdir -p logs
mkdir -p checkpoint/PSALM_refcoco_mixed_finetune

echo "======================================================================"
echo "开始混合数据微调"
echo "基础模型: checkpoint-70000"
echo "训练数据: RefCOCO:RefCOCO+ = 1:2 (混合训练)"
echo "学习率: 5e-6 (小学习率微调)"
echo "调度器: cosine (余弦退火)"
echo "训练轮数: 0.5 epoch"
echo "======================================================================"

# 使用DeepSpeed启动微调
deepspeed --master_port=25999 psalm/train/train.py \
    --deepspeed ./scripts/zero2_config.json \
    --model_name_or_path "./checkpoint/PSALM_refcoco/checkpoint-70000" \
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
    --output_dir ./checkpoint/PSALM_refcoco_mixed_finetune \
    --num_train_epochs 0.5 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 1000 \
    --save_total_limit 5 \
    --learning_rate 5e-6 \
    --weight_decay 0.01 \
    --warmup_ratio 0.1 \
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

echo "======================================================================"
echo "微调完成！"
echo "检查点保存在: ./checkpoint/PSALM_refcoco_mixed_finetune/"
echo "======================================================================"
