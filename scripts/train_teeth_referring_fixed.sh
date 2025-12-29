#!/bin/bash
# Training script for teeth-x-ray Referring Segmentation - FIXED VERSION
#
# This script fixes the NaN loss issue by:
# 1. Reducing learning rate from 6e-5 to 2e-5
# 2. Adding gradient clipping (max_grad_norm=1.0)
# 3. Disabling fp16 and using bf16 for better numerical stability
#
# Usage: nohup bash scripts/train_teeth_referring_fixed.sh > logs/train_teeth_referring_fixed_$(date +%Y%m%d_%H%M%S).log 2>&1 &

export DISABLE_ADDMM_CUDA_LT=1
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64

# 训练参数说明：
# --ref_coco_path: 牙齿引用分割数据集路径
# --refcoco_image_folder: 牙齿图像文件夹
# --data_ratio: '0||1||0||0' 表示只使用 RefCOCO 类型数据（引用分割）
#   格式: panoptic||refcoco||region||mmconv
#   - 0: 不使用全景分割
#   - 1: 使用引用分割（teeth referring）
#   - 0: 不使用区域交互分割
#   - 0: 不使用多模态对话

deepspeed --master_port=24999 psalm/train/train.py \
    --deepspeed ./scripts/zero2_bf16_config.json \
    --model_name_or_path "./checkpoint/PSALM_teeth_referring/checkpoint-5000" \
    --version "llava_phi" \
    --ref_coco_path "./datasets/teeth_refcoco/teeth_refcoco_train.json" \
    --ref_coco_plus_path "./datasets/teeth_refcoco/teeth_refcoco_train.json" \
    --ref_coco_g_path "./datasets/teeth_refcoco/teeth_refcoco_train.json" \
    --refcoco_image_folder "/data/liuziye/tooth_datasets/2D/teeth-x-ray/COCO/train" \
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
    --seg_task 'referring' \
    --data_ratio '0||1||0||0'

echo ""
echo "============================================================"
echo "训练完成！模型已保存到: ./checkpoint/PSALM_teeth_referring"
echo "============================================================"
echo ""
echo "本次训练的关键修复："
echo "  1. 学习率从 6e-5 降低到 2e-5"
echo "  2. 添加梯度裁剪 max_grad_norm=1.0"
echo "  3. 使用 bf16 替代 fp16 提升数值稳定性"
echo ""
echo "支持的文本引用示例："
echo "  - 'tooth13' (直接使用牙齿编号)"
echo "  - 'tooth 13' (带空格)"
echo "  - 'upper right canine' (自然语言描述)"
echo "  - '13' (仅编号)"
echo ""
