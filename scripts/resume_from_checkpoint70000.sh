#!/bin/bash

# ====================================================================
# PSALM 从 checkpoint-70000 继续训练
# ====================================================================
# 策略：从最佳checkpoint继续训练，适当提高学习率
# 基准性能：RefCOCO testA gIoU=0.8328, RefCOCO+ testA gIoU=0.7606
# 目标：在保持RefCOCO性能的同时提升RefCOCO+性能
# ====================================================================

# 激活conda环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate psalm

# 环境变量设置
export DISABLE_ADDMM_CUDA_LT=1
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
export PYTHONPATH="${PYTHONPATH}:/data/liuziye/PSALM"

# 创建日志和输出目录
mkdir -p logs
mkdir -p checkpoint/PSALM_refcoco_resume_ckpt70000

# 获取当前时间戳
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="logs/train_resume_ckpt70000_${TIMESTAMP}.log"

echo "======================================================================"
echo "从 checkpoint-70000 继续训练"
echo "基础模型: checkpoint/PSALM_refcoco/checkpoint-70000"
echo "训练数据: RefCOCO + RefCOCO+ + RefCOCOg (混合训练)"
echo "数据比例: 1:1:1 (均衡各数据集)"
echo "学习率策略:"
echo "  - 初始学习率: 8e-5 (比原始6e-5提高33%)"
echo "  - 调度器: cosine (余弦退火)"
echo "  - 预热: 3% warmup"
echo "训练轮数: 2 epochs (继续充分训练)"
echo "保存策略: 每5000步保存一次，保留最近5个checkpoint"
echo "======================================================================"

# 使用DeepSpeed启动训练
deepspeed --master_port=25000 psalm/train/train.py \
    --deepspeed ./config/zero2_config.json \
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
    --output_dir ./checkpoint/PSALM_refcoco_resume_ckpt70000 \
    --num_train_epochs 2 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 2000 \
    --save_total_limit 5 \
    --learning_rate 8e-5 \
    --weight_decay 0.01 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 10 \
    --tf32 False \
    --model_max_length 512 \
    --gradient_checkpointing True \
    --dataloader_num_workers 0 \
    --lazy_preprocess True \
    --report_to none \
    --seg_task 'referring' \
    --data_ratio '0||1||0||0' 2>&1 | tee "${LOG_FILE}"

echo "======================================================================"
echo "训练完成！"
echo "检查点保存在: ./checkpoint/PSALM_refcoco_resume_ckpt70000/"
echo "训练日志: ${LOG_FILE}"
echo "======================================================================"
echo ""
echo "下一步操作："
echo "1. 运行测试评估："
echo "   bash test/run_all_tests.sh"
echo "2. 对比checkpoint-70000和新checkpoint的性能"
echo "3. 如果性能提升，继续微调；如果性能下降，降低学习率重试"
echo "======================================================================"
