export DISABLE_ADDMM_CUDA_LT=1
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64

python psalm/train/train.py \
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
    --learning_rate 6e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 False \
    --model_max_length 1024 \
    --gradient_checkpointing True \
    --dataloader_num_workers 0 \
    --lazy_preprocess True \
    --report_to none \
    --seg_task 'panoptic' \
    --data_ratio '1||1||0||0'
