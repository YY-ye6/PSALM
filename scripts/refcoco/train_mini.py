import os
import subprocess

# ✅ 1. 环境变量
os.environ["DISABLE_ADDMM_CUDA_LT"] = "1"

# ✅ 2. 构建 DeepSpeed 命令
cmd = [
    "deepspeed", "psalm/train/train.py",
    "--deepspeed", "./scripts/zero2.json",
    "--model_name_or_path", "./PSALM_model",
    "--version", "llava_phi",
    "--region_json_path", "./datasets/mini_coco/annotations/mini_interactive.json",
    "--panoptic_json_path", "./datasets/mini_coco",
    "--ref_coco_path", "./datasets/mini_coco/annotations/mini_refcoco.json",
    "--ref_coco_plus_path", "./datasets/mini_coco/annotations/mini_refcoco_plus.json",
    "--ref_coco_g_path", "./datasets/mini_coco/annotations/mini_refcocog.json",
    "--image_folder", "./datasets/mini_coco/val2017",
    "--refcoco_image_folder", "./datasets/mini_coco/val2017",
    "--mmconv_path", "./datasets/mini_coco",
    "--vision_tower", "./model_final_54b88a.pkl",
    "--pretrain_mm_mlp_adapter", "./PSALM_stage1/mm_projector.bin",
    "--mm_vision_select_layer", "-2",
    "--mm_use_im_start_end", "False",
    "--mm_use_im_patch_token", "False",
    "--fp16", "True",
    "--output_dir", "./checkpoint/PSALM_mini",
    "--num_train_epochs", "5",
    "--per_device_train_batch_size", "2",
    "--per_device_eval_batch_size", "1",
    "--gradient_accumulation_steps", "2",
    "--evaluation_strategy", "no",
    "--save_strategy", "steps",
    "--save_steps", "5000",
    "--save_total_limit", "1",
    "--learning_rate", "1e-4",
    "--weight_decay", "0.",
    "--warmup_ratio", "0.03",
    "--lr_scheduler_type", "cosine",
    "--logging_steps", "1",
    "--tf32", "False",
    "--model_max_length", "512",
    "--gradient_checkpointing", "True",
    "--dataloader_num_workers", "2",
    "--lazy_preprocess", "True",
    "--report_to", "none",
    "--seg_task", "panoptic",
    "--data_ratio", "1||0||0||0"
]

# ✅ 3. 启动训练
subprocess.run(cmd, check=True)
