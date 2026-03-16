#!/bin/bash

################################################################################
# 牙齿实例分割评估脚本
# 功能：使用PSALM模型评估牙齿实例分割数据集的分割性能
# 数据集：datasets/teeth_instance/instance_test_psalm.json
# 评估指标：AP, AP50, AP75, APs, APm, APl
################################################################################

# 设置环境变量
export CUDA_VISIBLE_DEVICES=4
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

# 配置参数
CHECKPOINT_PATH="checkpoint/PSALM_teeth_all_tasks_lr2e5_gpu5/checkpoint-14000"
IMAGE_FOLDER="/data/liuziye/tooth_datasets/2D/teeth-x-ray/teeth_coco/test"
JSON_PATH="datasets/teeth_instance/instance_test_psalm_nonempty.json"
REFCOCO_CATEGORIES_JSON="/data/liuziye/tooth_datasets/2D/teeth-x-ray/teeth_coco/annotations/test.json"
OUTPUT_DIR="results/all_tasks_results/teeth_instance"
LOG_FILE="${OUTPUT_DIR}/eval.log"

# 创建输出目录
mkdir -p ${OUTPUT_DIR}
rm -f "${OUTPUT_DIR}/instruction_dataset_coco_format.json" "${OUTPUT_DIR}/instruction_dataset_coco_format.json.lock"

# 打印配置信息
echo "============================================" | tee -a ${LOG_FILE}
echo "牙齿实例分割评估" | tee -a ${LOG_FILE}
echo "============================================" | tee -a ${LOG_FILE}
echo "检查���路径: ${CHECKPOINT_PATH}" | tee -a ${LOG_FILE}
echo "图像文件夹: ${IMAGE_FOLDER}" | tee -a ${LOG_FILE}
echo "标注文件: ${JSON_PATH}" | tee -a ${LOG_FILE}
echo "类别文件: ${REFCOCO_CATEGORIES_JSON}" | tee -a ${LOG_FILE}
echo "输出目录: ${OUTPUT_DIR}" | tee -a ${LOG_FILE}
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a ${LOG_FILE}
echo "============================================" | tee -a ${LOG_FILE}

# 执行评估
python psalm/eval/instance_segmentation.py \
    --image_folder ${IMAGE_FOLDER} \
    --json_path ${JSON_PATH} \
    --refcoco_categories_json ${REFCOCO_CATEGORIES_JSON} \
    --model_path ${CHECKPOINT_PATH} \
    --output_dir ${OUTPUT_DIR} \
    --allow_cached_coco False \
    --eval_batch_size 1 \
    --dataloader_num_workers 4 \
    2>&1 | tee -a ${LOG_FILE}

# 打印结束信息
echo "============================================" | tee -a ${LOG_FILE}
echo "评估完成时间: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a ${LOG_FILE}
echo "============================================" | tee -a ${LOG_FILE}

echo "评估日志已保存到: ${LOG_FILE}"
