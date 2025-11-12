#!/bin/bash

# ====================================================================
# PSALM 单个测试集评估脚本
# ====================================================================
# 用法: bash test/run_single_test.sh <dataset> <split> [checkpoint] [image_folder]
#
# 示例:
#   bash test/run_single_test.sh refcoco testA
#   bash test/run_single_test.sh refcoco+ testB ./checkpoint/PSALM_refcoco/checkpoint-65000
#   bash test/run_single_test.sh refcocog test
# ====================================================================

# 环境变量设置
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="${PYTHONPATH}:/data/liuziye/PSALM"

# 参数解析
DATASET="${1}"
SPLIT="${2}"
CHECKPOINT="${3:-./checkpoint/PSALM_refcoco/checkpoint-70000}"
IMAGE_FOLDER="${4:-./datasets/coco/train2017}"
OUTPUT_DIR="${5:-./test/results}"

# 检查必需参数
if [ -z "${DATASET}" ] || [ -z "${SPLIT}" ]; then
    echo "错误: 缺少必需参数"
    echo ""
    echo "用法: bash test/run_single_test.sh <dataset> <split> [checkpoint] [image_folder]"
    echo ""
    echo "参数说明:"
    echo "  dataset      数据集名称 (refcoco, refcoco+, refcocog)"
    echo "  split        测试集分割 (testA, testB, test)"
    echo "  checkpoint   (可选) checkpoint路径 [默认: ./checkpoint/PSALM_refcoco/checkpoint-70000]"
    echo "  image_folder (可选) 图像目录 [默认: ./datasets/coco/train2014]"
    echo ""
    echo "示例:"
    echo "  bash test/run_single_test.sh refcoco testA"
    echo "  bash test/run_single_test.sh refcoco+ testB ./checkpoint/PSALM_refcoco/checkpoint-65000"
    echo "  bash test/run_single_test.sh refcocog test"
    exit 1
fi

echo "========================================"
echo "PSALM 测试集评估"
echo "========================================"
echo "数据集: ${DATASET}"
echo "分割: ${SPLIT}"
echo "Checkpoint: ${CHECKPOINT}"
echo "图像目录: ${IMAGE_FOLDER}"
echo "输出目录: ${OUTPUT_DIR}"
echo "========================================"
echo ""

# 创建输出目录
mkdir -p "${OUTPUT_DIR}"
mkdir -p "${OUTPUT_DIR}/logs"

# 运行测试
CHECKPOINT_NAME=$(basename "${CHECKPOINT}")
LOG_FILE="${OUTPUT_DIR}/logs/${DATASET}_${SPLIT}_${CHECKPOINT_NAME}.log"

echo "开始时间: $(date)"
echo "日志文件: ${LOG_FILE}"
echo ""

python test/test_refcoco.py \
    --checkpoint "${CHECKPOINT}" \
    --dataset "${DATASET}" \
    --split "${SPLIT}" \
    --image_folder "${IMAGE_FOLDER}" \
    --output_dir "${OUTPUT_DIR}" \
    --batch_size 1 \
    --num_workers 4 \
    2>&1 | tee "${LOG_FILE}"

echo ""
echo "========================================"
echo "测试完成！"
echo "结束时间: $(date)"
echo "========================================"
echo ""
echo "结果文件: ${OUTPUT_DIR}/${DATASET}_${SPLIT}_${CHECKPOINT_NAME}.txt"
echo "预测文件: ${OUTPUT_DIR}/${DATASET}_${SPLIT}_${CHECKPOINT_NAME}_predictions.pkl"
echo "日志文件: ${LOG_FILE}"
