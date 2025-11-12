#!/bin/bash

# ====================================================================
# PSALM 测试集批量评估脚本
# ====================================================================
# 功能：批量运行所有测试集的评估
# 支持数据集：RefCOCO (testA, testB)
#             RefCOCO+ (testA, testB)
#             RefCOCOg (test)
# ====================================================================

# 环境变量设置
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="${PYTHONPATH}:/data/liuziye/PSALM"

# 默认参数
CHECKPOINT="${1:-./checkpoint/PSALM_refcoco/checkpoint-70000}"
IMAGE_FOLDER="${2:-./datasets/coco/train2017}"
OUTPUT_DIR="${3:-./test/results}"

echo "========================================"
echo "PSALM 测试集批量评估"
echo "========================================"
echo "Checkpoint: ${CHECKPOINT}"
echo "图像目录: ${IMAGE_FOLDER}"
echo "输出目录: ${OUTPUT_DIR}"
echo "========================================"
echo ""

# 创建输出目录
mkdir -p "${OUTPUT_DIR}"
mkdir -p "${OUTPUT_DIR}/logs"

# 获取checkpoint名称（用于日志文件）
CHECKPOINT_NAME=$(basename "${CHECKPOINT}")

# 函数：运行单个测试
run_test() {
    local dataset=$1
    local split=$2
    local log_file="${OUTPUT_DIR}/logs/${dataset}_${split}_${CHECKPOINT_NAME}.log"

    echo "========================================"
    echo "运行: ${dataset} - ${split}"
    echo "日志: ${log_file}"
    echo "========================================"

    python test/test_refcoco.py \
        --checkpoint "${CHECKPOINT}" \
        --dataset "${dataset}" \
        --split "${split}" \
        --image_folder "${IMAGE_FOLDER}" \
        --output_dir "${OUTPUT_DIR}" \
        --batch_size 1 \
        --num_workers 4 \
        2>&1 | tee "${log_file}"

    echo ""
}

# 开始时间
START_TIME=$(date +%s)
echo "开始时间: $(date)"
echo ""

# RefCOCO 测试集
echo "###################################"
echo "# RefCOCO 测试集"
echo "###################################"
run_test "refcoco" "testA"
run_test "refcoco" "testB"

# RefCOCO+ 测试集
echo "###################################"
echo "# RefCOCO+ 测试集"
echo "###################################"
run_test "refcoco+" "testA"
run_test "refcoco+" "testB"

# RefCOCOg 测试集
echo "###################################"
echo "# RefCOCOg 测试集"
echo "###################################"
run_test "refcocog" "test"

# 结束时间
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
HOURS=$((ELAPSED / 3600))
MINUTES=$(((ELAPSED % 3600) / 60))

echo ""
echo "========================================"
echo "所有测试完成！"
echo "总耗时: ${HOURS}小时 ${MINUTES}分钟"
echo "结束时间: $(date)"
echo "========================================"
echo ""
echo "结果汇总："
echo "----------------------------------------"

# 汇总所有结果
for result_file in "${OUTPUT_DIR}"/*.txt; do
    if [ -f "$result_file" ]; then
        echo "$(basename "$result_file"):"
        cat "$result_file"
        echo "----------------------------------------"
    fi
done

echo ""
echo "详细结果保存在: ${OUTPUT_DIR}"
echo "日志文件保存在: ${OUTPUT_DIR}/logs"
