#!/bin/bash

# ====================================================================
# PSALM Teeth RefCOCO 测试集评估脚本
# ====================================================================
# 使用方法:
#   bash scripts/eval_teeth_test.sh [checkpoint_name]
#
# 示例:
#   bash scripts/eval_teeth_test.sh checkpoint-15000
#   bash scripts/eval_teeth_test.sh  # 使用默认 checkpoint
#
# 注意：如果测试集较大，建议使用 nohup 后台运行：
#   nohup bash scripts/eval_teeth_test.sh checkpoint-15000 > logs/eval_teeth_test_15000.log 2>&1 &
# ====================================================================

# 设置环境变量
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="${PYTHONPATH}:/data/liuziye/PSALM"

# 默认参数
CHECKPOINT_NAME=${1:-"checkpoint-20000"}

# 路径配置
CHECKPOINT_PATH="./checkpoint/PSALM_teeth_referring_fixed/${CHECKPOINT_NAME}"
JSON_PATH="./datasets/teeth_refcoco/teeth_refcoco_test.json.bak"
IMAGE_FOLDER="/data/liuziye/tooth_datasets/2D/teeth-x-ray/COCO/test"
MASK_CONFIG="./psalm/mask_config/maskformer2_swin_base_384_bs16_50ep.yaml"

echo "========================================"
echo "PSALM Teeth RefCOCO 测试集评估 (使用训练时版本 .bak)"
echo "========================================"
echo "Checkpoint: ${CHECKPOINT_PATH}"
echo "测试集: ${JSON_PATH}"
echo "图像目录: ${IMAGE_FOLDER}"
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"
echo ""

# 检查checkpoint是否存在
if [ ! -d "${CHECKPOINT_PATH}" ]; then
    echo "❌ 错误: Checkpoint 不存在: ${CHECKPOINT_PATH}"
    echo ""
    echo "可用的 checkpoints:"
    ls -1 ./checkpoint/PSALM_teeth_referring_fixed/ 2>/dev/null || echo "  (checkpoint 目录为空)"
    exit 1
fi

# 检查测试集JSON是否存在
if [ ! -f "${JSON_PATH}" ]; then
    echo "❌ 错误: 测试集文件不存在: ${JSON_PATH}"
    exit 1
fi

# 检查图像目录是否存在
if [ ! -d "${IMAGE_FOLDER}" ]; then
    echo "❌ 错误: 图像目录不存在: ${IMAGE_FOLDER}"
    exit 1
fi

# 运行测试集评估
python psalm/eval/referring_segmentation.py \
    --model_path "${CHECKPOINT_PATH}" \
    --json_path "${JSON_PATH}" \
    --image_folder "${IMAGE_FOLDER}" \
    --mask_config "${MASK_CONFIG}" \
    --version "llava_phi" \
    --seg_task "referring" \
    --eval_batch_size 1 \
    --dataloader_num_workers 4

echo ""
echo "========================================"
echo "✅ 测试集评估完成！"
echo "结束时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"

# 创建 results 目录
RESULTS_DIR="./results"
mkdir -p "${RESULTS_DIR}"

# 显示并复制结果
RESULT_FILE="${CHECKPOINT_PATH}/pred_pkl/pred_teeth_refcoco_test.txt"
RESULT_COPY="${RESULTS_DIR}/teeth_test_bak_${CHECKPOINT_NAME}.txt"

if [ -f "${RESULT_FILE}" ]; then
    echo ""
    echo "评估结果："
    cat "${RESULT_FILE}"
    echo ""

    # 复制结果到 results 目录
    cp "${RESULT_FILE}" "${RESULT_COPY}"

    echo "原始结果: ${RESULT_FILE}"
    echo "复制结果: ${RESULT_COPY}"

    # 如果有预测的 pickle 文件也复制过去
    PRED_PKL="${CHECKPOINT_PATH}/pred_pkl/pred_teeth_refcoco_test.pkl"
    if [ -f "${PRED_PKL}" ]; then
        cp "${PRED_PKL}" "${RESULTS_DIR}/teeth_test_bak_${CHECKPOINT_NAME}.pkl"
        echo "预测文件: ${RESULTS_DIR}/teeth_test_bak_${CHECKPOINT_NAME}.pkl"
    fi
else
    echo "⚠️  未找到结果文件: ${RESULT_FILE}"
fi
