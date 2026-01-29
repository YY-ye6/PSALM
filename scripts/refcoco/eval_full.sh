#!/bin/bash

# ====================================================================
# PSALM RefCOCO 完整验证集评估脚本（3811样本）
# ====================================================================
# 使用方法:
#   bash scripts/eval_full.sh checkpoint-65000
#
# 注意：完整验证需要约5-6小时，建议使用 nohup 后台运行：
#   nohup bash scripts/eval_full.sh checkpoint-65000 > logs/eval_65000.log 2>&1 &
# ====================================================================

# 设置环境变量
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="${PYTHONPATH}:/data/liuziye/PSALM"

# 默认参数
CHECKPOINT_NAME=${1:-"checkpoint-65000"}

# 路径配置
CHECKPOINT_PATH="./checkpoint/PSALM_refcoco/${CHECKPOINT_NAME}"

echo "========================================"
echo "PSALM RefCOCO 完整验证集评估"
echo "========================================"
echo "Checkpoint: ${CHECKPOINT_PATH}"
echo "验证集: RefCOCO val (3,811 samples)"
echo "预计耗时: 5-6 小时"
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"
echo ""

# 检查checkpoint是否存在
if [ ! -d "${CHECKPOINT_PATH}" ]; then
    echo "❌ 错误: Checkpoint 不存在: ${CHECKPOINT_PATH}"
    exit 1
fi

# 运行完整验证
python psalm/eval/referring_segmentation.py \
    --model_path "${CHECKPOINT_PATH}" \
    --json_path "./datasets/PSALM_data/refcoco/refcoco_val.json" \
    --image_folder "./datasets/coco/train2017" \
    --mask_config "./psalm/mask_config/maskformer2_swin_base_384_bs16_50ep.yaml" \
    --version "llava_phi" \
    --seg_task "referring" \
    --eval_batch_size 1 \
    --dataloader_num_workers 4

echo ""
echo "========================================"
echo "✅ 完整验证完成！"
echo "结束时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"

# 显示结果
RESULT_FILE="${CHECKPOINT_PATH}/pred_pkl/pred_refcoco_val.txt"
if [ -f "${RESULT_FILE}" ]; then
    echo ""
    echo "评估结果："
    cat "${RESULT_FILE}"
    echo ""
    echo "详细结果保存在: ${RESULT_FILE}"
else
    echo "⚠️  未找到结果文件: ${RESULT_FILE}"
fi
