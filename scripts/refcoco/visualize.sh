#!/bin/bash

# ====================================================================
# PSALM 快速可视化脚本 (支持 RefCOCO 和 Teeth 数据集)
# ====================================================================
# 使用方法:
#   bash scripts/visualize.sh [checkpoint_name] [dataset_type]
#
# 参数:
#   checkpoint_name: checkpoint名称 (默认: checkpoint-65000 for refcoco, checkpoint-5000 for teeth)
#   dataset_type: 数据集类型 (refcoco 或 teeth, 默认: teeth)
#
# 示例:
#   bash scripts/visualize.sh checkpoint-5000 teeth
#   bash scripts/visualize.sh checkpoint-50000 refcoco
# ====================================================================

# 设置环境变量
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="${PYTHONPATH}:/data/liuziye/PSALM"

# 默认参数
DATASET_TYPE=${2:-"teeth"}  # 默认使用牙齿数据集

# 根据数据集类型设置不同的默认checkpoint
if [ "$DATASET_TYPE" == "teeth" ]; then
    CHECKPOINT_NAME=${1:-"checkpoint-5000"}
    CHECKPOINT_PATH="./checkpoint/PSALM_teeth_referring/${CHECKPOINT_NAME}"
    JSON_PATH="./datasets/teeth_refcoco/teeth_refcoco_val.json"
    IMAGE_FOLDER="/data/liuziye/tooth_datasets/2D/teeth-x-ray/COCO/val"
    DATASET_DISPLAY_NAME="Teeth RefCOCO"
else
    CHECKPOINT_NAME=${1:-"checkpoint-65000"}
    CHECKPOINT_PATH="./checkpoint/PSALM_refcoco/${CHECKPOINT_NAME}"
    JSON_PATH="./datasets/PSALM_data/refcoco/refcoco_val.json"
    IMAGE_FOLDER="./datasets/coco/train2017"
    DATASET_DISPLAY_NAME="RefCOCO"
fi

# 显示配置信息
echo "========================================"
echo "PSALM ${DATASET_DISPLAY_NAME} 快速可视化"
echo "========================================"
echo "数据集类型: ${DATASET_TYPE}"
echo "Checkpoint: ${CHECKPOINT_PATH}"
echo "JSON 路径: ${JSON_PATH}"
echo "图像目录: ${IMAGE_FOLDER}"
echo "生成数量: 3张对比图"
echo "输出目录: ./vis/output/teeth"
echo "========================================"
echo ""

# 检查checkpoint是否存在
if [ ! -d "${CHECKPOINT_PATH}" ]; then
    echo "❌ 错误: Checkpoint 不存在: ${CHECKPOINT_PATH}"
    echo ""
    if [ "$DATASET_TYPE" == "teeth" ]; then
        echo "可用的 teeth checkpoints:"
        ls -d ./checkpoint/PSALM_teeth_referring/checkpoint-* 2>/dev/null || echo "  未找到任何 checkpoint"
    else
        echo "可用的 refcoco checkpoints:"
        ls -d ./checkpoint/PSALM_refcoco/checkpoint-* 2>/dev/null || echo "  未找到任何 checkpoint"
    fi
    exit 1
fi

# 检查JSON文件是否存在
if [ ! -f "${JSON_PATH}" ]; then
    echo "❌ 错误: JSON 文件不存在: ${JSON_PATH}"
    exit 1
fi

# 检查图像文件夹是否存在
if [ ! -d "${IMAGE_FOLDER}" ]; then
    echo "❌ 错误: 图像文件夹不存在: ${IMAGE_FOLDER}"
    exit 1
fi

# 运行可视化
python vis/quick_visualize.py \
    --checkpoint "${CHECKPOINT_PATH}" \
    --json_path "${JSON_PATH}" \
    --image_folder "${IMAGE_FOLDER}" \
    --mask_config "./psalm/mask_config/maskformer2_swin_base_384_bs16_50ep.yaml" \
    --output_dir "./vis/output" \
    --version "llava_phi" \
    --seg_task "referring"

# 检查执行结果
if [ $? -eq 0 ]; then
    echo ""
    echo "========================================"
    echo "✅ 可视化完成！"
    echo "📁 结果目录: ./vis/output"
    echo "========================================"
else
    echo ""
    echo "❌ 可视化失败，请检查上方错误信息"
    exit 1
fi


# ====================================================================
# 原 RefCOCO 快速可视化脚本 (已注释)
# ====================================================================
# 使用方法:
#   bash scripts/visualize.sh [checkpoint_name]
#
# 示例:
#   bash scripts/visualize.sh checkpoint-50000
#   bash scripts/visualize.sh checkpoint-54611
# ====================================================================

# # 设置环境变量
# export CUDA_VISIBLE_DEVICES=0
# export PYTHONPATH="${PYTHONPATH}:/data/liuziye/PSALM"
#
# # 默认参数
# CHECKPOINT_NAME=${1:-"checkpoint-65000"}
#
# # 路径配置
# CHECKPOINT_PATH="./checkpoint/PSALM_refcoco/${CHECKPOINT_NAME}"
#
# # 显示配置信息
# echo "========================================"
# echo "PSALM RefCOCO 快速可视化"
# echo "========================================"
# echo "Checkpoint: ${CHECKPOINT_PATH}"
# echo "生成数量: 3张对比图"
# echo "输出目录: ./vis/output"
# echo "========================================"
# echo ""
#
# # 检查checkpoint是否存在
# if [ ! -d "${CHECKPOINT_PATH}" ]; then
#     echo "❌ 错误: Checkpoint 不存在: ${CHECKPOINT_PATH}"
#     echo ""
#     echo "可用的 checkpoints:"
#     ls -d ./checkpoint/PSALM_refcoco/checkpoint-* 2>/dev/null || echo "  未找到任何 checkpoint"
#     exit 1
# fi
#
# # 运行可视化
# python vis/quick_visualize.py \
#     --checkpoint "${CHECKPOINT_PATH}" \
#     --json_path "./datasets/PSALM_data/refcoco/refcoco_val.json" \
#     --image_folder "./datasets/coco/train2017" \
#     --mask_config "./psalm/mask_config/maskformer2_swin_base_384_bs16_50ep.yaml" \
#     --output_dir "./vis/output" \
#     --version "llava_phi" \
#     --seg_task "referring"
#
# # 检查执行结果
# if [ $? -eq 0 ]; then
#     echo ""
#     echo "========================================"
#     echo "✅ 可视化完成！"
#     echo "📁 结果目录: ./vis/output"
#     echo "========================================"
# else
#     echo ""
#     echo "❌ 可视化失败，请检查上方错误信息"
#     exit 1
# fi
