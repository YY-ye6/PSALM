#!/bin/bash

################################################################################
# 牙齿交互式分割按提示类型评估脚本
# 功能：分别评估4种视觉提示类型的分割性能
# 提示类型：point, mask, box, scribble
################################################################################

# 设置环境变量
export CUDA_VISIBLE_DEVICES=5
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 配置参数
CHECKPOINT_PATH="checkpoint/PSALM_teeth_all_tasks_lr1e4_gpu4/checkpoint-6000"
IMAGE_FOLDER="/data/liuziye/tooth_datasets/2D/teeth-x-ray/teeth_coco/test"
JSON_PATH="datasets/teeth_interactive/interactive_test_psalm.json"
OUTPUT_BASE="results/all_tasks_results/teeth_interactive"
PRED_SRC_DIR="${CHECKPOINT_PATH}/pred_pkl"

# 定义4种提示类型
PROMPT_TYPES=(
    "point_visual_prompt_mask"
    "mask_visual_prompt_mask"
    "box_visual_prompt_mask"
    "scribble_visual_prompt_mask"
)

PROMPT_NAMES=(
    "point"
    "mask"
    "box"
    "scribble"
)

echo "============================================"
echo "开始评估所有视觉提示类型"
echo "============================================"

# 遍历每种提示类型进行评估
for i in {0..3}; do
    PROMPT_TYPE=${PROMPT_TYPES[$i]}
    PROMPT_NAME=${PROMPT_NAMES[$i]}
    OUTPUT_DIR="${OUTPUT_BASE}/${PROMPT_NAME}"
    LOG_FILE="${OUTPUT_DIR}/eval.log"

    mkdir -p ${OUTPUT_DIR}

    echo "" | tee -a ${LOG_FILE}
    echo "============================================" | tee -a ${LOG_FILE}
    echo "评估提示类型: ${PROMPT_NAME}" | tee -a ${LOG_FILE}
    echo "============================================" | tee -a ${LOG_FILE}
    echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a ${LOG_FILE}

    python psalm/eval/region_segmentation.py \
        --image_folder ${IMAGE_FOLDER} \
        --json_path ${JSON_PATH} \
        --model_path ${CHECKPOINT_PATH} \
        --output_dir ${OUTPUT_DIR} \
        --eval_batch_size 1 \
        --dataloader_num_workers 4 \
        --seg_task region \
        --region_mask_type ${PROMPT_TYPE} \
        2>&1 | tee -a ${LOG_FILE}

    # region_segmentation.py 默认将 pred 文件写到 checkpoint/pred_pkl
    # 这里同步复制到统一结果目录，便于集中管理 all_tasks 结果
    SAVE_SUFFIX="$(basename "${JSON_PATH}" .json)_${PROMPT_NAME}"
    PRED_TXT_FILE="${PRED_SRC_DIR}/pred_${SAVE_SUFFIX}.txt"
    if [ -f "${PRED_TXT_FILE}" ]; then
        cp "${PRED_TXT_FILE}" "${OUTPUT_DIR}/"
    fi
    # 不保留 pkl 结果文件
    rm -f "${PRED_SRC_DIR}/pred_${SAVE_SUFFIX}.pkl"

    echo "完成时间: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a ${LOG_FILE}
    echo "============================================" | tee -a ${LOG_FILE}
done

echo ""
echo "============================================"
echo "所有提示类型评估完成！"
echo "============================================"

# 生成汇总报告
SUMMARY_FILE="${OUTPUT_BASE}/summary_all_prompts.txt"
echo "生成汇总报告..."

# 提取各提示类型的gIoU和cIoU
echo "============================================" > ${SUMMARY_FILE}
echo "牙齿交互式分割评估 - 所有提示类型汇总报告" >> ${SUMMARY_FILE}
echo "============================================" >> ${SUMMARY_FILE}
echo "检查点: ${CHECKPOINT_PATH}" >> ${SUMMARY_FILE}
echo "评估时间: $(date '+%Y-%m-%d %H:%M:%S')" >> ${SUMMARY_FILE}
echo "数据集: ${JSON_PATH}" >> ${SUMMARY_FILE}
echo "============================================" >> ${SUMMARY_FILE}
echo "" >> ${SUMMARY_FILE}

# 声明变量存储结果
declare -a GIOU_VALUES
declare -a CIOU_VALUES
TOTAL_GIOU=0
TOTAL_CIOU=0
COUNT=0

# 遍历每种提示类型提取结果
for i in {0..3}; do
    PROMPT_NAME=${PROMPT_NAMES[$i]}
    LOG_FILE="${OUTPUT_BASE}/${PROMPT_NAME}/eval.log"

    echo "----------------------------------------" >> ${SUMMARY_FILE}
    echo "提示类型: ${PROMPT_NAME}" >> ${SUMMARY_FILE}
    echo "----------------------------------------" >> ${SUMMARY_FILE}

    # 提取gIoU和cIoU
    if grep -q "giou:" ${LOG_FILE}; then
        GIOU_LINE=$(grep "giou:" ${LOG_FILE} | tail -1)
        CIOU_LINE=$(grep "ciou:" ${LOG_FILE} | tail -1)

        # 提取数值
        GIOU_VALUE=$(echo ${GIOU_LINE} | grep -oP "giou: \K[0-9.]+")
        CIOU_VALUE=$(echo ${CIOU_LINE} | grep -oP "ciou: \K[0-9.]+")

        GIOU_VALUES[$i]=${GIOU_VALUE}
        CIOU_VALUES[$i]=${CIOU_VALUE}

        echo "  gIoU: ${GIOU_VALUE}" >> ${SUMMARY_FILE}
        echo "  cIoU: ${CIOU_VALUE}" >> ${SUMMARY_FILE}
        echo "  日志: ${LOG_FILE}" >> ${SUMMARY_FILE}

        # 累加计算平均值
        TOTAL_GIOU=$(echo "$TOTAL_GIOU + $GIOU_VALUE" | bc)
        TOTAL_CIOU=$(echo "$TOTAL_CIOU + $CIOU_VALUE" | bc)
        COUNT=$((COUNT + 1))
    else
        echo "  错误: 未找到评估结果" >> ${SUMMARY_FILE}
        GIOU_VALUES[$i]="N/A"
        CIOU_VALUES[$i]="N/A"
    fi
    echo "" >> ${SUMMARY_FILE}
done

# 计算平均值
echo "============================================" >> ${SUMMARY_FILE}
echo "整体汇总结果" >> ${SUMMARY_FILE}
echo "============================================" >> ${SUMMARY_FILE}

if [ $COUNT -gt 0 ]; then
    AVG_GIOU=$(echo "scale=4; $TOTAL_GIOU / $COUNT" | bc)
    AVG_CIOU=$(echo "scale=4; $TOTAL_CIOU / $COUNT" | bc)

    echo "" >> ${SUMMARY_FILE}
    echo "平均性能指标：" >> ${SUMMARY_FILE}
    echo "  平均 gIoU: ${AVG_GIOU}" >> ${SUMMARY_FILE}
    echo "  平均 cIoU: ${AVG_CIOU}" >> ${SUMMARY_FILE}
    echo "" >> ${SUMMARY_FILE}

    echo "详细对比表：" >> ${SUMMARY_FILE}
    echo "+--------------+----------+----------+" >> ${SUMMARY_FILE}
    echo "| 提示类型     | gIoU     | cIoU     |" >> ${SUMMARY_FILE}
    echo "+--------------+----------+----------+" >> ${SUMMARY_FILE}
    for i in {0..3}; do
        printf "| %-12s | %8s | %8s |\n" "${PROMPT_NAMES[$i]}" "${GIOU_VALUES[$i]}" "${CIOU_VALUES[$i]}" >> ${SUMMARY_FILE}
    done
    echo "+--------------+----------+----------+" >> ${SUMMARY_FILE}
    printf "| %-12s | %8s | %8s |\n" "平均" "${AVG_GIOU}" "${AVG_CIOU}" >> ${SUMMARY_FILE}
    echo "+--------------+----------+----------+" >> ${SUMMARY_FILE}

    # 找出最佳提示类型
    BEST_GIOU_IDX=0
    BEST_CIOU_IDX=0
    for i in {0..3}; do
        if [ "${GIOU_VALUES[$i]}" != "N/A" ]; then
            if (( $(echo "${GIOU_VALUES[$i]} > ${GIOU_VALUES[$BEST_GIOU_IDX]}" | bc -l) )); then
                BEST_GIOU_IDX=$i
            fi
            if (( $(echo "${CIOU_VALUES[$i]} > ${CIOU_VALUES[$BEST_CIOU_IDX]}" | bc -l) )); then
                BEST_CIOU_IDX=$i
            fi
        fi
    done

    echo "" >> ${SUMMARY_FILE}
    echo "最佳提示类型：" >> ${SUMMARY_FILE}
    echo "  gIoU最高: ${PROMPT_NAMES[$BEST_GIOU_IDX]} (${GIOU_VALUES[$BEST_GIOU_IDX]})" >> ${SUMMARY_FILE}
    echo "  cIoU最高: ${PROMPT_NAMES[$BEST_CIOU_IDX]} (${CIOU_VALUES[$BEST_CIOU_IDX]})" >> ${SUMMARY_FILE}
else
    echo "错误: 没有成功提取任何评估结果" >> ${SUMMARY_FILE}
fi

echo "" >> ${SUMMARY_FILE}
echo "生成时间: $(date '+%Y-%m-%d %H:%M:%S')" >> ${SUMMARY_FILE}
echo "============================================" >> ${SUMMARY_FILE}

# 打印汇总到控制台
echo ""
echo "============================================"
echo "评估结果汇总"
echo "============================================"
cat ${SUMMARY_FILE}
echo ""
echo "汇总报告已保存到: ${SUMMARY_FILE}"
echo "============================================"
