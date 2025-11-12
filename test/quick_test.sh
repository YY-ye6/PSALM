#!/bin/bash

# ====================================================================
# PSALM 快速测试脚本
# ====================================================================
# 用于快速验证测试集评估功能是否正常
# 仅测试 RefCOCO testA（较小的测试集）
# ====================================================================

export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="${PYTHONPATH}:/data/liuziye/PSALM"

CHECKPOINT="${1:-./checkpoint/PSALM_refcoco/checkpoint-70000}"

echo "========================================"
echo "PSALM 快速测试"
echo "========================================"
echo "Checkpoint: ${CHECKPOINT}"
echo "数据集: RefCOCO testA"
echo "========================================"
echo ""

# 运行测试
bash test/run_single_test.sh refcoco testA "${CHECKPOINT}"

echo ""
echo "快速测试完成！"
echo "如需测试所有数据集，请运行: bash test/run_all_tests.sh"
