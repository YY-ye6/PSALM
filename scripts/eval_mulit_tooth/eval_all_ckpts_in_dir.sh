#!/usr/bin/env bash

# ====================================================================
# 批量评估指定目录下所有 checkpoints
# ====================================================================
# 使用方法:
#   bash scripts/mulit_tooth/eval_all_ckpts_in_dir.sh <checkpoint_dir>
#
# 示例:
#   bash scripts/mulit_tooth/eval_all_ckpts_in_dir.sh checkpoint/teeth_multi_lr1e4
#   bash scripts/mulit_tooth/eval_all_ckpts_in_dir.sh checkpoint/teeth_multi_lr2e5
#
# 可选环境变量:
#   CUDA_VISIBLE_DEVICES   使用的 GPU（默认: 0）
#   TEETH_IMAGE_FOLDER     图像目录（默认: /data/liuziye/tooth_datasets/2D/teeth-x-ray/teeth_coco）
# ====================================================================

set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"
export PYTHONUNBUFFERED=1

if [ $# -lt 1 ]; then
  echo "❌ 错误: 请指定 checkpoint 目录"
  echo "用法: bash $0 <checkpoint_dir>"
  echo "示例: bash $0 checkpoint/teeth_multi_lr1e4"
  exit 1
fi

CHECKPOINT_DIR="$1"
JSON_PATH="./datasets/teeth_refcoco_multi_v2/teeth_refcoco_multi_test.json"
TEETH_IMAGE_FOLDER="${TEETH_IMAGE_FOLDER:-/data/liuziye/tooth_datasets/2D/teeth-x-ray/teeth_coco}"
MASK_CONFIG="./psalm/mask_config/maskformer2_swin_base_384_bs16_50ep.yaml"

if [ ! -d "${CHECKPOINT_DIR}" ]; then
  echo "❌ 错误: 目录不存在: ${CHECKPOINT_DIR}"
  exit 1
fi

if [ ! -f "${JSON_PATH}" ]; then
  echo "❌ 错误: 测试集 JSON 不存在: ${JSON_PATH}"
  exit 1
fi

if [ ! -d "${TEETH_IMAGE_FOLDER}" ]; then
  echo "❌ 错误: 图像目录不存在: ${TEETH_IMAGE_FOLDER}"
  exit 1
fi

# 查找所有 checkpoint-* 目录并排序
CHECKPOINTS=($(ls -d ${CHECKPOINT_DIR}/checkpoint-* 2>/dev/null | sort -V))

if [ ${#CHECKPOINTS[@]} -eq 0 ]; then
  echo "❌ 错误: 在 ${CHECKPOINT_DIR} 中未找到任何 checkpoint-* 目录"
  exit 1
fi

# 创建结果汇总目录（本脚本仅评估多目标子集：target_count > 1）
RESULTS_DIR="./results/$(basename ${CHECKPOINT_DIR})"
mkdir -p "${RESULTS_DIR}"

# 过滤测试集：去掉单目标样本（target_count==1；缺失时回退 len(anns)==1）
FILTERED_JSON_PATH="${RESULTS_DIR}/teeth_refcoco_multi_test.json"
export FILTERED_JSON_PATH
python - <<'PY'
import json
import os
from pathlib import Path

src = Path("./datasets/teeth_refcoco_multi_v2/teeth_refcoco_multi_test.json")
dst = Path(os.environ["FILTERED_JSON_PATH"])

data = json.loads(src.read_text(encoding="utf-8"))
if not isinstance(data, list):
    raise ValueError(f"JSON 格式错误（不是 list）: {src}")

kept = []
for sample in data:
    tc = sample.get("target_count")
    if tc is None:
        anns = sample.get("anns") or []
        tc = len(anns) if isinstance(anns, list) else 0
    try:
        tc_int = int(tc)
    except Exception:
        tc_int = 0
    if tc_int > 1:
        kept.append(sample)

dst.write_text(json.dumps(kept, ensure_ascii=False), encoding="utf-8")
print(f"[multi-only] wrote {len(kept)}/{len(data)} samples -> {dst}")
PY

JSON_PATH="${FILTERED_JSON_PATH}"

echo "========================================"
echo "🦷 批量评估 Teeth RefCOCO Multi 测试集（仅多目标子集：target_count>1）"
echo "========================================"
echo "Checkpoint 目录: ${CHECKPOINT_DIR}"
echo "找到 ${#CHECKPOINTS[@]} 个 checkpoints:"
for ckpt in "${CHECKPOINTS[@]}"; do
  echo "  - $(basename ${ckpt})"
done
echo "测试集 JSON:    ${JSON_PATH}"
echo "图像目录:       ${TEETH_IMAGE_FOLDER}"
echo "GPU:            ${CUDA_VISIBLE_DEVICES}"
echo "开始时间:       $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"
echo ""

# 逐个评估
for CHECKPOINT_PATH in "${CHECKPOINTS[@]}"; do
  CHECKPOINT_NAME=$(basename ${CHECKPOINT_PATH})

  echo ""
  echo "========================================="
  echo "📊 评估: ${CHECKPOINT_NAME}"
  echo "========================================="

  python psalm/eval/referring_segmentation_multi_instance.py \
    --model_path "${CHECKPOINT_PATH}" \
    --json_path "${JSON_PATH}" \
    --image_folder "${TEETH_IMAGE_FOLDER}" \
    --mask_config "${MASK_CONFIG}" \
    --version "llava_phi" \
    --seg_task "referring" \
    --eval_batch_size 1 \
    --dataloader_num_workers 4 \
    --topk_mode "gt" \
    --topk 16 \
    --score_thr 0.0 \
    --group_by_target_count True

  # 复制结果
  RESULT_FILE="${CHECKPOINT_PATH}/pred_pkl/pred_teeth_refcoco_multi_test.txt"
  if [ -f "${RESULT_FILE}" ]; then
    cp "${RESULT_FILE}" "${RESULTS_DIR}/${CHECKPOINT_NAME}.txt"
    echo "✅ 结果已保存: ${RESULTS_DIR}/${CHECKPOINT_NAME}.txt"
  else
    echo "⚠️  未找到结果文件: ${RESULT_FILE}"
  fi
done

echo ""
echo "========================================"
echo "✅ 所有评估完成！"
echo "========================================"
echo "结果汇总目录: ${RESULTS_DIR}"
echo ""
echo "各 checkpoint 结果对比:"
echo "----------------------------------------"

for CHECKPOINT_PATH in "${CHECKPOINTS[@]}"; do
  CHECKPOINT_NAME=$(basename ${CHECKPOINT_PATH})
  RESULT_FILE="${RESULTS_DIR}/${CHECKPOINT_NAME}.txt"

  if [ -f "${RESULT_FILE}" ]; then
    echo ""
    echo "📌 ${CHECKPOINT_NAME}:"
    cat "${RESULT_FILE}"
  fi
done

echo ""
echo "========================================"
echo "结束时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"
