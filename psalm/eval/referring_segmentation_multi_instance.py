"""
Referring Segmentation（多目标 / multi-instance）评估脚本

背景 / Background
-----------------
本仓库默认的 `psalm/eval/referring_segmentation.py` 假设每条样本只有 1 个 GT 实例（`len(anns)==1`）。
但 `datasets/teeth_refcoco_multi` 这类数据集里，一条文本会对应多个 GT 实例（`anns` 为一个实例集合），
因此需要一个支持 multi-instance 的评估脚本。

评估指标 / Metrics
-----------------
为兼容“集合语义（set semantics）”的多目标指代，本脚本提供两个常用指标：

1) Union IoU（推荐作为主指标）:
   - 把 Top-K 预测实例做并集得到 `pred_union`
   - 把所有 GT 实例做并集得到 `gt_union`
   - 对二值 mask 计算 IoU，并输出：
     - `union_giou`: 样本级 IoU 平均值
     - `union_ciou`: 全数据集交并比（sum(intersection) / sum(union)）

2) Match IoU（辅助指标）:
   - 对每个 GT 实例，取与 Top-K 预测中最大 IoU 的那个作为匹配
   - 对 GT 实例 IoU 取平均，再对样本取平均，输出 `match_giou`

注意 / Notes
------------
Top-K 的选择默认使用 `K = len(anns)`（即 GT 实例数），也可通过参数固定 K 或使用全部预测。
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Tuple

import cv2
import numpy as np
import torch
import transformers
from pycocotools import mask as mask_utils
from torch.utils.data import DataLoader

from psalm import conversation as conversation_lib
from psalm.model.builder import load_pretrained_model
from psalm.mm_utils import get_model_name_from_path
from psalm.train.train_datasets import DataCollatorForCOCODatasetV2, RefCOCO_dataset
from psalm.utils import disable_torch_init


def _decode_anns_to_bool_masks(anns: List[dict], height: int, width: int) -> np.ndarray:
    """
    将 COCO annotations 的 segmentation 解码为 bool masks
    Decode COCO-style segmentations into boolean masks.
    """
    masks: List[np.ndarray] = []
    for ann in anns:
        seg = ann.get("segmentation")
        if seg is None:
            continue

        if isinstance(seg, list):
            # polygon: list[list[float]]
            segm = np.zeros((height, width), dtype=np.uint8)
            for poly in seg:
                poly_arr = np.array(poly, dtype=np.int32).reshape(-1, 2)
                cv2.fillPoly(segm, [poly_arr], 1)
            masks.append(segm.astype(np.bool_))
            continue

        # RLE
        counts = seg.get("counts") if isinstance(seg, dict) else None
        if counts is None:
            continue
        if isinstance(counts, list):
            rle = mask_utils.frPyObjects(seg, *seg["size"])
            segm = mask_utils.decode(rle)
        else:
            segm = mask_utils.decode(seg)

        if segm.ndim == 3:
            segm = np.any(segm, axis=2)
        masks.append(segm.astype(np.bool_))

    if not masks:
        return np.zeros((0, height, width), dtype=np.bool_)
    return np.stack(masks, axis=0)


def _binary_iou(pred: np.ndarray, gt: np.ndarray) -> Tuple[int, int, float]:
    """
    计算二值 mask 的 intersection/union/iou
    Compute intersection / union / IoU for binary masks.
    """
    pred_bool = pred.astype(bool)
    gt_bool = gt.astype(bool)
    inter = int(np.logical_and(pred_bool, gt_bool).sum())
    union = int(np.logical_or(pred_bool, gt_bool).sum())
    iou = float(inter) / float(union + 1e-10)
    return inter, union, iou


def _best_match_mean_iou(pred_masks: np.ndarray, gt_masks: np.ndarray) -> float:
    """
    对每个 GT 实例，取与预测实例集合中的最大 IoU，最后对 GT 求平均
    For each GT instance, take max IoU over predictions, then average over GT.
    """
    if gt_masks.size == 0:
        return 0.0
    if pred_masks.size == 0:
        return 0.0

    gt_count = gt_masks.shape[0]
    pred_count = pred_masks.shape[0]
    ious = np.zeros((gt_count, pred_count), dtype=np.float32)

    for gi in range(gt_count):
        gt = gt_masks[gi]
        for pi in range(pred_count):
            _, _, iou = _binary_iou(pred_masks[pi], gt)
            ious[gi, pi] = iou

    return float(np.mean(np.max(ious, axis=1)))


@dataclass
class DataArguments:
    """评测参数 / Evaluation arguments"""

    model_path: str = field(metadata={"help": "模型checkpoint路径 / Model checkpoint path"})
    json_path: str = field(metadata={"help": "评测 JSON 路径 / Dataset JSON path"})
    image_folder: str = field(metadata={"help": "图像目录 / Image folder"})
    model_map_name: str = field(
        default="psalm",
        metadata={"help": "模型类型映射名（通常为 psalm）/ Model map name"},
    )
    mask_config: str = field(
        default="./psalm/mask_config/maskformer2_swin_base_384_bs16_50ep.yaml",
        metadata={"help": "mask decoder 配置 / Mask decoder config"},
    )
    version: str = field(default="llava_phi")
    seg_task: str = field(default="referring")

    eval_batch_size: int = field(default=1)
    dataloader_num_workers: int = field(default=4)

    # Top-K 选择策略 / Top-K policy
    topk_mode: str = field(
        default="gt",
        metadata={"help": "gt: K=len(anns); fixed: K=topk; all: 用全部预测 / Use K policy"},
    )
    topk: int = field(default=16, metadata={"help": "topk_mode=fixed 时的 K / K when fixed"})
    score_thr: float = field(default=0.0, metadata={"help": "预测分数阈值 / Score threshold"})

    # 输出控制 / Output control
    save_pkl: bool = field(default=False, metadata={"help": "是否保存预测 pkl / Save predictions pkl"})


def _select_topk_pred_masks(
    pred_masks: np.ndarray,
    scores: np.ndarray,
    *,
    k: int,
    score_thr: float,
) -> np.ndarray:
    """
    根据 score 选 Top-K 预测 mask（可先按阈值过滤）
    Select Top-K predicted masks by score (optionally with score threshold).
    """
    if pred_masks.size == 0 or scores.size == 0:
        return np.zeros((0,) + pred_masks.shape[1:], dtype=np.uint8)

    keep = scores >= float(score_thr)
    pred_masks = pred_masks[keep]
    scores = scores[keep]
    if scores.size == 0:
        return np.zeros((0,) + pred_masks.shape[1:], dtype=np.uint8)

    k = max(int(k), 0)
    if k == 0:
        return np.zeros((0,) + pred_masks.shape[1:], dtype=np.uint8)

    k = min(k, scores.size)
    top_idx = np.argsort(-scores)[:k]
    return pred_masks[top_idx]


def _iter_gt_data(json_path: str) -> Iterable[dict]:
    with open(json_path, "r") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"JSON 格式错误（不是 list）: {json_path}")
    return data


def evaluation() -> None:
    """
    主入口 / Entry point
    """
    parser = transformers.HfArgumentParser(DataArguments)
    data_args = parser.parse_args_into_dataclasses()[0]

    # 当前实现与官方脚本保持一致，默认按 batch_size=1 写法（inputs/outputs 按单样本处理）
    # Keep consistent with existing eval scripts: this implementation assumes batch_size=1.
    if int(data_args.eval_batch_size) != 1:
        raise ValueError(
            f"当前脚本仅支持 --eval_batch_size 1（收到 {data_args.eval_batch_size}）。"
            "如需批量评测，可扩展为按 batch 内逐条样本计算。"
        )

    disable_torch_init()

    model_path = os.path.expanduser(data_args.model_path)
    model_name = get_model_name_from_path(model_path)

    save_suffix = os.path.basename(data_args.json_path).split(".")[0]
    print(f"save suffix: {save_suffix}")
    print(f"model path:  {model_path}")
    print(f"image dir:   {data_args.image_folder}")

    tokenizer, model, image_processor, _ = load_pretrained_model(
        model_path,
        None,
        model_name,
        model_args=data_args,
        mask_config=data_args.mask_config,
        device="cuda",
    )

    data_args.refcoco_image_folder = data_args.image_folder
    data_args.image_processor = image_processor
    data_args.is_multimodal = True
    conversation_lib.default_conversation = conversation_lib.conv_templates[data_args.version]

    eval_dataset = RefCOCO_dataset(json_path=data_args.json_path, tokenizer=tokenizer, data_args=data_args)
    data_collator = DataCollatorForCOCODatasetV2(tokenizer=tokenizer)
    eval_dataloader = DataLoader(
        eval_dataset,
        batch_size=data_args.eval_batch_size,
        collate_fn=data_collator,
        num_workers=data_args.dataloader_num_workers,
    )
    total_samples = len(eval_dataloader)
    print(f"dataset size: {total_samples}", flush=True)

    gt_data = list(_iter_gt_data(data_args.json_path))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device=device, dtype=torch.float).eval()

    # 统计量 / Aggregates
    union_inter_total = 0
    union_union_total = 0
    union_iou_sum = 0.0
    match_iou_sum = 0.0
    sample_count = 0
    target_count_sum = 0

    # 可选保存 / Optional saving
    save_list = []

    with torch.no_grad():
        start_time = time.time()
        for idx, inputs in enumerate(eval_dataloader):
            sample = gt_data[idx]
            anns = sample.get("anns") or []
            h = int(sample["image_info"]["height"])
            w = int(sample["image_info"]["width"])

            gt_masks = _decode_anns_to_bool_masks(anns, h, w).astype(np.uint8)
            gt_union = np.any(gt_masks.astype(bool), axis=0).astype(np.uint8) if gt_masks.size else np.zeros((h, w), dtype=np.uint8)

            # Top-K: 默认按 GT 个数 / K defaults to GT instance count
            topk_mode = (data_args.topk_mode or "gt").lower()
            if topk_mode == "all":
                k = 10**9
            elif topk_mode == "fixed":
                k = int(data_args.topk)
            else:
                k = int(gt_masks.shape[0])

            inputs = {k_: v.to(device) if torch.is_tensor(v) else v for k_, v in inputs.items()}
            inputs["token_refer_id"] = [ids.to(device) for ids in inputs["token_refer_id"]]

            outputs = model.eval_seg(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                images=inputs["images"].float(),
                seg_info=inputs["seg_info"],
                token_refer_id=inputs["token_refer_id"],
                refer_embedding_indices=inputs["refer_embedding_indices"],
                labels=inputs["labels"],
            )

            out0 = outputs[0]
            inst = out0["instances"]
            pred_masks = inst.pred_masks.detach().cpu().numpy().astype(np.uint8)
            scores = inst.scores.detach().cpu().numpy().astype(np.float32)

            pred_sel = _select_topk_pred_masks(
                pred_masks,
                scores,
                k=k,
                score_thr=float(data_args.score_thr),
            )
            pred_union = np.any(pred_sel.astype(bool), axis=0).astype(np.uint8) if pred_sel.size else np.zeros((h, w), dtype=np.uint8)

            inter, uni, iou = _binary_iou(pred_union, gt_union)
            match_iou = _best_match_mean_iou(pred_sel, gt_masks)

            union_inter_total += inter
            union_union_total += uni
            union_iou_sum += iou
            match_iou_sum += match_iou
            sample_count += 1
            target_count_sum += int(gt_masks.shape[0])

            if data_args.save_pkl:
                save_list.append(
                    {
                        "pred_union": pred_union,
                        "gt_union": gt_union,
                        "pred_masks": pred_sel,
                        "gt_masks": gt_masks,
                        "name": inputs["seg_info"][0]["file_name"],
                        "scores": scores,
                    }
                )

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            # 后台跑时给一个可见进度（避免误以为“卡住”）
            # Print progress periodically when running under nohup.
            if (idx == 0) or ((idx + 1) % 20 == 0) or ((idx + 1) == total_samples):
                elapsed = time.time() - start_time
                it_s = (idx + 1) / max(elapsed, 1e-6)
                union_giou_so_far = union_iou_sum / max(sample_count, 1)
                match_giou_so_far = match_iou_sum / max(sample_count, 1)
                avg_targets_so_far = target_count_sum / max(sample_count, 1)
                print(
                    f"[{idx+1}/{total_samples}] "
                    f"it/s={it_s:.2f} "
                    f"union_giou={union_giou_so_far:.4f} "
                    f"match_giou={match_giou_so_far:.4f} "
                    f"avg_targets={avg_targets_so_far:.2f}",
                    flush=True,
                )

    union_ciou = float(union_inter_total) / float(union_union_total + 1e-10)
    union_giou = float(union_iou_sum) / float(sample_count + 1e-10)
    match_giou = float(match_iou_sum) / float(sample_count + 1e-10)
    avg_targets = float(target_count_sum) / float(sample_count + 1e-10)

    msg = (
        f"benchmark: {save_suffix}: "
        f"union_giou: {union_giou:.4f}, "
        f"union_ciou: {union_ciou:.4f}, "
        f"match_giou: {match_giou:.4f}, "
        f"avg_targets: {avg_targets:.2f}"
    )
    print(msg)

    save_dir = Path(model_path) / "pred_pkl"
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / f"pred_{save_suffix}.txt").write_text(msg, encoding="utf-8")

    if data_args.save_pkl:
        import pickle

        with open(save_dir / f"pred_{save_suffix}.pkl", "wb") as f:
            pickle.dump(save_list, f)


if __name__ == "__main__":
    evaluation()
