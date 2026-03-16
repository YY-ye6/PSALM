#!/usr/bin/env python3
"""
Class-agnostic instance segmentation evaluation for teeth results.

Given COCO-format prediction json and GT json, merge all categories into one
foreground class and run COCO segm evaluation. Also report best-IoU recall
without category constraint.
"""

import argparse
import copy
import json
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as mask_utils


def _load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _ensure_rle_counts_bytes(rle: dict) -> dict:
    if isinstance(rle.get("counts"), str):
        return {"size": rle["size"], "counts": rle["counts"].encode("utf-8")}
    return rle


def make_class_agnostic_gt(gt: dict) -> dict:
    out = copy.deepcopy(gt)
    out["categories"] = [{"id": 1, "name": "tooth"}]
    for ann in out.get("annotations", []):
        ann["category_id"] = 1
    return out


def make_class_agnostic_pred(pred: List[dict]) -> List[dict]:
    out = copy.deepcopy(pred)
    for p in out:
        p["category_id"] = 1
    return out


def coco_segm_eval(gt_ag: dict, pred_ag: List[dict]) -> Dict[str, float]:
    coco_gt = COCO()
    coco_gt.dataset = gt_ag
    coco_gt.createIndex()

    coco_dt = coco_gt.loadRes(pred_ag)

    coco_eval = COCOeval(coco_gt, coco_dt, iouType="segm")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    stats = coco_eval.stats
    return {
        "AP": float(stats[0]),
        "AP50": float(stats[1]),
        "AP75": float(stats[2]),
        "APs": float(stats[3]),
        "APm": float(stats[4]),
        "APl": float(stats[5]),
        "AR1": float(stats[6]),
        "AR10": float(stats[7]),
        "AR100": float(stats[8]),
        "ARs": float(stats[9]),
        "ARm": float(stats[10]),
        "ARl": float(stats[11]),
    }


def best_iou_metrics(gt: dict, pred: List[dict]) -> Dict[str, float]:
    img_sizes: Dict[int, Tuple[int, int]] = {im["id"]: (im["height"], im["width"]) for im in gt["images"]}

    gt_by_img: Dict[int, List[dict]] = defaultdict(list)
    for ann in gt.get("annotations", []):
        gt_by_img[ann["image_id"]].append(ann)

    pred_by_img: Dict[int, List[dict]] = defaultdict(list)
    for p in pred:
        pred_by_img[p["image_id"]].append(p)

    best_ious: List[float] = []
    per_image_recall50: List[float] = []

    for image_id, gt_anns in gt_by_img.items():
        if not gt_anns:
            continue
        preds = sorted(pred_by_img.get(image_id, []), key=lambda x: x.get("score", 0.0), reverse=True)[:100]
        if not preds:
            best_ious.extend([0.0] * len(gt_anns))
            per_image_recall50.append(0.0)
            continue

        h, w = img_sizes[image_id]

        gt_rles = []
        for ann in gt_anns:
            seg = ann["segmentation"]
            if isinstance(seg, list):
                gt_rle = mask_utils.merge(mask_utils.frPyObjects(seg, h, w))
            elif isinstance(seg, dict) and isinstance(seg.get("counts"), list):
                gt_rle = mask_utils.frPyObjects(seg, *seg["size"])
            else:
                gt_rle = _ensure_rle_counts_bytes(seg)
            gt_rles.append(gt_rle)

        pred_rles = []
        for p in preds:
            seg = p["segmentation"]
            if isinstance(seg, list):
                pred_rle = mask_utils.merge(mask_utils.frPyObjects(seg, h, w))
            elif isinstance(seg, dict) and isinstance(seg.get("counts"), list):
                pred_rle = mask_utils.frPyObjects(seg, *seg["size"])
            else:
                pred_rle = _ensure_rle_counts_bytes(seg)
            pred_rles.append(pred_rle)

        ious = mask_utils.iou(pred_rles, gt_rles, [0] * len(gt_rles))  # [P, G]
        best_for_gt = ious.max(axis=0)
        best_ious.extend(best_for_gt.tolist())
        per_image_recall50.append(float((best_for_gt >= 0.5).mean()))

    arr = np.array(best_ious, dtype=np.float64) if best_ious else np.array([0.0], dtype=np.float64)
    return {
        "best_iou_mean": float(arr.mean()),
        "best_iou_median": float(np.median(arr)),
        "recall_at_0.5": float((arr >= 0.5).mean()),
        "per_image_recall_at_0.5": float(np.mean(per_image_recall50)) if per_image_recall50 else 0.0,
        "num_gt_instances": int(len(best_ious)),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Class-agnostic eval for teeth instance segmentation")
    parser.add_argument(
        "--pred_json",
        default="results/all_tasks_results/teeth_instance/coco_instances_results.json",
        help="COCO-format prediction json",
    )
    parser.add_argument(
        "--gt_json",
        default="results/all_tasks_results/teeth_instance/instruction_dataset_coco_format.json",
        help="COCO-format GT json",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    gt = _load_json(args.gt_json)
    pred = _load_json(args.pred_json)

    gt_ag = make_class_agnostic_gt(gt)
    pred_ag = make_class_agnostic_pred(pred)

    print("=" * 80)
    print("Class-Agnostic COCO segm evaluation (all teeth merged into one class)")
    print("=" * 80)
    coco_metrics = coco_segm_eval(gt_ag, pred_ag)

    print("\n[Class-Agnostic COCO Metrics]")
    for k, v in coco_metrics.items():
        print(f"{k}: {v:.6f}")

    print("\n[Class-Agnostic Overlap Metrics]")
    overlap_metrics = best_iou_metrics(gt, pred)
    for k, v in overlap_metrics.items():
        if isinstance(v, float):
            print(f"{k}: {v:.6f}")
        else:
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()
