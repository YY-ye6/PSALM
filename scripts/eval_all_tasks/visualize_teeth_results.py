#!/usr/bin/env python3
"""
Visualize teeth instance + interactive segmentation results for a checkpoint.
"""

import argparse
import json
import os
import pickle
import random
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from pycocotools import mask as mask_utils


PROMPT_TO_KEY = {
    "point": "point_visual_prompt_mask",
    "mask": "mask_visual_prompt_mask",
    "box": "box_visual_prompt_mask",
    "scribble": "scribble_visual_prompt_mask",
}


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def decode_any_segmentation(segmentation, height: int, width: int) -> np.ndarray:
    if isinstance(segmentation, list):
        seg = np.zeros((height, width), dtype=np.uint8)
        for poly in segmentation:
            arr = np.array(poly, dtype=np.int32).reshape(-1, 2)
            cv2.fillPoly(seg, [arr], 1)
        return seg.astype(bool)
    if isinstance(segmentation, dict):
        rle = segmentation
        if isinstance(rle.get("counts"), list):
            rle = mask_utils.frPyObjects(rle, *rle["size"])
        decoded = mask_utils.decode(rle)
        if decoded.ndim == 3:
            decoded = decoded[:, :, 0]
        return decoded.astype(bool)
    raise TypeError(f"Unsupported segmentation type: {type(segmentation)}")


def deterministic_color(index: int) -> Tuple[int, int, int]:
    rng = np.random.default_rng(index * 1299709 + 7)
    c = rng.integers(40, 256, size=3).tolist()
    return int(c[0]), int(c[1]), int(c[2])


def overlay_masks(
    image_bgr: np.ndarray,
    masks: List[np.ndarray],
    ids: List[int] | None = None,
    alpha: float = 0.45,
) -> np.ndarray:
    out = image_bgr.copy()
    for i, m in enumerate(masks):
        if m is None:
            continue
        mask_bin = m.astype(bool)
        if not mask_bin.any():
            continue
        color_idx = ids[i] if ids is not None and i < len(ids) else (i + 1)
        color = deterministic_color(int(color_idx))
        color_img = np.zeros_like(out, dtype=np.uint8)
        color_img[:, :] = color
        out = np.where(mask_bin[:, :, None], (1 - alpha) * out + alpha * color_img, out).astype(np.uint8)
        contours, _ = cv2.findContours(mask_bin.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (255, 255, 255), 1)
    return out


def build_diff_panel(
    image_bgr: np.ndarray,
    gt_union: np.ndarray,
    pred_union: np.ndarray,
    alpha: float = 0.55,
) -> np.ndarray:
    tp = gt_union & pred_union
    fp = (~gt_union) & pred_union
    fn = gt_union & (~pred_union)

    overlay = image_bgr.copy().astype(np.float32)
    green = np.array([60, 200, 60], dtype=np.float32)
    red = np.array([40, 40, 230], dtype=np.float32)
    blue = np.array([230, 120, 30], dtype=np.float32)

    overlay[tp] = (1 - alpha) * overlay[tp] + alpha * green
    overlay[fp] = (1 - alpha) * overlay[fp] + alpha * red
    overlay[fn] = (1 - alpha) * overlay[fn] + alpha * blue
    return overlay.astype(np.uint8)


def add_title(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.putText(out, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 1, cv2.LINE_AA)
    return out


def stack_h(images: List[np.ndarray]) -> np.ndarray:
    h = max(im.shape[0] for im in images)
    resized = []
    for im in images:
        if im.shape[0] == h:
            resized.append(im)
            continue
        scale = h / im.shape[0]
        w = int(im.shape[1] * scale)
        resized.append(cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR))
    return cv2.hconcat(resized)


def run_interactive_eval_if_needed(args) -> None:
    if not args.auto_run_interactive_eval:
        return
    pred_dir = Path(args.checkpoint_path) / "pred_pkl"
    ensure_dir(str(pred_dir))
    for prompt in args.prompts:
        pkl_path = pred_dir / f"pred_{Path(args.interactive_json_path).stem}_{prompt}.pkl"
        if pkl_path.exists():
            continue
        prompt_key = PROMPT_TO_KEY[prompt]
        cmd = [
            "python",
            "psalm/eval/region_segmentation.py",
            "--image_folder",
            args.image_folder,
            "--json_path",
            args.interactive_json_path,
            "--model_path",
            args.checkpoint_path,
            "--output_dir",
            args.output_dir,
            "--eval_batch_size",
            "1",
            "--dataloader_num_workers",
            str(args.dataloader_num_workers),
            "--seg_task",
            "region",
            "--region_mask_type",
            prompt_key,
        ]
        env = os.environ.copy()
        if args.cuda_visible_devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(args.cuda_visible_devices)
        print(f"[interactive] missing {pkl_path.name}, running region eval for prompt={prompt}")
        subprocess.run(cmd, check=True, env=env)


def visualize_instance(args) -> Dict[str, float]:
    with open(args.instance_json_path, "r", encoding="utf-8") as f:
        gt_data = json.load(f)
    with open(args.instance_pred_json, "r", encoding="utf-8") as f:
        pred_data = json.load(f)

    by_img_pred: Dict[int, List[dict]] = defaultdict(list)
    for p in pred_data:
        if p.get("score", 0.0) < args.instance_score_thr:
            continue
        by_img_pred[int(p["image_id"])].append(p)
    for k in by_img_pred:
        by_img_pred[k].sort(key=lambda x: x["score"], reverse=True)
        by_img_pred[k] = by_img_pred[k][: args.instance_topk]

    out_dir = os.path.join(args.output_dir, "instance")
    ensure_dir(out_dir)

    indices = list(range(len(gt_data)))
    random.Random(args.seed).shuffle(indices)
    indices = indices[: min(args.max_images, len(indices))]

    iou_list = []
    for idx in indices:
        sample = gt_data[idx]
        image_name = sample["image"]
        image_id = int(sample["new_img_id"])
        h, w = int(sample["image_info"]["height"]), int(sample["image_info"]["width"])
        image_path = os.path.join(args.image_folder, image_name)
        img = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if img is None:
            print(f"[instance] skip missing image: {image_path}")
            continue

        gt_masks, gt_ids = [], []
        for ann in sample["anns"]:
            gt_masks.append(decode_any_segmentation(ann["segmentation"], h, w))
            gt_ids.append(int(ann["category_id"]))

        pred_masks, pred_ids = [], []
        for pred in by_img_pred.get(image_id, []):
            pred_masks.append(decode_any_segmentation(pred["segmentation"], h, w))
            pred_ids.append(int(pred["category_id"]))

        gt_union = np.zeros((h, w), dtype=bool)
        for m in gt_masks:
            gt_union |= m
        pred_union = np.zeros((h, w), dtype=bool)
        for m in pred_masks:
            pred_union |= m

        inter = np.logical_and(gt_union, pred_union).sum()
        union = np.logical_or(gt_union, pred_union).sum()
        iou = float(inter / (union + 1e-6))
        iou_list.append(iou)

        p0 = add_title(img, f"Image: {image_name}")
        p1 = add_title(overlay_masks(img, gt_masks, gt_ids), f"GT instances: {len(gt_masks)}")
        p2 = add_title(overlay_masks(img, pred_masks, pred_ids), f"Pred instances: {len(pred_masks)}")
        p3 = add_title(build_diff_panel(img, gt_union, pred_union), f"Diff TP/FP/FN IoU={iou:.3f}")
        panel = stack_h([p0, p1, p2, p3])

        save_name = f"{idx:04d}_img{image_id:04d}_iou{iou:.3f}_{Path(image_name).stem}.jpg"
        cv2.imwrite(os.path.join(out_dir, save_name), panel)

    mean_iou = float(np.mean(iou_list)) if iou_list else 0.0
    print(f"[instance] saved {len(iou_list)} visualizations to {out_dir}, mean union IoU={mean_iou:.4f}")
    return {"instance_count": len(iou_list), "instance_mean_union_iou": mean_iou}


def load_interactive_pred_map(pkl_path: str) -> Dict[str, dict]:
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    out = {}
    for item in data:
        key = os.path.basename(item["name"])
        out[key] = item
    return out


def decode_rle_list(rles: List[dict], h: int, w: int) -> List[np.ndarray]:
    masks = []
    for rle in rles:
        dec = mask_utils.decode(rle)
        if dec.ndim == 3:
            dec = dec[:, :, 0]
        dec = dec.astype(bool)
        if dec.shape[0] != h or dec.shape[1] != w:
            dec = cv2.resize(dec.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        masks.append(dec)
    return masks


def visualize_interactive(args) -> Dict[str, float]:
    with open(args.interactive_json_path, "r", encoding="utf-8") as f:
        gt_data = json.load(f)

    pred_dir = Path(args.checkpoint_path) / "pred_pkl"
    out_root = os.path.join(args.output_dir, "interactive")
    ensure_dir(out_root)

    indices = list(range(len(gt_data)))
    random.Random(args.seed).shuffle(indices)
    indices = indices[: min(args.max_images, len(indices))]

    summary = {}
    for prompt in args.prompts:
        pkl_path = pred_dir / f"pred_{Path(args.interactive_json_path).stem}_{prompt}.pkl"
        if not pkl_path.exists():
            print(f"[interactive] skip prompt={prompt}, missing pkl: {pkl_path}")
            continue

        prompt_key = PROMPT_TO_KEY[prompt]
        pred_map = load_interactive_pred_map(str(pkl_path))
        out_dir = os.path.join(out_root, prompt)
        ensure_dir(out_dir)

        iou_list = []
        for idx in indices:
            sample = gt_data[idx]
            image_name = sample["image"]
            h, w = int(sample["image_info"]["height"]), int(sample["image_info"]["width"])
            image_path = os.path.join(args.image_folder, image_name)
            img = cv2.imread(image_path, cv2.IMREAD_COLOR)
            if img is None:
                continue
            if image_name not in pred_map:
                continue

            anns = sample["anns"]
            prompt_masks = [decode_any_segmentation(ann[prompt_key], h, w) for ann in anns]
            gt_masks = [decode_any_segmentation(ann["segmentation"], h, w) for ann in anns]
            pred_masks = decode_rle_list(pred_map[image_name]["pred"], h, w)

            prompt_union = np.zeros((h, w), dtype=bool)
            gt_union = np.zeros((h, w), dtype=bool)
            pred_union = np.zeros((h, w), dtype=bool)
            for m in prompt_masks:
                prompt_union |= m
            for m in gt_masks:
                gt_union |= m
            for m in pred_masks:
                pred_union |= m

            inter = np.logical_and(gt_union, pred_union).sum()
            union = np.logical_or(gt_union, pred_union).sum()
            iou = float(inter / (union + 1e-6))
            iou_list.append(iou)

            p0 = add_title(img, f"Image: {image_name}")
            p1 = add_title(overlay_masks(img, [prompt_union], [1], alpha=0.5), f"{prompt} prompt union")
            p2 = add_title(overlay_masks(img, [gt_union], [2], alpha=0.5), "GT union")
            p3 = add_title(overlay_masks(img, [pred_union], [3], alpha=0.5), "Pred union")
            p4 = add_title(build_diff_panel(img, gt_union, pred_union), f"Diff TP/FP/FN IoU={iou:.3f}")
            panel = stack_h([p0, p1, p2, p3, p4])

            save_name = f"{idx:04d}_iou{iou:.3f}_{Path(image_name).stem}.jpg"
            cv2.imwrite(os.path.join(out_dir, save_name), panel)

        mean_iou = float(np.mean(iou_list)) if iou_list else 0.0
        summary[f"interactive_{prompt}_count"] = len(iou_list)
        summary[f"interactive_{prompt}_mean_union_iou"] = mean_iou
        print(f"[interactive/{prompt}] saved {len(iou_list)} visualizations to {out_dir}, mean union IoU={mean_iou:.4f}")

    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize teeth instance/interative segmentation results.")
    parser.add_argument("--mode", choices=["all", "instance", "interactive"], default="all")
    parser.add_argument("--checkpoint_path", default="checkpoint/PSALM_teeth_all_tasks_lr1e4_gpu4/checkpoint-6000")
    parser.add_argument("--image_folder", default="/data/liuziye/tooth_datasets/2D/teeth-x-ray/teeth_coco/test")
    parser.add_argument("--instance_json_path", default="datasets/teeth_instance/instance_test_psalm_nonempty.json")
    parser.add_argument("--instance_pred_json", default="results/all_tasks_results/teeth_instance/coco_instances_results.json")
    parser.add_argument("--interactive_json_path", default="datasets/teeth_interactive/interactive_test_psalm.json")
    parser.add_argument("--prompts", default="point,mask,box,scribble")
    parser.add_argument("--output_dir", default="vis/output/all_tasks")
    parser.add_argument("--max_images", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--instance_score_thr", type=float, default=0.2)
    parser.add_argument("--instance_topk", type=int, default=64)
    parser.add_argument("--auto_run_interactive_eval", action="store_true")
    parser.add_argument("--dataloader_num_workers", type=int, default=4)
    parser.add_argument("--cuda_visible_devices", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    args.prompts = [x.strip() for x in args.prompts.split(",") if x.strip()]
    invalid = [x for x in args.prompts if x not in PROMPT_TO_KEY]
    if invalid:
        raise ValueError(f"Invalid prompts: {invalid}. Allowed: {list(PROMPT_TO_KEY.keys())}")

    ensure_dir(args.output_dir)
    run_interactive_eval_if_needed(args)

    summary = {}
    if args.mode in ("all", "instance"):
        summary.update(visualize_instance(args))
    if args.mode in ("all", "interactive"):
        summary.update(visualize_interactive(args))

    summary_path = os.path.join(args.output_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[done] summary written to {summary_path}")


if __name__ == "__main__":
    main()
