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
from typing import Any, Dict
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


def _binary_dice_from_areas(inter: int, pred_area: int, gt_area: int) -> float:
    """
    Dice 系数（F1）/ Dice coefficient (F1).
    dice = 2*|A∩B| / (|A|+|B|)
    """
    denom = float(pred_area + gt_area)
    if denom <= 0.0:
        return 1.0
    return float(2.0 * float(inter)) / float(denom + 1e-10)


def _mask_boundary(mask: np.ndarray) -> np.ndarray:
    """
    提取二值 mask 的边界（1 像素宽）
    Extract 1-pixel boundary from a binary mask.
    """
    m = (mask.astype(np.uint8) > 0).astype(np.uint8)
    if int(m.sum()) == 0:
        return np.zeros_like(m, dtype=np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    eroded = cv2.erode(m, kernel, iterations=1)
    boundary = (m ^ eroded).astype(np.uint8)
    return boundary


def _hd95_pixels(pred: np.ndarray, gt: np.ndarray) -> float:
    """
    Hausdorff Distance 95%（像素单位）/ HD95 in pixel units.

    使用距离变换实现（避免额外依赖 scipy）。
    Implemented with distance transform (no scipy dependency).
    """
    pred_b = _mask_boundary(pred)
    gt_b = _mask_boundary(gt)

    pred_has = int(pred_b.sum()) > 0
    gt_has = int(gt_b.sum()) > 0
    if (not pred_has) and (not gt_has):
        return 0.0

    # 任何一方为空时，HD95 不可定义；这里用对角线长度作为惩罚上限，保证可比较与可聚合
    # If either side is empty, HD95 is undefined; use image diagonal as a capped penalty.
    h, w = pred_b.shape[:2]
    diag = float((h * h + w * w) ** 0.5)
    if (not pred_has) or (not gt_has):
        return diag

    # cv2.distanceTransform: distance to nearest zero pixel
    # so set boundary pixels to 0, others to 1
    dt_gt = cv2.distanceTransform((1 - gt_b).astype(np.uint8), cv2.DIST_L2, 3)
    dt_pred = cv2.distanceTransform((1 - pred_b).astype(np.uint8), cv2.DIST_L2, 3)

    d_pred_to_gt = dt_gt[pred_b.astype(bool)]
    d_gt_to_pred = dt_pred[gt_b.astype(bool)]
    if d_pred_to_gt.size == 0 or d_gt_to_pred.size == 0:
        return diag

    d = np.concatenate([d_pred_to_gt, d_gt_to_pred], axis=0)
    return float(np.percentile(d, 95))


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
class _MetricsAgg:
    """指标聚合器 / Metric aggregator"""

    sample_count: int = 0
    union_inter_total: int = 0
    union_union_total: int = 0
    union_iou_sum: float = 0.0
    union_pred_area_total: int = 0
    union_gt_area_total: int = 0
    union_dice_sum: float = 0.0
    union_hd95_sum: float = 0.0

    match_iou_sum: float = 0.0
    target_count_sum: int = 0

    def update(
        self,
        *,
        inter: int,
        union: int,
        iou: float,
        pred_area: int,
        gt_area: int,
        dice: float,
        hd95: float,
        match_iou: float,
        target_count: int,
    ) -> None:
        self.sample_count += 1
        self.union_inter_total += int(inter)
        self.union_union_total += int(union)
        self.union_iou_sum += float(iou)
        self.union_pred_area_total += int(pred_area)
        self.union_gt_area_total += int(gt_area)
        self.union_dice_sum += float(dice)
        self.union_hd95_sum += float(hd95)
        self.match_iou_sum += float(match_iou)
        self.target_count_sum += int(target_count)

    def summary(self) -> Dict[str, float]:
        n = float(self.sample_count) if self.sample_count > 0 else 0.0
        union_ciou = float(self.union_inter_total) / float(self.union_union_total + 1e-10)
        union_giou = float(self.union_iou_sum) / float(n + 1e-10)
        union_cdice = float(2.0 * float(self.union_inter_total)) / float(
            float(self.union_pred_area_total + self.union_gt_area_total) + 1e-10
        )
        union_gdice = float(self.union_dice_sum) / float(n + 1e-10)
        union_hd95 = float(self.union_hd95_sum) / float(n + 1e-10)
        match_giou = float(self.match_iou_sum) / float(n + 1e-10)
        avg_targets = float(self.target_count_sum) / float(n + 1e-10)
        return {
            "union_giou": union_giou,
            "union_ciou": union_ciou,
            "union_gdice": union_gdice,
            "union_cdice": union_cdice,
            "union_hd95": union_hd95,
            "match_giou": match_giou,
            "avg_targets": avg_targets,
            "sample_count": float(self.sample_count),
        }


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
    output_dir: str = field(
        default="",
        metadata={"help": "结果输出目录；为空则默认写到 <model_path>/pred_pkl / Output directory"},
    )
    save_pkl: bool = field(default=False, metadata={"help": "是否保存预测 pkl / Save predictions pkl"})
    group_by_target_count: bool = field(
        default=False,
        metadata={"help": "是否按 JSON 中 target_count 分组统计 / Group metrics by target_count"},
    )
    group_oracle_max: bool = field(
        default=False,
        metadata={"help": "是否按提示组取最大分数再汇总 / Aggregate by prompt-group max"},
    )
    group_oracle_metric: str = field(
        default="union_iou",
        metadata={"help": "组内取最大时使用的指标: union_iou 或 match_iou / Metric used for group max"},
    )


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


def _pct_change(new: float, base: float) -> float:
    """百分比变化 / percent change in %."""
    return (float(new) - float(base)) / (abs(float(base)) + 1e-10) * 100.0


def _build_prompt_group_key(sample: dict, target_count_fallback: int) -> Tuple[Any, ...]:
    """
    构建“同目标不同提示”的分组键。
    Build grouping key for "same target set with different prompts".

    规则 / Rules:
    - group 类型优先使用 (image, group_key)
    - 其余类型使用 (sample_type, image, tooth_set, target_count)
    """
    sample_type = str(sample.get("sample_type") or "unknown")
    image_key = str(sample.get("image") or sample.get("image_info", {}).get("file_name") or "")

    tooth_set_raw = sample.get("tooth_set") or []
    tooth_set = tuple(int(t) for t in tooth_set_raw)

    target_count_json = sample.get("target_count")
    if target_count_json is None:
        target_count = int(target_count_fallback)
    else:
        target_count = int(target_count_json)

    group_key = sample.get("group_key")
    if sample_type == "group" and group_key is not None:
        return ("group", image_key, str(group_key), tooth_set, target_count)

    return (sample_type, image_key, tooth_set, target_count)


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
    overall = _MetricsAgg()
    by_target_count: Dict[int, _MetricsAgg] = {}
    group_oracle_best: Dict[Tuple[Any, ...], Dict[str, float]] = {}

    # 可选保存 / Optional saving
    save_list = []

    with torch.no_grad():
        start_time = time.time()
        for idx, inputs in enumerate(eval_dataloader):
            sample = gt_data[idx]
            anns = sample.get("anns") or []
            h = int(sample["image_info"]["height"])
            w = int(sample["image_info"]["width"])
            target_count_json = sample.get("target_count")

            gt_masks = _decode_anns_to_bool_masks(anns, h, w).astype(np.uint8)
            gt_union = np.any(gt_masks.astype(bool), axis=0).astype(np.uint8) if gt_masks.size else np.zeros((h, w), dtype=np.uint8)
            target_count = int(gt_masks.shape[0])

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
            pred_area = int(pred_union.astype(bool).sum())
            gt_area = int(gt_union.astype(bool).sum())
            dice = _binary_dice_from_areas(inter, pred_area, gt_area)
            hd95 = _hd95_pixels(pred_union, gt_union)
            match_iou = _best_match_mean_iou(pred_sel, gt_masks)

            overall.update(
                inter=inter,
                union=uni,
                iou=iou,
                pred_area=pred_area,
                gt_area=gt_area,
                dice=dice,
                hd95=hd95,
                match_iou=match_iou,
                target_count=target_count,
            )

            if data_args.group_oracle_max:
                group_key_prompt = _build_prompt_group_key(sample, target_count)
                select_metric = (data_args.group_oracle_metric or "union_iou").lower()
                if select_metric == "match_iou":
                    sel_score = float(match_iou)
                else:
                    sel_score = float(iou)
                    select_metric = "union_iou"

                prev = group_oracle_best.get(group_key_prompt)
                if (prev is None) or (sel_score > float(prev["sel_score"])):
                    group_oracle_best[group_key_prompt] = {
                        "sel_score": sel_score,
                        "inter": float(inter),
                        "union": float(uni),
                        "iou": float(iou),
                        "pred_area": float(pred_area),
                        "gt_area": float(gt_area),
                        "dice": float(dice),
                        "hd95": float(hd95),
                        "match_iou": float(match_iou),
                        "target_count": float(target_count),
                    }

            if data_args.group_by_target_count:
                # 优先以 JSON 的 target_count 为准，缺失时回退到 len(anns)
                # Prefer JSON target_count; fallback to len(anns) if missing.
                if target_count_json is not None:
                    group_key = int(target_count_json)
                else:
                    group_key = int(target_count)
                if group_key not in by_target_count:
                    by_target_count[group_key] = _MetricsAgg()
                by_target_count[group_key].update(
                    inter=inter,
                    union=uni,
                    iou=iou,
                    pred_area=pred_area,
                    gt_area=gt_area,
                    dice=dice,
                    hd95=hd95,
                    match_iou=match_iou,
                    target_count=target_count,
                )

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
                sofar = overall.summary()
                print(
                    f"[{idx+1}/{total_samples}] "
                    f"it/s={it_s:.2f} "
                    f"union_giou={sofar['union_giou']:.4f} "
                    f"union_gdice={sofar['union_gdice']:.4f} "
                    f"union_hd95={sofar['union_hd95']:.2f} "
                    f"match_giou={sofar['match_giou']:.4f} "
                    f"avg_targets={sofar['avg_targets']:.2f}",
                    flush=True,
                )

    final = overall.summary()

    lines: List[str] = []
    lines.append(
        "benchmark: {save_suffix}: "
        "union_giou: {union_giou:.4f}, "
        "union_ciou: {union_ciou:.4f}, "
        "union_gdice: {union_gdice:.4f}, "
        "union_cdice: {union_cdice:.4f}, "
        "union_hd95(px): {union_hd95:.2f}, "
        "match_giou: {match_giou:.4f}, "
        "avg_targets: {avg_targets:.2f}".format(
            save_suffix=save_suffix,
            union_giou=final["union_giou"],
            union_ciou=final["union_ciou"],
            union_gdice=final["union_gdice"],
            union_cdice=final["union_cdice"],
            union_hd95=final["union_hd95"],
            match_giou=final["match_giou"],
            avg_targets=final["avg_targets"],
        )
    )

    if data_args.group_by_target_count:
        lines.append("by_target_count:")
        for tc in sorted(by_target_count.keys()):
            s = by_target_count[tc].summary()
            lines.append(
                "  target_count={tc} (n={n}): "
                "union_giou={union_giou:.4f}, "
                "union_ciou={union_ciou:.4f}, "
                "union_gdice={union_gdice:.4f}, "
                "union_cdice={union_cdice:.4f}, "
                "union_hd95(px)={union_hd95:.2f}, "
                "match_giou={match_giou:.4f}".format(
                    tc=tc,
                    n=int(s["sample_count"]),
                    union_giou=s["union_giou"],
                    union_ciou=s["union_ciou"],
                    union_gdice=s["union_gdice"],
                    union_cdice=s["union_cdice"],
                    union_hd95=s["union_hd95"],
                    match_giou=s["match_giou"],
                )
            )

    if data_args.group_oracle_max:
        oracle_agg = _MetricsAgg()
        for rec in group_oracle_best.values():
            oracle_agg.update(
                inter=int(rec["inter"]),
                union=int(rec["union"]),
                iou=float(rec["iou"]),
                pred_area=int(rec["pred_area"]),
                gt_area=int(rec["gt_area"]),
                dice=float(rec["dice"]),
                hd95=float(rec["hd95"]),
                match_iou=float(rec["match_iou"]),
                target_count=int(rec["target_count"]),
            )
        oracle = oracle_agg.summary()
        select_metric = (data_args.group_oracle_metric or "union_iou").lower()
        if select_metric not in {"union_iou", "match_iou"}:
            select_metric = "union_iou"
        lines.append(
            "group_oracle_max (metric={metric}, groups={groups}, raw_samples={raw}): "
            "union_giou={union_giou:.4f}, "
            "union_ciou={union_ciou:.4f}, "
            "union_gdice={union_gdice:.4f}, "
            "union_cdice={union_cdice:.4f}, "
            "union_hd95(px)={union_hd95:.2f}, "
            "match_giou={match_giou:.4f}, "
            "avg_targets={avg_targets:.2f}".format(
                metric=select_metric,
                groups=len(group_oracle_best),
                raw=total_samples,
                union_giou=oracle["union_giou"],
                union_ciou=oracle["union_ciou"],
                union_gdice=oracle["union_gdice"],
                union_cdice=oracle["union_cdice"],
                union_hd95=oracle["union_hd95"],
                match_giou=oracle["match_giou"],
                avg_targets=oracle["avg_targets"],
            )
        )
        lines.append(
            "oracle_gain_vs_raw: "
            "union_giou={ugi:+.2f}%, "
            "union_ciou={uci:+.2f}%, "
            "union_gdice={ugd:+.2f}%, "
            "union_cdice={ucd:+.2f}%, "
            "union_hd95={uhd:+.2f}%, "
            "match_giou={mgi:+.2f}%".format(
                ugi=_pct_change(oracle["union_giou"], final["union_giou"]),
                uci=_pct_change(oracle["union_ciou"], final["union_ciou"]),
                ugd=_pct_change(oracle["union_gdice"], final["union_gdice"]),
                ucd=_pct_change(oracle["union_cdice"], final["union_cdice"]),
                uhd=_pct_change(oracle["union_hd95"], final["union_hd95"]),
                mgi=_pct_change(oracle["match_giou"], final["match_giou"]),
            )
        )

    msg = "\n".join(lines)
    print(msg)

    if str(data_args.output_dir).strip():
        save_dir = Path(data_args.output_dir)
    else:
        save_dir = Path(model_path) / "pred_pkl"
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / f"pred_{save_suffix}.txt").write_text(msg, encoding="utf-8")

    if data_args.save_pkl:
        import pickle

        with open(save_dir / f"pred_{save_suffix}.pkl", "wb") as f:
            pickle.dump(save_list, f)


if __name__ == "__main__":
    evaluation()
