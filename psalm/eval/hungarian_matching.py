#!/usr/bin/env python3
"""
匈牙利算法匹配模块 / Hungarian Matching Module

提供统一的实例分割评估函数，使用匈牙利算法进行 GT-Pred 一对一匹配。
适用于单目标和多目标场景。

作者：Claude Code
日期：2026-01-30
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import binary_erosion, distance_transform_edt


def compute_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """计算两个 mask 的 IoU"""
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    if union == 0:
        return 0.0
    return float(intersection / union)


def compute_dice(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """计算 Dice 系数 (F1 Score)"""
    a = mask1.astype(bool)
    b = mask2.astype(bool)
    inter = np.logical_and(a, b).sum()
    denom = a.sum() + b.sum()
    if denom == 0:
        return 0.0
    return float(2.0 * inter / denom)


def _mask_bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """计算二值 mask 的外接 bbox: (min_y, min_x, max_y, max_x)。空 mask 返回 None。"""
    coords = np.argwhere(mask.astype(bool))
    if coords.size == 0:
        return None
    min_y, min_x = coords.min(axis=0)
    max_y, max_x = coords.max(axis=0)
    return int(min_y), int(min_x), int(max_y), int(max_x)


def compute_giou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """计算 Generalized IoU (GIoU)，使用 mask 的外接矩形。"""
    a = mask1.astype(bool)
    b = mask2.astype(bool)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    iou = inter / union

    bbox_a = _mask_bbox(a)
    bbox_b = _mask_bbox(b)
    if bbox_a is None or bbox_b is None:
        return 0.0

    min_y = min(bbox_a[0], bbox_b[0])
    min_x = min(bbox_a[1], bbox_b[1])
    max_y = max(bbox_a[2], bbox_b[2])
    max_x = max(bbox_a[3], bbox_b[3])
    c_area = (max_y - min_y + 1) * (max_x - min_x + 1)
    if c_area <= 0:
        return float(iou)

    giou = iou - (c_area - union) / c_area
    return float(giou)


def compute_ciou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """计算 Complete IoU (CIoU)，使用 mask 的外接矩形。"""
    a = mask1.astype(bool)
    b = mask2.astype(bool)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    iou = inter / union

    bbox_a = _mask_bbox(a)
    bbox_b = _mask_bbox(b)
    if bbox_a is None or bbox_b is None:
        return 0.0

    a_cy = (bbox_a[0] + bbox_a[2]) / 2.0
    a_cx = (bbox_a[1] + bbox_a[3]) / 2.0
    b_cy = (bbox_b[0] + bbox_b[2]) / 2.0
    b_cx = (bbox_b[1] + bbox_b[3]) / 2.0
    center_dist = (a_cy - b_cy) ** 2 + (a_cx - b_cx) ** 2

    min_y = min(bbox_a[0], bbox_b[0])
    min_x = min(bbox_a[1], bbox_b[1])
    max_y = max(bbox_a[2], bbox_b[2])
    max_x = max(bbox_a[3], bbox_b[3])
    c_diag = (max_y - min_y) ** 2 + (max_x - min_x) ** 2
    if c_diag == 0:
        return float(iou)

    a_h = bbox_a[2] - bbox_a[0] + 1
    a_w = bbox_a[3] - bbox_a[1] + 1
    b_h = bbox_b[2] - bbox_b[0] + 1
    b_w = bbox_b[3] - bbox_b[1] + 1

    v = (4.0 / (np.pi ** 2)) * ((np.arctan(a_w / (a_h + 1e-6)) - np.arctan(b_w / (b_h + 1e-6))) ** 2)
    alpha = v / (1.0 - iou + v + 1e-6)
    ciou = iou - center_dist / c_diag - alpha * v
    return float(ciou)


def compute_hd95(mask1: np.ndarray, mask2: np.ndarray) -> Optional[float]:
    """计算 95th percentile Hausdorff Distance (HD95)。

    返回 None 表示其中一个 mask 为空（无法计算）。
    """
    a = mask1.astype(bool)
    b = mask2.astype(bool)
    if a.sum() == 0 or b.sum() == 0:
        return None

    a_erode = binary_erosion(a)
    b_erode = binary_erosion(b)
    a_bd = np.logical_xor(a, a_erode)
    b_bd = np.logical_xor(b, b_erode)
    if a_bd.sum() == 0 or b_bd.sum() == 0:
        return None

    dist_to_b = distance_transform_edt(~b_bd)
    dist_to_a = distance_transform_edt(~a_bd)
    d_ab = dist_to_b[a_bd]
    d_ba = dist_to_a[b_bd]
    if d_ab.size == 0 or d_ba.size == 0:
        return None

    all_dist = np.concatenate([d_ab, d_ba], axis=0)
    return float(np.percentile(all_dist, 95))


def match_masks_hungarian(
    pred_masks: np.ndarray,
    gt_masks: np.ndarray,
    iou_threshold: float = 0.5
) -> Dict:
    """使用匈牙利算法匹配预测 mask 和 GT mask，并计算多种指标。

    参数：
        pred_masks: 预测 masks，shape (N, H, W)，N 为预测实例数
        gt_masks: GT masks，shape (M, H, W)，M 为 GT 实例数
        iou_threshold: IoU 阈值，用于计算检测率

    返回：
        Dict 包含以下字段：
        - matched_ious: List[float]，每个 GT 的匹配 IoU
        - matched_dice: List[float]，每个 GT 的匹配 Dice
        - matched_giou: List[float]，每个 GT 的匹配 GIoU
        - matched_ciou: List[float]，每个 GT 的匹配 CIoU
        - matched_hd95: List[Optional[float]]，每个 GT 的匹配 HD95
        - mean_iou: float，平均 IoU
        - mean_dice: float，平均 Dice
        - mean_giou: float，平均 GIoU
        - mean_ciou: float，平均 CIoU
        - mean_hd95: Optional[float]，平均 HD95
        - detection_rate: float，检测率（IoU >= threshold 的比例）
    """
    # 处理空输入
    if len(gt_masks) == 0:
        return {
            'matched_ious': [],
            'matched_dice': [],
            'matched_giou': [],
            'matched_ciou': [],
            'matched_hd95': [],
            'mean_iou': 0.0,
            'mean_dice': 0.0,
            'mean_giou': 0.0,
            'mean_ciou': 0.0,
            'mean_hd95': None,
            'detection_rate': 0.0,
            'num_gt': 0,
            'num_pred': len(pred_masks),
        }

    if len(pred_masks) == 0:
        return {
            'matched_ious': [0.0] * len(gt_masks),
            'matched_dice': [0.0] * len(gt_masks),
            'matched_giou': [0.0] * len(gt_masks),
            'matched_ciou': [0.0] * len(gt_masks),
            'matched_hd95': [None] * len(gt_masks),
            'mean_iou': 0.0,
            'mean_dice': 0.0,
            'mean_giou': 0.0,
            'mean_ciou': 0.0,
            'mean_hd95': None,
            'detection_rate': 0.0,
            'num_gt': len(gt_masks),
            'num_pred': 0,
        }

    # 计算 IoU 矩阵
    iou_matrix = np.zeros((len(gt_masks), len(pred_masks)))
    for i, gt_mask in enumerate(gt_masks):
        for j, pred_mask in enumerate(pred_masks):
            iou_matrix[i, j] = compute_iou(pred_mask, gt_mask)

    # 使用匈牙利算法找到最优匹配（最大化 IoU）
    row_ind, col_ind = linear_sum_assignment(-iou_matrix)

    # 收集匹配结果
    matched_ious: List[float] = []
    matched_dice: List[float] = []
    matched_giou: List[float] = []
    matched_ciou: List[float] = []
    matched_hd95: List[Optional[float]] = []

    row_list = row_ind.tolist()
    col_list = col_ind.tolist()

    for gt_idx in range(len(gt_masks)):
        if gt_idx in row_list:
            # 找到匹配的预测
            pred_idx = col_list[row_list.index(gt_idx)]
            gt_mask = gt_masks[gt_idx]
            pred_mask = pred_masks[pred_idx]

            matched_ious.append(float(iou_matrix[gt_idx, pred_idx]))
            matched_dice.append(compute_dice(pred_mask, gt_mask))
            matched_giou.append(compute_giou(pred_mask, gt_mask))
            matched_ciou.append(compute_ciou(pred_mask, gt_mask))
            matched_hd95.append(compute_hd95(pred_mask, gt_mask))
        else:
            # 没有匹配的预测
            matched_ious.append(0.0)
            matched_dice.append(0.0)
            matched_giou.append(0.0)
            matched_ciou.append(0.0)
            matched_hd95.append(None)

    # 计算平均值
    mean_iou = float(np.mean(matched_ious))
    mean_dice = float(np.mean(matched_dice))
    mean_giou = float(np.mean(matched_giou))
    mean_ciou = float(np.mean(matched_ciou))

    valid_hd95 = [x for x in matched_hd95 if x is not None]
    mean_hd95 = float(np.mean(valid_hd95)) if len(valid_hd95) > 0 else None

    # 计算检测率
    detection_rate = sum(1 for iou in matched_ious if iou >= iou_threshold) / len(gt_masks)

    return {
        'matched_ious': matched_ious,
        'matched_dice': matched_dice,
        'matched_giou': matched_giou,
        'matched_ciou': matched_ciou,
        'matched_hd95': matched_hd95,
        'mean_iou': mean_iou,
        'mean_dice': mean_dice,
        'mean_giou': mean_giou,
        'mean_ciou': mean_ciou,
        'mean_hd95': mean_hd95,
        'detection_rate': detection_rate,
        'num_gt': len(gt_masks),
        'num_pred': len(pred_masks),
    }

