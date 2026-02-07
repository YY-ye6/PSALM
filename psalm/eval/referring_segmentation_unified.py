#!/usr/bin/env python3
"""
统一的 Referring Segmentation 评估脚本 / Unified Referring Segmentation Evaluation

功能 / Features:
- 使用匈牙利算法进行 GT-Pred 一对一匹配
- 支持单目标和多目标样本的统一评估
- 输出多维度分组统计：Overall / By target_count / By sample_type

作者：Claude Code
日期：2026-01-30
"""

from __future__ import annotations

import os
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
import transformers
from torch.utils.data import DataLoader

from psalm import conversation as conversation_lib
from psalm.eval.hungarian_matching import match_masks_hungarian
from psalm.eval.referring_segmentation_multi_instance import (
    DataArguments as _BaseDataArguments,
    _iter_gt_data,
)
from psalm.model.builder import load_pretrained_model
from psalm.mm_utils import get_model_name_from_path
from psalm.train.train_datasets import DataCollatorForCOCODatasetV2, RefCOCO_dataset
from psalm.utils import disable_torch_init


@dataclass
class DataArguments(_BaseDataArguments):
    """评测参数 / Evaluation arguments"""

    use_hungarian: bool = field(
        default=True,
        metadata={"help": "使用匈牙利算法进行匹配 / Use Hungarian algorithm for matching"},
    )

    iou_threshold: float = field(
        default=0.5,
        metadata={"help": "IoU 阈值，用于计算检测率 / IoU threshold for detection rate"},
    )

    group_by_target_count: bool = field(
        default=True,
        metadata={"help": "按 target_count 分组统计 / Group statistics by target_count"},
    )

    group_by_sample_type: bool = field(
        default=True,
        metadata={"help": "按 sample_type 分组统计 / Group statistics by sample_type"},
    )

    filter_by_target_count: Optional[str] = field(
        default=None,
        metadata={
            "help": "筛选样本：'single'(仅单目标), 'multi'(仅多目标), None(全部) / "
                    "Filter samples: 'single' (single-target only), 'multi' (multi-target only), None (all)"
        },
    )



class MetricsAggregator:
    """指标聚合器（基于匈牙利匹配）/ Metrics Aggregator (Hungarian-based)"""

    def __init__(self):
        self.sample_count = 0
        self.iou_sum = 0.0
        self.dice_sum = 0.0
        self.giou_sum = 0.0
        self.ciou_sum = 0.0
        self.hd95_sum = 0.0
        self.hd95_count = 0
        self.detection_sum = 0.0
        self.target_count_sum = 0

    def update(self, match_result: Dict) -> None:
        """更新指标"""
        self.sample_count += 1
        self.iou_sum += match_result['mean_iou']
        self.dice_sum += match_result['mean_dice']
        self.giou_sum += match_result['mean_giou']
        self.ciou_sum += match_result['mean_ciou']

        if match_result['mean_hd95'] is not None:
            self.hd95_sum += match_result['mean_hd95']
            self.hd95_count += 1

        self.detection_sum += match_result['detection_rate']
        self.target_count_sum += match_result['num_gt']

    def summary(self) -> Dict[str, float]:
        """计算汇总统计"""
        n = float(self.sample_count) if self.sample_count > 0 else 1e-10

        return {
            'sample_count': self.sample_count,
            'mean_iou': self.iou_sum / n,
            'mean_dice': self.dice_sum / n,
            'mean_giou': self.giou_sum / n,
            'mean_ciou': self.ciou_sum / n,
            'mean_hd95': self.hd95_sum / self.hd95_count if self.hd95_count > 0 else None,
            'detection_rate': self.detection_sum / n,
            'avg_targets': self.target_count_sum / n,
        }


def _convert_segmentation_to_mask(segmentation: List, height: int, width: int) -> np.ndarray:
    """将 COCO 格式的 segmentation 转成二值 mask（与 vis 脚本保持一致）。

    注意 / Note:
    - 这里只实现 polygon list[list[float]] 的解码；RLE 情况按 vis 脚本策略直接忽略。
    """
    mask = np.zeros((int(height), int(width)), dtype=np.uint8)
    if isinstance(segmentation, list):
        if len(segmentation) > 0 and isinstance(segmentation[0], list):
            for poly in segmentation:
                poly_array = np.array(poly).reshape(-1, 2).astype(np.int32)
                cv2.fillPoly(mask, [poly_array], 1)
        else:
            # RLE format (not implemented in vis script)
            pass
    return mask.astype(bool)


def _resize_pred_masks_like_vis(pred_masks: np.ndarray, height: int, width: int) -> np.ndarray:
    """按 vis 脚本的策略 resize 并二值化预测 mask。"""
    if pred_masks is None or pred_masks.size == 0:
        return np.zeros((0, int(height), int(width)), dtype=np.uint8)

    resized: List[np.ndarray] = []
    for mask in pred_masks:
        resized_mask = cv2.resize(
            mask.astype(np.float32),
            (int(width), int(height)),
            interpolation=cv2.INTER_LINEAR,
        )
        resized.append((resized_mask > 0.5).astype(np.uint8))
    return np.stack(resized, axis=0) if resized else np.zeros((0, int(height), int(width)), dtype=np.uint8)


def evaluation() -> None:
    """主评估函数 / Main evaluation function"""
    parser = transformers.HfArgumentParser(DataArguments)
    data_args = parser.parse_args_into_dataclasses()[0]

    if int(data_args.eval_batch_size) != 1:
        raise ValueError(
            f"当前脚本仅支持 --eval_batch_size 1（收到 {data_args.eval_batch_size}）。"
        )

    disable_torch_init()

    model_path = os.path.expanduser(data_args.model_path)
    model_name = get_model_name_from_path(model_path)

    # 构建保存路径和文件名
    json_base = os.path.basename(data_args.json_path).split(".")[0]
    checkpoint_name = os.path.basename(model_path)

    # 根据筛选模式添加后缀
    if data_args.filter_by_target_count == "single":
        filter_suffix = "single"
    elif data_args.filter_by_target_count == "multi":
        filter_suffix = "multi"
    else:
        filter_suffix = "all"

    save_suffix = f"{json_base}_{filter_suffix}_unified"

    print("=" * 60)
    print("统一评估脚本 / Unified Evaluation")
    print("=" * 60)
    print(f"Model path:      {model_path}")
    print(f"Checkpoint name: {checkpoint_name}")
    print(f"JSON path:       {data_args.json_path}")
    print(f"Image folder:    {data_args.image_folder}")
    print(f"Use Hungarian:   {data_args.use_hungarian}")
    print(f"IoU threshold:   {data_args.iou_threshold}")
    print(f"Filter mode:     {filter_suffix}")
    print(f"Save suffix:     {save_suffix}")
    print("=" * 60)
    print()

    # 加载模型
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

    # 加载数据
    gt_data_all = list(_iter_gt_data(data_args.json_path))
    print(f"Total samples in JSON: {len(gt_data_all)}")

    # 筛选样本
    if data_args.filter_by_target_count == "single":
        gt_data = [s for s in gt_data_all if s.get("target_count", len(s.get("anns", []))) == 1]
        print(f"Filtered to single-target samples: {len(gt_data)}")
    elif data_args.filter_by_target_count == "multi":
        gt_data = [s for s in gt_data_all if s.get("target_count", len(s.get("anns", []))) > 1]
        print(f"Filtered to multi-target samples: {len(gt_data)}")
    else:
        gt_data = gt_data_all
        print(f"Using all samples: {len(gt_data)}")

    if len(gt_data) == 0:
        raise ValueError("筛选后样本数为 0，请检查筛选条件")

    eval_dataset = RefCOCO_dataset(json_path=data_args.json_path, tokenizer=tokenizer, data_args=data_args)
    eval_dataset.data = gt_data

    data_collator = DataCollatorForCOCODatasetV2(tokenizer=tokenizer)
    eval_dataloader = DataLoader(
        eval_dataset,
        batch_size=data_args.eval_batch_size,
        collate_fn=data_collator,
        num_workers=data_args.dataloader_num_workers,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device=device, dtype=torch.float).eval()

    # 初始化聚合器
    overall = MetricsAggregator()
    by_target_count: Dict[int, MetricsAggregator] = defaultdict(MetricsAggregator)
    by_sample_type: Dict[str, MetricsAggregator] = defaultdict(MetricsAggregator)

    # 评估循环
    with torch.no_grad():
        start_time = time.time()
        for idx, inputs in enumerate(eval_dataloader):
            sample = gt_data[idx]
            anns = sample.get("anns") or []
            h = int(sample["image_info"]["height"])
            w = int(sample["image_info"]["width"])
            target_count = sample.get("target_count", len(anns))
            sample_type = sample.get("sample_type", "unknown")

            # 解码 GT masks（与 vis/evaluate_prompt_robustness_by_target_count.py 对齐）
            gt_list: List[np.ndarray] = []
            for ann in anns:
                seg = ann.get("segmentation")
                if seg is None:
                    continue
                gt_list.append(_convert_segmentation_to_mask(seg, h, w))
            if gt_list:
                gt_masks = np.stack(gt_list, axis=0).astype(np.uint8)
            else:
                gt_masks = np.zeros((0, h, w), dtype=np.uint8)

            # 准备输入
            inputs = {k_: v.to(device) if torch.is_tensor(v) else v for k_, v in inputs.items()}
            inputs["token_refer_id"] = [ids.to(device) for ids in inputs["token_refer_id"]]

            # 模型推理
            outputs = model.eval_seg(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                images=inputs["images"].float(),
                seg_info=inputs["seg_info"],
                token_refer_id=inputs["token_refer_id"],
                refer_embedding_indices=inputs["refer_embedding_indices"],
                labels=inputs["labels"],
            )

            # 提取预测 masks
            out0 = outputs[0]
            inst = out0["instances"]
            pred_masks = inst.pred_masks.detach().cpu().numpy()

            # 与 vis 脚本一致：对每个预测 mask 做 resize 到原图尺寸 + 0.5 阈值二值化
            pred_sel = _resize_pred_masks_like_vis(pred_masks, h, w)

            # 使用匈牙利算法匹配
            if data_args.use_hungarian:
                match_result = match_masks_hungarian(
                    pred_sel,
                    gt_masks,
                    iou_threshold=data_args.iou_threshold
                )
            else:
                # 回退到简单的最大 IoU 匹配（用于对比）
                raise NotImplementedError("Non-Hungarian matching not implemented yet")

            # 更新聚合器
            overall.update(match_result)

            if data_args.group_by_target_count:
                by_target_count[int(target_count)].update(match_result)

            if data_args.group_by_sample_type:
                by_sample_type[sample_type].update(match_result)

            # 同步 CUDA
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            # 打印进度
            if (idx == 0) or ((idx + 1) % 20 == 0) or ((idx + 1) == len(eval_dataloader)):
                elapsed = time.time() - start_time
                it_s = (idx + 1) / max(elapsed, 1e-6)
                sofar = overall.summary()
                print(
                    f"[{idx+1}/{len(eval_dataloader)}] "
                    f"it/s={it_s:.2f} "
                    f"mIoU={sofar['mean_iou']:.4f} "
                    f"mDice={sofar['mean_dice']:.4f} "
                    f"mGIoU={sofar['mean_giou']:.4f} "
                    f"DetRate={sofar['detection_rate']:.4f}",
                    flush=True,
                )

    # 生成报告
    final = overall.summary()

    lines: List[str] = []
    lines.append("=" * 60)
    lines.append("Overall Performance")
    lines.append("=" * 60)
    lines.append(
        f"Samples: {final['sample_count']}, "
        f"Avg Targets: {final['avg_targets']:.2f}"
    )
    lines.append(
        f"mIoU: {final['mean_iou']:.4f}, "
        f"mDice: {final['mean_dice']:.4f}, "
        f"mGIoU: {final['mean_giou']:.4f}, "
        f"mCIoU: {final['mean_ciou']:.4f}"
    )
    if final['mean_hd95'] is not None:
        lines.append(f"mHD95: {final['mean_hd95']:.2f} px")
    lines.append(f"Detection Rate (IoU>={data_args.iou_threshold}): {final['detection_rate']:.4f}")

    # 按 target_count 分组
    if data_args.group_by_target_count and by_target_count:
        lines.append("")
        lines.append("=" * 60)
        lines.append("Performance by Target Count")
        lines.append("=" * 60)
        for tc in sorted(by_target_count.keys()):
            s = by_target_count[tc].summary()
            lines.append(
                f"target_count={tc} (n={s['sample_count']}): "
                f"mIoU={s['mean_iou']:.4f}, "
                f"mDice={s['mean_dice']:.4f}, "
                f"mGIoU={s['mean_giou']:.4f}, "
                f"mCIoU={s['mean_ciou']:.4f}, "
                f"DetRate={s['detection_rate']:.4f}"
            )

    # 按 sample_type 分组
    if data_args.group_by_sample_type and by_sample_type:
        lines.append("")
        lines.append("=" * 60)
        lines.append("Performance by Sample Type")
        lines.append("=" * 60)
        for st in sorted(by_sample_type.keys()):
            s = by_sample_type[st].summary()
            lines.append(
                f"sample_type={st} (n={s['sample_count']}): "
                f"mIoU={s['mean_iou']:.4f}, "
                f"mDice={s['mean_dice']:.4f}, "
                f"mGIoU={s['mean_giou']:.4f}, "
                f"mCIoU={s['mean_ciou']:.4f}, "
                f"DetRate={s['detection_rate']:.4f}"
            )

    lines.append("=" * 60)

    msg = "\n".join(lines)
    print("\n" + msg)

    # 保存结果
    from pathlib import Path

    # 保存到 results/{checkpoint_name}/ 目录
    save_dir = Path("results") / checkpoint_name
    save_dir.mkdir(parents=True, exist_ok=True)
    save_file = save_dir / f"pred_{save_suffix}.txt"
    save_file.write_text(msg, encoding="utf-8")

    print(f"\nResults saved to: {save_file}")
    print(f"Full path: {save_file.absolute()}")


if __name__ == "__main__":
    evaluation()
