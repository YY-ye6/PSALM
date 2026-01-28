"""
Referring Segmentation（单目标子集 / single-target subset）评估脚本

动机 / Motivation
-----------------
`datasets/teeth_refcoco_multi_v2` 这类 JSON 同时包含单目标与多目标样本（通常以 `target_count` 标注）。
有时我们只想在“单目标”子集上计算指标，但仍希望沿用 multi_v2 JSON（不另建数据集目录）。

做法 / Approach
---------------
本脚本读取原始 multi_v2 JSON，并按如下规则筛选出单目标样本：
1) 若样本包含 `target_count` 字段：保留 `target_count == 1`
2) 否则回退：保留 `len(anns) == 1`

指标与实现 / Metrics & Implementation
------------------------------------
指标与 `psalm/eval/referring_segmentation_multi_instance.py` 保持一致（Union IoU / Match IoU 等）。
实现上不修改训练数据集代码，而是在构建 `RefCOCO_dataset` 后直接将 `dataset.data` 替换为筛选后的样本列表，
从而确保 dataloader 顺序与用于评估的 GT 列表完全一致。
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import torch
import transformers
from torch.utils.data import DataLoader

from psalm import conversation as conversation_lib
from psalm.eval.referring_segmentation_multi_instance import (
    DataArguments as _BaseDataArguments,
    _MetricsAgg,
    _best_match_mean_iou,
    _binary_dice_from_areas,
    _binary_iou,
    _decode_anns_to_bool_masks,
    _hd95_pixels,
    _iter_gt_data,
    _select_topk_pred_masks,
)
from psalm.model.builder import load_pretrained_model
from psalm.mm_utils import get_model_name_from_path
from psalm.train.train_datasets import DataCollatorForCOCODatasetV2, RefCOCO_dataset
from psalm.utils import disable_torch_init


@dataclass
class DataArguments(_BaseDataArguments):
    """
    评测参数 / Evaluation arguments
    继承 multi-instance 脚本的参数，并额外提供单目标筛选控制。
    """

    only_single_target: bool = field(
        default=True,
        metadata={"help": "仅评测单目标样本（target_count==1）/ Evaluate only single-target samples"},
    )


def _is_single_target_sample(sample: dict) -> bool:
    """
    判断样本是否为单目标 / Decide whether a sample is single-target.
    优先用 `target_count`，缺失时用 `len(anns)` 回退。
    """
    tc = sample.get("target_count")
    if tc is not None:
        try:
            return int(tc) == 1
        except Exception:
            return False
    anns = sample.get("anns") or []
    return int(len(anns)) == 1


def evaluation() -> None:
    """
    主入口 / Entry point
    """
    parser = transformers.HfArgumentParser(DataArguments)
    data_args = parser.parse_args_into_dataclasses()[0]

    if int(data_args.eval_batch_size) != 1:
        raise ValueError(
            f"当前脚本仅支持 --eval_batch_size 1（收到 {data_args.eval_batch_size}）。"
            "如需批量评测，可扩展为按 batch 内逐条样本计算。"
        )

    disable_torch_init()

    model_path = os.path.expanduser(data_args.model_path)
    model_name = get_model_name_from_path(model_path)

    json_base = os.path.basename(data_args.json_path).split(".")[0]
    save_suffix = f"{json_base}_tc1"

    print(f"save suffix: {save_suffix}")
    print(f"model path:  {model_path}")
    print(f"image dir:   {data_args.image_folder}")
    print(f"json path:   {data_args.json_path}")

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

    gt_all = list(_iter_gt_data(data_args.json_path))
    if data_args.only_single_target:
        gt_data: List[dict] = [s for s in gt_all if _is_single_target_sample(s)]
    else:
        gt_data = gt_all

    if len(gt_data) == 0:
        raise ValueError(
            "筛选后样本数为 0：请检查 JSON 是否包含 target_count==1 的样本，或 anns 字段是否完整。"
        )

    print(
        f"filter: only_single_target={bool(data_args.only_single_target)} "
        f"kept={len(gt_data)}/{len(gt_all)}",
        flush=True,
    )

    eval_dataset = RefCOCO_dataset(json_path=data_args.json_path, tokenizer=tokenizer, data_args=data_args)
    # 关键点：直接覆盖 dataset.data，保证 dataloader 与 gt_data 同序
    # Key: override dataset.data to ensure dataloader aligns with filtered gt_data.
    eval_dataset.data = gt_data

    data_collator = DataCollatorForCOCODatasetV2(tokenizer=tokenizer)
    eval_dataloader = DataLoader(
        eval_dataset,
        batch_size=data_args.eval_batch_size,
        collate_fn=data_collator,
        num_workers=data_args.dataloader_num_workers,
    )
    total_samples = len(eval_dataloader)
    print(f"dataset size (filtered): {total_samples}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device=device, dtype=torch.float).eval()

    overall = _MetricsAgg()
    by_target_count: Dict[int, _MetricsAgg] = {}
    save_list: List[dict] = []

    with torch.no_grad():
        start_time = time.time()
        for idx, inputs in enumerate(eval_dataloader):
            sample = gt_data[idx]
            anns = sample.get("anns") or []
            h = int(sample["image_info"]["height"])
            w = int(sample["image_info"]["width"])
            target_count_json = sample.get("target_count")

            gt_masks = _decode_anns_to_bool_masks(anns, h, w).astype(np.uint8)
            gt_union = (
                np.any(gt_masks.astype(bool), axis=0).astype(np.uint8)
                if gt_masks.size
                else np.zeros((h, w), dtype=np.uint8)
            )
            target_count = int(gt_masks.shape[0])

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
            pred_union = (
                np.any(pred_sel.astype(bool), axis=0).astype(np.uint8)
                if pred_sel.size
                else np.zeros((h, w), dtype=np.uint8)
            )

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

            if data_args.group_by_target_count:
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

    msg = "\n".join(lines)
    print(msg)

    from pathlib import Path

    save_dir = Path(model_path) / "pred_pkl"
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / f"pred_{save_suffix}.txt").write_text(msg, encoding="utf-8")

    if data_args.save_pkl:
        import pickle

        with open(save_dir / f"pred_{save_suffix}.pkl", "wb") as f:
            pickle.dump(save_list, f)


if __name__ == "__main__":
    evaluation()

