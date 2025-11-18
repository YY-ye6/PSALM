#!/usr/bin/env python3
"""
PSALM RefCOCO 快速可视化脚本 - 生成3张对比图
使用方法: python vis/quick_visualize.py --checkpoint ./checkpoint/PSALM_refcoco/checkpoint-50000
"""

import cv2
import numpy as np
import torch
import json
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
import transformers

from psalm.model.builder import load_pretrained_model
from psalm.utils import disable_torch_init
from psalm.train.train_datasets import RefCOCO_dataset, DataCollatorForCOCODatasetV2
from psalm import conversation as conversation_lib
from torch.utils.data import DataLoader
from pycocotools import mask as mask_utils


@dataclass
class VisArgs:
    checkpoint: str = field(
        default="./checkpoint/PSALM_refcoco/checkpoint-50000",
        metadata={"help": "模型checkpoint路径"}
    )
    json_path: str = field(
        default="./datasets/PSALM_data/refcoco/refcoco_val.json",
        metadata={"help": "RefCOCO验证集JSON路径"}
    )
    image_folder: str = field(
        default="./datasets/coco/train2017",
        metadata={"help": "COCO图像目录"}
    )
    mask_config: str = field(
        default="./psalm/mask_config/maskformer2_swin_base_384_bs16_50ep.yaml",
        metadata={"help": "掩码解码器配置"}
    )
    output_dir: str = field(
        default="./vis/output",
        metadata={"help": "输出目录"}
    )
    version: str = field(default="llava_phi")
    seg_task: str = field(default="referring")
    model_map_name: str = field(default="psalm")


def overlay_mask(image, mask, alpha=0.5, color=(0, 255, 0)):
    """在图像上叠加半透明掩码"""
    overlay = image.copy()
    mask_bool = mask.astype(bool)
    overlay[mask_bool] = color
    return cv2.addWeighted(image, 1-alpha, overlay, alpha, 0)


def add_text(image, text, position=(10, 30), font_scale=0.8, color=(255, 255, 255)):
    """添加带黑色背景的文本"""
    text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)[0]
    cv2.rectangle(image,
                 (position[0]-5, position[1]-text_size[1]-5),
                 (position[0]+text_size[0]+5, position[1]+5),
                 (0, 0, 0), -1)
    cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX,
               font_scale, color, 2, cv2.LINE_AA)
    return image


def decode_gt_mask(annotation, h, w):
    """解码GT掩码"""
    if isinstance(annotation['segmentation'], list):
        segm = np.zeros((h, w), dtype=np.uint8)
        for poly in annotation['segmentation']:
            poly = np.array(poly, dtype=np.int32).reshape(-1, 2)
            cv2.fillPoly(segm, [poly], 1)
        return segm
    else:
        if isinstance(annotation['segmentation']['counts'], list):
            rle = mask_utils.frPyObjects(annotation['segmentation'],
                                         *annotation['segmentation']['size'])
            segm = mask_utils.decode(rle)
        else:
            segm = mask_utils.decode(annotation['segmentation'])
        return segm.astype(np.uint8)


def compute_iou(pred_mask, gt_mask):
    """计算IoU"""
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()
    return intersection / union if union > 0 else 0.0


def main():
    parser = transformers.HfArgumentParser(VisArgs)
    args = parser.parse_args_into_dataclasses()[0]

    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "="*80)
    print("PSALM RefCOCO 快速可视化工具")
    print("="*80)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"输出目录: {args.output_dir}")
    print(f"生成数量: 3张对比图")
    print("="*80 + "\n")

    # 加载模型
    print("正在加载模型...")
    disable_torch_init()
    tokenizer, model, image_processor, _ = load_pretrained_model(
        args.checkpoint, None, "psalm",
        model_args=args, mask_config=args.mask_config, device='cuda'
    )
    # 使用 float32 精度（与官方评估脚本一致）
    model.to(device='cuda', dtype=torch.float).eval()
    print("✓ 模型加载完成\n")

    # 准备数据
    args.refcoco_image_folder = args.image_folder
    args.image_processor = image_processor
    args.is_multimodal = True
    conversation_lib.default_conversation = conversation_lib.conv_templates[args.version]

    dataset = RefCOCO_dataset(args.json_path, tokenizer, args)
    collator = DataCollatorForCOCODatasetV2(tokenizer)
    dataloader = DataLoader(dataset, batch_size=1, collate_fn=collator)

    # 加载GT数据
    with open(args.json_path, 'r') as f:
        gt_data = json.load(f)

    print("开始生成可视化...\n")

    with torch.no_grad():
        for idx, batch in enumerate(dataloader):
            if idx >= 3:  # 只处理3张
                break

            print(f"处理第 {idx+1}/3 张图像...")

            # 准备输入
            batch = {k: v.cuda() if torch.is_tensor(v) else v for k, v in batch.items()}
            batch['token_refer_id'] = [ids.cuda() for ids in batch['token_refer_id']]

            # 推理（使用 float32 精度）
            outputs = model.eval_seg(
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask'],
                images=batch['images'].float(),
                seg_info=batch['seg_info'],
                token_refer_id=batch['token_refer_id'],
                refer_embedding_indices=batch['refer_embedding_indices'],
                labels=batch['labels']
            )

            # 读取原图
            img_path = batch['seg_info'][0]['file_name']
            image = cv2.imread(img_path)
            if image is None:
                print(f"  ✗ 无法读取图像: {img_path}")
                continue
            h, w = image.shape[:2]

            # 提取预测掩码
            pred_masks = outputs[0]['instances'].pred_masks.cpu().numpy()
            scores = outputs[0]['instances'].scores.cpu().numpy()
            best_idx = np.argmax(scores)
            pred_mask = pred_masks[best_idx]
            confidence = scores[best_idx]

            # 调整掩码大小
            pred_mask_resized = cv2.resize(pred_mask.astype(np.uint8), (w, h),
                                          interpolation=cv2.INTER_NEAREST)

            # 获取GT
            gt_item = gt_data[idx]
            referring_text = ' '.join([sent['sent'] for sent in gt_item['instruction']])
            gt_mask = decode_gt_mask(gt_item['anns'][0], h, w)
            iou = compute_iou(pred_mask_resized, gt_mask)

            # 生成三栏对比图: 原图 | 预测 | GT
            pred_vis = overlay_mask(image.copy(), pred_mask_resized, alpha=0.5, color=(0, 255, 0))
            pred_vis = add_text(pred_vis, f"Prediction (IoU: {iou:.3f})", (10, 30))

            gt_vis = overlay_mask(image.copy(), gt_mask, alpha=0.5, color=(0, 0, 255))
            gt_vis = add_text(gt_vis, "Ground Truth", (10, 30))

            # 横向拼接
            comparison = np.hstack([image, pred_vis, gt_vis])

            # 添加指代表达式
            text = f"Query: {referring_text[:100]}"
            comparison = add_text(comparison, text, (10, h-20), font_scale=0.7)

            # 保存
            save_path = output_dir / f"result_{idx+1}.jpg"
            cv2.imwrite(str(save_path), comparison)

            print(f"  ✓ IoU: {iou:.3f} | 置信度: {confidence:.3f}")
            print(f"  ✓ 保存至: {save_path}")
            print(f"  ✓ 指代: {referring_text[:60]}...\n")

    print("="*80)
    print("✅ 可视化完成！")
    print(f"📁 结果保存在: {args.output_dir}")
    print(f"   - result_1.jpg")
    print(f"   - result_2.jpg")
    print(f"   - result_3.jpg")
    print("="*80)


if __name__ == "__main__":
    main()
