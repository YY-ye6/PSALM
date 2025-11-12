#!/usr/bin/env python3
"""
PSALM 测试集样本可视化脚本
从 RefCOCO、RefCOCO+、RefCOCOg 测试集中各取一张图像进行可视化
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
        default="./checkpoint/PSALM_refcoco/checkpoint-70000",
        metadata={"help": "模型checkpoint路径"}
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


def add_text(image, text, position=(10, 30), font_scale=0.8, color=(255, 255, 255), thickness=2):
    """添加带黑色背景的文本"""
    # 自动换行处理长文本
    max_width = image.shape[1] - 20
    words = text.split(' ')
    lines = []
    current_line = []

    for word in words:
        test_line = ' '.join(current_line + [word])
        text_size = cv2.getTextSize(test_line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
        if text_size[0] <= max_width:
            current_line.append(word)
        else:
            if current_line:
                lines.append(' '.join(current_line))
                current_line = [word]
            else:
                lines.append(word)
    if current_line:
        lines.append(' '.join(current_line))

    # 绘制每一行
    y_offset = position[1]
    for line in lines:
        text_size = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
        cv2.rectangle(image,
                     (position[0]-5, y_offset-text_size[1]-5),
                     (position[0]+text_size[0]+5, y_offset+5),
                     (0, 0, 0), -1)
        cv2.putText(image, line, (position[0], y_offset), cv2.FONT_HERSHEY_SIMPLEX,
                   font_scale, color, thickness, cv2.LINE_AA)
        y_offset += text_size[1] + 10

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


def visualize_single_sample(model, tokenizer, args, dataset_name, json_path, sample_idx=0):
    """可视化单个样本"""
    print(f"\n{'='*80}")
    print(f"处理数据集: {dataset_name}")
    print(f"JSON路径: {json_path}")
    print(f"样本索引: {sample_idx}")
    print('='*80)

    # 准备数据
    args.refcoco_image_folder = args.image_folder
    conversation_lib.default_conversation = conversation_lib.conv_templates[args.version]

    dataset = RefCOCO_dataset(json_path, tokenizer, args)
    collator = DataCollatorForCOCODatasetV2(tokenizer)
    dataloader = DataLoader(dataset, batch_size=1, collate_fn=collator)

    # 加载GT数据
    with open(json_path, 'r') as f:
        gt_data = json.load(f)

    print(f"数据集总样本数: {len(gt_data)}")

    # 获取指定样本
    with torch.no_grad():
        for idx, batch in enumerate(dataloader):
            if idx != sample_idx:
                continue

            print(f"正在推理...")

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
                print(f"✗ 无法读取图像: {img_path}")
                return None

            h, w = image.shape[:2]
            print(f"图像尺寸: {w}x{h}")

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

            print(f"指代表达式: {referring_text}")
            print(f"IoU: {iou:.4f}")
            print(f"置信度: {confidence:.4f}")

            # 生成三栏对比图: 原图 | 预测 | GT
            original_vis = image.copy()
            original_vis = add_text(original_vis, "Original Image", (10, 30))

            pred_vis = overlay_mask(image.copy(), pred_mask_resized, alpha=0.5, color=(0, 255, 0))
            pred_vis = add_text(pred_vis, f"Prediction (Conf: {confidence:.3f})", (10, 30))

            gt_vis = overlay_mask(image.copy(), gt_mask, alpha=0.5, color=(0, 0, 255))
            gt_vis = add_text(gt_vis, "Ground Truth", (10, 30))

            # 横向拼接
            comparison = np.hstack([original_vis, pred_vis, gt_vis])

            # 添加标题信息
            title_height = 80
            title_img = np.zeros((title_height, comparison.shape[1], 3), dtype=np.uint8)
            title_img = add_text(title_img, f"Dataset: {dataset_name}", (10, 25), font_scale=0.9)
            title_img = add_text(title_img, f"Query: {referring_text[:120]}", (10, 55), font_scale=0.7)

            # 添加底部IoU信息
            footer_height = 40
            footer_img = np.zeros((footer_height, comparison.shape[1], 3), dtype=np.uint8)
            footer_img = add_text(footer_img, f"IoU: {iou:.4f} | Confidence: {confidence:.4f}",
                                 (10, 28), font_scale=0.8, color=(0, 255, 0))

            # 垂直拼接
            final_img = np.vstack([title_img, comparison, footer_img])

            print("✓ 可视化生成完成")
            return final_img, dataset_name, iou

    return None


def main():
    parser = transformers.HfArgumentParser(VisArgs)
    args = parser.parse_args_into_dataclasses()[0]

    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "="*80)
    print("PSALM 测试集样本可视化工具")
    print("="*80)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"输出目录: {args.output_dir}")
    print(f"任务: 从3个测试集各生成1张可视化图像")
    print("="*80)

    # 加载模型（只加载一次）
    print("\n正在加载模型...")
    disable_torch_init()
    tokenizer, model, image_processor, _ = load_pretrained_model(
        args.checkpoint, None, "psalm",
        model_args=args, mask_config=args.mask_config, device='cuda'
    )
    model.to(device='cuda', dtype=torch.float).eval()
    args.image_processor = image_processor
    args.is_multimodal = True
    print("✓ 模型加载完成")

    # 定义测试集
    test_datasets = [
        {
            'name': 'refcoco_testA',
            'json_path': './datasets/PSALM_data/refcoco/refcoco_testA.json',
            'sample_idx': 0
        },
        {
            'name': 'refcoco+_testA',
            'json_path': './datasets/PSALM_data/refcoco+/refcoco+_testA.json',
            'sample_idx': 0
        },
        {
            'name': 'refcocog_test',
            'json_path': './datasets/PSALM_data/refcocog/refcocog_test.json',
            'sample_idx': 0
        }
    ]

    # 处理每个数据集
    results = []
    for dataset_config in test_datasets:
        result = visualize_single_sample(
            model, tokenizer, args,
            dataset_config['name'],
            dataset_config['json_path'],
            dataset_config['sample_idx']
        )

        if result is not None:
            final_img, dataset_name, iou = result

            # 保存图像
            checkpoint_name = Path(args.checkpoint).name
            output_filename = f"{dataset_name}_{checkpoint_name}_sample_{dataset_config['sample_idx']}.jpg"
            output_path = output_dir / output_filename
            cv2.imwrite(str(output_path), final_img)

            results.append({
                'dataset': dataset_name,
                'iou': iou,
                'path': output_path
            })

            print(f"✓ 已保存: {output_path}")
        else:
            print(f"✗ 处理失败: {dataset_config['name']}")

    # 打印总结
    print("\n" + "="*80)
    print("可视化完成总结")
    print("="*80)
    for result in results:
        print(f"✓ {result['dataset']:<20} IoU: {result['iou']:.4f}  →  {result['path'].name}")
    print("="*80)
    print(f"\n所有结果已保存到: {output_dir}")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
