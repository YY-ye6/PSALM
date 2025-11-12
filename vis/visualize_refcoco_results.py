#!/usr/bin/env python3
"""
PSALM RefCOCO 训练结果可视化脚本
用于快速验证指代表达式分割的训练效果

使用方法:
    python visualize_refcoco_results.py \
        --checkpoint ./checkpoint/PSALM_refcoco/checkpoint-50000 \
        --num_samples 50
"""

import cv2
import numpy as np
import torch
import json
import os
from pathlib import Path
from tqdm import tqdm
from dataclasses import dataclass, field
from typing import Optional, List
import transformers
from PIL import Image
import argparse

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
        metadata={"help": "Path to model checkpoint"}
    )
    json_path: str = field(
        default="./datasets/PSALM_data/refcoco/refcoco_val.json",
        metadata={"help": "Path to RefCOCO validation JSON"}
    )
    image_folder: str = field(
        default="./datasets/coco/train2017",
        metadata={"help": "Path to COCO images folder"}
    )
    mask_config: str = field(
        default="./psalm/mask_config/maskformer2_swin_base_384_bs16_50ep.yaml",
        metadata={"help": "Path to mask decoder config"}
    )
    output_dir: str = field(
        default="./visualizations",
        metadata={"help": "Output directory for visualizations"}
    )
    num_samples: int = field(
        default=50,
        metadata={"help": "Number of samples to visualize"}
    )
    modes: str = field(
        default="overlay,contour,comparison",
        metadata={"help": "Visualization modes (comma-separated): overlay,mask,contour,comparison"}
    )
    show_text: bool = field(
        default=True,
        metadata={"help": "Show referring expression and confidence score on images"}
    )
    alpha: float = field(
        default=0.5,
        metadata={"help": "Transparency for mask overlay (0.0-1.0)"}
    )
    mask_color: str = field(
        default="0,255,0",
        metadata={"help": "Mask color in BGR format (e.g., '0,255,0' for green)"}
    )
    contour_color: str = field(
        default="0,0,255",
        metadata={"help": "Contour color in BGR format (e.g., '0,0,255' for red)"}
    )
    version: str = field(default="llava_phi")
    seg_task: str = field(default="referring")
    show_gt: bool = field(
        default=True,
        metadata={"help": "Show ground truth mask in comparison mode"}
    )
    confidence_threshold: float = field(
        default=0.0,
        metadata={"help": "Minimum confidence threshold for visualization"}
    )


class RefCOCOVisualizer:
    def __init__(self, args):
        self.args = args
        self.mask_color = tuple(map(int, args.mask_color.split(',')))
        self.contour_color = tuple(map(int, args.contour_color.split(',')))
        self.modes = args.modes.split(',')

        # 创建输出目录
        self.output_dir = Path(args.output_dir) / Path(args.checkpoint).name
        for mode in self.modes:
            (self.output_dir / mode).mkdir(parents=True, exist_ok=True)

        # 加载模型
        print("Loading model from:", args.checkpoint)
        disable_torch_init()

        self.tokenizer, self.model, self.image_processor, _ = load_pretrained_model(
            args.checkpoint,
            None,
            "psalm",
            model_args=args,
            mask_config=args.mask_config,
            device='cuda'
        )

        self.model.cuda().eval()
        print("Model loaded successfully!")

        # 准备数据集
        args.refcoco_image_folder = args.image_folder
        args.image_processor = self.image_processor
        args.is_multimodal = True
        conversation_lib.default_conversation = conversation_lib.conv_templates[args.version]

        self.dataset = RefCOCO_dataset(args.json_path, self.tokenizer, args)
        self.collator = DataCollatorForCOCODatasetV2(self.tokenizer)
        self.dataloader = DataLoader(
            self.dataset,
            batch_size=1,
            collate_fn=self.collator,
            num_workers=0
        )

        # 加载原始JSON数据用于获取GT和文本
        with open(args.json_path, 'r') as f:
            self.gt_data = json.load(f)

        # 统计信息
        self.iou_list = []

    def overlay_mask(self, image, mask, alpha=0.5, color=None):
        """在图像上叠加半透明掩码"""
        if color is None:
            color = self.mask_color
        overlay = image.copy()
        mask_bool = mask.astype(bool)
        overlay[mask_bool] = color
        return cv2.addWeighted(image, 1-alpha, overlay, alpha, 0)

    def draw_contour(self, image, mask, color=None, thickness=3):
        """绘制掩码轮廓"""
        if color is None:
            color = self.contour_color
        result = image.copy()
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(result, contours, -1, color, thickness)
        return result

    def add_text(self, image, text, position=(10, 30), font_scale=0.8, color=(255, 255, 255), thickness=2):
        """在图像上添加文本"""
        # 添加黑色背景使文字更清晰
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
        cv2.rectangle(image,
                     (position[0]-5, position[1]-text_size[1]-5),
                     (position[0]+text_size[0]+5, position[1]+5),
                     (0, 0, 0), -1)
        cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX,
                   font_scale, color, thickness, cv2.LINE_AA)
        return image

    def create_comparison(self, image, pred_mask, gt_mask=None, text="", score=0.0):
        """创建对比图: 原图 | 预测 | GT"""
        h, w = image.shape[:2]

        # 预测结果
        pred_vis = self.overlay_mask(image.copy(), pred_mask, self.args.alpha)
        if self.args.show_text:
            pred_vis = self.add_text(pred_vis, f"Pred (IoU: {score:.3f})", (10, 30))

        if gt_mask is not None and self.args.show_gt:
            # GT结果
            gt_vis = self.overlay_mask(image.copy(), gt_mask, self.args.alpha, color=(255, 0, 0))
            gt_vis = self.add_text(gt_vis, "Ground Truth", (10, 30))

            # 拼接: 原图 | 预测 | GT
            comparison = np.hstack([image, pred_vis, gt_vis])
        else:
            # 拼接: 原图 | 预测
            comparison = np.hstack([image, pred_vis])

        # 添加指代表达式到顶部
        if self.args.show_text and text:
            comparison = self.add_text(comparison, text, (10, h - 20), font_scale=0.7)

        return comparison

    def decode_gt_mask(self, annotation, h, w):
        """解码GT掩码"""
        if isinstance(annotation['segmentation'], list):
            # Polygon格式
            segm = np.zeros((h, w), dtype=np.uint8)
            for poly in annotation['segmentation']:
                poly = np.array(poly, dtype=np.int32).reshape(-1, 2)
                cv2.fillPoly(segm, [poly], 1)
            return segm
        else:
            # RLE格式
            if isinstance(annotation['segmentation']['counts'], list):
                rle = mask_utils.frPyObjects(
                    annotation['segmentation'],
                    *annotation['segmentation']['size']
                )
                segm = mask_utils.decode(rle)
            else:
                segm = mask_utils.decode(annotation['segmentation'])
            return segm.astype(np.uint8)

    def compute_iou(self, pred_mask, gt_mask):
        """计算IoU"""
        intersection = np.logical_and(pred_mask, gt_mask).sum()
        union = np.logical_or(pred_mask, gt_mask).sum()
        if union == 0:
            return 1.0 if intersection == 0 else 0.0
        return intersection / union

    def visualize(self):
        """主可视化循环"""
        print(f"\nStarting visualization for {min(self.args.num_samples, len(self.dataloader))} samples...")
        print(f"Output directory: {self.output_dir}")
        print(f"Visualization modes: {', '.join(self.modes)}")
        print("-" * 80)

        with torch.no_grad():
            for idx, batch in tqdm(enumerate(self.dataloader),
                                  total=min(self.args.num_samples, len(self.dataloader)),
                                  desc="Visualizing"):
                if idx >= self.args.num_samples:
                    break

                # 准备输入
                batch = {k: v.cuda() if torch.is_tensor(v) else v for k, v in batch.items()}
                batch['token_refer_id'] = [ids.cuda() for ids in batch['token_refer_id']]

                # 推理
                outputs = self.model.eval_seg(
                    input_ids=batch['input_ids'],
                    attention_mask=batch['attention_mask'],
                    images=batch['images'].float(),
                    seg_info=batch['seg_info'],
                    token_refer_id=batch['token_refer_id'],
                    refer_embedding_indices=batch['refer_embedding_indices'],
                    labels=batch['labels']
                )

                # 读取原始图像
                img_path = batch['seg_info'][0]['file_name']
                image = cv2.imread(img_path)
                if image is None:
                    print(f"Warning: Could not read image {img_path}")
                    continue

                h, w = image.shape[:2]

                # 提取预测掩码（选择得分最高的）
                pred_masks = outputs[0]['instances'].pred_masks.cpu().numpy()
                scores = outputs[0]['instances'].scores.cpu().numpy()

                # 过滤低置信度预测
                valid_indices = scores >= self.args.confidence_threshold
                if not valid_indices.any():
                    print(f"Warning: No predictions above threshold for sample {idx}")
                    continue

                best_idx = np.argmax(scores)
                pred_mask = pred_masks[best_idx]
                confidence = scores[best_idx]

                # 调整掩码尺寸到原图
                pred_mask_resized = cv2.resize(
                    pred_mask.astype(np.uint8),
                    (w, h),
                    interpolation=cv2.INTER_NEAREST
                )

                # 获取GT掩码和文本
                gt_item = self.gt_data[idx]
                gt_annotations = gt_item['anns']
                referring_text = ' '.join([sent['sent'] for sent in gt_item['instruction']])

                # 解码GT掩码
                gt_mask = None
                if gt_annotations:
                    gt_mask = self.decode_gt_mask(gt_annotations[0], h, w)
                    iou = self.compute_iou(pred_mask_resized, gt_mask)
                    self.iou_list.append(iou)
                else:
                    iou = 0.0

                # 生成各种可视化
                save_name = f"{idx:05d}"

                if 'overlay' in self.modes:
                    overlay_img = self.overlay_mask(image.copy(), pred_mask_resized, self.args.alpha)
                    if self.args.show_text:
                        text_line1 = f"Score: {confidence:.3f}, IoU: {iou:.3f}"
                        text_line2 = referring_text[:80] + "..." if len(referring_text) > 80 else referring_text
                        overlay_img = self.add_text(overlay_img, text_line1, (10, 30))
                        overlay_img = self.add_text(overlay_img, text_line2, (10, h - 20), font_scale=0.6)
                    cv2.imwrite(str(self.output_dir / 'overlay' / f'{save_name}.jpg'), overlay_img)

                if 'mask' in self.modes:
                    mask_img = pred_mask_resized * 255
                    cv2.imwrite(str(self.output_dir / 'mask' / f'{save_name}.png'), mask_img)

                if 'contour' in self.modes:
                    contour_img = self.draw_contour(image.copy(), pred_mask_resized)
                    if self.args.show_text:
                        text_line = f"IoU: {iou:.3f} | {referring_text[:60]}"
                        contour_img = self.add_text(contour_img, text_line, (10, 30))
                    cv2.imwrite(str(self.output_dir / 'contour' / f'{save_name}.jpg'), contour_img)

                if 'comparison' in self.modes:
                    comparison_img = self.create_comparison(
                        image.copy(), pred_mask_resized, gt_mask, referring_text, iou
                    )
                    cv2.imwrite(str(self.output_dir / 'comparison' / f'{save_name}.jpg'), comparison_img)

        # 保存统计信息
        self.save_metrics()
        print("\n" + "=" * 80)
        print("Visualization completed successfully!")
        print(f"Results saved to: {self.output_dir}")
        self.print_summary()

    def save_metrics(self):
        """保存评估指标"""
        metrics_file = self.output_dir / "metrics.txt"
        with open(metrics_file, 'w') as f:
            f.write("RefCOCO Visualization Metrics\n")
            f.write("=" * 50 + "\n")
            f.write(f"Checkpoint: {self.args.checkpoint}\n")
            f.write(f"Dataset: {self.args.json_path}\n")
            f.write(f"Number of samples: {len(self.iou_list)}\n")
            f.write("\n")

            if self.iou_list:
                mean_iou = np.mean(self.iou_list)
                median_iou = np.median(self.iou_list)
                std_iou = np.std(self.iou_list)

                f.write(f"Mean IoU: {mean_iou:.4f}\n")
                f.write(f"Median IoU: {median_iou:.4f}\n")
                f.write(f"Std IoU: {std_iou:.4f}\n")
                f.write(f"Min IoU: {min(self.iou_list):.4f}\n")
                f.write(f"Max IoU: {max(self.iou_list):.4f}\n")

                # IoU分布
                f.write("\nIoU Distribution:\n")
                thresholds = [0.5, 0.6, 0.7, 0.8, 0.9]
                for thresh in thresholds:
                    count = sum(iou >= thresh for iou in self.iou_list)
                    percentage = 100 * count / len(self.iou_list)
                    f.write(f"  IoU >= {thresh:.1f}: {count}/{len(self.iou_list)} ({percentage:.1f}%)\n")

    def print_summary(self):
        """打印统计摘要"""
        if self.iou_list:
            print(f"\nMetrics Summary:")
            print(f"  Mean IoU: {np.mean(self.iou_list):.4f}")
            print(f"  Median IoU: {np.median(self.iou_list):.4f}")
            print(f"  IoU@0.5: {100 * sum(iou >= 0.5 for iou in self.iou_list) / len(self.iou_list):.1f}%")
            print(f"  IoU@0.7: {100 * sum(iou >= 0.7 for iou in self.iou_list) / len(self.iou_list):.1f}%")
        print(f"\nDetailed metrics saved to: {self.output_dir / 'metrics.txt'}")


def main():
    parser = transformers.HfArgumentParser(VisArgs)
    args = parser.parse_args_into_dataclasses()[0]

    # 显示配置
    print("\n" + "=" * 80)
    print("PSALM RefCOCO Visualization Tool")
    print("=" * 80)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Dataset: {args.json_path}")
    print(f"Samples: {args.num_samples}")
    print(f"Output: {args.output_dir}")
    print("=" * 80 + "\n")

    visualizer = RefCOCOVisualizer(args)
    visualizer.visualize()


if __name__ == "__main__":
    main()
