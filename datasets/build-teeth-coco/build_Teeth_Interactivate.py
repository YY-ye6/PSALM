"""
牙齿交互式分割数据集转换脚本
功能：将牙齿COCO格式转换为PSALM交互式分割格式
输出：为每个标注生成4种视觉提示（point/mask/box/scribble）
"""

import json
import os
import argparse
import numpy as np
from pycocotools.coco import COCO
from pycocotools.mask import encode, frPyObjects
from tqdm import tqdm
from skimage.measure import label, regionprops
from skimage.draw import line
from scipy.ndimage import gaussian_filter
import random


def calculate_iou(box1, box2):
    """计算两个边界框的交并比（IoU）"""
    xA = max(box1[1], box2[1])
    yA = max(box1[0], box2[0])
    xB = min(box1[3], box2[3])
    yB = min(box1[2], box2[2])

    interArea = max(0, xB - xA + 1) * max(0, yB - yA + 1)

    box1Area = (box1[2] - box1[0] + 1) * (box1[3] - box1[1] + 1)
    box2Area = (box2[2] - box2[0] + 1) * (box2[3] - box2[1] + 1)

    iou = interArea / float(box1Area + box2Area - interArea)
    return iou


def generate_visual_prompt(mask):
    """
    为单个mask生成4种视觉提示

    参数:
        mask: numpy.ndarray, 二值mask (H, W)

    返回:
        point_visual_prompt_mask: numpy.ndarray, 点提示mask
        mask_visual_prompt_mask: numpy.ndarray, 模糊mask提示
        box_visual_prompt_mask: numpy.ndarray, 边界框提示mask
        scribble_visual_prompt_mask: numpy.ndarray, 涂鸦提示mask
    """
    # point提示：在掩码区域随机选择一个点
    label_mask = label(mask)
    props_ = regionprops(label_mask)
    props = []
    for prop in props_:
        if prop.area > 5:
            props.append(prop)
    point_visual_prompt_mask = np.zeros_like(mask, dtype=np.uint8)

    for prop in props:
        # 在区域内随机选择一个点
        min_row, min_col, max_row, max_col = prop.bbox
        centroid = prop.centroid
        for _ in range(1000):
            radius = min(prop.bbox[2] - prop.bbox[0], prop.bbox[3] - prop.bbox[1]) * 0.5
            angle = random.uniform(0, 2 * np.pi)
            offset = (random.uniform(0, radius) * np.cos(angle), random.uniform(0, radius) * np.sin(angle))
            point = (int(centroid[0] + offset[0]), int(centroid[1] + offset[1]))
            point = (np.clip(point[0], min_row, max_row - 1), np.clip(point[1], min_col, max_col - 1))
            if mask[point[0], point[1]] > 0:
                point_visual_prompt_mask[point[0], point[1]] = 1
                break

    # mask提示：使用高斯模糊平滑原始掩码
    mask_visual_prompt_mask = gaussian_filter(mask.astype(float), sigma=2)
    mask_visual_prompt_mask = (mask_visual_prompt_mask > mask_visual_prompt_mask.mean()).astype(np.uint8)

    # box提示：生成边界框（带随机缩放）
    box_visual_prompt_mask = np.zeros_like(mask, dtype=np.uint8)

    for prop in props:
        min_row, min_col, max_row, max_col = prop.bbox
        scale_factor = random.uniform(0.9, 1.1)

        height = max_row - min_row
        width = max_col - min_col

        delta_height = height * (scale_factor - 1)
        delta_width = width * (scale_factor - 1)
        min_row = max(0, int(min_row - delta_height / 2))
        min_col = max(0, int(min_col - delta_width / 2))
        max_row = min(mask.shape[0], int(max_row + delta_height / 2))
        max_col = min(mask.shape[1], int(max_col + delta_width / 2))

        box_visual_prompt_mask[min_row:max_row, min_col:max_col] = 1

    # scribble提示：绘制随机曲线（正弦波叠加）
    scribble_visual_prompt_mask = np.zeros_like(mask, dtype=np.uint8)

    for prop in props:
        min_row, min_col, max_row, max_col = prop.bbox
        center_row, center_col = prop.centroid

        new_height = (max_row - min_row) * random.uniform(0.5, 1.2)
        new_width = (max_col - min_col) * random.uniform(0.5, 1.2)

        new_min_row = int(center_row - new_height / 2)
        new_min_col = int(center_col - new_width / 2)
        new_max_row = int(center_row + new_height / 2)
        new_max_col = int(center_col + new_width / 2)

        new_min_row, new_min_col = max(new_min_row, 0), max(new_min_col, 0)
        new_max_row, new_max_col = min(new_max_row, mask.shape[0]), min(new_max_col, mask.shape[1])

        new_box = (new_min_row, new_min_col, new_max_row, new_max_col)
        original_box = (min_row, min_col, max_row, max_col)
        flag = True

        # 确保新区域与原始区域的IoU < 0.5
        for _ in range(1000):
            if calculate_iou(new_box, original_box) < 0.5:
                new_height = (max_row - min_row) * random.uniform(0.5, 1.2)
                new_width = (max_col - min_col) * random.uniform(0.5, 1.2)

                new_min_row = int(center_row - new_height / 2)
                new_min_col = int(center_col - new_width / 2)
                new_max_row = int(center_row + new_height / 2)
                new_max_col = int(center_col + new_width / 2)

                new_min_row, new_min_col = max(new_min_row, 0), max(new_min_col, 0)
                new_max_row, new_max_col = min(new_max_row, mask.shape[0]), min(new_max_col, mask.shape[1])

                new_box = (new_min_row, new_min_col, new_max_row, new_max_col)
            else:
                flag = False
                break
        if flag:
            continue

        # 从角点开始绘制正弦波线条
        corners = [(new_min_row, new_min_col), (new_min_row, new_max_col),
                   (new_max_row, new_min_col), (new_max_row, new_max_col)]

        start_point = random.choice(corners)
        corners.remove(start_point)
        if start_point in [(new_min_row, new_min_col), (new_max_row, new_max_col)]:
            end_point = (new_max_row if start_point[0] == new_min_row else new_min_row,
                         new_max_col if start_point[1] == new_min_col else new_min_col)
        else:
            end_point = (new_max_row if start_point[0] == new_min_row else new_min_row,
                         new_min_col if start_point[1] == new_max_col else new_max_col)

        rr, cc = line(start_point[0], start_point[1], end_point[0], end_point[1])
        rr = np.array(rr, dtype=np.float32)
        cc = np.array(cc, dtype=np.float32)

        # 添加正弦波扰动
        amplitude = random.uniform(10, 20)
        frequency = random.uniform(0.2, 1)
        phase_shift = random.uniform(0, 2 * np.pi)
        sine_wave = amplitude * np.sin(2 * np.pi * frequency * np.linspace(0, 1, len(rr)) + phase_shift)
        rr += sine_wave

        rr = np.clip(rr, 0, mask.shape[0] - 1).astype(np.int32)
        cc = np.clip(cc, 0, mask.shape[1] - 1).astype(np.int32)

        scribble_visual_prompt_mask[rr, cc] = 1

    return point_visual_prompt_mask, mask_visual_prompt_mask, box_visual_prompt_mask, scribble_visual_prompt_mask


def process_annotation_with_prompts(ann, img_info, coco):
    """
    为单个标注生成视觉提示并添加到annotation中

    参数:
        ann: dict, 单个COCO标注
        img_info: dict, 图像信息
        coco: COCO对象

    返回:
        ann: dict, 添加了4种visual_prompt_mask的标注
    """
    # 1. 生成二值mask
    if isinstance(ann['segmentation'], list):
        # Polygon格式
        mask = coco.annToMask(ann)
    elif isinstance(ann['segmentation'], dict):
        # RLE格式
        mask = coco.annToMask(ann)
    else:
        raise ValueError(f"Unknown segmentation format: {type(ann['segmentation'])}")

    # 2. 生成4种视觉提示
    point_mask, blur_mask, box_mask, scribble_mask = generate_visual_prompt(mask)

    # 3. 编码为RLE格式
    point_rle = encode(np.asfortranarray(point_mask))
    blur_rle = encode(np.asfortranarray(blur_mask))
    box_rle = encode(np.asfortranarray(box_mask))
    scribble_rle = encode(np.asfortranarray(scribble_mask))

    # 4. 添加到annotation（使用字典格式以兼容JSON序列化）
    ann['point_visual_prompt_mask'] = {
        'counts': point_rle['counts'].decode('ascii'),
        'size': point_rle['size']
    }
    ann['mask_visual_prompt_mask'] = {
        'counts': blur_rle['counts'].decode('ascii'),
        'size': blur_rle['size']
    }
    ann['box_visual_prompt_mask'] = {
        'counts': box_rle['counts'].decode('ascii'),
        'size': box_rle['size']
    }
    ann['scribble_visual_prompt_mask'] = {
        'counts': scribble_rle['counts'].decode('ascii'),
        'size': scribble_rle['size']
    }

    return ann


def convert_teeth_to_interactive_format(coco, split):
    """
    将牙齿COCO格式转换为PSALM交互式分割格式

    参数:
        coco: COCO对象
        split: str, 数据集划分

    返回:
        custom_dataset: list, PSALM交互式格式数据列表
    """
    custom_dataset = []
    new_img_id = 0

    for img_id in tqdm(coco.imgs, desc=f'Converting {split}'):
        img_info = coco.imgs[img_id]
        ann_ids = coco.getAnnIds(imgIds=img_id)
        anns = coco.loadAnns(ann_ids)

        # 交互式分割需要标注，跳过无标注图像
        if len(anns) == 0:
            print(f'\nWarning: No annotations for image {img_id}, skipping...')
            continue

        # 为每个标注生成视觉提示
        for ann in anns:
            ann = process_annotation_with_prompts(ann, img_info, coco)

        # 创建交互式格式条目（注意：没有instruction字段）
        custom_dataset.append({
            'image': img_info['file_name'],
            'image_info': img_info,
            'new_img_id': new_img_id,
            'anns': anns
        })

        new_img_id += 1

    return custom_dataset


def save_dataset(dataset, output_path):
    """
    保存转换后的数据集到JSON文件

    参数:
        dataset: list, PSALM格式的数据列表
        output_path: str, 输出文件路径
    """
    with open(output_path, 'w') as f:
        json.dump(dataset, f, indent=2)
    print(f'Dataset saved to {output_path}, total samples: {len(dataset)}')


def main():
    parser = argparse.ArgumentParser(
        description='Convert Teeth COCO format to PSALM interactive segmentation format'
    )
    parser.add_argument(
        '--data_root',
        type=str,
        default='/data/liuziye/tooth_datasets/2D/teeth-x-ray/teeth_coco',
        help='Root directory of teeth COCO dataset'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='datasets/teeth',
        help='Output directory for PSALM format files'
    )
    parser.add_argument(
        '--splits',
        type=str,
        default='train,val,test',
        help='Dataset splits to process (comma-separated)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for visual prompt generation'
    )

    args = parser.parse_args()

    # 设置随机种子（用于视觉提示生成）
    random.seed(args.seed)
    np.random.seed(args.seed)

    # 处理splits
    splits = args.splits.split(',')

    # 确保输出目录存在
    os.makedirs(args.output_dir, exist_ok=True)

    # 遍历每个split
    for split in splits:
        split = split.strip()
        print(f'\n{"="*50}')
        print(f'Processing {split} split...')
        print(f'{"="*50}')

        # 输入路径
        coco_path = os.path.join(args.data_root, f'annotations/{split}.json')
        if not os.path.exists(coco_path):
            print(f'Warning: {coco_path} not found, skipping...')
            continue

        # 输出路径
        output_file = os.path.join(args.output_dir, f'interactive_{split}_psalm.json')

        # 加载COCO数据
        coco = COCO(coco_path)
        print(f'Loaded {len(coco.imgs)} images, {len(coco.anns)} annotations')

        # 转换
        custom_dataset = convert_teeth_to_interactive_format(coco, split)

        # 保存
        save_dataset(custom_dataset, output_file)
        print(f'Max new_img_id: {custom_dataset[-1]["new_img_id"] if custom_dataset else 0}')

    print('\n' + '='*50)
    print('Conversion completed!')


if __name__ == '__main__':
    main()
