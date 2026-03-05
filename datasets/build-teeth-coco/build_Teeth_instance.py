"""
牙齿实例分割数据集转换脚本
功能：将牙齿COCO格式转换为PSALM实例分割格式
输出：每个图像与指令配对，包含所有牙齿的标注信息
"""

import json
import os
import argparse
from pycocotools.coco import COCO
from tqdm import tqdm


def convert_teeth_to_instance_format(coco, split, instruction):
    """
    将牙齿COCO格式转换为PSALM实例分割格式

    参数:
        coco: COCO对象，已加载牙齿标注文件
        split: str, 数据集划分 ('train', 'val', 'test')
        instruction: str, 分割指令文本

    返回:
        custom_dataset: list, PSALM格式的数据列表
    """
    # 牙齿类别ID范围（Universal编号系统1-32）
    TEETH_CATEGORY_IDS = list(range(1, 33))

    custom_dataset = []
    new_img_id = 0

    # 遍历COCO数据集中的每一张图像
    for img_id in tqdm(coco.imgs, desc=f'Converting {split}'):
        # 获取图像的基本信息
        img_info = coco.imgs[img_id]

        # 获取当前图像中所有牙齿的标注
        ann_ids = coco.getAnnIds(imgIds=img_id, catIds=TEETH_CATEGORY_IDS)
        anns = coco.loadAnns(ann_ids)

        # 构建mask_classes和mask_classes_id列表
        mask_classes = []
        mask_classes_id = []

        for ann in anns:
            category_id = ann['category_id']
            # category_id直接对应牙号1-32
            class_name = f'tooth{category_id}'
            mask_classes.append(class_name)
            # 使用列表格式以兼容现有代码
            mask_classes_id.append([category_id])

        # 创建PSALM格式条目
        custom_dataset.append({
            'image': img_info['file_name'],
            'image_info': img_info,
            'instruction': instruction,
            'new_img_id': new_img_id,
            'anns': anns,
            'mask_classes': mask_classes,
            'mask_classes_id': mask_classes_id
        })

        new_img_id += 1

    return custom_dataset


def save_dataset(dataset, output_path):
    """
    保存转换后的数据集到JSON文��

    参数:
        dataset: list, PSALM格式的数据列表
        output_path: str, 输出文件路径
    """
    with open(output_path, 'w') as f:
        json.dump(dataset, f, indent=2)
    print(f'Dataset saved to {output_path}, total samples: {len(dataset)}')


def main():
    parser = argparse.ArgumentParser(
        description='Convert Teeth COCO format to PSALM instance segmentation format'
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
        '--instruction',
        type=str,
        default='Please segment all teeth in this image',
        help='Instruction text for the task'
    )

    args = parser.parse_args()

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
        output_file = os.path.join(args.output_dir, f'instance_{split}_psalm.json')

        # 加载COCO数据
        coco = COCO(coco_path)
        print(f'Loaded {len(coco.imgs)} images, {len(coco.anns)} annotations')

        # 转换
        custom_dataset = convert_teeth_to_instance_format(coco, split, args.instruction)

        # 保存
        save_dataset(custom_dataset, output_file)
        print(f'Max new_img_id: {custom_dataset[-1]["new_img_id"] if custom_dataset else 0}')

    print('\n' + '='*50)
    print('Conversion completed!')


if __name__ == '__main__':
    main()
