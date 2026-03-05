"""
生成多目标牙齿 RefCOCO 数据集
支持同时标注多颗牙齿，用于训练能够处理 "tooth41 and tooth43" 这类查询的模型

使用方法:
    python datasets/build_TeethRefCOCO_Multi.py

输出:
    datasets/teeth_refcoco_multi/
    ├── teeth_refcoco_multi_train.json
    ├── teeth_refcoco_multi_val.json
    └── teeth_refcoco_multi_test.json
"""

import json
import os
import random
from pathlib import Path
from itertools import combinations
from tqdm import tqdm

# ============ 配置 ============
SOURCE_COCO_PATH = '/data/liuziye/tooth_datasets/2D/teeth-x-ray/COCO/annotations'
OUTPUT_DIR = 'datasets/teeth_refcoco_multi'

# 多目标组合策略
MAX_TARGETS_PER_SAMPLE = 4  # 最多同时标注几颗牙齿
MIN_TARGETS_PER_SAMPLE = 1  # 最少1颗（保留单目标样本）

# 数据增强比例
SINGLE_TARGET_RATIO = 0.5   # 50% 单目标样本
DUAL_TARGET_RATIO = 0.3     # 30% 双目标样本
MULTI_TARGET_RATIO = 0.2    # 20% 多目标样本（3-4颗）


# ============ FDI 描述映射 ============
FDI_TOOTH_DESCRIPTIONS = {
    11: "upper right central incisor", 12: "upper right lateral incisor",
    13: "upper right canine", 14: "upper right first premolar",
    15: "upper right second premolar", 16: "upper right first molar",
    17: "upper right second molar", 18: "upper right third molar",
    21: "upper left central incisor", 22: "upper left lateral incisor",
    23: "upper left canine", 24: "upper left first premolar",
    25: "upper left second premolar", 26: "upper left first molar",
    27: "upper left second molar", 28: "upper left third molar",
    31: "lower left central incisor", 32: "lower left lateral incisor",
    33: "lower left canine", 34: "lower left first premolar",
    35: "lower left second premolar", 36: "lower left first molar",
    37: "lower left second molar", 38: "lower left third molar",
    41: "lower right central incisor", 42: "lower right lateral incisor",
    43: "lower right canine", 44: "lower right first premolar",
    45: "lower right second premolar", 46: "lower right first molar",
    47: "lower right second molar", 48: "lower right third molar",
}

QUADRANT_ABBR = {
    1: "UR", 2: "UL", 3: "LL", 4: "LR"
}


def generate_multi_target_descriptions(tooth_ids):
    """
    为多个牙齿生成自然语言描述

    Args:
        tooth_ids: 牙齿 FDI 编号列表，如 [13, 16]

    Returns:
        descriptions: 描述列表
    """
    descriptions = []

    # 1. 基本格式: "tooth13 and tooth16"
    basic = " and ".join([f"tooth{tid}" for tid in tooth_ids])
    descriptions.append(basic)

    # 2. 带空格: "tooth 13 and tooth 16"
    spaced = " and ".join([f"tooth {tid}" for tid in tooth_ids])
    descriptions.append(spaced)

    # 3. 纯编号: "13 and 16"
    numbers = " and ".join([str(tid) for tid in tooth_ids])
    descriptions.append(numbers)

    # 4. 完整自然语言描述（仅标准 FDI）
    if all(tid in FDI_TOOTH_DESCRIPTIONS for tid in tooth_ids):
        full_desc = " and ".join([FDI_TOOTH_DESCRIPTIONS[tid] for tid in tooth_ids])
        descriptions.append(full_desc)

        # 5. 缩写版本
        abbr_parts = []
        for tid in tooth_ids:
            quadrant = tid // 10
            position = tid % 10
            tooth_type = FDI_TOOTH_DESCRIPTIONS[tid].split()[-2:]  # "first molar"
            abbr_parts.append(f"{QUADRANT_ABBR[quadrant]} {' '.join(tooth_type)}")
        abbr_desc = " and ".join(abbr_parts)
        descriptions.append(abbr_desc)

    return descriptions


def create_multi_target_sample(image_data, selected_anns, image_id):
    """
    创建多目标样本

    Args:
        image_data: 图像信息
        selected_anns: 选中的标注列表
        image_id: 新的图像ID

    Returns:
        RefCOCO 格式的样本
    """
    tooth_ids = sorted([ann['category_id'] for ann in selected_anns])
    descriptions = generate_multi_target_descriptions(tooth_ids)

    # 构建 instruction
    instructions = []
    for idx, desc in enumerate(descriptions):
        instructions.append({
            "sent": desc,
            "sent_id": idx,
            "raw": desc.upper(),
            "tokens": desc.split()
        })

    sample = {
        "image": image_data['file_name'],
        "image_info": {
            "id": image_id,
            "file_name": image_data['file_name'],
            "height": image_data['height'],
            "width": image_data['width']
        },
        "instruction": instructions,
        "anns": selected_anns,
        "new_img_id": image_id,
        "target_count": len(selected_anns)  # 新增字段
    }

    return sample


def load_coco_annotations(split):
    """加载 COCO 格式标注"""
    anno_file = os.path.join(SOURCE_COCO_PATH, f'instances_{split}.json')
    with open(anno_file, 'r') as f:
        coco_data = json.load(f)

    # 构建图像ID到标注的映射
    image_to_anns = {}
    for ann in coco_data['annotations']:
        img_id = ann['image_id']
        if img_id not in image_to_anns:
            image_to_anns[img_id] = []
        image_to_anns[img_id].append(ann)

    # 构建图像ID到图像信息的映射
    images_dict = {img['id']: img for img in coco_data['images']}

    return images_dict, image_to_anns


def generate_multi_target_dataset(split):
    """
    生成多目标数据集

    Args:
        split: 'train', 'val', or 'test'

    Returns:
        samples: RefCOCO 格式样本列表
    """
    print(f"\n{'='*80}")
    print(f"生成 {split} 集多目标数据...")
    print(f"{'='*80}")

    images_dict, image_to_anns = load_coco_annotations(split)
    samples = []
    new_img_id = 0

    for img_id, image_data in tqdm(images_dict.items(), desc=f"Processing {split}"):
        anns = image_to_anns.get(img_id, [])
        if len(anns) == 0:
            continue

        # 策略：为每张图像生成多个样本（不同的牙齿组合）
        num_teeth = len(anns)

        # 1. 单目标样本（50%）
        num_single = int(num_teeth * SINGLE_TARGET_RATIO)
        for ann in random.sample(anns, min(num_single, num_teeth)):
            sample = create_multi_target_sample(image_data, [ann], new_img_id)
            samples.append(sample)
            new_img_id += 1

        # 2. 双目标样本（30%）
        if num_teeth >= 2:
            num_dual = max(1, int(num_teeth * DUAL_TARGET_RATIO))
            dual_combos = list(combinations(anns, 2))
            for combo in random.sample(dual_combos, min(num_dual, len(dual_combos))):
                sample = create_multi_target_sample(image_data, list(combo), new_img_id)
                samples.append(sample)
                new_img_id += 1

        # 3. 多目标样本（20%，3-4颗）
        if num_teeth >= 3:
            num_multi = max(1, int(num_teeth * MULTI_TARGET_RATIO / 2))
            for target_count in [3, 4]:
                if num_teeth >= target_count:
                    multi_combos = list(combinations(anns, target_count))
                    for combo in random.sample(multi_combos, min(num_multi, len(multi_combos))):
                        sample = create_multi_target_sample(image_data, list(combo), new_img_id)
                        samples.append(sample)
                        new_img_id += 1

    print(f"✅ {split} 集生成完成: {len(samples)} 个样本")
    return samples


def main():
    """主函数"""
    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("\n" + "="*80)
    print("🦷 生成多目标牙齿 RefCOCO 数据集")
    print("="*80)
    print(f"源数据: {SOURCE_COCO_PATH}")
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"目标数量范围: {MIN_TARGETS_PER_SAMPLE}-{MAX_TARGETS_PER_SAMPLE}")
    print("="*80)

    # 生成三个数据集
    for split in ['train', 'val', 'test']:
        samples = generate_multi_target_dataset(split)

        # 保存
        output_file = os.path.join(OUTPUT_DIR, f'teeth_refcoco_multi_{split}.json')
        with open(output_file, 'w') as f:
            json.dump(samples, f, indent=2)

        print(f"💾 保存至: {output_file}")

    # 统计信息
    print("\n" + "="*80)
    print("📊 数据集统计")
    print("="*80)

    for split in ['train', 'val', 'test']:
        file_path = os.path.join(OUTPUT_DIR, f'teeth_refcoco_multi_{split}.json')
        with open(file_path, 'r') as f:
            data = json.load(f)

        target_counts = {}
        for sample in data:
            count = sample['target_count']
            target_counts[count] = target_counts.get(count, 0) + 1

        print(f"\n{split.upper()} 集:")
        print(f"  总样本数: {len(data)}")
        for count in sorted(target_counts.keys()):
            print(f"  {count} 个目标: {target_counts[count]} 样本 ({target_counts[count]/len(data)*100:.1f}%)")

    print("\n" + "="*80)
    print("✅ 所有数据集生成完成！")
    print("="*80)

    # 示例
    print("\n📝 样本示例:")
    with open(os.path.join(OUTPUT_DIR, 'teeth_refcoco_multi_val.json'), 'r') as f:
        data = json.load(f)

    for sample in data[:3]:
        print(f"\n图像: {sample['image']}")
        print(f"目标数量: {sample['target_count']}")
        print(f"牙齿编号: {[ann['category_id'] for ann in sample['anns']]}")
        print(f"文本描述:")
        for inst in sample['instruction'][:2]:
            print(f"  - {inst['sent']}")


if __name__ == "__main__":
    main()
