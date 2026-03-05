"""
将 teeth-x-ray COCO 格式数据集转换为 RefCOCO 风格（单目标 / single-target）。
用于训练引用表达式分割模型（Referring Expression Segmentation）。

更新（2026）
----------
适配新数据集目录：`/data/liuziye/tooth_datasets/2D/teeth-x-ray/teeth_coco`
其特点（见 teeth_coco/README.md）：
  - annotations/{train,val,test}.json 为 COCO instance segmentation 标注
  - category_id 直接为 Universal 牙号 1..32
  - images 的 file_name 为纯文件名（如 564.jpg），但图片实际在 train/val/test 子目录

因此本脚本在输出 RefCOCO 风格样本时，会把 file_name 写成：
  - train/564.jpg、val/xxx.jpg、test/yyy.jpg
从而让训练侧只需设置：
  --refcoco_image_folder /data/liuziye/tooth_datasets/2D/teeth-x-ray/teeth_coco
即可正确拼出图片路径。

注意
----
本脚本只负责生成 RefCOCO 风格 JSON（每个 ann -> 一个样本）。
如果训练侧仍使用 COCO80 类别映射，且你的 category_id 是 1..32，可能会因缺失类 id 报错；
请配合训练侧开启“从 teeth_coco 的 categories 读取 32 类映射”的逻辑（方案 B）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# 兼容以脚本方式运行：`python datasets/xxx.py` 时，sys.path 默认是 `datasets/`
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        return iterable


# ============ 牙齿自然语言描述映射表 ============
#
# 重要说明 / Important
# -------------------
# teeth_refcoco 数据集实际使用 tooth1~tooth32（Universal Numbering System），不是 FDI(11~48)。
# 因此自然语言描述也必须按 Universal 体系生成，避免“文本 -> mask”监督信号错配。
#
# 映射表复用 `datasets/teeth_universal_mapping.py`。
from datasets.teeth_universal_mapping import universal_to_tooth_text


def build_teeth_referring_dataset(
    coco_json_path: str,
    split: str,
    save_path: str,
    *,
    use_chinese: bool = False,
    image_subdir_in_filename: bool = True,
):
    """
    功能：将 COCO 格式的 teeth-x-ray 数据集转换为 RefCOCO 格式

    参数：
        coco_json_path : str  —— COCO 格式的标注文件路径
        split          : str  —— 数据划分名（train / val / test）
        save_path      : str  —— 保存输出 JSON 文件的路径
        use_chinese    : bool —— 是否包含中文描述（默认 False）
    """

    print(f'Reading {coco_json_path}...')
    with open(coco_json_path, 'r') as f:
        coco_data = json.load(f)

    images = coco_data['images']
    annotations = coco_data['annotations']
    categories = coco_data['categories']

    # 建立类别 ID 到名称的映射
    cat_id2name = {cat['id']: cat['name'] for cat in categories}
    print(f'Found {len(categories)} tooth categories')

    # 建立图像 ID 到图像信息的映射
    img_id2info = {img['id']: img for img in images}

    # 按图像ID分组标注
    img_id2anns = {}
    for ann in annotations:
        img_id = ann['image_id']
        if img_id not in img_id2anns:
            img_id2anns[img_id] = []
        img_id2anns[img_id].append(ann)

    # 生成 RefCOCO 格式数据
    outputs = []
    new_img_id = 0

    print(f'Converting to RefCOCO format...')
    for img_id, anns in tqdm(img_id2anns.items()):
        img_info = img_id2info[img_id]

        # 为每个标注生成一个样本
        for ann in anns:
            cat_id = ann['category_id']
            cat_name = cat_id2name[cat_id]

            # 生成多种自然语言描述方式
            instructions = generate_tooth_instructions(cat_name, use_chinese=use_chinese)

            # teeth_coco: images.file_name 只有 "564.jpg"，但图片实际在 train/val/test 目录下。
            # 为了让 refcoco_image_folder 直接指向 teeth_coco 根目录，这里把 split 作为前缀写入。
            file_name = img_info["file_name"]
            if image_subdir_in_filename:
                file_name = os.path.join(split, file_name)

            sample = {
                "image": file_name,
                "image_info": {
                    "id": img_info["id"],
                    "file_name": file_name,
                    "height": img_info["height"],
                    "width": img_info["width"],
                },
                "instruction": instructions,
                "anns": [ann],
                "new_img_id": new_img_id,
            }
            outputs.append(sample)
            new_img_id += 1

    # 保存结果
    print(f'Saving to {save_path}...')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(outputs, f, indent=2, ensure_ascii=False)

    print(f'✓ Saved {len(outputs)} samples to {save_path}')
    print(f'  - Original images: {len(images)}')
    print(f'  - Generated samples: {len(outputs)} (one per tooth annotation)')


def generate_tooth_instructions(tooth_name: str, use_chinese: bool = False):
    """
    为给定的牙齿名称生成多种自然语言描述

    参数：
        tooth_name  : str  —— 牙齿类别名（如 "tooth13"）
        use_chinese : bool —— 是否包含中文描述

    返回：
        list[dict] —— 包含多种描述方式的列表
    """
    instructions = []
    sent_id = 0

    # 提取牙齿编号
    tooth_num_str = tooth_name.replace('tooth', '')
    try:
        tooth_num = int(tooth_num_str)
    except ValueError:
        tooth_num = None

    # 1. 直接使用牙齿编号（如 "tooth13"）
    instructions.append({
        'sent': tooth_name,
        'sent_id': sent_id,
        'raw': tooth_name.upper(),
        'tokens': [tooth_name]
    })
    sent_id += 1

    # 2. 带空格的版本（如 "tooth 13"）
    spaced_name = f'tooth {tooth_num_str}'
    instructions.append({
        'sent': spaced_name,
        'sent_id': sent_id,
        'raw': spaced_name.upper(),
        'tokens': spaced_name.split()
    })
    sent_id += 1

    # 3. 仅编号（如 "13"）
    instructions.append({
        'sent': tooth_num_str,
        'sent_id': sent_id,
        'raw': tooth_num_str,
        'tokens': [tooth_num_str]
    })
    sent_id += 1

    # 4. 基于 Universal(1-32) 的自然语言描述
    if tooth_num and 1 <= tooth_num <= 32:
        tooth_text = universal_to_tooth_text(tooth_num)

        natural_desc = tooth_text.full_en
        instructions.append({
            'sent': natural_desc,
            'sent_id': sent_id,
            'raw': natural_desc.upper(),
            'tokens': natural_desc.split()
        })
        sent_id += 1

        abbr_desc = tooth_text.short_en
        instructions.append({
            'sent': abbr_desc,
            'sent_id': sent_id,
            'raw': abbr_desc.upper(),
            'tokens': abbr_desc.split()
        })
        sent_id += 1

        # 5. 中文描述（如果启用）
        if use_chinese and tooth_text.full_cn:
            chinese_desc = tooth_text.full_cn
            instructions.append({
                'sent': chinese_desc,
                'sent_id': sent_id,
                'raw': chinese_desc,
                'tokens': list(chinese_desc)  # 中文分词
            })
            sent_id += 1

    return instructions


def get_quadrant_abbreviation(quadrant):
    """
    历史兼容：旧版本按 FDI 的象限编号生成缩写。
    目前 Universal(1-32) 不再使用该逻辑，但保留函数以避免外部引用报错。
    """
    abbr_map = {1: "UR", 2: "UL", 3: "LL", 4: "LR"}
    return abbr_map.get(quadrant, "")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root_path",
        type=str,
        default="/data/liuziye/tooth_datasets/2D/teeth-x-ray/teeth_coco",
        help="teeth_coco 数据集根目录（包含 annotations/train.json 与 train/val/test 图片子目录）",
    )
    parser.add_argument("--output_dir", type=str, default="datasets/teeth_refcoco")
    parser.add_argument(
        "--use_chinese",
        action="store_true",
        help="是否包含中文自然语言描述（默认不包含）",
    )
    parser.add_argument(
        "--no_split_prefix",
        action="store_true",
        help="不在 image_info.file_name 前加 train/val/test 前缀（一般不建议）",
    )
    args = parser.parse_args()

    splits = ["train", "val", "test"]

    print("=" * 60)
    print("Converting teeth_coco COCO -> RefCOCO style (single-target)")
    print("=" * 60)
    print(f"root_path: {args.root_path}")
    print(f"output_dir: {args.output_dir}")
    print(f"Chinese descriptions: {'Enabled' if args.use_chinese else 'Disabled'}")
    print(f"Prefix split in file_name: {'Disabled' if args.no_split_prefix else 'Enabled'}")
    print()

    for split in splits:
        coco_json = os.path.join(args.root_path, "annotations", f"{split}.json")

        if not os.path.exists(coco_json):
            print(f"⚠ Skipping {split}: file not found at {coco_json}")
            continue

        save_path = os.path.join(args.output_dir, f"teeth_refcoco_{split}.json")

        print(f"\n📋 Processing {split}...")
        print(f"  Input:  {coco_json}")
        print(f"  Output: {save_path}")

        build_teeth_referring_dataset(
            coco_json_path=coco_json,
            split=split,
            save_path=save_path,
            use_chinese=args.use_chinese,
            image_subdir_in_filename=not args.no_split_prefix,
        )

    print("\n" + "=" * 60)
    print("✓ All conversions completed!")
    print("=" * 60)
    print(f"\n📁 Generated files in: {args.output_dir}/")
    print('\n📝 Example text prompts that will work:')
    print('  Basic:')
    print('    - "tooth13"')
    print('    - "tooth 13"')
    print('    - "13"')
    print("  Natural language (Universal 1-32):")
    print('    - "upper right canine"  (tooth6)')
    print('    - "upper left first molar"  (tooth14)')
    print('    - "lower left central incisor"  (tooth24)')
    print("  Abbreviated:")
    print('    - "UR canine"  (tooth6)')
    print('    - "UL first molar"  (tooth14)')
