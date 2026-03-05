"""
Build multi-target Teeth RefCOCO dataset from single-target teeth_refcoco JSONs.

目标 / Goals
------------
1) 支持多颗牙查询：如 "tooth12 and tooth13" / "12 and 13" / "tooth 12 and tooth 13"
2) 支持分组查询：如 "upper teeth" / "lower teeth" / "upper left teeth"
   以及中文："上牙" / "分割上牙" / "上颌牙齿" 等
3) 不依赖原始 COCO 标注文件；直接从 `datasets/teeth_refcoco/teeth_refcoco_{split}.json` 聚合得到多目标样本

说明 / Notes
------------
- 输入单目标 RefCOCO：每个样本仅包含一颗牙（anns 长度为 1）
- 输出多目标 RefCOCO：一个样本可包含多颗牙（anns 列表）
- 为避免历史数据中 `ann['category_id']` 与 toothXX 不一致的问题，输出时会将每个 ann 的
  `category_id` 统一改写为对应的 tooth number（Universal 1-32）

Usage
-----
python datasets/build_TeethRefCOCO_Multi_from_refcoco.py \
  --input_dir datasets/teeth_refcoco \
  --output_dir datasets/teeth_refcoco_multi \
  --seed 42
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from itertools import combinations
from typing import Dict, List, Sequence, Tuple

# 兼容以脚本方式运行：`python datasets/xxx.py` 时，sys.path 默认是 `datasets/`
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from datasets.teeth_universal_mapping import (
    ToothText,
    is_lower,
    is_upper,
    universal_to_tooth_text,
)


_TOOTH_RE = re.compile(r"^tooth(\d+)$")


def _tokenize(sent: str) -> List[str]:
    if " " in sent.strip():
        return sent.strip().split()
    if any("\u4e00" <= ch <= "\u9fff" for ch in sent):
        return [ch for ch in sent if ch.strip()]
    return [sent.strip()]


def _make_inst(sent: str, sent_id: int) -> Dict:
    return {
        "sent": sent,
        "sent_id": sent_id,
        "raw": sent.upper() if sent.isascii() else sent,
        "tokens": _tokenize(sent),
    }


def _extract_tooth_num(single_sample: Dict) -> int:
    sent0 = single_sample["instruction"][0]["sent"]
    m = _TOOTH_RE.match(sent0)
    if not m:
        raise ValueError(f"Cannot parse tooth number from instruction[0].sent={sent0!r}")
    return int(m.group(1))


def build_multi_tooth_descriptions(tooth_nums: Sequence[int]) -> List[str]:
    """
    多颗牙的文本描述（英文 + 少量中文组合）。
    """
    tooth_nums = sorted(set(int(x) for x in tooth_nums))
    tooth_texts: List[ToothText] = [universal_to_tooth_text(t) for t in tooth_nums]

    # 1) tooth12 and tooth13
    basic = " and ".join([f"tooth{t}" for t in tooth_nums])
    # 2) tooth 12 and tooth 13
    spaced = " and ".join([f"tooth {t}" for t in tooth_nums])
    # 3) 12 and 13
    numbers = " and ".join([str(t) for t in tooth_nums])
    # 4) full English: "upper right ... and upper left ..."
    full_en = " and ".join([tt.full_en for tt in tooth_texts])
    # 5) short English: "UR ... and UL ..."
    short_en = " and ".join([tt.short_en for tt in tooth_texts])

    # 中文（不做强制，只给最常用的 “和/与” 连接）
    cn_join_1 = "和".join([f"tooth{t}" for t in tooth_nums])
    cn_join_2 = "与".join([f"tooth{t}" for t in tooth_nums])
    cn_nums_1 = "和".join([str(t) for t in tooth_nums])

    # 去重
    cand = [basic, spaced, numbers, full_en, short_en, cn_join_1, cn_join_2, cn_nums_1]
    out: List[str] = []
    seen = set()
    for s in cand:
        if s and s not in seen:
            out.append(s)
            seen.add(s)
    return out


def build_group_descriptions(group_key: str) -> List[str]:
    """
    group_key:
      - upper / lower
      - upper_right / upper_left / lower_left / lower_right
    """
    if group_key == "upper":
        return [
            "upper teeth",
            "upper jaw teeth",
            "all upper teeth",
            "上牙",
            "上颌牙齿",
            "分割上牙",
        ]
    if group_key == "lower":
        return [
            "lower teeth",
            "lower jaw teeth",
            "all lower teeth",
            "下牙",
            "下颌牙齿",
            "分割下牙",
        ]
    if group_key == "upper_right":
        return [
            "upper right teeth",
            "UR teeth",
            "右上牙",
            "右上牙齿",
        ]
    if group_key == "upper_left":
        return [
            "upper left teeth",
            "UL teeth",
            "左上牙",
            "左上牙齿",
        ]
    if group_key == "lower_left":
        return [
            "lower left teeth",
            "LL teeth",
            "左下牙",
            "左下牙齿",
        ]
    if group_key == "lower_right":
        return [
            "lower right teeth",
            "LR teeth",
            "右下牙",
            "右下牙齿",
        ]
    raise ValueError(f"Unknown group_key={group_key}")


def create_sample(image: str, image_info: Dict, anns: List[Dict], descriptions: List[str], new_img_id: int) -> Dict:
    instructions = [_make_inst(d, idx) for idx, d in enumerate(descriptions)]
    return {
        "image": image,
        "image_info": image_info,
        "instruction": instructions,
        "anns": anns,
        "new_img_id": new_img_id,
        "target_count": len(anns),
    }


def load_single_split(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected list JSON: {path}")
    return data


def group_by_image(single_data: List[Dict]) -> Dict[str, List[Tuple[int, Dict]]]:
    """
    Return: image_file -> list[(tooth_num, single_sample)]
    """
    by_img: Dict[str, List[Tuple[int, Dict]]] = {}
    for s in single_data:
        img = s["image"]
        tooth_num = _extract_tooth_num(s)
        by_img.setdefault(img, []).append((tooth_num, s))
    return by_img


def build_multi_split(
    single_path: str,
    seed: int,
    max_targets_per_sample: int,
    single_target_ratio: float,
    dual_target_ratio: float,
    multi_target_ratio: float,
    include_group_queries: bool,
) -> List[Dict]:
    rnd = random.Random(seed)
    single_data = load_single_split(single_path)
    by_img = group_by_image(single_data)

    outputs: List[Dict] = []
    new_img_id = 0

    for img, items in by_img.items():
        # 每张图像可能缺牙；这里只用当前图像实际存在的牙
        # items: [(tooth_num, sample)]
        items_sorted = sorted(items, key=lambda x: x[0])
        tooth_nums = [t for t, _ in items_sorted]

        image_info = items_sorted[0][1]["image_info"]

        # 重要：不要强行修改 ann['category_id']。
        # 训练管线里 category_id 会被映射到连续类别 id（通常沿用 COCO 的 id 空间），
        # teeth_refcoco 的历史版本里 category_id 与 toothXX 不一定一致，但训练/可视化可能依赖它的稳定性。
        tooth_to_ann: Dict[int, Dict] = {}
        for t, sample in items_sorted:
            ann = sample["anns"][0]
            tooth_to_ann[t] = ann

        # 1) 单目标样本（保留一部分，方便对齐原训练）
        num_teeth = len(tooth_nums)
        if num_teeth == 0:
            continue
        num_single = max(1, int(round(num_teeth * single_target_ratio)))
        for t in rnd.sample(tooth_nums, k=min(num_single, num_teeth)):
            desc = build_multi_tooth_descriptions([t])
            outputs.append(create_sample(img, image_info, [tooth_to_ann[t]], desc, new_img_id))
            new_img_id += 1

        # 2) 双目标
        if num_teeth >= 2:
            all_pairs = list(combinations(tooth_nums, 2))
            num_dual = max(1, int(round(num_teeth * dual_target_ratio)))
            for a, b in rnd.sample(all_pairs, k=min(num_dual, len(all_pairs))):
                anns = [tooth_to_ann[a], tooth_to_ann[b]]
                desc = build_multi_tooth_descriptions([a, b])
                outputs.append(create_sample(img, image_info, anns, desc, new_img_id))
                new_img_id += 1

        # 3) 多目标（3~max_targets_per_sample）
        if num_teeth >= 3 and max_targets_per_sample >= 3:
            base = max(1, int(round(num_teeth * multi_target_ratio / 2)))
            for k in range(3, max_targets_per_sample + 1):
                if num_teeth < k:
                    continue
                all_combos = list(combinations(tooth_nums, k))
                for combo in rnd.sample(all_combos, k=min(base, len(all_combos))):
                    anns = [tooth_to_ann[t] for t in combo]
                    desc = build_multi_tooth_descriptions(combo)
                    outputs.append(create_sample(img, image_info, anns, desc, new_img_id))
                    new_img_id += 1

        # 4) 分组查询（上牙/下牙/四象限）
        if include_group_queries:
            upper = [t for t in tooth_nums if is_upper(t)]
            lower = [t for t in tooth_nums if is_lower(t)]
            if len(upper) >= 2:
                anns = [tooth_to_ann[t] for t in upper]
                outputs.append(
                    create_sample(img, image_info, anns, build_group_descriptions("upper"), new_img_id)
                )
                new_img_id += 1
            if len(lower) >= 2:
                anns = [tooth_to_ann[t] for t in lower]
                outputs.append(
                    create_sample(img, image_info, anns, build_group_descriptions("lower"), new_img_id)
                )
                new_img_id += 1

            # 四象限
            groups = {
                "upper_right": [t for t in tooth_nums if 1 <= t <= 8],
                "upper_left": [t for t in tooth_nums if 9 <= t <= 16],
                "lower_left": [t for t in tooth_nums if 17 <= t <= 24],
                "lower_right": [t for t in tooth_nums if 25 <= t <= 32],
            }
            for key, ts in groups.items():
                if len(ts) >= 2:
                    anns = [tooth_to_ann[t] for t in ts]
                    outputs.append(create_sample(img, image_info, anns, build_group_descriptions(key), new_img_id))
                    new_img_id += 1

    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, default="datasets/teeth_refcoco")
    parser.add_argument("--output_dir", type=str, default="datasets/teeth_refcoco_multi")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_targets_per_sample", type=int, default=4)
    parser.add_argument("--single_target_ratio", type=float, default=0.5)
    parser.add_argument("--dual_target_ratio", type=float, default=0.3)
    parser.add_argument("--multi_target_ratio", type=float, default=0.2)
    parser.add_argument("--include_group_queries", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    for split in ["train", "val", "test"]:
        in_path = os.path.join(args.input_dir, f"teeth_refcoco_{split}.json")
        if not os.path.exists(in_path):
            raise FileNotFoundError(in_path)
        out_path = os.path.join(args.output_dir, f"teeth_refcoco_multi_{split}.json")

        samples = build_multi_split(
            single_path=in_path,
            seed=args.seed,
            max_targets_per_sample=args.max_targets_per_sample,
            single_target_ratio=args.single_target_ratio,
            dual_target_ratio=args.dual_target_ratio,
            multi_target_ratio=args.multi_target_ratio,
            include_group_queries=args.include_group_queries,
        )
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(samples, f, ensure_ascii=False, indent=2)
        print(f"[{split}] {len(samples)} samples -> {out_path}")


if __name__ == "__main__":
    main()
