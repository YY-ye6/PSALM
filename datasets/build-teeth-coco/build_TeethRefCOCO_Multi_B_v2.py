"""
Build Teeth RefCOCO Multi dataset (B scheme, fixed buckets).

需求 / Requirements (User)
-------------------------
三大类样本：
1) 单目标：每张图里每颗牙都生成一个单目标集合（target_count=1）。
2) 多目标组合：每张图固定采样 4 个不同组合（bucket 固定为：2、3-4、7-8、9-12）。
3) 组会/区域：每张图按 6 个区域生成集合（上/下/右上/左上/左下/右下），区域为空则跳过。

提示词组织方式（B 方案）：
--------------------------
每个“目标集合”会生成多条样本；每条样本只包含 1 条提示词（instruction list 长度=1）。
这样训练侧（psalm/train/train_datasets.py）即使会拼接 instruction，也只会看到一条自然短句。

输入 / Input
------------
默认从单目标 teeth_refcoco（RefCOCO 风格）聚合：
  datasets/teeth_refcoco/teeth_refcoco_{split}.json

注意：不要把 annotation['category_id'] 改写为牙号 1-32。
因为 RefCOCO_dataset 里会用 COCO 80 类 id 做映射（其中缺少 12/26/29/30），
直接写 1-32 会在训练时触发 ValueError。

Usage
-----
python datasets/build_TeethRefCOCO_Multi_B_v2.py \
  --input_dir datasets/teeth_refcoco \
  --output_dir datasets/teeth_refcoco_multi_v2 \
  --seed 42
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import re
import sys
import zlib
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

# 兼容以脚本方式运行：`python datasets/xxx.py` 时，sys.path 默认是 `datasets/`
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from datasets.teeth_universal_mapping import ToothText, universal_to_tooth_text

_TOOTH_RE = re.compile(r"^tooth(\d+)$")


def _tokenize(sent: str) -> List[str]:
    if " " in sent.strip():
        return sent.strip().split()
    if any("\u4e00" <= ch <= "\u9fff" for ch in sent):
        return [ch for ch in sent if ch.strip()]
    return [sent.strip()]


def _make_inst(sent: str) -> Dict:
    return {
        "sent": sent,
        "sent_id": 0,
        "raw": sent.upper() if sent.isascii() else sent,
        "tokens": _tokenize(sent),
    }


def _extract_tooth_num(single_sample: Dict) -> int:
    sent0 = single_sample["instruction"][0]["sent"]
    m = _TOOTH_RE.match(sent0)
    if not m:
        raise ValueError(f"Cannot parse tooth number from instruction[0].sent={sent0!r}")
    tooth_num = int(m.group(1))
    if not (1 <= tooth_num <= 32):
        raise ValueError(f"Unexpected Universal tooth number: {tooth_num}")
    return tooth_num


def build_single_descriptions(tooth_num: int) -> List[str]:
    """
    单目标提示词模板（B 方案：每句会拆成独立样本）。
    """
    tt: ToothText = universal_to_tooth_text(tooth_num)
    return [
        f"tooth{tooth_num}",
        f"tooth {tooth_num}",
        f"{tooth_num}",
        tt.full_en,
        tt.short_en,
    ]


def build_multi_tooth_descriptions(tooth_nums: Sequence[int]) -> List[str]:
    """
    多目标提示词模板（B 方案：每句会拆成独立样本）。
    """
    tooth_nums = sorted(set(int(x) for x in tooth_nums))
    tooth_texts: List[ToothText] = [universal_to_tooth_text(t) for t in tooth_nums]

    basic = " and ".join([f"tooth{t}" for t in tooth_nums])
    spaced = " and ".join([f"tooth {t}" for t in tooth_nums])
    numbers = " and ".join([str(t) for t in tooth_nums])
    full_en = " and ".join([tt.full_en for tt in tooth_texts])
    short_en = " and ".join([tt.short_en for tt in tooth_texts])

    cn_join_1 = "和".join([f"tooth{t}" for t in tooth_nums])
    cn_join_2 = "与".join([f"tooth{t}" for t in tooth_nums])
    cn_nums_1 = "和".join([str(t) for t in tooth_nums])

    cand = [basic, spaced, numbers, full_en, short_en, cn_join_1, cn_join_2, cn_nums_1]
    out: List[str] = []
    seen: Set[str] = set()
    for s in cand:
        if s and s not in seen:
            out.append(s)
            seen.add(s)
    return out


def build_group_descriptions(group_key: str) -> List[str]:
    if group_key == "upper":
        return ["upper teeth", "upper jaw teeth", "all upper teeth", "上牙", "上颌牙齿", "分割上牙"]
    if group_key == "lower":
        return ["lower teeth", "lower jaw teeth", "all lower teeth", "下牙", "下颌牙齿", "分割下牙"]
    if group_key == "upper_right":
        return ["upper right teeth", "UR teeth", "右上牙", "右上牙齿"]
    if group_key == "upper_left":
        return ["upper left teeth", "UL teeth", "左上牙", "左上牙齿"]
    if group_key == "lower_left":
        return ["lower left teeth", "LL teeth", "左下牙", "左下牙齿"]
    if group_key == "lower_right":
        return ["lower right teeth", "LR teeth", "右下牙", "右下牙齿"]
    raise ValueError(f"Unknown group_key={group_key}")


def _stable_image_seed(seed: int, image_name: str) -> int:
    """
    让每张图像的采样可复现（不同机器/不同进程一致）。
    使用 adler32 避免 Python hash 随机化带来的不稳定。
    """
    h = zlib.adler32(image_name.encode("utf-8")) & 0xFFFFFFFF
    return (seed << 32) + h


@dataclass(frozen=True)
class Bucket:
    """
    组合 bucket（固定 Y 方案）：
      - k=2
      - k=3-4
      - k=7-8
      - k=9-12
    """

    name: str
    k_min: int
    k_max: int


DEFAULT_BUCKETS: Tuple[Bucket, ...] = (
    Bucket(name="k2", k_min=2, k_max=2),
    Bucket(name="k3_4", k_min=3, k_max=4),
    Bucket(name="k7_8", k_min=7, k_max=8),
    Bucket(name="k9_12", k_min=9, k_max=12),
)


def load_single_split(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected list JSON: {path}")
    return data


def group_by_image(single_data: List[Dict]) -> Dict[str, List[Tuple[int, Dict]]]:
    by_img: Dict[str, List[Tuple[int, Dict]]] = {}
    for s in single_data:
        img = s["image"]
        tooth_num = _extract_tooth_num(s)
        by_img.setdefault(img, []).append((tooth_num, s))
    return by_img


def _dedup_tooth_to_ann(items: List[Tuple[int, Dict]]) -> Tuple[Dict[int, Dict], Dict]:
    """
    同图同牙去重：只保留一份 ann（避免伪多目标组合：同一个 ann 被选两次）。
    返回：tooth_num -> ann，以及 image_info。
    """
    items_sorted = sorted(items, key=lambda x: x[0])
    image_info = items_sorted[0][1]["image_info"]
    tooth_to_ann: Dict[int, Dict] = {}
    for t, sample in items_sorted:
        if t in tooth_to_ann:
            continue
        if not sample.get("anns") or len(sample["anns"]) != 1:
            raise ValueError("Expected single-target teeth_refcoco sample with exactly 1 ann.")
        tooth_to_ann[t] = sample["anns"][0]
    return tooth_to_ann, image_info


def _choose_k_for_bucket(rnd: random.Random, bucket: Bucket, num_teeth: int) -> Optional[int]:
    k_min = bucket.k_min
    k_max = min(bucket.k_max, num_teeth)
    if num_teeth < k_min:
        return None
    if k_min == k_max:
        return k_min
    return rnd.randint(k_min, k_max)


def _sample_tooth_set(
    rnd: random.Random,
    tooth_nums: Sequence[int],
    k: int,
    used: Set[Tuple[int, ...]],
    max_tries: int = 50,
) -> Optional[Tuple[int, ...]]:
    """
    采样一个长度为 k 的牙集合（tuple sorted），并确保与已采样集合不重复。
    """
    tooth_list = list(tooth_nums)
    if k > len(tooth_list):
        return None
    for _ in range(max_tries):
        chosen = tuple(sorted(rnd.sample(tooth_list, k=k)))
        if chosen not in used:
            used.add(chosen)
            return chosen
    return None


def _iter_group_sets(tooth_nums: Iterable[int]) -> List[Tuple[str, Tuple[int, ...]]]:
    """
    6 个区域集合；为空则跳过。
    """
    ts = sorted(set(int(t) for t in tooth_nums))
    upper = tuple([t for t in ts if 1 <= t <= 16])
    lower = tuple([t for t in ts if 17 <= t <= 32])
    upper_right = tuple([t for t in ts if 1 <= t <= 8])
    upper_left = tuple([t for t in ts if 9 <= t <= 16])
    lower_left = tuple([t for t in ts if 17 <= t <= 24])
    lower_right = tuple([t for t in ts if 25 <= t <= 32])

    out: List[Tuple[str, Tuple[int, ...]]] = []
    if upper:
        out.append(("upper", upper))
    if lower:
        out.append(("lower", lower))
    if upper_right:
        out.append(("upper_right", upper_right))
    if upper_left:
        out.append(("upper_left", upper_left))
    if lower_left:
        out.append(("lower_left", lower_left))
    if lower_right:
        out.append(("lower_right", lower_right))
    return out


def _create_samples_for_tooth_set(
    *,
    image: str,
    image_info: Dict,
    tooth_set: Tuple[int, ...],
    tooth_to_ann: Dict[int, Dict],
    sample_type: str,
    group_key: Optional[str],
    new_img_id_start: int,
) -> Tuple[List[Dict], int]:
    """
    给定牙集合，生成 B 方案样本：每个提示词一句 -> 一条样本。
    """
    if len(tooth_set) == 1:
        descriptions = build_single_descriptions(tooth_set[0])
    else:
        descriptions = build_multi_tooth_descriptions(tooth_set)
    if group_key is not None:
        descriptions = build_group_descriptions(group_key)

    # anns 深拷贝，避免训练时 annotation 原地修改造成跨样本污染
    anns = [copy.deepcopy(tooth_to_ann[t]) for t in tooth_set]

    outputs: List[Dict] = []
    new_img_id = new_img_id_start
    for sent in descriptions:
        outputs.append(
            {
                "image": image,
                "image_info": {
                    "id": new_img_id,
                    "file_name": image_info["file_name"],
                    "height": image_info["height"],
                    "width": image_info["width"],
                },
                "instruction": [_make_inst(sent)],
                "anns": copy.deepcopy(anns),
                "new_img_id": new_img_id,
                "target_count": len(tooth_set),
                "sample_type": sample_type,  # single / combo / group
                "group_key": group_key,  # None or one of 6 groups
                "tooth_set": list(tooth_set),  # 方便统计/调试（训练可忽略）
            }
        )
        new_img_id += 1
    return outputs, new_img_id


def build_split(
    *,
    single_path: str,
    seed: int,
    buckets: Sequence[Bucket],
) -> List[Dict]:
    single_data = load_single_split(single_path)
    by_img = group_by_image(single_data)

    outputs: List[Dict] = []
    new_img_id = 0

    for image, items in by_img.items():
        tooth_to_ann, image_info = _dedup_tooth_to_ann(items)
        tooth_nums = sorted(tooth_to_ann.keys())
        if not tooth_nums:
            continue

        rnd = random.Random(_stable_image_seed(seed, image))

        # 1) 单目标：该图每颗牙都生成
        for t in tooth_nums:
            s, new_img_id = _create_samples_for_tooth_set(
                image=image,
                image_info=image_info,
                tooth_set=(t,),
                tooth_to_ann=tooth_to_ann,
                sample_type="single",
                group_key=None,
                new_img_id_start=new_img_id,
            )
            outputs.extend(s)

        # 2) 多目标组合：每图固定 4 个 bucket，各采样 1 个组合（若不可行则跳过）
        used_sets: Set[Tuple[int, ...]] = set()
        for bucket in buckets:
            k = _choose_k_for_bucket(rnd, bucket, num_teeth=len(tooth_nums))
            if k is None:
                continue
            tooth_set = _sample_tooth_set(rnd, tooth_nums, k=k, used=used_sets)
            if tooth_set is None:
                continue
            s, new_img_id = _create_samples_for_tooth_set(
                image=image,
                image_info=image_info,
                tooth_set=tooth_set,
                tooth_to_ann=tooth_to_ann,
                sample_type="combo",
                group_key=None,
                new_img_id_start=new_img_id,
            )
            outputs.extend(s)

        # 3) 组会：6 个区域集合（为空跳过）
        for group_key, tooth_set in _iter_group_sets(tooth_nums):
            s, new_img_id = _create_samples_for_tooth_set(
                image=image,
                image_info=image_info,
                tooth_set=tooth_set,
                tooth_to_ann=tooth_to_ann,
                sample_type="group",
                group_key=group_key,
                new_img_id_start=new_img_id,
            )
            outputs.extend(s)

    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, default="datasets/teeth_refcoco")
    parser.add_argument("--output_dir", type=str, default="datasets/teeth_refcoco_multi_v2")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    for split in ["train", "val", "test"]:
        in_path = os.path.join(args.input_dir, f"teeth_refcoco_{split}.json")
        if not os.path.exists(in_path):
            raise FileNotFoundError(in_path)
        out_path = os.path.join(args.output_dir, f"teeth_refcoco_multi_{split}.json")

        data = build_split(single_path=in_path, seed=args.seed, buckets=DEFAULT_BUCKETS)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"[{split}] {len(data)} samples -> {out_path}")


if __name__ == "__main__":
    main()
