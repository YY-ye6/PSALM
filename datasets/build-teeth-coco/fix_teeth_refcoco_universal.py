"""
Fix teeth_refcoco instructions to Universal 1–32 numbering.

背景 / Background
-----------------
当前 `datasets/teeth_refcoco/teeth_refcoco_{split}.json` 的样本 id 是 tooth1~tooth32（Universal），
但 instruction 中包含了按 FDI(11-48) 生成的自然语言描述（例如把 tooth21 解释为 upper left central incisor）。
这会导致“文本 -> mask”监督信号错配，影响训练与交互分割结果。

本脚本做什么 / What this script does
--------------------------------------
1) 不改动 mask / bbox / segmentation，仅重写每条样本的 instruction（文本集合）。
2) 以 Universal 1-32 为准，同时生成：
   - toothXX / tooth XX / XX
   - English: "upper right first molar" + "UR first molar"
   - Chinese: "右上第一磨牙"（可选）
3) 可选择原地覆盖，并自动备份旧文件。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from copy import deepcopy
from typing import Dict, List

# 兼容以脚本方式运行：`python datasets/xxx.py` 时，sys.path 默认是 `datasets/`
# 这里把项目根目录插入 sys.path，确保可以 import `datasets.*`
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from datasets.teeth_universal_mapping import ToothText, universal_to_tooth_text


_TOOTH_RE = re.compile(r"^tooth(\d+)$")


def _tokenize(sent: str) -> List[str]:
    """
    简单 tokenizer：
    - 英文/有空格：按空格切分
    - 中文/无空格：按字符切分（更接近很多工程里对中文的处理习惯）
    """
    if " " in sent.strip():
        return sent.strip().split()
    # 只要包含常见 CJK 字符，就按字符切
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


def build_instructions_universal(tooth_num: int, include_chinese: bool) -> List[Dict]:
    """
    给定 Universal tooth number，生成 instruction 列表。
    """
    tooth_text: ToothText = universal_to_tooth_text(tooth_num)

    candidates: List[str] = []
    candidates.append(f"tooth{tooth_num}")
    candidates.append(f"tooth {tooth_num}")
    candidates.append(str(tooth_num))

    # English full description + abbreviation
    candidates.append(tooth_text.full_en)
    candidates.append(tooth_text.short_en)

    if include_chinese and tooth_text.full_cn:
        candidates.append(tooth_text.full_cn)

    # 去重保持顺序 / de-duplicate while preserving order
    seen = set()
    uniq: List[str] = []
    for s in candidates:
        if s not in seen:
            uniq.append(s)
            seen.add(s)

    return [_make_inst(s, idx) for idx, s in enumerate(uniq)]


def extract_tooth_num(sample: Dict) -> int:
    """
    从现有样本中提取 tooth number：优先从 instruction[0]['sent'] 解析 toothXX。
    """
    if not sample.get("instruction"):
        raise ValueError("Sample has no instruction field.")
    sent0 = sample["instruction"][0].get("sent", "")
    m = _TOOTH_RE.match(sent0)
    if not m:
        raise ValueError(f"Cannot parse tooth number from instruction[0].sent={sent0!r}")
    return int(m.group(1))


def fix_split(in_path: str, out_path: str, include_chinese: bool) -> int:
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected list JSON, got {type(data)} at {in_path}")

    fixed = []
    for sample in data:
        tooth_num = extract_tooth_num(sample)
        new_sample = deepcopy(sample)
        new_sample["instruction"] = build_instructions_universal(
            tooth_num=tooth_num,
            include_chinese=include_chinese,
        )
        fixed.append(new_sample)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(fixed, f, ensure_ascii=False, indent=2)
    return len(fixed)


def maybe_backup(path: str) -> str:
    backup_path = f"{path}.bak"
    if os.path.exists(backup_path):
        return backup_path
    os.replace(path, backup_path)
    return backup_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_dir",
        type=str,
        default="datasets/teeth_refcoco",
        help="Directory containing teeth_refcoco_{train,val,test}.json",
    )
    parser.add_argument(
        "--inplace",
        action="store_true",
        help="Overwrite the original files (will create .bak backups).",
    )
    parser.add_argument(
        "--include_chinese",
        action="store_true",
        help="Also include Chinese tooth descriptions in instruction.",
    )
    args = parser.parse_args()

    for split in ["train", "val", "test"]:
        in_path = os.path.join(args.data_dir, f"teeth_refcoco_{split}.json")
        if not os.path.exists(in_path) and not os.path.exists(f"{in_path}.bak"):
            raise FileNotFoundError(in_path)

    for split in ["train", "val", "test"]:
        in_path = os.path.join(args.data_dir, f"teeth_refcoco_{split}.json")
        if args.inplace:
            # 允许中断后恢复：如果原文件已被移动到 .bak，则直接复用 .bak
            if os.path.exists(in_path):
                backup = maybe_backup(in_path)
                print(f"[{split}] backup -> {backup}")
            else:
                backup = f"{in_path}.bak"
                print(f"[{split}] reuse backup -> {backup}")
            out_path = in_path
        else:
            out_path = os.path.join(args.data_dir, f"teeth_refcoco_{split}.universal.json")

        src_path = in_path if not args.inplace else backup
        n = fix_split(src_path, out_path, args.include_chinese)
        print(f"[{split}] wrote {n} samples -> {out_path}")


if __name__ == "__main__":
    main()
