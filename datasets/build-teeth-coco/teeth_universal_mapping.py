"""
Teeth numbering utilities (Universal 1–32).

用途 / Purpose
----------------
本文件提供 Universal Numbering System（1-32 号牙）的：
- 牙位 -> 英文自然语言描述（upper/lower + left/right + tooth type）
- 牙位 -> 缩写描述（UR/UL/LL/LR）
- 牙位分组（上牙/下牙/四象限）

注意 / Note
-----------
当前 teeth_refcoco 数据集实际使用的是 tooth1~tooth32（Universal），而不是 FDI(11~48)。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple


@dataclass(frozen=True)
class ToothText:
    """
    单颗牙的结构化描述 / Structured description for a single tooth (Universal).
    """

    tooth_num: int
    quadrant_abbr: str  # UR/UL/LL/LR
    full_en: str  # e.g. "upper right first molar"
    short_en: str  # e.g. "UR first molar"
    full_cn: str  # e.g. "右上第一磨牙"


_UNIVERSAL_TO_FULL_EN: Dict[int, str] = {
    # Upper Right (UR): 1-8
    1: "upper right third molar",
    2: "upper right second molar",
    3: "upper right first molar",
    4: "upper right second premolar",
    5: "upper right first premolar",
    6: "upper right canine",
    7: "upper right lateral incisor",
    8: "upper right central incisor",
    # Upper Left (UL): 9-16
    9: "upper left central incisor",
    10: "upper left lateral incisor",
    11: "upper left canine",
    12: "upper left first premolar",
    13: "upper left second premolar",
    14: "upper left first molar",
    15: "upper left second molar",
    16: "upper left third molar",
    # Lower Left (LL): 17-24
    17: "lower left third molar",
    18: "lower left second molar",
    19: "lower left first molar",
    20: "lower left second premolar",
    21: "lower left first premolar",
    22: "lower left canine",
    23: "lower left lateral incisor",
    24: "lower left central incisor",
    # Lower Right (LR): 25-32
    25: "lower right central incisor",
    26: "lower right lateral incisor",
    27: "lower right canine",
    28: "lower right first premolar",
    29: "lower right second premolar",
    30: "lower right first molar",
    31: "lower right second molar",
    32: "lower right third molar",
}

_QUADRANT_ABBR: Dict[str, str] = {
    "upper right": "UR",
    "upper left": "UL",
    "lower left": "LL",
    "lower right": "LR",
}

_UNIVERSAL_TO_FULL_CN: Dict[int, str] = {
    1: "右上第三磨牙",
    2: "右上第二磨牙",
    3: "右上第一磨牙",
    4: "右上第二前磨牙",
    5: "右上第一前磨牙",
    6: "右上尖牙",
    7: "右上侧切牙",
    8: "右上中切牙",
    9: "左上中切牙",
    10: "左上侧切牙",
    11: "左上尖牙",
    12: "左上第一前磨牙",
    13: "左上第二前磨牙",
    14: "左上第一磨牙",
    15: "左上第二磨牙",
    16: "左上第三磨牙",
    17: "左下第三磨牙",
    18: "左下第二磨牙",
    19: "左下第一磨牙",
    20: "左下第二前磨牙",
    21: "左下第一前磨牙",
    22: "左下尖牙",
    23: "左下侧切牙",
    24: "左下中切牙",
    25: "右下中切牙",
    26: "右下侧切牙",
    27: "右下尖牙",
    28: "右下第一前磨牙",
    29: "右下第二前磨牙",
    30: "右下第一磨牙",
    31: "右下第二磨牙",
    32: "右下第三磨牙",
}


def universal_to_tooth_text(tooth_num: int) -> ToothText:
    """
    根据 Universal 编号生成单颗牙的中英文描述 / Build EN+CN descriptions from Universal tooth id.
    """
    if tooth_num not in _UNIVERSAL_TO_FULL_EN:
        raise ValueError(f"Unsupported Universal tooth number: {tooth_num}")

    full_en = _UNIVERSAL_TO_FULL_EN[tooth_num]
    # full_en starts with "upper right" / "lower left" etc.
    quad_key = " ".join(full_en.split()[:2])  # "upper right"
    quadrant_abbr = _QUADRANT_ABBR[quad_key]
    tooth_type = " ".join(full_en.split()[2:])  # "first molar"
    short_en = f"{quadrant_abbr} {tooth_type}"
    full_cn = _UNIVERSAL_TO_FULL_CN.get(tooth_num, "")
    return ToothText(
        tooth_num=tooth_num,
        quadrant_abbr=quadrant_abbr,
        full_en=full_en,
        short_en=short_en,
        full_cn=full_cn,
    )


def is_upper(tooth_num: int) -> bool:
    return 1 <= tooth_num <= 16


def is_lower(tooth_num: int) -> bool:
    return 17 <= tooth_num <= 32


def quadrant_name_en(tooth_num: int) -> str:
    """
    返回象限英文名（upper right / upper left / lower left / lower right）
    """
    if 1 <= tooth_num <= 8:
        return "upper right"
    if 9 <= tooth_num <= 16:
        return "upper left"
    if 17 <= tooth_num <= 24:
        return "lower left"
    if 25 <= tooth_num <= 32:
        return "lower right"
    raise ValueError(f"Unsupported Universal tooth number: {tooth_num}")


def quadrant_abbr(tooth_num: int) -> str:
    return _QUADRANT_ABBR[quadrant_name_en(tooth_num)]


def upper_teeth() -> List[int]:
    return list(range(1, 17))


def lower_teeth() -> List[int]:
    return list(range(17, 33))


def upper_right_teeth() -> List[int]:
    return list(range(1, 9))


def upper_left_teeth() -> List[int]:
    return list(range(9, 17))


def lower_left_teeth() -> List[int]:
    return list(range(17, 25))


def lower_right_teeth() -> List[int]:
    return list(range(25, 33))

