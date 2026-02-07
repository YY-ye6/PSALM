#!/usr/bin/env python3
"""
PSALM Teeth 多目标提示词鲁棒性评估工具
功能：对指定图片的多牙齿组合使用不同格式的提示词进行推理，计算并对比各项指标
使用方法: python vis/evaluate_prompt_robustness_multi_target.py --image_name 16.jpg --tooth_set "9,15,26,27"
"""

import cv2
import numpy as np
import torch
import json
import os
import csv
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple
import transformers
from PIL import Image, ImageDraw, ImageFont
from collections import defaultdict
import re
import hashlib
from scipy.optimize import linear_sum_assignment

from psalm.model.builder import load_pretrained_model
from psalm.utils import disable_torch_init
from psalm import conversation as conversation_lib
from psalm.constants import (
    IGNORE_INDEX,
    IMAGE_TOKEN_INDEX,
    SEG_TOKEN_INDEX,
    CLS_TOKEN_INDEX,
    REGION_TOKEN_INDEX,
    REFER_TOKEN_INDEX,
)


@dataclass
class MultiTargetPromptRobustnessArgs:
    """多目标提示词鲁棒性评估工具的配置参数类"""

    checkpoint: str = field(
        default="./checkpoint/teeth_multi_lr2e5/checkpoint-20000",
        metadata={"help": "模型checkpoint路径"},
    )
    json_path: str = field(
        default="./datasets/teeth_refcoco_multi_v2/teeth_refcoco_multi_test.json",
        metadata={"help": "Teeth RefCOCO多目标数据集JSON路径"},
    )
    image_folder: str = field(
        default="/data/liuziye/tooth_datasets/2D/teeth-x-ray/teeth_coco/test",
        metadata={"help": "牙齿X光图像目录"},
    )
    image_name: str = field(default="16.jpg", metadata={"help": "要评估的图像文件名"})
    tooth_set: str = field(
        default="9,15,26,27",
        metadata={"help": "要评估的牙齿组合（逗号分隔，如 9,15,26,27）"},
    )
    prompts: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "按提示词匹配GT的模式：使用 | 分隔多个提示词，例如："
                '"upper teeth|分割下牙|上颌牙齿"。'
                "提供该参数后，将忽略 tooth_set，改为为每个 prompt 在数据集里找匹配样本并使用其 GT。"
            )
        },
    )
    mask_config: str = field(
        default="./psalm/mask_config/maskformer2_swin_base_384_bs16_50ep.yaml",
        metadata={"help": "掩码解码器配置"},
    )
    output_dir: str = field(
        default="./vis/output/prompt_robustness_multi_target",
        metadata={"help": "输出目录"},
    )
    iou_threshold: float = field(default=0.5, metadata={"help": "成功检测的IoU阈值"})
    save_visualization: bool = field(
        default=True, metadata={"help": "是否保存可视化对比图"}
    )
    export_csv: bool = field(default=True, metadata={"help": "是否导出CSV格式结果"})
    export_json: bool = field(default=True, metadata={"help": "是否导出JSON格式结果"})
    version: str = field(default="llava_phi")
    seg_task: str = field(default="referring")
    model_map_name: str = field(default="psalm")


class MultiTargetPromptRobustnessEvaluator:
    """多目标提示词鲁棒性评估器类"""

    # 为不同牙齿分配颜色（BGR格式）
    TOOTH_COLORS = [
        (0, 0, 255),  # 红色
        (0, 255, 0),  # 绿色
        (255, 0, 0),  # 蓝色
        (0, 255, 255),  # 黄色
        (255, 0, 255),  # 品红
        (255, 255, 0),  # 青色
        (128, 0, 255),  # 紫色
        (0, 128, 255),  # 橙色
        (255, 128, 0),  # 天蓝
        (128, 255, 0),  # 黄绿
    ]

    def __init__(self, args):
        """初始化评估器"""
        self.args = args
        self.output_dir = Path(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        print("\n" + "=" * 80)
        print("🦷 PSALM Teeth 多目标提示词鲁棒性评估工具")
        print("=" * 80)
        print(f"📦 Checkpoint: {args.checkpoint}")
        print(f"📷 目标图像: {args.image_name}")
        if args.prompts is not None and str(args.prompts).strip():
            print(f"🧾 Prompts: {args.prompts}")
        else:
            print(f"🎯 牙齿组合: {args.tooth_set}")
        print(f"📁 输出目录: {args.output_dir}")
        print("=" * 80 + "\n")

        # 加载模型
        print("⏳ 正在加载模型...")
        disable_torch_init()
        self.tokenizer, self.model, self.image_processor, _ = load_pretrained_model(
            args.checkpoint,
            None,
            "psalm",
            model_args=args,
            mask_config=args.mask_config,
            device="cuda",
        )
        self.model.to(device="cuda", dtype=torch.float).eval()
        print("✅ 模型加载完成！\n")

        # 设置对话模板
        conversation_lib.default_conversation = conversation_lib.conv_templates[
            args.version
        ]

        # prompts 模式：按 prompt 在数据集里找对应样本及 GT（不固定 tooth_set）
        # prompts mode: match dataset samples by prompt and use their own GT, do not require fixed tooth_set.
        self.custom_prompts: Optional[List[str]] = None
        if args.prompts is not None and str(args.prompts).strip():
            self.custom_prompts = [
                p.strip() for p in str(args.prompts).split("|") if p.strip()
            ]

        # 解析牙齿组合（仅固定 tooth_set 模式下使用）
        self.target_teeth: Optional[List[int]] = None
        if not self.custom_prompts:
            self.target_teeth = sorted(
                [int(t.strip()) for t in args.tooth_set.split(",") if t.strip()]
            )
            print(f"📊 目标牙齿: {self.target_teeth}\n")
        else:
            print(
                f"🧾 Prompts 模式：将评估 {len(self.custom_prompts)} 条提示词，并为每条提示词匹配其对应GT\n"
            )

        # 加载数据集索引
        self.dataset_samples = self._load_multi_target_samples(args.json_path)
        print(f"📊 找到 {len(self.dataset_samples)} 个匹配的多目标样本\n")

        # prompts 模式：将 dataset_samples 进一步过滤为“每个 prompt 对应的一条样本”
        if self.custom_prompts:
            self.dataset_samples = self._select_samples_by_prompts(
                self.dataset_samples, self.custom_prompts
            )
            print(
                f"📊 Prompts 模式：最终将评估 {len(self.dataset_samples)} 条提示词样本\n"
            )

    def _select_samples_by_prompts(
        self, samples: List[Dict], prompts: List[str]
    ) -> List[Dict]:
        """
        为每个 prompt 选择一条匹配样本。
        Select one dataset sample per prompt (exact match first; fallback to normalized match).
        """
        by_exact = defaultdict(list)
        by_norm = defaultdict(list)
        for s in samples:
            p = (s.get("prompt_text") or "").strip()
            by_exact[p].append(s)
            by_norm[self._normalize_prompt_text(p)].append(s)

        selected = []
        missing = []
        for p in prompts:
            cand = by_exact.get(p, [])
            if not cand:
                cand = by_norm.get(self._normalize_prompt_text(p), [])
            if not cand:
                missing.append(p)
                continue
            # 若有多条匹配，默认取第一条（GT 应一致）
            selected.append(cand[0])

        if missing:
            print("⚠️  Prompts 模式：以下提示词在该图像下未找到匹配样本，将跳过：")
            for p in missing:
                print(f"  - {p}")
        return selected

    def _load_multi_target_samples(self, json_path: str) -> List[Dict]:
        """
        加载数据集中匹配指定图片的多目标样本。
        - 固定 tooth_set 模式：同时要求牙齿组合匹配（tooth_set一致）
        - Prompts 模式：不固定 tooth_set，后续再按 prompt 选择样本
        返回：样本列表（包含 prompt、GT anns、tooth_set 等信息）
        """
        try:
            with open(json_path, "r") as f:
                data = json.load(f)
        except Exception as e:
            print(f"❌ 无法加载数据集JSON: {json_path} ({e})")
            return []

        if not isinstance(data, list):
            print(f"❌ 数据集JSON格式异常（非list）：{json_path}")
            return []

        # 筛选匹配的样本
        matched_samples = []
        target_teeth_set = set(self.target_teeth or [])

        for item in data:
            try:
                # 检查图片名称
                image_info = item.get("image_info") or {}
                image_name = (
                    item.get("image") or image_info.get("file_name") or ""
                ).strip()
                if Path(image_name).name != self.args.image_name:
                    continue

                # 检查牙齿组合
                tooth_set = set(item.get("tooth_set", []))
                if not self.custom_prompts:
                    if tooth_set != target_teeth_set:
                        continue

                # 检查是否为多目标样本
                target_count = item.get("target_count", 0)
                if target_count <= 1:
                    continue

                # 提取提示词
                instructions = item.get("instruction") or []
                if not instructions:
                    continue
                prompt_text = instructions[0].get("sent", "")

                # 提取GT annotations
                anns = item.get("anns") or []
                if not isinstance(anns, list) or not anns:
                    continue

                # 固定 tooth_set 模式下，GT 数量应与目标牙齿数量一致；
                # Prompts 模式下，GT 数量应与样本自己的 tooth_set 一致（避免后续无法构造GT）。
                if self.custom_prompts:
                    if not tooth_set:
                        continue
                    if len(anns) != len(tooth_set):
                        continue
                else:
                    if self.target_teeth is None:
                        continue
                    if len(anns) != len(self.target_teeth):
                        continue

                # 保存样本信息
                matched_samples.append(
                    {
                        "prompt_text": prompt_text,
                        "prompt_raw": instructions[0].get("raw", ""),
                        "tooth_set": sorted(list(tooth_set)),
                        "anns": anns,
                        "image_info": image_info,
                    }
                )
            except Exception:
                continue

        return matched_samples

    @staticmethod
    def _normalize_prompt_text(prompt_text: str) -> str:
        """
        对提示词做轻量归一化，方便后续分类（不影响实际送入模型的原始文本）。
        Light normalization for prompt-type classification only (does NOT change model input).
        """
        t = (prompt_text or "").strip().lower()

        # 常见中文动作词/礼貌前缀：去掉这类前缀，有利于把“分割下牙”等归到同一类。
        # Chinese action/polite prefixes: strip for stable bucketing.
        t = re.sub(
            r"^(请|帮我|麻烦)?\s*(分割|圈出|标注|勾画|分割出|分割一下)\s*", "", t
        )
        return t

    @staticmethod
    def _prompt_signature(prompt_text: str, length: int = 8) -> str:
        """对提示词生成稳定短签名，避免输出文件名覆盖 / Stable short hash to avoid overwrites."""
        digest = hashlib.sha1((prompt_text or "").encode("utf-8")).hexdigest()
        return digest[: max(1, int(length))]

    @staticmethod
    def _sanitize_prompt_for_filename(prompt_text: str, max_len: int = 80) -> str:
        """
        将提示词清洗为可用文件名片段（尽量保留中英文可读性）。
        Sanitize prompt to be filesystem-friendly while keeping it readable.
        """
        t = (prompt_text or "").strip()
        if not t:
            return "empty_prompt"

        # whitespace -> underscore
        t = re.sub(r"\s+", "_", t)
        # remove quotes
        t = t.replace('"', "").replace("'", "")
        # replace path separators and other unsafe chars
        t = re.sub(r"[\\/:\*\?\<\>\|\r\n\t]+", "_", t)
        # keep CJK + word chars + dash + underscore; replace the rest
        t = re.sub(r"[^\w\u4e00-\u9fff\-]+", "_", t, flags=re.UNICODE)
        t = re.sub(r"_+", "_", t).strip("_")
        if not t:
            t = "prompt"
        return t[: max(1, int(max_len))]

    @staticmethod
    def _find_font_path() -> Optional[str]:
        """
        尝试寻找支持中文的字体文件（存在则用于渲染提示词，避免OpenCV putText显示???）。
        Try to locate a CJK-capable font for prompt rendering.
        """
        candidates = [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.otf",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.otf",
            "/usr/share/fonts/truetype/noto/NotoSansCJKsc-Regular.otf",
            "/usr/share/fonts/truetype/arphic/ukai.ttc",
            "/usr/share/fonts/truetype/arphic/uming.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
        for p in candidates:
            if os.path.exists(p):
                return p
        return None

    @classmethod
    def _draw_text_pil(
        cls,
        bgr: np.ndarray,
        text: str,
        xy: Tuple[int, int],
        font_size: int = 20,
        color: Tuple[int, int, int] = (255, 255, 255),
    ) -> np.ndarray:
        """
        使用PIL绘制文字（支持中文，依赖字体）。
        Draw text with PIL to support CJK (if font is available).
        """
        if not text:
            return bgr

        font_path = cls._find_font_path()
        if not font_path:
            return bgr

        try:
            font = ImageFont.truetype(font_path, font_size)
        except Exception:
            return bgr

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        draw = ImageDraw.Draw(pil_img)
        draw.text(xy, text, font=font, fill=(color[2], color[1], color[0]))
        out = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        return out

    @classmethod
    def _draw_text(
        cls,
        bgr: np.ndarray,
        text: str,
        org: Tuple[int, int],
        font_scale: float = 0.6,
        color: Tuple[int, int, int] = (255, 255, 255),
        thickness: int = 1,
    ) -> np.ndarray:
        """
        文字绘制统一入口：优先用PIL（若有字体），否则回退OpenCV。
        Unified text drawing: prefer PIL (with font), fallback to OpenCV.
        """
        out = cls._draw_text_pil(
            bgr, text, org, font_size=int(32 * font_scale), color=color
        )
        if out is not bgr:
            return out
        cv2.putText(
            out,
            text,
            org,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA,
        )
        return out

    @classmethod
    def _classify_prompt_type(cls, prompt_text: str) -> str:
        """
        将多目标提示词分类到 type1~type5

        type1: tooth9 and tooth15 and tooth26 and tooth27
        type2: tooth 9 and tooth 15 and tooth 26 and tooth 27
        type3: 9 and 15 and 26 and 27
        type4: upper left central incisor and upper left second molar...
        type5: UL central incisor and UL second molar...
        """
        t = cls._normalize_prompt_text(prompt_text)

        def _has_cjk(s: str) -> bool:
            return re.search(r"[\u4e00-\u9fff]", s) is not None

        def _contains_any(s: str, keywords: Tuple[str, ...]) -> bool:
            return any(k in s for k in keywords)

        # Type 1: tooth9 and tooth15（紧凑）
        if re.match(r"^tooth\d+(\s+and\s+tooth\d+)*$", t):
            return "type1"
        # Type 2: tooth 9 and tooth 15（空格）
        if re.match(r"^tooth\s+\d+(\s+and\s+tooth\s+\d+)*$", t):
            return "type2"
        # Type 3: 9 and 15（纯数字）
        if re.match(r"^\d+(\s+and\s+\d+)*$", t):
            return "type3"
        # Type 5: UL ... and UR ...（缩写）
        if re.search(r"\b(ur|ul|lr|ll)\b", t):
            return "type5"

        # Chinese / mixed formats (previously became "unknown" and caused overwrite issues)
        if _has_cjk(t):
            # 更细粒度的方向信息优先 / directional buckets first
            if "左上" in t:
                return "cn_upper_left"
            if "右上" in t:
                return "cn_upper_right"
            if "左下" in t:
                return "cn_lower_left"
            if "右下" in t:
                return "cn_lower_right"

            # 全口牙 / all teeth
            if _contains_any(t, ("全口", "所有牙齿", "全部牙齿", "全口牙齿")):
                return "cn_teeth_all"

            # 上/下颌（不区分左右） / upper & lower jaw (non-directional)
            if _contains_any(t, ("上颌", "上顎", "上牙", "上排")):
                return "cn_upper"
            if _contains_any(t, ("下颌", "下顎", "下牙", "下排")):
                return "cn_lower"

            # 中文连接词：tooth2和tooth28 / 2和28
            if re.match(r"^tooth\d+(\s*(和|与)\s*tooth\d+)+$", t):
                return "cn_tooth_and"
            if re.match(r"^\d+(\s*(和|与)\s*\d+)+$", t):
                return "cn_digits_and"

            return "cn_other"

        # Type 4: upper/lower right/left（完整解剖学名称）
        if any(k in t for k in ("upper", "lower", "right", "left")):
            return "type4"

        return "unknown"

    def _prepare_input(self, image_path: str, text_prompt: str):
        """准备模型输入"""
        # 加载图像
        image = Image.open(image_path).convert("RGB")
        original_height = image.height
        original_width = image.width

        # 构建 data_dict
        data_dict = {
            "file_name": image_path,
            "height": original_height,
            "width": original_width,
            "image_id": 0,
        }

        # 使用图像处理器
        if isinstance(self.image_processor, dict):
            processor = self.image_processor["instance"]
        else:
            processor = self.image_processor

        data_dict = processor.preprocess(data_dict, mask_format="bitmask")

        # 构建对话
        conv = conversation_lib.default_conversation.copy()
        conv.messages = []

        prefix_inst = "This is an image <image>, Please doing Referring Segmentation according to the following instruction:"
        sources = [
            [
                {"from": "human", "value": prefix_inst + "\n<refer>"},
                {"from": "gpt", "value": "\nSure, the segmentation result is <seg>"},
            ]
        ]

        # 预处理对话文本
        text_dict = self._preprocess_llama2(sources, self.tokenizer)
        input_ids = text_dict["input_ids"][0]
        labels = text_dict["labels"][0]

        # 预处理引用指令
        token_refer_id = self._preprocess_referring_instruction(text_prompt)

        # 标记引用 embedding 位置
        refer_embedding_indices = torch.zeros_like(input_ids)
        refer_embedding_indices[input_ids == REFER_TOKEN_INDEX] = 1

        # 准备 padding_mask
        padding_mask = data_dict.get("padding_mask")
        if padding_mask is None:
            if "image" in data_dict and hasattr(data_dict["image"], "shape"):
                _, proc_h, proc_w = data_dict["image"].shape
                padding_mask = np.zeros((proc_h, proc_w), dtype=bool)
            else:
                padding_mask = np.zeros((original_height, original_width), dtype=bool)

        batch = {
            "input_ids": input_ids.unsqueeze(0).cuda(),
            "attention_mask": (input_ids != self.tokenizer.pad_token_id)
            .long()
            .unsqueeze(0)
            .cuda(),
            "images": data_dict["image"].unsqueeze(0).cuda(),
            "seg_info": [
                {
                    "file_name": image_path,
                    "height": data_dict.get("height", original_height),
                    "width": data_dict.get("width", original_width),
                    "padding_mask": padding_mask,
                    "image_id": data_dict.get("image_id", 0),
                }
            ],
            "token_refer_id": [token_refer_id.cuda()],
            "refer_embedding_indices": [refer_embedding_indices.cuda()],
            "labels": labels.unsqueeze(0).cuda(),
        }

        return batch, image

    def _preprocess_referring_instruction(self, instruction, REFER_token="[SEG]"):
        """预处理引用指令"""
        tokenized = self.tokenizer.encode(instruction, add_special_tokens=False)
        tokenized = tokenized + [
            self.tokenizer.encode(REFER_token, add_special_tokens=False)[0]
        ]
        return torch.tensor(tokenized)

    def _tokenizer_special_tokens(
        self,
        prompt,
        tokenizer,
        image_token_index=IMAGE_TOKEN_INDEX,
        seg_token_index=SEG_TOKEN_INDEX,
        cls_token_index=CLS_TOKEN_INDEX,
        region_token_index=REGION_TOKEN_INDEX,
        refer_token_index=REFER_TOKEN_INDEX,
        return_tensors=None,
    ):
        """处理特殊 token"""
        import re

        input_ids = []
        special_token_map = {
            "<image>": image_token_index,
            "<seg>": seg_token_index,
            "<cls>": cls_token_index,
            "<region>": region_token_index,
            "<refer>": refer_token_index,
        }
        prompt_chunks = re.split("(<image>|<seg>|<cls>|<region>|<refer>)", prompt)

        for chunk in prompt_chunks:
            if chunk in special_token_map:
                input_ids.append(special_token_map[chunk])
            else:
                input_ids.extend(tokenizer.encode(chunk, add_special_tokens=False))

        if return_tensors is not None:
            if return_tensors == "pt":
                return torch.tensor(input_ids, dtype=torch.long).squeeze()
            raise ValueError(f"Unsupported tensor type: {return_tensors}")
        else:
            return input_ids

    def _preprocess_llama2(self, sources, tokenizer):
        """使用 LLaMA2 格式预处理对话"""
        conv = conversation_lib.default_conversation.copy()
        roles = {"human": conv.roles[0], "gpt": conv.roles[1]}

        conversations = []
        for i, source in enumerate(sources):
            if roles[source[0]["from"]] != conv.roles[0]:
                source = source[1:]

            conv.messages = []
            for j, sentence in enumerate(source):
                role = roles[sentence["from"]]
                assert role == conv.roles[j % 2], f"{i}"
                conv.append_message(role, sentence["value"])
            conversations.append(conv.get_prompt())

        input_ids = torch.stack(
            [
                self._tokenizer_special_tokens(prompt, tokenizer, return_tensors="pt")
                for prompt in conversations
            ],
            dim=0,
        )

        targets = input_ids.clone()

        # Mask 标签
        sep = "[/INST] "
        for conversation, target in zip(conversations, targets):
            total_len = int(target.ne(tokenizer.pad_token_id).sum())

            rounds = conversation.split(conv.sep2)

            if conv.version == "phi":
                cur_len = 0
                target[:cur_len] = IGNORE_INDEX
                idx = 0
                for i, rou in enumerate(rounds):
                    if rou == "":
                        continue

                    parts = rou.split(sep)
                    if len(parts) != 2:
                        break
                    parts[0] += sep

                    if idx > 0:
                        round_len = (
                            len(self._tokenizer_special_tokens(rou, tokenizer)) + 2
                        )
                    else:
                        round_len = (
                            len(self._tokenizer_special_tokens(rou, tokenizer)) + 1
                        )
                    if idx > 0:
                        instruction_len = len(
                            self._tokenizer_special_tokens(parts[0], tokenizer)
                        )
                    else:
                        instruction_len = (
                            len(self._tokenizer_special_tokens(parts[0], tokenizer)) - 1
                        )

                    target[cur_len : cur_len + instruction_len] = IGNORE_INDEX

                    cur_len += round_len
                    idx += 1
                target[cur_len:] = IGNORE_INDEX
            else:
                cur_len = 1
                target[:cur_len] = IGNORE_INDEX
                for i, rou in enumerate(rounds):
                    if rou == "":
                        continue

                    parts = rou.split(sep)
                    if len(parts) != 2:
                        break
                    parts[0] += sep
                    round_len = len(self._tokenizer_special_tokens(rou, tokenizer))
                    instruction_len = (
                        len(self._tokenizer_special_tokens(parts[0], tokenizer)) - 2
                    )

                    target[cur_len : cur_len + instruction_len] = IGNORE_INDEX

                    cur_len += round_len
                target[cur_len:] = IGNORE_INDEX

        return dict(
            input_ids=input_ids,
            labels=targets,
        )

    def _run_inference(
        self, image_path: str, text_prompt: str
    ) -> Tuple[np.ndarray, np.ndarray, int, int]:
        """
        运行模型推理
        返回：(pred_masks, scores, image_height, image_width)
        """
        batch, pil_image = self._prepare_input(image_path, text_prompt)

        with torch.no_grad():
            outputs = self.model.eval_seg(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                images=batch["images"].float(),
                seg_info=batch["seg_info"],
                token_refer_id=batch["token_refer_id"],
                refer_embedding_indices=batch["refer_embedding_indices"],
                labels=batch["labels"],
            )
        # 直接print(outputs)会输出原始对象，可能格式不友好。可根据实际需求，进一步格式化或只输出关键信息。
        print("模型eval_seg输出结果类型:", type(outputs))
        if isinstance(outputs, list) and outputs and "instances" in outputs[0]:
            print("输出包含键:", outputs[0].keys())
            print("pred_masks shape:", outputs[0]["instances"].pred_masks.shape)
            print("scores shape:", outputs[0]["instances"].scores.shape)
        else:
            print("outputs内容:", outputs)
        # 提取预测掩码
        pred_masks = outputs[0]["instances"].pred_masks.cpu().numpy()
        scores = outputs[0]["instances"].scores.cpu().numpy()

        # 获取图像尺寸
        image = cv2.imread(image_path)
        h, w = image.shape[:2]

        return pred_masks, scores, h, w

    def _get_gt_mask(
        self, polygons: List, ann_w: int, ann_h: int, out_h: int, out_w: int
    ) -> np.ndarray:
        """根据 polygon 栅格化为 mask"""
        sx = float(out_w) / float(ann_w)
        sy = float(out_h) / float(ann_h)

        mask = np.zeros((out_h, out_w), dtype=np.uint8)
        for poly in polygons:
            if not isinstance(poly, list) or len(poly) < 6:
                continue
            pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
            pts[:, 0] *= sx
            pts[:, 1] *= sy
            pts = np.round(pts).astype(np.int32)
            pts[:, 0] = np.clip(pts[:, 0], 0, out_w - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, out_h - 1)
            cv2.fillPoly(mask, [pts], 1)
        return mask

    def _compute_iou(self, mask_a: np.ndarray, mask_b: np.ndarray) -> float:
        """计算两个二值 mask 的 IoU"""
        a = mask_a.astype(bool)
        b = mask_b.astype(bool)
        inter = np.logical_and(a, b).sum()
        union = np.logical_or(a, b).sum()
        return float(inter / (union + 1e-6))

    def _match_masks(self, pred_masks: np.ndarray, gt_masks: List[np.ndarray]) -> Dict:
        """
        使用匈牙利算法匹配预测mask和GT mask

        返回：{
            'matched_pairs': [(pred_idx, gt_idx, iou), ...],
            'unmatched_preds': [pred_idx, ...],
            'unmatched_gts': [gt_idx, ...]
        }
        """
        n_pred = len(pred_masks)
        n_gt = len(gt_masks)

        if n_pred == 0:
            return {
                "matched_pairs": [],
                "unmatched_preds": [],
                "unmatched_gts": list(range(n_gt)),
            }

        if n_gt == 0:
            return {
                "matched_pairs": [],
                "unmatched_preds": list(range(n_pred)),
                "unmatched_gts": [],
            }

        # 计算IoU矩阵
        iou_matrix = np.zeros((n_pred, n_gt))
        for i in range(n_pred):
            for j in range(n_gt):
                iou_matrix[i, j] = self._compute_iou(pred_masks[i], gt_masks[j])

        # 使用匈牙利算法找最优匹配（最大化IoU）
        # linear_sum_assignment 默认最小化，所以用负IoU
        pred_indices, gt_indices = linear_sum_assignment(-iou_matrix)

        # 构建匹配结果
        matched_pairs = []
        for pred_idx, gt_idx in zip(pred_indices, gt_indices):
            iou = iou_matrix[pred_idx, gt_idx]
            matched_pairs.append((int(pred_idx), int(gt_idx), float(iou)))

        # 找未匹配的
        matched_pred_set = set(pred_indices)
        matched_gt_set = set(gt_indices)
        unmatched_preds = [i for i in range(n_pred) if i not in matched_pred_set]
        unmatched_gts = [i for i in range(n_gt) if i not in matched_gt_set]

        return {
            "matched_pairs": matched_pairs,
            "unmatched_preds": unmatched_preds,
            "unmatched_gts": unmatched_gts,
        }

    @staticmethod
    def _overlay_mask(
        bgr: np.ndarray, mask: np.ndarray, color: Tuple[int, int, int], alpha: float
    ) -> np.ndarray:
        """在 BGR 图上叠加 mask（半透明）"""
        out = bgr.copy()
        if mask is None:
            return out
        m = mask.astype(np.uint8)
        if m.max() <= 1:
            m = m * 255
        m = (m > 0).astype(np.uint8)
        if m.sum() == 0:
            return out
        overlay = np.zeros_like(out, dtype=np.uint8)
        overlay[:] = np.array(color, dtype=np.uint8)
        idx = m.astype(bool)
        out[idx] = (out[idx] * (1.0 - alpha) + overlay[idx] * alpha).astype(np.uint8)
        return out

    @staticmethod
    def _draw_mask_contour(
        bgr: np.ndarray,
        mask: np.ndarray,
        color: Tuple[int, int, int],
        thickness: int = 2,
    ) -> np.ndarray:
        """绘制 mask 轮廓"""
        out = bgr.copy()
        if mask is None:
            return out
        m = (mask.astype(np.uint8) > 0).astype(np.uint8) * 255
        if m.sum() == 0:
            return out
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(out, contours, -1, color, thickness)
        return out

    def _get_timestamp(self) -> str:
        """生成时间戳字符串 (YYYYMMDD_HHMMSS)"""
        from datetime import datetime

        return datetime.now().strftime("%Y%m%d_%H%M%S")

    def _build_save_paths(
        self, image_name: str, tooth_ids: List[int]
    ) -> Tuple[Path, str]:
        """
        构建分层保存路径

        返回：(save_dir, run_id)
        - save_dir: {output_dir}/{image_stem}/{tooth_set}_{timestamp}/
        - run_id: 用于文件命名的标识符
        """
        image_stem = Path(image_name).stem
        teeth_str = "_".join(map(str, tooth_ids))
        timestamp = self._get_timestamp()

        # 构建路径: {output_dir}/{image_stem}/{teeth_str}_{timestamp}/
        save_dir = self.output_dir / image_stem / f"{teeth_str}_{timestamp}"
        save_dir.mkdir(parents=True, exist_ok=True)

        return save_dir, f"{teeth_str}_{timestamp}"

    def _visualize_multi_target(
        self,
        image_name: str,
        prompt_type: str,
        prompt_text: str,
        base_bgr: np.ndarray,
        gt_masks: List[np.ndarray],
        pred_masks: List[np.ndarray],
        tooth_ids: List[int],
        ious: List[float],
        mean_iou: float,
        save_dir: Path,
    ) -> None:
        """
        保存多目标的 Pred vs GT 对比可视化

        左侧：GT（多个牙齿用不同颜色）
        右侧：Pred（多个牙齿用不同颜色）
        """
        if not self.args.save_visualization:
            return

        # 创建GT可视化
        gt_vis = base_bgr.copy()
        for i, (tooth_id, gt_mask) in enumerate(zip(tooth_ids, gt_masks)):
            color = self.TOOTH_COLORS[i % len(self.TOOTH_COLORS)]
            gt_vis = self._overlay_mask(gt_vis, gt_mask, color, alpha=0.4)
            gt_vis = self._draw_mask_contour(gt_vis, gt_mask, color, thickness=2)

        # 创建Pred可视化
        pred_vis = base_bgr.copy()
        for i, (tooth_id, pred_mask) in enumerate(zip(tooth_ids, pred_masks)):
            color = self.TOOTH_COLORS[i % len(self.TOOTH_COLORS)]
            if pred_mask is not None:
                pred_vis = self._overlay_mask(pred_vis, pred_mask, color, alpha=0.4)
                pred_vis = self._draw_mask_contour(
                    pred_vis, pred_mask, color, thickness=2
                )
            # 绘制GT轮廓作为参考
            pred_vis = self._draw_mask_contour(
                pred_vis, gt_masks[i], (128, 128, 128), thickness=1
            )

        # 组装左右对比图
        canvas = np.concatenate([gt_vis, pred_vis], axis=1)
        h, w = canvas.shape[:2]
        cv2.line(canvas, (w // 2, 0), (w // 2, h), (255, 255, 255), 2)

        # 添加标题
        canvas = self._draw_text(
            canvas, "GT", (10, 35), font_scale=1.0, color=(255, 255, 255), thickness=2
        )
        canvas = self._draw_text(
            canvas,
            "Pred",
            (w // 2 + 10, 35),
            font_scale=1.0,
            color=(255, 255, 255),
            thickness=2,
        )

        # 添加信息
        teeth_str = "_".join(map(str, tooth_ids))
        header = f"{Path(image_name).name} | Teeth: {teeth_str} | {prompt_type} | Mean IoU={mean_iou:.3f}"
        canvas = self._draw_text(
            canvas, header, (10, 70), font_scale=0.7, color=(255, 255, 255), thickness=2
        )

        # 显示每个牙齿的IoU
        y_offset = 105
        for i, (tooth_id, iou) in enumerate(zip(tooth_ids, ious)):
            color = self.TOOTH_COLORS[i % len(self.TOOTH_COLORS)]
            text = f"Tooth{tooth_id}: IoU={iou:.3f}"
            canvas = self._draw_text(
                canvas, text, (10, y_offset), font_scale=0.6, color=color, thickness=2
            )
            y_offset += 30

        # 右上角显示提示词（OpenCV对中文可能显示???，优先用PIL渲染）
        prompt_display = (
            prompt_text if len(prompt_text) <= 80 else prompt_text[:77] + "..."
        )
        prompt_label = f'Prompt: "{prompt_display}"'
        # 放在整张图右上角，便于识别 / top-right corner
        x_right = max(10, canvas.shape[1] - 10 - min(1200, int(len(prompt_label) * 12)))
        canvas = self._draw_text(
            canvas,
            prompt_label,
            (x_right, 30),
            font_scale=0.6,
            color=(255, 255, 255),
            thickness=2,
        )

        # 保存 - 使用简化的文件名: {prompt_type}_{idx}.png
        out_name = f"{prompt_type}.png"
        out_path = save_dir / out_name
        cv2.imwrite(str(out_path), canvas)

    def evaluate(self):
        """执行评估"""
        if not self.dataset_samples:
            print("❌ 没有找到匹配的多目标样本")
            return []

        image_path = str(Path(self.args.image_folder) / self.args.image_name)
        if not os.path.exists(image_path):
            print(f"❌ 图像文件不存在: {image_path}")
            return []

        # 读取图像
        image = cv2.imread(image_path)
        h, w = image.shape[:2]

        print(f"\n{'=' * 80}")
        print(f"📷 评估图像: {self.args.image_name}")
        if self.target_teeth:
            print(f"🎯 牙齿组合: {self.target_teeth}")
        else:
            print("🎯 牙齿组合: Prompts模式（每条提示词使用其对应GT）")
        print(f"📊 提示词数量: {len(self.dataset_samples)}")
        print(f"{'=' * 80}\n")

        # 构建保存目录结构
        # 主目录: {output_dir}/{image_stem}/
        image_stem = Path(self.args.image_name).stem
        main_save_dir = self.output_dir / image_stem
        main_save_dir.mkdir(parents=True, exist_ok=True)

        # 用于跟踪不同 tooth_set 的子目录
        tooth_set_dirs: Dict[Tuple[int, ...], Path] = {}
        current_save_dir = main_save_dir

        # 存储所有结果
        all_results = []

        # 对每种提示词进行评估
        for idx, sample in enumerate(self.dataset_samples, 1):
            prompt_text = sample["prompt_text"]
            prompt_raw = sample["prompt_raw"]
            prompt_type = self._classify_prompt_type(prompt_text)

            # prompts 模式：每条提示词使用自己的 tooth_set / GT
            # prompts mode: each prompt uses its own tooth_set / GT.
            tooth_ids = (
                self.target_teeth
                if self.target_teeth
                else sorted([int(x) for x in (sample.get("tooth_set") or [])])
            )
            if not tooth_ids:
                print(
                    f'[{idx}/{len(self.dataset_samples)}] 评估提示词({prompt_type}): "{prompt_text}" ... ❌ 错误: tooth_set为空'
                )
                continue

            # 根据 tooth_set 获取或创建子目录
            tooth_set_key = tuple(tooth_ids)
            if tooth_set_key not in tooth_set_dirs:
                teeth_str = "_".join(map(str, tooth_ids))
                timestamp = self._get_timestamp()
                tooth_set_dir = main_save_dir / f"{teeth_str}_{timestamp}"
                tooth_set_dir.mkdir(parents=True, exist_ok=True)
                tooth_set_dirs[tooth_set_key] = tooth_set_dir
                print(f"📁 创建保存目录: {tooth_set_dir}")
            current_save_dir = tooth_set_dirs[tooth_set_key]

            image_info = sample["image_info"]
            ann_w = int(image_info.get("width", w))
            ann_h = int(image_info.get("height", h))

            gt_masks_dict = {}
            for ann in sample["anns"]:
                category_id = ann.get("category_id")
                if category_id in tooth_ids:
                    seg = ann.get("segmentation")
                    if seg:
                        gt_mask = self._get_gt_mask(seg, ann_w, ann_h, h, w)
                        gt_masks_dict[category_id] = gt_mask

            gt_masks = [gt_masks_dict.get(tooth_id) for tooth_id in tooth_ids]

            print(
                f'[{idx}/{len(self.dataset_samples)}] 评估提示词({prompt_type}): "{prompt_text}"',
                end=" ... ",
            )

            try:
                # 运行推理
                pred_masks, scores, _, _ = self._run_inference(image_path, prompt_text)

                # 调整预测mask到原图尺寸
                resized_pred_masks = []
                for m in pred_masks:
                    resized_pred_masks.append(
                        cv2.resize(
                            m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
                        )
                    )

                # 匹配预测mask和GT mask
                match_result = self._match_masks(resized_pred_masks, gt_masks)

                # 构建每个牙齿的结果
                tooth_ious = []
                matched_pred_masks = []

                for gt_idx, tooth_id in enumerate(tooth_ids):
                    # 找到匹配的预测mask
                    matched_pred_idx = None
                    matched_iou = 0.0

                    for pred_idx, matched_gt_idx, iou in match_result["matched_pairs"]:
                        if matched_gt_idx == gt_idx:
                            matched_pred_idx = pred_idx
                            matched_iou = iou
                            break

                    tooth_ious.append(matched_iou)

                    if matched_pred_idx is not None:
                        matched_pred_masks.append(resized_pred_masks[matched_pred_idx])
                    else:
                        matched_pred_masks.append(None)

                # 计算平均IoU
                mean_iou = np.mean(tooth_ious)
                detection_rate = sum(
                    1 for iou in tooth_ious if iou >= self.args.iou_threshold
                ) / len(tooth_ious)

                print(
                    f"✅ Mean IoU={mean_iou:.3f}, Detection Rate={detection_rate:.1%}"
                )

                # 可视化
                self._visualize_multi_target(
                    image_name=self.args.image_name,
                    prompt_type=prompt_type,
                    prompt_text=prompt_text,
                    base_bgr=image,
                    gt_masks=gt_masks,
                    pred_masks=matched_pred_masks,
                    tooth_ids=tooth_ids,
                    ious=tooth_ious,
                    mean_iou=mean_iou,
                    save_dir=current_save_dir,
                )

                # 保存结果
                result_record = {
                    "image": self.args.image_name,
                    "tooth_set": str(tooth_ids),
                    "prompt_type": prompt_type,
                    "prompt_text": prompt_text,
                    "prompt_raw": prompt_raw,
                    "prompt_sig": self._prompt_signature(prompt_text, length=8),
                    "mean_iou": mean_iou,
                    "detection_rate": detection_rate,
                    "num_predictions": len(pred_masks),
                }

                # 添加每个牙齿的IoU
                for tooth_id, iou in zip(tooth_ids, tooth_ious):
                    result_record[f"tooth{tooth_id}_iou"] = iou

                all_results.append(result_record)

            except Exception as e:
                print(f"❌ 错误: {str(e)}")
                import traceback

                traceback.print_exc()

        # 输出结果
        self._output_results(all_results, tooth_set_dirs)

        return all_results

    def _output_results(
        self,
        results: List[Dict],
        tooth_set_dirs: Optional[Dict[Tuple[int, ...], Path]] = None,
    ):
        """输出评估结果

        Args:
            results: 所有评估结果
            tooth_set_dirs: 每个tooth_set对应的保存目录（可选）
        """
        if not results:
            print("\n⚠️  没有有效结果")
            return

        # 1. 打印统计摘要
        self._print_summary(results)

        # 构建主保存目录
        image_stem = Path(self.args.image_name).stem
        main_save_dir = self.output_dir / image_stem

        # 生成时间戳用于汇总文件名
        timestamp = self._get_timestamp()

        # 2. 导出CSV - 主汇总文件
        if self.args.export_csv:
            # 保存主汇总文件
            csv_path = main_save_dir / f"{image_stem}_all_results_{timestamp}.csv"
            self._export_csv(csv_path, results)
            print(f"\n💾 主汇总CSV结果已保存: {csv_path}")

            # 如果提供了tooth_set_dirs，为每个tooth_set单独保存结果
            if tooth_set_dirs:
                for tooth_set, save_dir in tooth_set_dirs.items():
                    teeth_str = "_".join(map(str, tooth_set))
                    # 过滤出该tooth_set的结果
                    subset_results = [
                        r for r in results if r.get("tooth_set") == str(list(tooth_set))
                    ]
                    if subset_results:
                        subset_csv_path = save_dir / f"results_{teeth_str}.csv"
                        self._export_csv(subset_csv_path, subset_results)
                        print(f"💾 子目录CSV结果已保存: {subset_csv_path}")

        # 3. 导出JSON - 主汇总文件
        if self.args.export_json:
            # 保存主汇总文件
            json_path = main_save_dir / f"{image_stem}_all_results_{timestamp}.json"
            self._export_json(json_path, results)
            print(f"💾 主汇总JSON结果已保存: {json_path}")

            # 如果提供了tooth_set_dirs，为每个tooth_set单独保存结果
            if tooth_set_dirs:
                for tooth_set, save_dir in tooth_set_dirs.items():
                    teeth_str = "_".join(map(str, tooth_set))
                    # 过滤出该tooth_set的结果
                    subset_results = [
                        r for r in results if r.get("tooth_set") == str(list(tooth_set))
                    ]
                    if subset_results:
                        subset_json_path = save_dir / f"results_{teeth_str}.json"
                        self._export_json(subset_json_path, subset_results)

    def _print_summary(self, results: List[Dict]):
        """打印统计摘要"""
        print(f"\n\n{'=' * 80}")
        print(f"📊 多目标提示词性能摘要")
        print(f"{'=' * 80}")
        print(f"图像: {self.args.image_name}")
        if self.target_teeth:
            print(f"牙齿组合: {self.target_teeth}")
        else:
            print("牙齿组合: Prompts模式（每条提示词可能不同）")

        # 按提示词类型分组
        by_type = defaultdict(list)
        for r in results:
            by_type[r["prompt_type"]].append(r)

        if not by_type:
            print("⚠️  没有有效结果")
            return

        # 计算每种类型的统计
        print(
            f"\n{'Prompt Type':<15} {'Mean IoU':<12} {'Detection Rate':<15} {'Example':<40}"
        )
        print("-" * 80)

        type_stats = []
        for ptype in sorted(by_type.keys()):
            records = by_type[ptype]
            avg_mean_iou = np.mean([r["mean_iou"] for r in records])
            avg_detection_rate = np.mean([r["detection_rate"] for r in records])

            # 获取示例文本
            example_text = records[0]["prompt_text"]
            if len(example_text) > 37:
                example_text = example_text[:34] + "..."

            type_stats.append(
                {
                    "type": ptype,
                    "example": example_text,
                    "avg_mean_iou": avg_mean_iou,
                    "avg_detection_rate": avg_detection_rate,
                }
            )

            print(
                f"{ptype:<15} {avg_mean_iou:<12.3f} {avg_detection_rate:<15.1%} {example_text:<40}"
            )

        print("-" * 80)

        # 总体统计
        overall_mean_iou = np.mean([r["mean_iou"] for r in results])
        overall_detection_rate = np.mean([r["detection_rate"] for r in results])

        print(
            f"{'Overall Average':<15} {overall_mean_iou:<12.3f} {overall_detection_rate:<15.1%}"
        )
        print()

        # 最佳/最差提示词类型
        if len(type_stats) > 1:
            best_type = max(type_stats, key=lambda x: x["avg_mean_iou"])
            worst_type = min(type_stats, key=lambda x: x["avg_mean_iou"])

            print(
                f"🏆 最佳提示词类型: {best_type['type']} (Mean IoU={best_type['avg_mean_iou']:.3f})"
            )
            print(
                f"⚠️  最差提示词类型: {worst_type['type']} (Mean IoU={worst_type['avg_mean_iou']:.3f})"
            )

        # 每个牙齿的平均IoU
        # 各牙齿平均IoU：仅当所有结果的 tooth_set 相同才展示
        tooth_sets = {r.get("tooth_set", "") for r in results}
        if len(tooth_sets) == 1 and self.target_teeth:
            print(f"\n📊 各牙齿平均IoU:")
            for tooth_id in self.target_teeth:
                key = f"tooth{tooth_id}_iou"
                if key in results[0]:
                    avg_iou = np.mean([r[key] for r in results])
                    print(f"  Tooth {tooth_id}: {avg_iou:.3f}")
        else:
            print("\n📊 各牙齿平均IoU: Prompts模式下 tooth_set 不固定，已跳过该统计")

        print(f"\n{'=' * 80}\n")

    def _export_csv(self, csv_path: Path, results: List[Dict]):
        """导出CSV格式结果"""
        if not results:
            return

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            # 动态构建字段名
            fieldnames = [
                "image",
                "tooth_set",
                "prompt_type",
                "prompt_text",
                "prompt_raw",
                "prompt_sig",
                "mean_iou",
                "detection_rate",
                "num_predictions",
            ]

            # 添加每个牙齿的IoU字段（Prompts模式下不同记录可能不同 tooth_set）
            tooth_ids = set()
            for r in results:
                for k in r.keys():
                    if k.startswith("tooth") and k.endswith("_iou"):
                        m = re.match(r"^tooth(\d+)_iou$", k)
                        if m:
                            tooth_ids.add(int(m.group(1)))
            for tooth_id in sorted(tooth_ids):
                fieldnames.append(f"tooth{tooth_id}_iou")

            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)

    def _export_json(self, json_path: Path, results: List[Dict]):
        """导出JSON格式结果"""
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)


def main():
    """主函数"""
    parser = transformers.HfArgumentParser(MultiTargetPromptRobustnessArgs)
    args = parser.parse_args_into_dataclasses()[0]

    # 创建评估器
    evaluator = MultiTargetPromptRobustnessEvaluator(args)

    # 执行评估
    results = evaluator.evaluate()

    if results:
        print(f"\n{'=' * 80}")
        print(f"✅ 评估完成！")
        print(f"📊 总共评估了 {len(results)} 种提示词格式")
        print(f"📁 结果保存在: {args.output_dir}")
        print(f"{'=' * 80}\n")
    else:
        print("\n❌ 评估失败或没有结果")


if __name__ == "__main__":
    main()
