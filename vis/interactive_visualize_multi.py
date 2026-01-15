#!/usr/bin/env python3
"""
PSALM Teeth 多目标（multi-instance）交互式可视化工具

目标 / Goal
------------
针对 `teeth_refcoco_multi` 这类“一个文本 -> 多个目标实例(anns)”的数据格式，进行一次前向推理，
并把模型输出的多个 instance mask 以不同颜色叠加展示；可选同时叠加 GT 多实例 mask 便于对比。

与 `vis/interactive_visualize.py` 的区别 / Differences
----------------------------------------------------
`interactive_visualize.py` 的“多目标”是把 `tooth13 and tooth24` 拆成多个子目标并多次推理。
本脚本则模拟 multi 数据集：**同一条指令只推理一次**，然后从输出的多个候选实例中取 Top-K（默认 K=target_count）。

使用方法 / Usage
---------------
1) 直接可视化一个样本（推荐）:
   python vis/interactive_visualize_multi.py --checkpoint ... --json_path ... --image_folder ...

2) 进入交互式循环:
   python vis/interactive_visualize_multi.py --interactive
   - 输入 `next` 随机抽样
   - 输入 `idx:123` 指定样本索引
   - 输入 `find:upper teeth` 按指令关键词搜索
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment

from psalm import conversation as conversation_lib
from psalm.constants import (
    CLS_TOKEN_INDEX,
    IGNORE_INDEX,
    IMAGE_TOKEN_INDEX,
    REFER_TOKEN_INDEX,
    REGION_TOKEN_INDEX,
    SEG_TOKEN_INDEX,
)
from psalm.model.builder import load_pretrained_model
from psalm.utils import disable_torch_init


@dataclass
class MultiInteractiveVisArgs:
    """多目标交互式可视化参数 / Args for multi-target visualization"""

    checkpoint: str = field(
        default="./checkpoint/PSALM_teeth_refcoco_multi/checkpoint-10000",
        metadata={"help": "模型checkpoint路径 / Model checkpoint path"},
    )
    json_path: str = field(
        default="./datasets/teeth_refcoco_multi/teeth_refcoco_multi_val.json",
        metadata={"help": "teeth_refcoco_multi 的 JSON 标注 / Dataset JSON"},
    )
    image_folder: str = field(
        default="/data/liuziye/tooth_datasets/2D/teeth-x-ray/COCO/val",
        metadata={"help": "图像目录 / Image folder"},
    )
    mask_config: str = field(
        default="./psalm/mask_config/maskformer2_swin_base_384_bs16_50ep.yaml",
        metadata={"help": "mask decoder 配置 / Mask decoder config"},
    )
    output_dir: str = field(
        default="./vis/output/teeth_multi",
        metadata={"help": "输出目录 / Output dir"},
    )

    # 指令如何选取 / How to pick an instruction sentence
    sent_mode: str = field(
        default="random",
        metadata={"help": "instruction 选择方式: random/first/concat"},
    )

    # 预测实例选择策略 / How to select predicted instances
    use_target_count: bool = field(
        default=True,
        metadata={"help": "优先使用样本的 target_count 作为 Top-K"},
    )
    topk: int = field(
        default=16,
        metadata={"help": "Top-K 备选（当没有 target_count 或 use_target_count=False 时）"},
    )
    score_thr: float = field(
        default=0.0,
        metadata={"help": "score 阈值过滤（在 Top-K 前应用）"},
    )
    diversity_iou: float = field(
        default=0.3,
        metadata={"help": "多实例去重：选择 Top-K 时要求两两 IoU < 阈值（避免重复选中同一颗牙）"},
    )
    min_mask_area: int = field(
        default=0,
        metadata={"help": "过滤太小的 mask（像素数），0 表示不过滤"},
    )

    show_gt: bool = field(
        default=True,
        metadata={"help": "是否显示 GT 多实例 mask / Show GT masks"},
    )
    seed: int = field(
        default=42,
        metadata={"help": "随机种子 / Random seed"},
    )

    # 交互 / Interactive
    interactive: bool = field(
        default=False,
        metadata={"help": "是否进入交互模式 / Interactive loop"},
    )
    sample_index: Optional[int] = field(
        default=None,
        metadata={"help": "指定样本索引（不指定则随机） / Sample index"},
    )

    # PSALM 对话模板 / Conversation template
    version: str = field(default="llava_phi")
    seg_task: str = field(default="referring")
    model_map_name: str = field(default="psalm")


class MultiTargetInteractiveVisualizer:
    """
    多目标（multi-instance）可视化器
    Multi-instance visualizer for Teeth RefCOCO Multi style.
    """

    def __init__(self, args: MultiInteractiveVisArgs):
        self.args = args
        self.output_dir = Path(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.result_counter = 0

        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

        self.dataset = self._load_dataset(args.json_path)
        if not self.dataset:
            raise RuntimeError(f"数据集为空或读取失败: {args.json_path}")

        print("\n" + "=" * 80)
        print("🦷 PSALM Teeth 多目标(一次推理，多实例输出) 可视化工具")
        print("=" * 80)
        print(f"📦 Checkpoint: {args.checkpoint}")
        print(f"🧾 Dataset: {args.json_path} (N={len(self.dataset)})")
        print(f"🖼️  Image folder: {args.image_folder}")
        print(f"📁 Output: {args.output_dir}")
        print("=" * 80 + "\n")

        print("⏳ 正在加载模型...")
        disable_torch_init()
        self.tokenizer, self.model, self.image_processor, _ = load_pretrained_model(
            args.checkpoint,
            None,
            args.model_map_name,
            model_args=args,
            mask_config=args.mask_config,
            device="cuda",
        )
        self.model.to(device="cuda", dtype=torch.float).eval()
        conversation_lib.default_conversation = conversation_lib.conv_templates[args.version]
        print("✅ 模型加载完成！\n")

        # 简单索引：便于 find: 查询 / Light index for find:
        self._instruction_index = self._build_instruction_index(self.dataset)

    def _load_dataset(self, json_path: str) -> List[Dict]:
        try:
            with open(json_path, "r") as f:
                data = json.load(f)
        except Exception as e:
            print(f"❌ 读取 JSON 失败: {json_path} ({e})")
            return []
        if not isinstance(data, list):
            print(f"❌ JSON 格式错误（不是 list）: {json_path}")
            return []
        return data

    def _build_instruction_index(self, data: List[Dict]) -> List[Tuple[int, str]]:
        """
        把每条样本可用的指令文本摊平成 (idx, sent) 列表，便于关键字搜索。
        Flatten instruction sentences for keyword search.
        """
        pairs: List[Tuple[int, str]] = []
        for idx, item in enumerate(data):
            ins_list = item.get("instruction") or []
            for ins in ins_list:
                if isinstance(ins, dict) and ins.get("sent"):
                    pairs.append((idx, str(ins["sent"])))
        return pairs

    def _pick_instruction(self, sample: Dict) -> str:
        ins_list = sample.get("instruction") or []
        sents = [ins.get("sent") for ins in ins_list if isinstance(ins, dict) and ins.get("sent")]
        if not sents:
            return ""

        mode = (self.args.sent_mode or "random").lower()
        if mode == "first":
            return str(sents[0])
        if mode == "concat":
            # 训练里可能会拼接多句；这里用简单拼接便于覆盖更多同义表达
            return " / ".join(str(s) for s in sents)
        # 默认 random
        return str(random.choice(sents))

    def _resolve_image_path(self, sample: Dict) -> str:
        """
        根据样本的 image 字段找到真实图像路径。
        Resolve image path from sample["image"] and args.image_folder.
        """
        image_name = (sample.get("image") or "").strip()
        if not image_name:
            image_info = sample.get("image_info") or {}
            image_name = (image_info.get("file_name") or "").strip()
        if not image_name:
            raise ValueError("样本缺少 image / image_info.file_name 字段")
        image_path = Path(self.args.image_folder) / image_name
        return str(image_path)

    def _preprocess_referring_instruction(self, instruction: str, refer_token: str = "[SEG]") -> torch.Tensor:
        """
        将 instruction token 化，并在末尾追加 [SEG] token（与训练/推理 pipeline 对齐）。
        Tokenize instruction and append [SEG].
        """
        tokenized = self.tokenizer.encode(instruction, add_special_tokens=False)
        tokenized = tokenized + [self.tokenizer.encode(refer_token, add_special_tokens=False)[0]]
        return torch.tensor(tokenized)

    def _tokenizer_special_tokens(
        self,
        prompt: str,
        tokenizer,
        image_token_index: int = IMAGE_TOKEN_INDEX,
        seg_token_index: int = SEG_TOKEN_INDEX,
        cls_token_index: int = CLS_TOKEN_INDEX,
        region_token_index: int = REGION_TOKEN_INDEX,
        refer_token_index: int = REFER_TOKEN_INDEX,
        return_tensors: Optional[str] = None,
    ):
        """
        把 <image>/<seg>/<refer> 等特殊 token 替换为固定 index，保证与模型内特殊 token 对齐。
        Replace special tokens with fixed indices.
        """
        import re

        input_ids: List[int] = []
        special_token_map = {
            "<image>": image_token_index,
            "<seg>": seg_token_index,
            "<cls>": cls_token_index,
            "<region>": region_token_index,
            "<refer>": refer_token_index,
        }

        # 注意：这里用捕获组 split，保留分隔符本身
        pattern = "(" + "|".join(re.escape(k) for k in special_token_map.keys()) + ")"
        prompt_chunks = re.split(pattern, prompt)

        for chunk in prompt_chunks:
            if chunk in special_token_map:
                input_ids.append(special_token_map[chunk])
            elif chunk:
                input_ids.extend(tokenizer.encode(chunk, add_special_tokens=False))

        if return_tensors is None:
            return input_ids
        if return_tensors == "pt":
            return torch.tensor(input_ids, dtype=torch.long).squeeze()
        raise ValueError(f"Unsupported tensor type: {return_tensors}")

    def _preprocess_llama2(self, sources, tokenizer):
        """
        使用对话模板生成 prompt，并把 human 部分 label 置为 IGNORE_INDEX。
        Build LLaMA-style prompt and mask labels for human parts.
        """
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
            [self._tokenizer_special_tokens(prompt, tokenizer, return_tensors="pt") for prompt in conversations],
            dim=0,
        )
        targets = input_ids.clone()

        sep = "[/INST] "
        for conversation, target in zip(conversations, targets):
            rounds = conversation.split(conv.sep2)

            if conv.version == "phi":
                cur_len = 0
                target[:cur_len] = IGNORE_INDEX
                idx = 0
                for rou in rounds:
                    if rou == "":
                        continue
                    parts = rou.split(sep)
                    if len(parts) != 2:
                        break
                    parts[0] += sep

                    round_len = len(self._tokenizer_special_tokens(rou, tokenizer)) + (2 if idx > 0 else 1)
                    instruction_len = len(self._tokenizer_special_tokens(parts[0], tokenizer)) + (0 if idx > 0 else -1)
                    target[cur_len : cur_len + instruction_len] = IGNORE_INDEX
                    cur_len += round_len
                    idx += 1
                target[cur_len:] = IGNORE_INDEX
            else:
                cur_len = 1
                target[:cur_len] = IGNORE_INDEX
                for rou in rounds:
                    if rou == "":
                        continue
                    parts = rou.split(sep)
                    if len(parts) != 2:
                        break
                    parts[0] += sep
                    round_len = len(self._tokenizer_special_tokens(rou, tokenizer))
                    instruction_len = len(self._tokenizer_special_tokens(parts[0], tokenizer)) - 2
                    target[cur_len : cur_len + instruction_len] = IGNORE_INDEX
                    cur_len += round_len
                target[cur_len:] = IGNORE_INDEX

        return {"input_ids": input_ids, "labels": targets}

    def _prepare_input(self, image_path: str, instruction_text: str):
        """
        构建 eval_seg 所需 batch，与训练/评测的 referring segmentation 入口保持一致。
        Prepare batch for model.eval_seg.
        """
        image = Image.open(image_path).convert("RGB")
        original_height, original_width = image.height, image.width

        data_dict = {"file_name": image_path, "height": original_height, "width": original_width, "image_id": 0}

        processor = self.image_processor["instance"] if isinstance(self.image_processor, dict) else self.image_processor
        data_dict = processor.preprocess(data_dict, mask_format="bitmask")

        conv = conversation_lib.default_conversation.copy()
        conv.messages = []

        prefix_inst = "This is an image <image>, Please doing Referring Segmentation according to the following instruction:"
        sources = [
            [
                {"from": "human", "value": prefix_inst + "\n<refer>"},
                {"from": "gpt", "value": "\nSure, the segmentation result is <seg>"},
            ]
        ]

        text_dict = self._preprocess_llama2(sources, self.tokenizer)
        input_ids = text_dict["input_ids"][0]
        labels = text_dict["labels"][0]

        token_refer_id = self._preprocess_referring_instruction(instruction_text)
        refer_embedding_indices = torch.zeros_like(input_ids)
        refer_embedding_indices[input_ids == REFER_TOKEN_INDEX] = 1

        # padding_mask: 部分 processor 可能不返回；这里兜底为全 False
        padding_mask = data_dict.get("padding_mask")
        if padding_mask is None:
            if "image" in data_dict and hasattr(data_dict["image"], "shape"):
                _, proc_h, proc_w = data_dict["image"].shape
                padding_mask = np.zeros((proc_h, proc_w), dtype=bool)
            else:
                padding_mask = np.zeros((original_height, original_width), dtype=bool)

        batch = {
            "input_ids": input_ids.unsqueeze(0).cuda(),
            "attention_mask": (input_ids != self.tokenizer.pad_token_id).long().unsqueeze(0).cuda(),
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
        return batch

    def _overlay_mask_region_only(
        self, image: np.ndarray, mask: np.ndarray, *, alpha: float, color: Tuple[int, int, int]
    ) -> np.ndarray:
        """只在 mask 区域做 alpha blend，避免整体 addWeighted 稀释对比度 / Blend only inside mask region."""
        mask_bool = mask.astype(bool)
        if not np.any(mask_bool):
            return image
        out = image.copy()
        out_f = out.astype(np.float32)
        color_f = np.array(color, dtype=np.float32)
        out_f[mask_bool] = out_f[mask_bool] * (1.0 - alpha) + color_f * alpha
        return np.clip(out_f, 0, 255).astype(np.uint8)

    def _draw_mask_contour(
        self, image: np.ndarray, mask: np.ndarray, *, color: Tuple[int, int, int], thickness: int = 2
    ) -> np.ndarray:
        mask_u8 = (mask.astype(np.uint8) * 255)
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(image, contours, -1, color, thickness)
        return image

    def _add_text(
        self,
        image: np.ndarray,
        text: str,
        position: Tuple[int, int] = (10, 30),
        font_scale: float = 0.7,
        color: Tuple[int, int, int] = (255, 255, 255),
    ) -> np.ndarray:
        """在图像上写字（带黑底），便于叠加结果可读 / Draw text with black background."""
        x, y = position
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        cv2.rectangle(image, (x - 5, y - th - 8), (x + tw + 5, y + 6), (0, 0, 0), -1)
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 2, cv2.LINE_AA)
        return image

    def _rasterize_coco_polygons(
        self, polygons: List, ann_w: int, ann_h: int, out_w: int, out_h: int
    ) -> np.ndarray:
        """
        COCO polygon -> binary mask（支持缩放到 out_w/out_h）
        COCO polygon -> mask (scaled to output size).
        """
        if ann_w <= 0 or ann_h <= 0:
            return np.zeros((out_h, out_w), dtype=np.uint8)

        sx = float(out_w) / float(ann_w)
        sy = float(out_h) / float(ann_h)

        mask = np.zeros((out_h, out_w), dtype=np.uint8)
        if not isinstance(polygons, list):
            return mask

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
        a = mask_a.astype(bool)
        b = mask_b.astype(bool)
        inter = np.logical_and(a, b).sum()
        union = np.logical_or(a, b).sum()
        if union == 0:
            return 0.0
        return float(inter) / float(union)

    def _match_pred_to_gt_greedy(self, pred_masks: List[np.ndarray], gt_masks: List[np.ndarray]) -> List[Tuple[int, int, float]]:
        """
        用匈牙利算法做 pred->gt 匹配（全局最优的一对一配对）。
        Hungarian algorithm matching by IoU (globally optimal assignment).
        """
        pairs: List[Tuple[int, int, float]] = []
        if not pred_masks or not gt_masks:
            return pairs

        # 构建 IoU 成本矩阵 / Build IoU cost matrix
        n_pred = len(pred_masks)
        n_gt = len(gt_masks)
        iou_matrix = np.zeros((n_pred, n_gt), dtype=np.float32)

        for pi, pm in enumerate(pred_masks):
            for gi, gm in enumerate(gt_masks):
                iou_matrix[pi, gi] = self._compute_iou(pm, gm)

        # 匈牙利算法求最大化 IoU（使用负成本） / Hungarian algorithm for max IoU
        row_indices, col_indices = linear_sum_assignment(-iou_matrix)

        # 构建匹配对 / Build pairs
        for pi, gi in zip(row_indices, col_indices):
            iou = float(iou_matrix[pi, gi])
            pairs.append((int(pi), int(gi), iou))

        return pairs

        # ========== 原贪心算法实现（已注释）/ Original greedy implementation (commented) ==========
        # """
        # 用贪心方式做 pred->gt 匹配（按 IoU 从大到小选不冲突的配对）。
        # Greedy matching by IoU; no extra deps (no scipy).
        # """
        # pairs: List[Tuple[int, int, float]] = []
        # if not pred_masks or not gt_masks:
        #     return pairs
        #
        # iou_list: List[Tuple[int, int, float]] = []
        # for pi, pm in enumerate(pred_masks):
        #     for gi, gm in enumerate(gt_masks):
        #         iou_list.append((pi, gi, self._compute_iou(pm, gm)))
        #
        # iou_list.sort(key=lambda x: x[2], reverse=True)
        # used_p, used_g = set(), set()
        # for pi, gi, iou in iou_list:
        #     if pi in used_p or gi in used_g:
        #         continue
        #     used_p.add(pi)
        #     used_g.add(gi)
        #     pairs.append((pi, gi, iou))
        # return pairs

    def _distinct_colors_bgr(self, n: int) -> List[Tuple[int, int, int]]:
        """
        生成 N 个区分度较高的颜色（BGR），避免颜色过于相近。
        Get visually distinct BGR colors.
        """
        base = [
            (0, 255, 0),
            (0, 0, 255),
            (255, 0, 0),
            (0, 255, 255),
            (255, 0, 255),
            (255, 255, 0),
            (128, 0, 255),
            (0, 128, 255),
            (255, 128, 0),
            (0, 255, 128),
            (128, 255, 0),
            (255, 0, 128),
            (64, 64, 255),
            (64, 255, 64),
            (255, 64, 64),
            (192, 192, 0),
            (192, 0, 192),
            (0, 192, 192),
            (128, 128, 128),
            (255, 255, 255),
        ]
        colors = []
        for i in range(n):
            colors.append(base[i % len(base)])
        return colors

    def _select_pred_instances(
        self, pred_masks: np.ndarray, scores: np.ndarray, *, target_k: int
    ) -> Tuple[List[np.ndarray], List[float]]:
        """
        从模型输出候选 instance 中选取 Top-K，并应用 score_thr 过滤。
        同时加入“多样性选择”：优先挑高分且彼此 IoU 不重叠的实例，避免重复选中同一个目标。

        Select top instances from model outputs with score thresholding and diversity (IoU-based de-dup).
        """
        if pred_masks.size == 0 or scores.size == 0:
            return [], []

        # score 阈值过滤
        keep = scores >= float(self.args.score_thr)
        pred_masks = pred_masks[keep]
        scores = scores[keep]
        if scores.size == 0:
            return [], []

        order = np.argsort(scores)[::-1]

        # Step 1: 过滤小面积候选（可选）/ Optional tiny-mask filtering
        min_area = int(self.args.min_mask_area or 0)
        filtered_order: List[int] = []
        if min_area > 0:
            for i in order:
                if int(pred_masks[i].astype(bool).sum()) >= min_area:
                    filtered_order.append(int(i))
        else:
            filtered_order = [int(i) for i in order]

        if not filtered_order:
            return [], []

        # Step 2: 多样性选择 / Diversity selection
        k = int(max(1, target_k))
        iou_thr = float(self.args.diversity_iou)
        selected_indices: List[int] = []

        for idx in filtered_order:
            if len(selected_indices) >= k:
                break
            if not selected_indices:
                selected_indices.append(idx)
                continue

            # 与已选 mask 做 IoU 去重 / de-dup by IoU
            keep = True
            for sel_idx in selected_indices:
                iou = self._compute_iou(pred_masks[idx], pred_masks[sel_idx])
                if iou >= iou_thr:
                    keep = False
                    break
            if keep:
                selected_indices.append(idx)

        # Step 3: 如果去重后不够 K，则用剩余高分补齐（允许重叠）/ fill up if not enough
        if len(selected_indices) < k:
            for idx in filtered_order:
                if len(selected_indices) >= k:
                    break
                if idx in selected_indices:
                    continue
                selected_indices.append(idx)

        selected_masks = [pred_masks[i].astype(np.uint8) for i in selected_indices]
        selected_scores = [float(scores[i]) for i in selected_indices]
        return selected_masks, selected_scores

    def visualize_one(self, sample_index: Optional[int] = None, *, save: bool = True) -> Optional[Path]:
        """
        可视化一个样本，并保存结果图。
        Visualize one dataset sample and save result panel.
        """
        if sample_index is None:
            sample_index = random.randint(0, len(self.dataset) - 1)
        if sample_index < 0 or sample_index >= len(self.dataset):
            print(f"⚠️  样本索引越界: {sample_index} (0..{len(self.dataset)-1})")
            return None

        sample = self.dataset[int(sample_index)]
        image_path = self._resolve_image_path(sample)
        instruction_text = self._pick_instruction(sample)

        if not instruction_text:
            print(f"⚠️  样本缺少 instruction: idx={sample_index}")
            return None

        if not os.path.exists(image_path):
            print(f"❌ 图像不存在: {image_path} (idx={sample_index})")
            return None

        target_count = int(sample.get("target_count") or 0)
        if not self.args.use_target_count or target_count <= 0:
            target_count = int(self.args.topk)

        print("\n" + "=" * 80)
        print(f"🧩 Sample idx: {sample_index}")
        print(f"🖼️  Image: {Path(image_path).name}")
        print(f"📝 Instruction({self.args.sent_mode}): {instruction_text}")
        print(f"🎯 target_count/TopK: {target_count}")
        print("=" * 80)

        batch = self._prepare_input(image_path, instruction_text)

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

        image_bgr = cv2.imread(image_path)
        if image_bgr is None:
            print(f"❌ OpenCV 读取图像失败: {image_path}")
            return None
        h, w = image_bgr.shape[:2]

        instances = outputs[0].get("instances")
        if instances is None:
            print("⚠️  输出中没有 instances 字段")
            return None

        pred_masks = instances.pred_masks.detach().cpu().numpy()  # [N, H', W']
        scores = instances.scores.detach().cpu().numpy()  # [N]

        if scores.size == 0:
            print("⚠️  模型没有输出任何候选实例")
            return None

        # resize 到原图尺寸，便于叠加 / Resize masks to original image size
        resized_pred_masks = []
        for m in pred_masks:
            resized_pred_masks.append(cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST))
        resized_pred_masks = np.stack(resized_pred_masks, axis=0) if resized_pred_masks else np.zeros((0, h, w), dtype=np.uint8)

        selected_pred_masks, selected_scores = self._select_pred_instances(
            resized_pred_masks, scores, target_k=target_count
        )

        # GT masks / 多实例 GT
        gt_masks: List[np.ndarray] = []
        if self.args.show_gt:
            image_info = sample.get("image_info") or {}
            ann_w = int(image_info.get("width") or w)
            ann_h = int(image_info.get("height") or h)
            for ann in (sample.get("anns") or []):
                polygons = ann.get("segmentation")
                gt_masks.append(self._rasterize_coco_polygons(polygons, ann_w, ann_h, w, h))

        # 构图：原图 / Pred overlay / GT overlay
        original = image_bgr.copy()
        pred_panel = image_bgr.copy()
        gt_panel = image_bgr.copy()

        pred_colors = self._distinct_colors_bgr(max(1, len(selected_pred_masks)))
        gt_colors = self._distinct_colors_bgr(max(1, len(gt_masks)))

        for i, (pm, sc) in enumerate(zip(selected_pred_masks, selected_scores)):
            color = pred_colors[i]
            pred_panel = self._overlay_mask_region_only(pred_panel, pm, alpha=0.45, color=color)
            pred_panel = self._draw_mask_contour(pred_panel, pm, color=color, thickness=2)
            pred_panel = self._add_text(pred_panel, f"Pred{i+1} score={sc:.3f}", (10, 30 + i * 22), 0.6, color)

        for i, gm in enumerate(gt_masks):
            color = gt_colors[i]
            gt_panel = self._overlay_mask_region_only(gt_panel, gm, alpha=0.45, color=color)
            gt_panel = self._draw_mask_contour(gt_panel, gm, color=color, thickness=2)
            gt_panel = self._add_text(gt_panel, f"GT{i+1}", (10, 30 + i * 22), 0.6, color)

        original = self._add_text(original, f"Original: {Path(image_path).name}", (10, 30), 0.8, (255, 255, 255))
        pred_panel = self._add_text(pred_panel, f"Prediction (Top-{len(selected_pred_masks)})", (10, h - 15), 0.8, (255, 255, 0))
        gt_panel = self._add_text(gt_panel, f"Ground Truth (N={len(gt_masks)})", (10, h - 15), 0.8, (255, 255, 0))

        # IoU 匹配诊断 / IoU matching diagnostics
        if self.args.show_gt and selected_pred_masks and gt_masks:
            pairs = self._match_pred_to_gt_greedy(selected_pred_masks, gt_masks)
            if pairs:
                avg_iou = float(np.mean([p[2] for p in pairs]))
                print("🔎 Greedy 匹配结果 (pred_idx -> gt_idx : IoU):")
                for pi, gi, iou in pairs:
                    print(f"   - P{pi+1} -> G{gi+1}: IoU={iou:.3f}")
                print(f"   - 平均IoU(匹配对): {avg_iou:.3f}")

        # 拼接输出 / Concatenate panels
        # 这里不做 resize，保持同尺寸便于观察细节
        comparison = np.hstack([original, pred_panel, gt_panel]) if self.args.show_gt else np.hstack([original, pred_panel])
        comparison = self._add_text(
            comparison,
            f"Instruction: {instruction_text}",
            (10, comparison.shape[0] - 10),
            0.7,
            (255, 255, 0),
        )

        if not save:
            return None

        self.result_counter += 1
        safe_name = "".join(c if c.isalnum() or c in ("_", "-", ".") else "_" for c in Path(image_path).stem)[:40]
        save_path = self.output_dir / f"multi_{self.result_counter:04d}_idx{sample_index}_{safe_name}.jpg"
        cv2.imwrite(str(save_path), comparison)
        print(f"✅ 保存结果: {save_path}")
        return save_path

    def _find_samples(self, keyword: str, limit: int = 20) -> List[int]:
        """
        在 instruction 文本中搜索关键字，返回样本索引列表。
        Search samples by keyword in instruction.
        """
        keyword_norm = (keyword or "").strip().lower()
        if not keyword_norm:
            return []
        hits: List[int] = []
        seen = set()
        for idx, sent in self._instruction_index:
            if keyword_norm in sent.lower():
                if idx not in seen:
                    seen.add(idx)
                    hits.append(idx)
                if len(hits) >= limit:
                    break
        return hits

    def run(self):
        """
        运行：非交互模式默认只可视化一次；交互模式可连续可视化多个样本。
        Run once (default) or interactive loop.
        """
        if not self.args.interactive:
            self.visualize_one(self.args.sample_index)
            return

        print("\n" + "🎮 " + "=" * 76)
        print("交互模式说明：")
        print("  - next            : 随机抽一个样本并可视化")
        print("  - idx:N           : 指定样本索引，例如 idx:123")
        print("  - find:关键词      : 按 instruction 搜索，返回候选 idx 列表")
        print("  - img:/path/to.jpg : 指定一张图像（不依赖数据集标注，可配合任意提示词）")
        print("  - k:N             : 设置本次/后续 Top-K（默认用 target_count，否则用 --topk）")
        print("  - iou:0.30        : 设置多实例去重阈值（越小越“强制不同目标”）")
        print("  - gt:on/off       : 交互中临时开关 GT 显示（默认跟随 --show_gt）")
        print("  - 其它任意输入     : 视为提示词(prompt)，对“当前图像”做一次推理并可视化")
        print("  - quit/exit       : 退出")
        print("=" * 80 + "\n")

        # 交互状态：当前图像/当前样本/Top-K/GT 开关
        current_sample_index: Optional[int] = self.args.sample_index
        current_image_path: Optional[str] = None
        current_topk_override: Optional[int] = None
        current_show_gt: bool = bool(self.args.show_gt)
        current_diversity_iou: float = float(self.args.diversity_iou)

        while True:
            try:
                user_in = input("请输入命令 (next/idx:N/find:xxx/quit): ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n退出。")
                break

            if user_in.lower() in {"quit", "exit"}:
                print("退出。")
                break

            if user_in.lower() == "next" or user_in == "":
                current_sample_index = None
                current_image_path = None
                current_topk_override = None
                self.visualize_one(None)
                continue

            if user_in.lower().startswith("idx:"):
                try:
                    idx = int(user_in.split(":", 1)[1])
                except Exception:
                    print("❌ idx 解析失败，格式应为 idx:123")
                    continue
                current_sample_index = idx
                current_image_path = None
                current_topk_override = None
                self.visualize_one(idx)
                continue

            if user_in.lower().startswith("find:"):
                keyword = user_in.split(":", 1)[1]
                hits = self._find_samples(keyword, limit=20)
                if not hits:
                    print(f"未找到包含关键字的样本: {keyword}")
                    continue
                print(f"找到 {len(hits)} 个候选 idx（最多展示 20 个）:")
                print("  " + ", ".join(str(i) for i in hits))
                # 默认直接可视化第一个命中
                current_sample_index = hits[0]
                current_image_path = None
                current_topk_override = None
                self.visualize_one(hits[0])
                continue

            if user_in.lower().startswith("img:"):
                path = user_in.split(":", 1)[1].strip().strip("\"' ")
                if not path:
                    print("❌ img: 解析失败，格式应为 img:/abs/or/rel/path.jpg")
                    continue
                if not os.path.isabs(path):
                    path = str(Path(path).resolve())
                if not os.path.exists(path):
                    print(f"❌ 图像不存在: {path}")
                    continue
                current_image_path = path
                current_sample_index = None
                print(f"✅ 已设置当前图像: {current_image_path}")
                continue

            if user_in.lower().startswith("k:"):
                try:
                    k = int(user_in.split(":", 1)[1])
                    if k <= 0:
                        raise ValueError("k must be > 0")
                except Exception:
                    print("❌ k 解析失败，格式应为 k:16 且 k>0")
                    continue
                current_topk_override = k
                print(f"✅ 已设置 Top-K 覆盖值: {current_topk_override}")
                continue

            if user_in.lower().startswith("iou:"):
                try:
                    v = float(user_in.split(":", 1)[1])
                    if not (0.0 <= v <= 1.0):
                        raise ValueError("iou must be in [0,1]")
                except Exception:
                    print("❌ iou 解析失败，格式应为 iou:0.30 且范围 [0,1]")
                    continue
                current_diversity_iou = v
                # 写回 args，影响后续选择逻辑 / write back to args for selection
                self.args.diversity_iou = float(current_diversity_iou)
                print(f"✅ 已设置多实例去重阈值 diversity_iou: {current_diversity_iou:.3f}")
                continue

            if user_in.lower().startswith("gt:"):
                val = user_in.split(":", 1)[1].strip().lower()
                if val in {"on", "1", "true", "yes", "y"}:
                    current_show_gt = True
                elif val in {"off", "0", "false", "no", "n"}:
                    current_show_gt = False
                else:
                    print("❌ gt: 解析失败，格式应为 gt:on 或 gt:off")
                    continue
                print(f"✅ GT 显示: {'ON' if current_show_gt else 'OFF'}")
                continue

            # 默认：把输入当作 prompt，对当前图像做推理并可视化
            prompt = user_in
            try:
                self._visualize_prompt_on_current(
                    prompt=prompt,
                    current_sample_index=current_sample_index,
                    current_image_path=current_image_path,
                    topk_override=current_topk_override,
                    show_gt_override=current_show_gt,
                )
            except Exception as e:
                print(f"❌ 运行失败: {e}")

    def _visualize_prompt_on_current(
        self,
        *,
        prompt: str,
        current_sample_index: Optional[int],
        current_image_path: Optional[str],
        topk_override: Optional[int],
        show_gt_override: bool,
    ) -> Optional[Path]:
        """
        对“当前图像”执行一次推理：prompt 为任意输入的提示词（不要求来自数据集）。
        Run one inference on current image with an arbitrary prompt.
        """
        prompt = (prompt or "").strip()
        if not prompt:
            print("⚠️  提示词为空，跳过。")
            return None

        # 确定 image_path / Resolve image_path
        sample: Optional[Dict] = None
        if current_image_path:
            image_path = current_image_path
        else:
            # 没有显式指定 img，则优先用当前 sample；再不行就随机抽一个 sample
            if current_sample_index is None:
                current_sample_index = random.randint(0, len(self.dataset) - 1)
            if current_sample_index < 0 or current_sample_index >= len(self.dataset):
                raise ValueError(f"样本索引越界: {current_sample_index}")
            sample = self.dataset[int(current_sample_index)]
            image_path = self._resolve_image_path(sample)

        if not os.path.exists(image_path):
            raise FileNotFoundError(f"图像不存在: {image_path}")

        # Top-K：优先 topk_override；否则按样本 target_count；再否则 args.topk
        target_k = topk_override
        if target_k is None:
            if sample is not None and self.args.use_target_count:
                tc = int(sample.get("target_count") or 0)
                if tc > 0:
                    target_k = tc
        if target_k is None:
            target_k = int(self.args.topk)

        # GT masks：仅当有 sample 且 show_gt_override=True 时显示
        gt_masks: List[np.ndarray] = []
        if show_gt_override and sample is not None:
            image_bgr_for_shape = cv2.imread(image_path)
            if image_bgr_for_shape is None:
                raise RuntimeError(f"OpenCV 读取图像失败: {image_path}")
            h, w = image_bgr_for_shape.shape[:2]
            image_info = sample.get("image_info") or {}
            ann_w = int(image_info.get("width") or w)
            ann_h = int(image_info.get("height") or h)
            for ann in (sample.get("anns") or []):
                polygons = ann.get("segmentation")
                gt_masks.append(self._rasterize_coco_polygons(polygons, ann_w, ann_h, w, h))

        # 推理 / Inference
        print("\n" + "=" * 80)
        print("📝 自定义 Prompt 推理（一次推理，多实例输出）")
        print(f"🖼️  Image: {Path(image_path).name}")
        if sample is not None:
            print(f"🧩 Sample idx: {current_sample_index} (GT={'ON' if show_gt_override else 'OFF'})")
        else:
            print("🧩 Sample idx: N/A (使用自定义图像，无GT)")
        print(f"💬 Prompt: {prompt}")
        print(f"🎯 Top-K: {target_k} (score_thr={float(self.args.score_thr):.3f})")
        print("=" * 80)

        batch = self._prepare_input(image_path, prompt)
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

        image_bgr = cv2.imread(image_path)
        if image_bgr is None:
            raise RuntimeError(f"OpenCV 读取图像失败: {image_path}")
        h, w = image_bgr.shape[:2]

        instances = outputs[0].get("instances")
        if instances is None:
            raise RuntimeError("输出中没有 instances 字段")

        pred_masks = instances.pred_masks.detach().cpu().numpy()
        scores = instances.scores.detach().cpu().numpy()
        if scores.size == 0:
            print("⚠️  模型没有输出任何候选实例")
            return None

        resized_pred_masks = []
        for m in pred_masks:
            resized_pred_masks.append(cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST))
        resized_pred_masks = (
            np.stack(resized_pred_masks, axis=0) if resized_pred_masks else np.zeros((0, h, w), dtype=np.uint8)
        )

        selected_pred_masks, selected_scores = self._select_pred_instances(
            resized_pred_masks, scores, target_k=int(target_k)
        )

        original = image_bgr.copy()
        pred_panel = image_bgr.copy()
        gt_panel = image_bgr.copy()

        pred_colors = self._distinct_colors_bgr(max(1, len(selected_pred_masks)))
        gt_colors = self._distinct_colors_bgr(max(1, len(gt_masks)))

        for i, (pm, sc) in enumerate(zip(selected_pred_masks, selected_scores)):
            color = pred_colors[i]
            pred_panel = self._overlay_mask_region_only(pred_panel, pm, alpha=0.45, color=color)
            pred_panel = self._draw_mask_contour(pred_panel, pm, color=color, thickness=2)
            pred_panel = self._add_text(pred_panel, f"Pred{i+1} score={sc:.3f}", (10, 30 + i * 22), 0.6, color)

        for i, gm in enumerate(gt_masks):
            color = gt_colors[i]
            gt_panel = self._overlay_mask_region_only(gt_panel, gm, alpha=0.45, color=color)
            gt_panel = self._draw_mask_contour(gt_panel, gm, color=color, thickness=2)
            gt_panel = self._add_text(gt_panel, f"GT{i+1}", (10, 30 + i * 22), 0.6, color)

        original = self._add_text(original, f"Original: {Path(image_path).name}", (10, 30), 0.8, (255, 255, 255))
        pred_panel = self._add_text(pred_panel, f"Prediction (Top-{len(selected_pred_masks)})", (10, h - 15), 0.8, (255, 255, 0))
        if show_gt_override and gt_masks:
            gt_panel = self._add_text(gt_panel, f"Ground Truth (N={len(gt_masks)})", (10, h - 15), 0.8, (255, 255, 0))

        if show_gt_override and selected_pred_masks and gt_masks:
            pairs = self._match_pred_to_gt_greedy(selected_pred_masks, gt_masks)
            if pairs:
                avg_iou = float(np.mean([p[2] for p in pairs]))
                print("🔎 Greedy 匹配结果 (pred_idx -> gt_idx : IoU):")
                for pi, gi, iou in pairs:
                    print(f"   - P{pi+1} -> G{gi+1}: IoU={iou:.3f}")
                print(f"   - 平均IoU(匹配对): {avg_iou:.3f}")

        if show_gt_override and sample is not None:
            comparison = np.hstack([original, pred_panel, gt_panel])
        else:
            comparison = np.hstack([original, pred_panel])
        comparison = self._add_text(comparison, f"Prompt: {prompt}", (10, comparison.shape[0] - 10), 0.7, (255, 255, 0))

        self.result_counter += 1
        safe_img = "".join(c if c.isalnum() or c in ("_", "-", ".") else "_" for c in Path(image_path).stem)[:40]
        safe_prompt = "".join(c if c.isalnum() or c in ("_", "-", ".") else "_" for c in prompt[:30])
        save_path = self.output_dir / f"prompt_{self.result_counter:04d}_{safe_img}_{safe_prompt}.jpg"
        cv2.imwrite(str(save_path), comparison)
        print(f"✅ 保存结果: {save_path}")
        return save_path


def main():
    # 兼容：部分环境可能未安装 transformers，这里提供 argparse 回退解析
    # Compatibility: fall back to argparse if transformers is not available.
    try:
        import transformers  # type: ignore

        parser = transformers.HfArgumentParser(MultiInteractiveVisArgs)
        (args,) = parser.parse_args_into_dataclasses()
    except ModuleNotFoundError:
        import argparse

        p = argparse.ArgumentParser(description="PSALM Teeth multi-instance interactive visualizer")
        defaults = MultiInteractiveVisArgs()
        p.add_argument("--checkpoint", default=defaults.checkpoint)
        p.add_argument("--json_path", default=defaults.json_path)
        p.add_argument("--image_folder", default=defaults.image_folder)
        p.add_argument("--mask_config", default=defaults.mask_config)
        p.add_argument("--output_dir", default=defaults.output_dir)
        p.add_argument("--sent_mode", default=defaults.sent_mode, choices=["random", "first", "concat"])
        p.add_argument("--use_target_count", dest="use_target_count", action="store_true", default=defaults.use_target_count)
        p.add_argument("--no_use_target_count", dest="use_target_count", action="store_false")
        p.add_argument("--topk", type=int, default=defaults.topk)
        p.add_argument("--score_thr", type=float, default=defaults.score_thr)
        p.add_argument("--show_gt", dest="show_gt", action="store_true", default=defaults.show_gt)
        p.add_argument("--no_show_gt", dest="show_gt", action="store_false")
        p.add_argument("--seed", type=int, default=defaults.seed)
        p.add_argument("--interactive", action="store_true", default=defaults.interactive)
        p.add_argument("--sample_index", type=int, default=None)
        p.add_argument("--version", default=defaults.version)
        p.add_argument("--seg_task", default=defaults.seg_task)
        p.add_argument("--model_map_name", default=defaults.model_map_name)

        ns = p.parse_args()
        args = MultiInteractiveVisArgs(**vars(ns))

    visualizer = MultiTargetInteractiveVisualizer(args)
    visualizer.run()


if __name__ == "__main__":
    main()
