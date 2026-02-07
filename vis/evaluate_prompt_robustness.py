#!/usr/bin/env python3
"""
PSALM Teeth 提示词鲁棒性评估工具
功能：对指定图片使用5种不同的提示词进行推理，计算并对比各项指标
使用方法: python vis/evaluate_prompt_robustness.py --checkpoint ./checkpoint/PSALM_teeth_referring/checkpoint-5000 --image_name 100.jpg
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
from PIL import Image
from collections import defaultdict
import re

from psalm.model.builder import load_pretrained_model
from psalm.utils import disable_torch_init
from psalm import conversation as conversation_lib
from psalm.constants import (
    IGNORE_INDEX, IMAGE_TOKEN_INDEX, SEG_TOKEN_INDEX,
    CLS_TOKEN_INDEX, REGION_TOKEN_INDEX, REFER_TOKEN_INDEX
)


@dataclass
class PromptRobustnessArgs:
    """提示词鲁棒性评估工具的配置参数类"""
    checkpoint: str = field(
        default="./checkpoint/teeth_multi_lr2e5/checkpoint-20000",
        metadata={"help": "模型checkpoint路径"}
    )
    json_path: str = field(
        default="./datasets/teeth_refcoco_multi_v2/teeth_refcoco_multi_test.json",
        metadata={"help": "Teeth RefCOCO验证集JSON路径"}
    )
    image_folder: str = field(
        default="/data/liuziye/tooth_datasets/2D/teeth-x-ray/COCO/test",
        metadata={"help": "牙齿X光图像目录"}
    )
    image_names: str = field(
        default="16.jpg,37.jpg",
        metadata={"help": "要评估的图像文件名（逗号分隔多个图像）"}
    )
    target_tooth: Optional[str] = field(
        default=None,
        metadata={"help": "只评估指定牙位（例如 tooth11）；为空则评估该图像全部目标"}
    )
    mask_config: str = field(
        default="./psalm/mask_config/maskformer2_swin_base_384_bs16_50ep.yaml",
        metadata={"help": "掩码解码器配置"}
    )
    output_dir: str = field(
        default="./vis/output/prompt_robustness",
        metadata={"help": "输出目录"}
    )
    iou_threshold: float = field(
        default=0.5,
        metadata={"help": "成功检测的IoU阈值"}
    )
    save_visualization: bool = field(
        default=True,
        metadata={"help": "是否保存可视化对比图"}
    )
    export_csv: bool = field(
        default=True,
        metadata={"help": "是否导出CSV格式结果"}
    )
    export_json: bool = field(
        default=True,
        metadata={"help": "是否导出JSON格式结果"}
    )
    # 批量评估参数
    batch_mode: bool = field(
        default=False,
        metadata={"help": "是否批量评估整个测试集（所有单目标图像）"}
    )
    max_images: Optional[int] = field(
        default=None,
        metadata={"help": "批量模式下限制评估的图像数量（用于测试）"}
    )
    save_only_high_variance: bool = field(
        default=False,
        metadata={"help": "只保存高方差样本的可视化（需要save_visualization=True）"}
    )
    variance_threshold: float = field(
        default=0.3,
        metadata={"help": "高方差阈值（变异系数CV），超过此值才保存可视化"}
    )
    resume_from: Optional[str] = field(
        default=None,
        metadata={"help": "从指定的CSV文件恢复评估进度"}
    )
    use_hungarian: bool = field(
        default=True,
        metadata={"help": "是否使用匈牙利匹配算法进行候选选择"}
    )
    version: str = field(default="llava_phi")
    seg_task: str = field(default="referring")
    model_map_name: str = field(default="psalm")


class PromptRobustnessEvaluator:
    """提示词鲁棒性评估器类"""

    def __init__(self, args):
        """初始化评估器"""
        self.args = args
        self.output_dir = Path(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        print("\n" + "="*80)
        print("🦷 PSALM Teeth 提示词鲁棒性评估工具")
        print("="*80)
        print(f"📦 Checkpoint: {args.checkpoint}")
        if args.batch_mode:
            print(f"📷 评估模式: 批量模式（自动加载所有单目标图像）")
            if args.max_images:
                print(f"   限制图像数: {args.max_images}")
        else:
            print(f"📷 目标图像: {args.image_names}")
        print(f"📁 输出目录: {args.output_dir}")
        print("="*80 + "\n")

        # 加载模型
        print("⏳ 正在加载模型...")
        disable_torch_init()
        self.tokenizer, self.model, self.image_processor, _ = load_pretrained_model(
            args.checkpoint, None, "psalm",
            model_args=args, mask_config=args.mask_config, device='cuda'
        )
        self.model.to(device='cuda', dtype=torch.float).eval()
        print("✅ 模型加载完成！\n")

        # 设置对话模板
        conversation_lib.default_conversation = conversation_lib.conv_templates[args.version]

        # 加载数据集索引
        self.dataset_index = self._load_dataset_index(args.json_path)
        print(f"📊 数据集索引加载完成: {len(self.dataset_index)} 张图像\n")

    @staticmethod
    def _normalize_tooth_name(tooth: Optional[str]) -> Optional[str]:
        """统一牙位名称格式：tooth11 / TOOTH 11 / 11 -> tooth11

        说明 / Note:
        - 数据集里 raw/sent 可能是 'TOOTH11'/'TOOTH 11'/'11'，这里统一为 'tooth{num}'
        """
        if tooth is None:
            return None
        s = str(tooth).strip().lower()
        if not s:
            return None
        m = re.search(r"\btooth\s*(\d+)\b", s)
        if m:
            return f"tooth{int(m.group(1))}"
        if re.fullmatch(r"\d+", s):
            return f"tooth{int(s)}"
        return s

    @staticmethod
    def _infer_tooth_from_instructions(instructions: List[Dict]) -> Optional[str]:
        """从 instruction 列表中推断牙位（优先 raw，其次 sent）。

        设计 / Design:
        - 针对 teeth_refcoco 数据集，通常每条样本对应一个牙齿目标，instruction 中会包含 TOOTHxx/xx 等信息。
        """
        for key in ("raw", "sent"):
            for inst in instructions or []:
                v = (inst.get(key) or "").strip()
                if not v:
                    continue
                norm = PromptRobustnessEvaluator._normalize_tooth_name(v)
                if norm and norm.startswith("tooth") and re.fullmatch(r"tooth\d+", norm):
                    return norm
        return None

    @staticmethod
    def _is_single_tooth_prompt(prompt_text: str) -> bool:
        """判断是否为单牙齿提示词（排除多牙齿组合）。

        说明 / Note:
        - 单牙齿提示词：指代单颗特定牙齿（如 "tooth1", "upper right third molar"）
        - 多牙齿提示词：指代多颗牙齿或牙齿组（如 "upper teeth", "上牙"）

        过滤规则 / Filtering Rules:
        1. 排除包含连接词的：'and', '和', '与'
        2. 排除复数形式：'teeth'（而非 'tooth'）
        3. 排除中文多牙齿泛指：'上牙', '下牙', '牙齿', '上颌牙', '下颌牙', '分割'
        4. 排除泛指量词：'all'
        """
        if not prompt_text:
            return False

        text = prompt_text.strip()
        text_lower = text.lower()

        # 1. 排除明确的多牙齿连接词
        if 'and' in text_lower or '和' in text or '与' in text:
            return False

        # 2. 排除复数形式 "teeth"（但保留 "tooth"）
        if 'teeth' in text_lower:
            return False

        # 3. 排除中文多牙齿泛指词
        # 注意：这些词通常不包含具体牙位编号
        multi_tooth_chinese_keywords = [
            '上牙',      # upper teeth
            '下牙',      # lower teeth
            '牙齿',      # teeth (general)
            '上颌牙',    # upper jaw teeth
            '下颌牙',    # lower jaw teeth
            '分割',      # segment (usually with multi-tooth context)
            '所有',      # all
        ]

        for keyword in multi_tooth_chinese_keywords:
            if keyword in text:
                # 额外检查：如果包含具体牙位编号，则可能是误判
                # 例如："tooth1牙齿" 虽然包含"牙齿"，但有具体编号
                if not re.search(r'tooth\s*\d+|\d+', text_lower):
                    return False

        # 4. 排除以 "all" 开头的泛指
        if text_lower.startswith('all '):
            return False

        # 5. 通过所有检查，认为是单牙齿提示词
        return True

    @staticmethod
    def _classify_prompt_type(prompt_text: str) -> Optional[str]:
        """将 prompt 文本分类到 type1~type5，保证不同数据顺序也稳定。

        type1: tooth11
        type2: tooth 11
        type3: 11
        type4: upper right central incisor
        type5: UR central incisor
        """
        t = (prompt_text or "").strip()
        tl = t.lower()

        # Type 1: tooth11（紧凑）
        if re.fullmatch(r"tooth\d+", tl):
            return "type1"
        # Type 2: tooth 11（空格）
        if re.fullmatch(r"tooth\s+\d+", tl):
            return "type2"
        # Type 3: 11（纯数字）
        if re.fullmatch(r"\d+", tl):
            return "type3"
        # Type 5: UR central incisor（缩写更容易明确匹配）
        if re.match(r"^(ur|ul|lr|ll)\b", tl):
            return "type5"
        # Type 4: upper right central incisor（长英文解剖学）
        if any(k in tl for k in ("upper", "lower", "right", "left")):
            return "type4"

        return None

    def _load_dataset_index(self, json_path: str) -> Dict[str, List[Dict]]:
        """
        构建数据集索引：image_name -> [target_info]
        每个 target_info 包含：instruction列表、GT polygon、图像尺寸等

        改进 / Improvement:
        - 按 annotation_id 分组，将同一目标的多个提示词变体合并到一个 target_info 中
        - 这样每个 target 会包含该牙齿的所有提示词（如 tooth11, tooth 11, 11, upper left canine, UL canine）
        """
        try:
            with open(json_path, "r") as f:
                data = json.load(f)
        except Exception as e:
            print(f"❌ 无法加载数据集JSON: {json_path} ({e})")
            return {}

        if not isinstance(data, list):
            print(f"❌ 数据集JSON格式异常（非list）：{json_path}")
            return {}

        # 第一步：按 (image_name, annotation_id) 分组
        grouped = defaultdict(list)
        for item in data:
            try:
                image_info = item.get("image_info") or {}
                image_name = (item.get("image") or image_info.get("file_name") or "").strip()
                if not image_name:
                    continue

                ann_w = int(image_info.get("width", 0) or 0)
                ann_h = int(image_info.get("height", 0) or 0)
                if ann_w <= 0 or ann_h <= 0:
                    continue

                # 提取instruction
                instructions = item.get("instruction") or []
                if not instructions:
                    continue

                # 提取GT polygon和annotation_id
                anns = item.get("anns") or []
                if not anns:
                    continue
                seg = anns[0].get("segmentation")
                if not isinstance(seg, list) or not seg:
                    continue

                ann_id = anns[0].get("id")
                if ann_id is None:
                    continue

                # 按 (image_name, annotation_id) 分组
                key = (Path(image_name).name, ann_id)
                grouped[key].append({
                    "instructions": instructions,
                    "polygons": seg,
                    "ann_w": ann_w,
                    "ann_h": ann_h,
                    "category_id": anns[0].get("category_id"),
                })
            except Exception:
                continue

        # 第二步：合并同一 annotation_id 的所有 instructions
        index = defaultdict(list)
        for (image_name, ann_id), items in grouped.items():
            if not items:
                continue

            # 合并所有 instructions（去重）
            all_instructions = []
            seen_sents = set()
            for item in items:
                for inst in item["instructions"]:
                    sent = inst.get("sent", "").strip()
                    if sent and sent not in seen_sents:
                        all_instructions.append(inst)
                        seen_sents.add(sent)

            if not all_instructions:
                continue

            # 从第一个 instruction 推断牙位名称
            tooth_name = self._infer_tooth_from_instructions(all_instructions)

            # 使用第一个item的其他信息（它们应该都相同）
            first_item = items[0]

            index[image_name].append({
                "instructions": all_instructions,  # 合并后的完整instruction列表
                "tooth": tooth_name,  # tooth11/tooth8 等（可能为空）
                "polygons": first_item["polygons"],
                "ann_w": first_item["ann_w"],
                "ann_h": first_item["ann_h"],
                "category_id": first_item["category_id"],
                "annotation_id": ann_id,  # 保存annotation_id用于调试
            })

        return dict(index)

    @staticmethod
    def _overlay_mask(bgr: np.ndarray, mask: np.ndarray, color: Tuple[int, int, int], alpha: float) -> np.ndarray:
        """在 BGR 图上叠加 mask（半透明）。

        说明 / Note:
        - OpenCV 使用 BGR；mask 支持 bool/0-1/0-255。
        """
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
    def _draw_mask_contour(bgr: np.ndarray, mask: np.ndarray, color: Tuple[int, int, int], thickness: int = 2) -> np.ndarray:
        """绘制 mask 轮廓，便于直观看边界偏差。"""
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

    def _save_prompt_visualization(
        self,
        image_name: str,
        tooth_name: Optional[str],
        prompt_type: str,
        prompt_text: str,
        base_bgr: np.ndarray,
        gt_mask: np.ndarray,
        pred_mask: Optional[np.ndarray],
        iou: float,
        confidence: float,
        error: Optional[str],
    ) -> None:
        """保存单个提示词的 Pred vs GT 对比可视化（左右拼接）。

        输出 / Output:
        - 左侧：GT 绿色叠加
        - 右侧：Pred 红色叠加 + GT 绿色轮廓（用于对齐对比）
        """
        if not self.args.save_visualization:
            return

        gt_color = (0, 255, 0)     # green
        pred_color = (0, 0, 255)   # red

        gt_vis = self._overlay_mask(base_bgr, gt_mask, gt_color, alpha=0.45)
        gt_vis = self._draw_mask_contour(gt_vis, gt_mask, gt_color, thickness=2)

        pred_vis = base_bgr.copy()
        if pred_mask is not None:
            pred_vis = self._overlay_mask(pred_vis, pred_mask, pred_color, alpha=0.45)
        pred_vis = self._draw_mask_contour(pred_vis, gt_mask, gt_color, thickness=2)

        # 组装左右对比图 / Side-by-side comparison
        canvas = np.concatenate([gt_vis, pred_vis], axis=1)
        h, w = canvas.shape[:2]
        cv2.line(canvas, (w // 2, 0), (w // 2, h), (255, 255, 255), 2)

        title_left = "GT"
        title_right = "Pred"
        cv2.putText(canvas, title_left, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, title_right, (w // 2 + 10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

        tooth_tag = tooth_name or "unknown_tooth"
        header = f"{Path(image_name).name} | {tooth_tag} | {prompt_type} | IoU={iou:.3f} Conf={confidence:.3f}"
        cv2.putText(canvas, header, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, f'Prompt: "{prompt_text}"', (10, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        if error:
            cv2.putText(canvas, f"Error: {error}", (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)

        out_name = f"{Path(image_name).stem}_{tooth_tag}_{prompt_type}.png"
        out_path = self.output_dir / out_name
        cv2.imwrite(str(out_path), canvas)

    def _prepare_input(self, image_path: str, text_prompt: str):
        """准备模型输入（复用 interactive_visualize.py 的逻辑）"""
        # 加载图像
        image = Image.open(image_path).convert('RGB')
        original_height = image.height
        original_width = image.width

        # 构建 data_dict
        data_dict = {
            'file_name': image_path,
            'height': original_height,
            'width': original_width,
            'image_id': 0,
        }

        # 使用图像处理器
        if isinstance(self.image_processor, dict):
            processor = self.image_processor['instance']
        else:
            processor = self.image_processor

        data_dict = processor.preprocess(data_dict, mask_format='bitmask')

        # 构建对话
        conv = conversation_lib.default_conversation.copy()
        conv.messages = []

        prefix_inst = 'This is an image <image>, Please doing Referring Segmentation according to the following instruction:'
        sources = [[
            {'from': 'human', 'value': prefix_inst + '\n<refer>'},
            {'from': 'gpt', 'value': '\nSure, the segmentation result is <seg>'}
        ]]

        # 预处理对话文本
        text_dict = self._preprocess_llama2(sources, self.tokenizer)
        input_ids = text_dict['input_ids'][0]
        labels = text_dict['labels'][0]

        # 预处理引用指令
        token_refer_id = self._preprocess_referring_instruction(text_prompt)

        # 标记引用 embedding 位置
        refer_embedding_indices = torch.zeros_like(input_ids)
        refer_embedding_indices[input_ids == REFER_TOKEN_INDEX] = 1

        # 准备 padding_mask
        padding_mask = data_dict.get('padding_mask')
        if padding_mask is None:
            if 'image' in data_dict and hasattr(data_dict['image'], 'shape'):
                _, proc_h, proc_w = data_dict['image'].shape
                padding_mask = np.zeros((proc_h, proc_w), dtype=bool)
            else:
                padding_mask = np.zeros((original_height, original_width), dtype=bool)

        batch = {
            'input_ids': input_ids.unsqueeze(0).cuda(),
            'attention_mask': (input_ids != self.tokenizer.pad_token_id).long().unsqueeze(0).cuda(),
            'images': data_dict['image'].unsqueeze(0).cuda(),
            'seg_info': [{
                'file_name': image_path,
                'height': data_dict.get('height', original_height),
                'width': data_dict.get('width', original_width),
                'padding_mask': padding_mask,
                'image_id': data_dict.get('image_id', 0),
            }],
            'token_refer_id': [token_refer_id.cuda()],
            'refer_embedding_indices': [refer_embedding_indices.cuda()],
            'labels': labels.unsqueeze(0).cuda(),
        }

        return batch, image

    def _preprocess_referring_instruction(self, instruction, REFER_token='[SEG]'):
        """预处理引用指令"""
        tokenized = self.tokenizer.encode(instruction, add_special_tokens=False)
        tokenized = tokenized + [self.tokenizer.encode(REFER_token, add_special_tokens=False)[0]]
        return torch.tensor(tokenized)

    def _tokenizer_special_tokens(self, prompt, tokenizer,
                                  image_token_index=IMAGE_TOKEN_INDEX,
                                  seg_token_index=SEG_TOKEN_INDEX,
                                  cls_token_index=CLS_TOKEN_INDEX,
                                  region_token_index=REGION_TOKEN_INDEX,
                                  refer_token_index=REFER_TOKEN_INDEX,
                                  return_tensors=None):
        """处理特殊 token"""
        import re
        input_ids = []
        special_token_map = {
            '<image>': image_token_index,
            '<seg>': seg_token_index,
            '<cls>': cls_token_index,
            '<region>': region_token_index,
            '<refer>': refer_token_index
        }
        prompt_chunks = re.split('(<image>|<seg>|<cls>|<region>|<refer>)', prompt)

        for chunk in prompt_chunks:
            if chunk in special_token_map:
                input_ids.append(special_token_map[chunk])
            else:
                input_ids.extend(tokenizer.encode(chunk, add_special_tokens=False))

        if return_tensors is not None:
            if return_tensors == 'pt':
                return torch.tensor(input_ids, dtype=torch.long).squeeze()
            raise ValueError(f'Unsupported tensor type: {return_tensors}')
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
            [self._tokenizer_special_tokens(prompt, tokenizer, return_tensors='pt')
             for prompt in conversations], dim=0)

        targets = input_ids.clone()

        # Mask 标签
        sep = "[/INST] "
        for conversation, target in zip(conversations, targets):
            total_len = int(target.ne(tokenizer.pad_token_id).sum())

            rounds = conversation.split(conv.sep2)

            if conv.version == 'phi':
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
                        round_len = len(self._tokenizer_special_tokens(rou, tokenizer)) + 2
                    else:
                        round_len = len(self._tokenizer_special_tokens(rou, tokenizer)) + 1
                    if idx > 0:
                        instruction_len = len(self._tokenizer_special_tokens(parts[0], tokenizer))
                    else:
                        instruction_len = len(self._tokenizer_special_tokens(parts[0], tokenizer)) - 1

                    target[cur_len: cur_len + instruction_len] = IGNORE_INDEX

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
                    instruction_len = len(self._tokenizer_special_tokens(parts[0], tokenizer)) - 2

                    target[cur_len: cur_len + instruction_len] = IGNORE_INDEX

                    cur_len += round_len
                target[cur_len:] = IGNORE_INDEX

        return dict(
            input_ids=input_ids,
            labels=targets,
        )

    def _get_gt_mask(self, polygons: List, ann_w: int, ann_h: int, out_h: int, out_w: int) -> np.ndarray:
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

    def _compute_giou(self, mask_a: np.ndarray, mask_b: np.ndarray) -> float:
        """计算 Generalized IoU (GIoU)

        GIoU = IoU - |C - (A ∪ B)| / |C|
        其中 C 是包含 A 和 B 的最小外接矩形
        """
        a = mask_a.astype(bool)
        b = mask_b.astype(bool)

        # 计算 IoU
        inter = np.logical_and(a, b).sum()
        union = np.logical_or(a, b).sum()
        if union == 0:
            return 0.0
        iou = inter / union

        # 找到最小外接矩形
        a_coords = np.argwhere(a)
        b_coords = np.argwhere(b)

        if len(a_coords) == 0 or len(b_coords) == 0:
            return 0.0

        all_coords = np.vstack([a_coords, b_coords])
        min_y, min_x = all_coords.min(axis=0)
        max_y, max_x = all_coords.max(axis=0)

        # 计算最小外接矩形面积
        c_area = (max_y - min_y + 1) * (max_x - min_x + 1)

        # GIoU = IoU - (C - Union) / C
        giou = iou - (c_area - union) / c_area
        return float(giou)

    def _compute_ciou(self, mask_a: np.ndarray, mask_b: np.ndarray) -> float:
        """计算 Complete IoU (CIoU)

        CIoU = IoU - (ρ²(center_a, center_b) / c²) - αv
        考虑了重叠面积、中心距离和宽高比
        """
        a = mask_a.astype(bool)
        b = mask_b.astype(bool)

        # 计算 IoU
        inter = np.logical_and(a, b).sum()
        union = np.logical_or(a, b).sum()
        if union == 0:
            return 0.0
        iou = inter / union

        # 计算中心点
        a_coords = np.argwhere(a)
        b_coords = np.argwhere(b)

        if len(a_coords) == 0 or len(b_coords) == 0:
            return 0.0

        center_a = a_coords.mean(axis=0)
        center_b = b_coords.mean(axis=0)

        # 计算中心距离
        center_dist = np.sum((center_a - center_b) ** 2)

        # 计算最小外接矩形对角线距离
        all_coords = np.vstack([a_coords, b_coords])
        min_y, min_x = all_coords.min(axis=0)
        max_y, max_x = all_coords.max(axis=0)
        c_diag = (max_y - min_y) ** 2 + (max_x - min_x) ** 2

        if c_diag == 0:
            return float(iou)

        # 计算宽高比一致性
        a_h = a_coords[:, 0].max() - a_coords[:, 0].min() + 1
        a_w = a_coords[:, 1].max() - a_coords[:, 1].min() + 1
        b_h = b_coords[:, 0].max() - b_coords[:, 0].min() + 1
        b_w = b_coords[:, 1].max() - b_coords[:, 1].min() + 1

        v = (4 / (np.pi ** 2)) * ((np.arctan(a_w / (a_h + 1e-6)) - np.arctan(b_w / (b_h + 1e-6))) ** 2)
        alpha = v / (1 - iou + v + 1e-6)

        ciou = iou - center_dist / c_diag - alpha * v
        return float(ciou)

    def _compute_dice(self, mask_a: np.ndarray, mask_b: np.ndarray) -> float:
        """计算 Dice 系数 (F1 Score)

        Dice = 2 * |A ∩ B| / (|A| + |B|)
        """
        a = mask_a.astype(bool)
        b = mask_b.astype(bool)
        inter = np.logical_and(a, b).sum()
        sum_masks = a.sum() + b.sum()
        if sum_masks == 0:
            return 0.0
        return float(2 * inter / sum_masks)

    def _compute_hd95(self, mask_a: np.ndarray, mask_b: np.ndarray) -> float:
        """计算 95th percentile Hausdorff Distance (HD95)

        HD95 是两个轮廓之间距离的第95百分位数
        """
        from scipy.spatial.distance import directed_hausdorff
        from scipy.ndimage import distance_transform_edt

        a = mask_a.astype(bool)
        b = mask_b.astype(bool)

        # 提取边界点
        a_coords = np.argwhere(a)
        b_coords = np.argwhere(b)

        if len(a_coords) == 0 or len(b_coords) == 0:
            return float('inf')

        # 计算双向 Hausdorff 距离
        # 从 A 到 B 的距离
        distances_a_to_b = []
        for point_a in a_coords:
            min_dist = np.min(np.sum((b_coords - point_a) ** 2, axis=1))
            distances_a_to_b.append(np.sqrt(min_dist))

        # 从 B 到 A 的距离
        distances_b_to_a = []
        for point_b in b_coords:
            min_dist = np.min(np.sum((a_coords - point_b) ** 2, axis=1))
            distances_b_to_a.append(np.sqrt(min_dist))

        # 合并所有距离并计算第95百分位数
        all_distances = distances_a_to_b + distances_b_to_a
        hd95 = np.percentile(all_distances, 95)

        return float(hd95)

    @staticmethod
    def _get_expected_tooth_position(tooth_name: str) -> np.ndarray:
        """返回牙位的预期归一化位置 (x, y) ∈ [0, 1]²

        基于ADA (Universal Numbering System) 牙位编号的解剖学位置
        ADA编号：1-32
        - 1-16: 上颌（从右到左）
        - 17-32: 下颌（从左到右）
        """
        # 提取数字
        tooth_num = int(tooth_name.replace('tooth', ''))

        # ADA编号系统
        # 上颌 (1-16)：从右到左
        # 下颌 (17-32)：从左到右

        # X坐标：归一化位置（0=左，1=右）
        if 1 <= tooth_num <= 16:  # 上颌
            # 从右到左编号，所以需要反转
            x = 1.0 - (tooth_num - 1) / 15.0
            y = 0.35  # 上颌位置
        elif 17 <= tooth_num <= 32:  # 下颌
            # 从左到右编号
            x = (tooth_num - 17) / 15.0
            y = 0.65  # 下颌位置
        else:
            x = 0.5
            y = 0.5

        return np.array([x, y])

    @staticmethod
    def _compute_position_penalty(mask: np.ndarray, tooth_name: str, image_shape: tuple) -> float:
        """计算mask中心与牙位预期位置的偏离度"""
        h, w = image_shape
        mask_coords = np.argwhere(mask > 0)

        if len(mask_coords) == 0:
            return 1.0  # 最大惩罚

        # Mask中心
        center_y, center_x = mask_coords.mean(axis=0)
        normalized_center = np.array([center_x / w, center_y / h])

        # 牙位预期位置
        expected_center = PromptRobustnessEvaluator._get_expected_tooth_position(tooth_name)

        # 欧氏距离
        distance = np.linalg.norm(normalized_center - expected_center)

        # 归一化到 [0, 1]（假设最大偏离是对角线的一半）
        max_distance = np.sqrt(2) / 2
        return min(distance / max_distance, 1.0)

    @staticmethod
    def _compute_shape_penalty(mask: np.ndarray) -> float:
        """计算mask形状的不合理度"""
        mask_uint8 = (mask > 0).astype(np.uint8)

        # 1. 连通性检查
        num_components, _ = cv2.connectedComponents(mask_uint8)
        connectivity_penalty = min((num_components - 1) * 0.3, 1.0)

        # 2. 紧密度 (圆度)
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours and len(contours[0]) >= 5:
            contour = contours[0]
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            if perimeter > 0:
                compactness = 4 * np.pi * area / (perimeter ** 2)
                # 理想圆形 compactness=1，牙齿通常 0.2-0.5
                shape_penalty = min(abs(compactness - 0.35) * 2, 1.0)
            else:
                shape_penalty = 1.0
        else:
            shape_penalty = 1.0

        # 3. 面积合理性 (避免过大或过小)
        h, w = mask.shape
        area_ratio = mask.sum() / (h * w)
        if area_ratio < 0.0005 or area_ratio > 0.15:
            size_penalty = 1.0
        else:
            size_penalty = 0.0

        return min(connectivity_penalty + shape_penalty * 0.5 + size_penalty * 0.5, 1.0)

    @staticmethod
    def _compute_semantic_similarity(prompt_text: str) -> float:
        """基于prompt类型计算语义相似度基线

        这是一个简化版本，后续可以集成CLIP等模型
        """
        text_lower = prompt_text.lower().strip()

        # Type 1: tooth11 (紧凑) - 最高
        if re.fullmatch(r'tooth\d+', text_lower):
            return 0.95
        # Type 2: tooth 11 (空格) - 高
        if re.fullmatch(r'tooth\s+\d+', text_lower):
            return 0.90
        # Type 3: 11 (纯数字) - 高
        if re.fullmatch(r'\d+', text_lower):
            return 0.92
        # Type 5: UR canine (缩写) - 中低
        if re.match(r'^(ur|ul|lr|ll)\b', text_lower):
            return 0.60
        # Type 4: upper right canine (完整英文) - 低
        if any(k in text_lower for k in ['upper', 'lower', 'left', 'right', 'canine', 'incisor', 'premolar', 'molar']):
            return 0.50

        return 0.70

    def _hungarian_match_selection(
        self,
        pred_masks: np.ndarray,
        scores: np.ndarray,
        prompt_text: str,
        tooth_name: str,
        image_shape: tuple
    ) -> tuple:
        """使用匈牙利匹配算法选择最优mask候选

        Args:
            pred_masks: (N, H, W) N个候选mask
            scores: (N,) N个confidence scores
            prompt_text: 提示词文本
            tooth_name: 牙位名称 (如 "tooth11")
            image_shape: (H, W)

        Returns:
            (best_mask, best_score, best_idx, cost_details)
        """
        N = len(pred_masks)
        if N == 0:
            return None, 0.0, -1, {}

        # 构建Cost矩阵 (N个候选 × 4个特征)
        cost_matrix = np.zeros((N, 4))

        for i, mask in enumerate(pred_masks):
            # 特征1: 负置信度 (越小越好)
            cost_matrix[i, 0] = -scores[i]

            # 特征2: 语义不匹配度 (转为cost)
            semantic_sim = self._compute_semantic_similarity(prompt_text)
            cost_matrix[i, 1] = 1.0 - semantic_sim

            # 特征3: 位置偏离度
            position_penalty = self._compute_position_penalty(mask, tooth_name, image_shape)
            cost_matrix[i, 2] = position_penalty

            # 特征4: 形状不合理度
            shape_penalty = self._compute_shape_penalty(mask)
            cost_matrix[i, 3] = shape_penalty

        # 归一化各列到 [0, 1]
        cost_matrix_normalized = cost_matrix.copy()
        for j in range(4):
            col_min = cost_matrix[:, j].min()
            col_max = cost_matrix[:, j].max()
            if col_max > col_min:
                cost_matrix_normalized[:, j] = (cost_matrix[:, j] - col_min) / (col_max - col_min)

        # 权重（可调节）
        weights = np.array([0.35, 0.25, 0.25, 0.15])

        # 计算总cost
        total_costs = (cost_matrix_normalized * weights).sum(axis=1)

        # 选择总cost最小的候选
        best_idx = int(np.argmin(total_costs))

        # 返回详细信息
        cost_details = {
            'cost_matrix': cost_matrix_normalized.tolist(),
            'weights': weights.tolist(),
            'total_costs': total_costs.tolist(),
            'best_idx': best_idx
        }

        return pred_masks[best_idx], float(scores[best_idx]), best_idx, cost_details

    def _run_inference(self, image_path: str, text_prompt: str) -> Tuple[np.ndarray, np.ndarray, int, int]:
        """
        运行模型推理
        返回：(pred_masks, scores, image_height, image_width)
        """
        batch, pil_image = self._prepare_input(image_path, text_prompt)

        with torch.no_grad():
            outputs = self.model.eval_seg(
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask'],
                images=batch['images'].float(),
                seg_info=batch['seg_info'],
                token_refer_id=batch['token_refer_id'],
                refer_embedding_indices=batch['refer_embedding_indices'],
                labels=batch['labels']
            )

        # 提取预测掩码
        pred_masks = outputs[0]['instances'].pred_masks.cpu().numpy()
        scores = outputs[0]['instances'].scores.cpu().numpy()

        # 获取图像尺寸
        image = cv2.imread(image_path)
        h, w = image.shape[:2]

        return pred_masks, scores, h, w

    def _evaluate_single_prompt(self, image_path: str, prompt_text: str, gt_mask: np.ndarray,
                                h: int, w: int, tooth_name: Optional[str] = None,
                                use_hungarian: bool = False) -> Dict:
        """
        评估单个提示词
        返回：{iou, confidence, rank, success, pred_mask}

        Args:
            image_path: 图像路径
            prompt_text: 提示词文本
            gt_mask: Ground truth mask
            h, w: 图像高度和宽度
            tooth_name: 牙位名称 (如 "tooth11")，用于匈牙利匹配
            use_hungarian: 是否使用匈牙利匹配算法选择候选
        """
        try:
            pred_masks, scores, _, _ = self._run_inference(image_path, prompt_text)

            if len(scores) == 0:
                return {
                    "iou": 0.0,
                    "confidence": 0.0,
                    "rank": -1,
                    "success": False,
                    "pred_mask": None,
                    "error": "No detection"
                }

            # 调整所有候选mask到原图尺寸
            resized_masks = []
            for m in pred_masks:
                resized_masks.append(
                    cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
                )
            resized_masks = np.array(resized_masks)

            # 计算所有候选与GT的IoU
            ious = np.array([self._compute_iou(resized_masks[i], gt_mask)
                            for i in range(len(resized_masks))])

            # 找到IoU最高的候选（用于计算rank和best_iou）
            best_iou_idx = int(np.argmax(ious))
            best_iou = float(ious[best_iou_idx])

            # 选择top1候选：根据参数选择方法
            if use_hungarian and tooth_name:
                # 使用匈牙利匹配算法
                top1_mask, top1_confidence, best_idx, cost_details = self._hungarian_match_selection(
                    pred_masks=resized_masks,
                    scores=scores,
                    prompt_text=prompt_text,
                    tooth_name=tooth_name,
                    image_shape=(h, w)
                )
                top1_iou = float(ious[best_idx])

                # 计算正确mask的排名（按score降序）
                score_order = np.argsort(scores)[::-1]
                rank = int(np.where(score_order == best_iou_idx)[0][0]) + 1

                # 保存匈牙利匹配的详细信息
                hungarian_info = {
                    "hungarian_used": True,
                    "hungarian_idx": best_idx,
                    "hungarian_cost": float(cost_details.get('total_costs', [])[best_idx]) if cost_details else 0.0
                }
            else:
                # 原始方法：使用score最高的候选
                best_score_idx = int(np.argmax(scores))
                top1_mask = resized_masks[best_score_idx]
                top1_confidence = float(scores[best_score_idx])
                top1_iou = float(ious[best_score_idx])
                best_idx = best_score_idx

                # 计算正确mask的排名（按score降序）
                score_order = np.argsort(scores)[::-1]
                rank = int(np.where(score_order == best_iou_idx)[0][0]) + 1

                hungarian_info = {
                    "hungarian_used": False,
                    "hungarian_idx": -1,
                    "hungarian_cost": 0.0
                }

            # 计算额外的评估指标（基于top1预测）
            top1_giou = self._compute_giou(top1_mask, gt_mask)
            top1_ciou = self._compute_ciou(top1_mask, gt_mask)
            top1_dice = self._compute_dice(top1_mask, gt_mask)
            top1_hd95 = self._compute_hd95(top1_mask, gt_mask)

            result = {
                "iou": top1_iou,  # top1的IoU
                "giou": top1_giou,  # top1的GIoU
                "ciou": top1_ciou,  # top1的CIoU
                "dice": top1_dice,  # top1的Dice系数
                "hd95": top1_hd95,  # top1的HD95
                "best_iou": best_iou,  # 所有候选中最高的IoU
                "confidence": top1_confidence,
                "rank": rank,  # 最佳IoU候选的排名
                "success": top1_iou >= self.args.iou_threshold,
                "pred_mask": top1_mask,
                "num_candidates": len(scores),
                "error": None
            }

            # 添加匈牙利匹配信息
            result.update(hungarian_info)

            return result

        except Exception as e:
            return {
                "iou": 0.0,
                "giou": 0.0,
                "ciou": 0.0,
                "dice": 0.0,
                "hd95": float('inf'),
                "confidence": 0.0,
                "rank": -1,
                "success": False,
                "pred_mask": None,
                "error": str(e),
                "hungarian_used": False,
                "hungarian_idx": -1,
                "hungarian_cost": 0.0
            }

    def evaluate_image(self, image_name: str, skip_completed: set = None):
        """评估指定图像的所有目标和提示词

        参数 / Args:
            image_name: 图像文件名
            skip_completed: 已完成的 (image, tooth, prompt_text) 集合（用于中断恢复）
        """
        if skip_completed is None:
            skip_completed = set()

        # 检查图像是否在数据集中
        if image_name not in self.dataset_index:
            print(f"❌ 图像 {image_name} 不在数据集中")
            return

        image_path = str(Path(self.args.image_folder) / image_name)
        if not os.path.exists(image_path):
            print(f"❌ 图像文件不存在: {image_path}")
            return

        targets = self.dataset_index[image_name]

        # 仅评估指定牙位 / Only evaluate the requested tooth
        target_tooth = self._normalize_tooth_name(self.args.target_tooth)
        if target_tooth:
            targets = [t for t in targets if self._normalize_tooth_name(t.get("tooth")) == target_tooth]
            if not targets:
                print(f"❌ 图像 {image_name} 中未找到目标牙位: {target_tooth}")
                return

        print(f"\n{'='*80}")
        print(f"📷 评估图像: {image_name}")
        print(f"🎯 目标数量: {len(targets)}")
        print(f"{'='*80}\n")

        # 读取图像尺寸
        image = cv2.imread(image_path)
        h, w = image.shape[:2]

        # 存储所有结果
        all_results = []

        # 对每个目标进行评估
        for target_idx, target_info in enumerate(targets, 1):
            instructions = target_info["instructions"]

            # 过滤单牙齿提示词（排除多牙齿组合）
            single_tooth_instructions = [
                inst for inst in instructions
                if self._is_single_tooth_prompt(inst.get("sent", ""))
            ]

            num_prompts = len(single_tooth_instructions)
            if num_prompts == 0:
                print(f"⚠️  目标 {target_idx} 没有单牙齿提示词，跳过")
                continue

            tooth_name = target_info.get("tooth")

            print(f"\n--- 目标 {target_idx}/{len(targets)} ({num_prompts} 种提示词) ---")

            # 获取GT mask
            gt_mask = self._get_gt_mask(
                target_info["polygons"],
                target_info["ann_w"],
                target_info["ann_h"],
                h, w
            )

            # 对每种提示词进行评估
            target_results = []
            for prompt_idx, inst in enumerate(single_tooth_instructions, 1):
                prompt_text = inst.get("sent", "")
                prompt_raw = inst.get("raw", "")
                prompt_type = self._classify_prompt_type(prompt_text) or f"type{prompt_idx}"


                # 检查是否已完成（中断恢复）
                skip_key = (image_name, tooth_name, prompt_text)
                if skip_key in skip_completed:
                    print(f"  [{prompt_idx}/{num_prompts}] ⏭️  跳过已完成: {prompt_type}")
                    continue

                print(f"  [{prompt_idx}/{num_prompts}] 评估提示词({prompt_type}): \"{prompt_text}\"", end=" ... ")

                result = self._evaluate_single_prompt(
                    image_path, prompt_text, gt_mask, h, w,
                    tooth_name=tooth_name,
                    use_hungarian=self.args.use_hungarian
                )

                if result["error"]:
                    print(f"❌ {result['error']}")
                else:
                    method_tag = "🇭🇺" if result.get("hungarian_used") else "📍"
                    print(f"✅ {method_tag} IoU={result['iou']:.3f}, GIoU={result['giou']:.3f}, CIoU={result['ciou']:.3f}, Dice={result['dice']:.3f}, HD95={result['hd95']:.2f}")
                    if result.get("hungarian_used"):
                        print(f"     └─ Hungarian idx={result.get('hungarian_idx', -1)}, cost={result.get('hungarian_cost', 0.0):.3f}")

                # 保存可视化：每种提示词各一张（Pred vs GT 对比）
                self._save_prompt_visualization(
                    image_name=image_name,
                    tooth_name=tooth_name,
                    prompt_type=prompt_type,
                    prompt_text=prompt_text,
                    base_bgr=image,
                    gt_mask=gt_mask,
                    pred_mask=result.get("pred_mask"),
                    iou=float(result.get("iou", 0.0) or 0.0),
                    confidence=float(result.get("confidence", 0.0) or 0.0),
                    error=result.get("error"),
                )

                # 保存结果
                result_record = {
                    "image": image_name,
                    "target_id": target_idx,
                    "tooth": tooth_name,
                    "prompt_type": prompt_type,
                    "prompt_text": prompt_text,
                    "prompt_raw": prompt_raw,
                    "iou": result["iou"],
                    "giou": result.get("giou", 0.0),
                    "ciou": result.get("ciou", 0.0),
                    "dice": result.get("dice", 0.0),
                    "hd95": result.get("hd95", float('inf')),
                    "best_iou": result.get("best_iou", result["iou"]),
                    "confidence": result["confidence"],
                    "rank": result["rank"],
                    "success": result["success"],
                    "num_candidates": result.get("num_candidates", 0),
                    "error": result["error"],
                    "hungarian_used": result.get("hungarian_used", False),
                    "hungarian_idx": result.get("hungarian_idx", -1),
                    "hungarian_cost": result.get("hungarian_cost", 0.0)
                }
                target_results.append(result_record)
                all_results.append(result_record)

            # 打印该目标的统计
            valid_results = [r for r in target_results if r["error"] is None]
            if valid_results:
                avg_iou = np.mean([r["iou"] for r in valid_results])
                avg_dice = np.mean([r["dice"] for r in valid_results])
                avg_hd95 = np.mean([r["hd95"] for r in valid_results if r["hd95"] != float('inf')])
                success_rate = np.mean([r["success"] for r in valid_results]) * 100
                print(f"  📊 目标 {target_idx} 统计: Avg IoU={avg_iou:.3f}, Avg Dice={avg_dice:.3f}, Avg HD95={avg_hd95:.2f}, Success={success_rate:.1f}%")

        # 输出结果
        self._output_results(image_name, all_results)

        return all_results

    def _output_results(self, image_name: str, results: List[Dict]):
        """输出评估结果"""
        if not results:
            print("\n⚠️  没有有效结果")
            return

        # 1. 打印统计摘要
        self._print_summary(image_name, results)

        # 2. 导出CSV
        if self.args.export_csv:
            suffix = ""
            if self.args.target_tooth:
                suffix = f"_{self._normalize_tooth_name(self.args.target_tooth) or self.args.target_tooth}"
            csv_path = self.output_dir / f"{Path(image_name).stem}{suffix}_results.csv"
            self._export_csv(csv_path, results)
            print(f"\n💾 CSV结果已保存: {csv_path}")

        # 3. 导出JSON
        if self.args.export_json:
            suffix = ""
            if self.args.target_tooth:
                suffix = f"_{self._normalize_tooth_name(self.args.target_tooth) or self.args.target_tooth}"
            json_path = self.output_dir / f"{Path(image_name).stem}{suffix}_results.json"
            self._export_json(json_path, results)
            print(f"💾 JSON结果已保存: {json_path}")

    def _print_summary(self, image_name: str, results: List[Dict]):
        """打印统计摘要"""
        print(f"\n\n{'='*80}")
        print(f"📊 提示词类型性能摘要")
        print(f"{'='*80}")
        print(f"图像: {image_name}")

        # 按提示词类型分组
        by_type = defaultdict(list)
        for r in results:
            if r["error"] is None:
                by_type[r["prompt_type"]].append(r)

        if not by_type:
            print("⚠️  没有有效结果")
            return

        # 计算每种类型的统计
        print(f"\n{'Prompt Type':<20} {'Avg IoU':<10} {'Avg Conf':<10} {'Top1 Rate':<12} {'Success Rate':<15}")
        print("-" * 80)

        type_stats = []
        for ptype in sorted(by_type.keys()):
            records = by_type[ptype]
            avg_iou = np.mean([r["iou"] for r in records])
            avg_conf = np.mean([r["confidence"] for r in records])
            top1_rate = np.mean([r["rank"] == 1 for r in records]) * 100
            success_rate = np.mean([r["success"] for r in records]) * 100

            # 获取示例文本
            example_text = records[0]["prompt_text"]
            if len(example_text) > 15:
                example_text = example_text[:12] + "..."

            type_stats.append({
                "type": ptype,
                "example": example_text,
                "avg_iou": avg_iou,
                "avg_conf": avg_conf,
                "top1_rate": top1_rate,
                "success_rate": success_rate
            })

            print(f"{ptype:<20} {avg_iou:<10.3f} {avg_conf:<10.3f} {top1_rate:<12.1f}% {success_rate:<15.1f}%")

        print("-" * 80)

        # 总体统计
        all_valid = [r for r in results if r["error"] is None]
        overall_iou = np.mean([r["iou"] for r in all_valid])
        overall_conf = np.mean([r["confidence"] for r in all_valid])
        overall_top1 = np.mean([r["rank"] == 1 for r in all_valid]) * 100
        overall_success = np.mean([r["success"] for r in all_valid]) * 100

        print(f"{'Overall Average':<20} {overall_iou:<10.3f} {overall_conf:<10.3f} {overall_top1:<12.1f}% {overall_success:<15.1f}%")
        print()

        # 最佳/最差提示词类型
        best_type = max(type_stats, key=lambda x: x["avg_iou"])
        worst_type = min(type_stats, key=lambda x: x["avg_iou"])

        print(f"🏆 最佳提示词类型: {best_type['type']} (示例: \"{best_type['example']}\", Avg IoU={best_type['avg_iou']:.3f})")
        print(f"⚠️  最差提示词类型: {worst_type['type']} (示例: \"{worst_type['example']}\", Avg IoU={worst_type['avg_iou']:.3f})")
        print(f"\n{'='*80}\n")

    def _export_csv(self, csv_path: Path, results: List[Dict]):
        """导出CSV格式结果"""
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            fieldnames = ["image", "target_id", "tooth", "prompt_type", "prompt_text", "prompt_raw",
                         "iou", "giou", "ciou", "dice", "hd95", "best_iou", "confidence", "rank", "success", "num_candidates", "error",
                         "hungarian_used", "hungarian_idx", "hungarian_cost"]
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(results)

    def _export_json(self, json_path: Path, results: List[Dict]):
        """导出JSON格式结果"""
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    def _load_progress(self, csv_path: str) -> set:
        """加载已完成的评估进度（用于中断恢复）

        返回 / Returns:
            已完成的 (image_name, tooth_name, prompt_text) 集合
        """
        completed = set()
        if not os.path.exists(csv_path):
            return completed

        try:
            with open(csv_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    key = (row['image'], row['tooth'], row['prompt_text'])
                    completed.add(key)
            print(f"📂 从 {csv_path} 加载了 {len(completed)} 条已完成的评估记录")
        except Exception as e:
            print(f"⚠️  加载进度文件失败: {e}")

        return completed

    def _compute_variance_metrics(self, results: List[Dict]) -> List[Dict]:
        """计算每个牙齿的提示词方差指标

        参数 / Args:
            results: 所有评估结果列表

        返回 / Returns:
            方差分析结果列表，每个牙齿一条记录
        """
        # 按 (image, tooth) 分组
        by_tooth = defaultdict(list)
        for r in results:
            if r['error'] is None:
                key = (r['image'], r['tooth'])
                by_tooth[key].append(r)

        variance_results = []
        for (image, tooth), records in by_tooth.items():
            if len(records) < 2:
                continue

            ious = [r['iou'] for r in records]
            gious = [r.get('giou', 0.0) for r in records]
            cious = [r.get('ciou', 0.0) for r in records]
            dices = [r.get('dice', 0.0) for r in records]
            hd95s = [r.get('hd95', float('inf')) for r in records if r.get('hd95', float('inf')) != float('inf')]
            confs = [r['confidence'] for r in records]

            iou_mean = np.mean(ious)
            iou_std = np.std(ious)
            iou_cv = iou_std / (iou_mean + 1e-6)  # 变异系数

            giou_mean = np.mean(gious)
            ciou_mean = np.mean(cious)
            dice_mean = np.mean(dices)
            hd95_mean = np.mean(hd95s) if hd95s else float('inf')

            conf_mean = np.mean(confs)
            conf_std = np.std(confs)

            variance_results.append({
                'image': image,
                'tooth': tooth,
                'num_prompts': len(records),
                'iou_mean': iou_mean,
                'iou_std': iou_std,
                'iou_min': min(ious),
                'iou_max': max(ious),
                'iou_cv': iou_cv,  # 变异系数
                'giou_mean': giou_mean,
                'ciou_mean': ciou_mean,
                'dice_mean': dice_mean,
                'hd95_mean': hd95_mean,
                'conf_mean': conf_mean,
                'conf_std': conf_std,
                'success_rate': np.mean([r['success'] for r in records]),
            })

        return variance_results

    def evaluate_batch(self):
        """批量评估所有单目标图像"""
        print("\n" + "="*80)
        print("🚀 批量评估模式")
        print("="*80)

        # 获取所有单目标图像列表
        all_images = sorted(self.dataset_index.keys())

        # 限制图像数量（用于测试）
        if self.args.max_images:
            all_images = all_images[:self.args.max_images]
            print(f"⚠️  测试模式：只评估前 {self.args.max_images} 张图像")

        print(f"📊 待评估图像数: {len(all_images)}")

        # 准备输出文件
        results_csv = self.output_dir / "batch_results.csv"
        variance_csv = self.output_dir / "variance_analysis.csv"
        summary_csv = self.output_dir / "summary_by_prompt_type.csv"

        # 加载已完成的进度（中断恢复）
        completed = set()
        if self.args.resume_from:
            completed = self._load_progress(self.args.resume_from)
        elif results_csv.exists():
            print(f"⚠️  发现已有结果文件: {results_csv}")
            response = input("是否从该文件恢复进度？(y/n): ").strip().lower()
            if response == 'y':
                completed = self._load_progress(str(results_csv))

        # 收集所有结果
        all_results = []

        # 使用 tqdm 显示进度
        try:
            from tqdm import tqdm
            use_tqdm = True
        except ImportError:
            print("⚠️  未安装 tqdm，将不显示进度条")
            use_tqdm = False

        image_iterator = tqdm(all_images, desc="评估图像") if use_tqdm else all_images

        for img_idx, image_name in enumerate(image_iterator, 1):
            if not use_tqdm:
                print(f"\n[{img_idx}/{len(all_images)}] 评估图像: {image_name}")

            # 评估该图像
            results = self.evaluate_image(image_name, skip_completed=completed)

            if results:
                all_results.extend(results)

                # 每处理100个样本保存一次（中断恢复）
                if len(all_results) % 100 == 0:
                    self._save_incremental_results(results_csv, all_results)

        # 保存最终结果
        print(f"\n{'='*80}")
        print(f"💾 保存最终结果...")
        self._save_batch_results(results_csv, variance_csv, summary_csv, all_results)

        print(f"{'='*80}")
        print(f"✅ 批量评估完成！")
        print(f"   总评估样本数: {len(all_results)}")
        print(f"   结果文件: {results_csv}")
        print(f"   方差分析: {variance_csv}")
        print(f"   提示词类型汇总: {summary_csv}")
        print(f"{'='*80}\n")

    def _save_incremental_results(self, csv_path: Path, results: List[Dict]):
        """增量保存结果（用于中断恢复）"""
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            fieldnames = ["image", "target_id", "tooth", "prompt_type", "prompt_text", "prompt_raw",
                         "iou", "giou", "ciou", "dice", "hd95", "best_iou", "confidence", "rank", "success", "num_candidates", "error",
                         "hungarian_used", "hungarian_idx", "hungarian_cost"]
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(results)

    def _save_batch_results(self, results_csv: Path, variance_csv: Path,
                           summary_csv: Path, all_results: List[Dict]):
        """保存批量评估的所有结果文件"""
        # 1. 保存详细结果
        self._export_csv(results_csv, all_results)

        # 2. 计算并保存方差分析
        variance_results = self._compute_variance_metrics(all_results)
        if variance_results:
            with open(variance_csv, 'w', newline='', encoding='utf-8') as f:
                fieldnames = ['image', 'tooth', 'num_prompts', 'iou_mean', 'iou_std',
                             'iou_min', 'iou_max', 'iou_cv', 'giou_mean', 'ciou_mean', 'dice_mean', 'hd95_mean',
                             'conf_mean', 'conf_std', 'success_rate']
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(variance_results)

        # 3. 按提示词类型汇总
        by_type = defaultdict(list)
        for r in all_results:
            if r['error'] is None:
                by_type[r['prompt_type']].append(r)

        summary_results = []
        for ptype, records in sorted(by_type.items()):
            ious = [r['iou'] for r in records]
            confs = [r['confidence'] for r in records]
            summary_results.append({
                'prompt_type': ptype,
                'count': len(records),
                'avg_iou': np.mean(ious),
                'std_iou': np.std(ious),
                'avg_confidence': np.mean(confs),
                'success_rate': np.mean([r['success'] for r in records]),
                'top1_rate': np.mean([r['rank'] == 1 for r in records]),
            })

        if summary_results:
            with open(summary_csv, 'w', newline='', encoding='utf-8') as f:
                fieldnames = ['prompt_type', 'count', 'avg_iou', 'std_iou',
                             'avg_confidence', 'success_rate', 'top1_rate']
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(summary_results)


def main():
    """主函数"""
    parser = transformers.HfArgumentParser(PromptRobustnessArgs)
    args = parser.parse_args_into_dataclasses()[0]

    # 创建评估器
    evaluator = PromptRobustnessEvaluator(args)

    # 批量模式 vs 单图像模式
    if args.batch_mode:
        # 批量评估所有单目标图像
        evaluator.evaluate_batch()
    else:
        # 单图像模式（原有逻辑）
        # 解析图像名称列表（支持逗号分隔）
        image_names = [name.strip() for name in args.image_names.split(',') if name.strip()]

        if not image_names:
            print("❌ 未指定要评估的图像")
            return

        # 对每张图像进行评估
        all_results = []
        for image_name in image_names:
            print(f"\n{'='*80}")
            print(f"开始评估图像: {image_name}")
            print(f"{'='*80}")
            results = evaluator.evaluate_image(image_name)
            if results:
                all_results.extend(results)

        # 如果评估了多张图像，输出汇总统计
        if len(image_names) > 1 and all_results:
            print(f"\n\n{'='*80}")
            print(f"📊 多图像汇总统计")
            print(f"{'='*80}")
            print(f"评估图像数: {len(image_names)}")
            print(f"总评估样本数: {len(all_results)}")

            valid_results = [r for r in all_results if r["error"] is None]
            if valid_results:
                avg_iou = np.mean([r["iou"] for r in valid_results])
                avg_conf = np.mean([r["confidence"] for r in valid_results])
                success_rate = np.mean([r["success"] for r in valid_results]) * 100
                print(f"总体平均 IoU: {avg_iou:.3f}")
                print(f"总体平均置信度: {avg_conf:.3f}")
                print(f"总体成功率: {success_rate:.1f}%")
            print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
