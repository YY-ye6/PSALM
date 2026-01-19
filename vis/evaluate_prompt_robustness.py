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
        default="./checkpoint/PSALM_teeth_referring/checkpoint-5000",
        metadata={"help": "模型checkpoint路径"}
    )
    json_path: str = field(
        default="./datasets/teeth_refcoco/teeth_refcoco_val.json",
        metadata={"help": "Teeth RefCOCO验证集JSON路径"}
    )
    image_folder: str = field(
        default="/data/liuziye/tooth_datasets/2D/teeth-x-ray/COCO/val",
        metadata={"help": "牙齿X光图像目录"}
    )
    image_name: str = field(
        default="1.jpg",
        metadata={"help": "要评估的图像文件名"}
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
        print(f"📷 目标图像: {args.image_name}")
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

        index = defaultdict(list)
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

                # 提取所有instruction
                instructions = item.get("instruction") or []
                if not instructions:
                    continue

                tooth_name = self._infer_tooth_from_instructions(instructions)

                # 提取GT polygon
                anns = item.get("anns") or []
                if not anns:
                    continue
                seg = anns[0].get("segmentation")
                if not isinstance(seg, list) or not seg:
                    continue

                # 保存目标信息
                index[Path(image_name).name].append({
                    "instructions": instructions,  # 完整的instruction列表
                    "tooth": tooth_name,  # tooth11/tooth8 等（可能为空）
                    "polygons": seg,
                    "ann_w": ann_w,
                    "ann_h": ann_h,
                    "category_id": anns[0].get("category_id"),
                })
            except Exception:
                continue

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
                                h: int, w: int) -> Dict:
        """
        评估单个提示词
        返回：{iou, confidence, rank, success, pred_mask}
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

            # 找到IoU最高的候选
            best_iou_idx = int(np.argmax(ious))
            best_iou = float(ious[best_iou_idx])

            # 找到score最高的候选（top1）
            best_score_idx = int(np.argmax(scores))
            top1_confidence = float(scores[best_score_idx])
            top1_mask = resized_masks[best_score_idx]

            # 计算top1的IoU
            top1_iou = float(ious[best_score_idx])

            # 计算正确mask的排名（按score降序）
            score_order = np.argsort(scores)[::-1]
            rank = int(np.where(score_order == best_iou_idx)[0][0]) + 1

            return {
                "iou": top1_iou,  # top1的IoU
                "best_iou": best_iou,  # 所有候选中最高的IoU
                "confidence": top1_confidence,
                "rank": rank,  # 最佳IoU候选的排名
                "success": top1_iou >= self.args.iou_threshold,
                "pred_mask": top1_mask,
                "num_candidates": len(scores),
                "error": None
            }

        except Exception as e:
            return {
                "iou": 0.0,
                "confidence": 0.0,
                "rank": -1,
                "success": False,
                "pred_mask": None,
                "error": str(e)
            }

    def evaluate_image(self, image_name: str):
        """评估指定图像的所有目标和提示词"""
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
            num_prompts = len(instructions)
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
            for prompt_idx, inst in enumerate(instructions, 1):
                prompt_text = inst.get("sent", "")
                prompt_raw = inst.get("raw", "")
                prompt_type = self._classify_prompt_type(prompt_text) or f"type{prompt_idx}"

                print(f"  [{prompt_idx}/{num_prompts}] 评估提示词({prompt_type}): \"{prompt_text}\"", end=" ... ")

                result = self._evaluate_single_prompt(image_path, prompt_text, gt_mask, h, w)

                if result["error"]:
                    print(f"❌ {result['error']}")
                else:
                    print(f"✅ IoU={result['iou']:.3f}, Conf={result['confidence']:.3f}, Rank={result['rank']}")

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
                    "best_iou": result.get("best_iou", result["iou"]),
                    "confidence": result["confidence"],
                    "rank": result["rank"],
                    "success": result["success"],
                    "num_candidates": result.get("num_candidates", 0),
                    "error": result["error"]
                }
                target_results.append(result_record)
                all_results.append(result_record)

            # 打印该目标的统计
            valid_results = [r for r in target_results if r["error"] is None]
            if valid_results:
                avg_iou = np.mean([r["iou"] for r in valid_results])
                avg_conf = np.mean([r["confidence"] for r in valid_results])
                success_rate = np.mean([r["success"] for r in valid_results]) * 100
                print(f"  📊 目标 {target_idx} 统计: Avg IoU={avg_iou:.3f}, Avg Conf={avg_conf:.3f}, Success={success_rate:.1f}%")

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
                         "iou", "best_iou", "confidence", "rank", "success", "num_candidates", "error"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)

    def _export_json(self, json_path: Path, results: List[Dict]):
        """导出JSON格式结果"""
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)


def main():
    """主函数"""
    parser = transformers.HfArgumentParser(PromptRobustnessArgs)
    args = parser.parse_args_into_dataclasses()[0]

    # 创建并运行评估器
    evaluator = PromptRobustnessEvaluator(args)
    evaluator.evaluate_image(args.image_name)


if __name__ == "__main__":
    main()
