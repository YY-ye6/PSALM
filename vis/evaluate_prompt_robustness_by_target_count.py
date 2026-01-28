#!/usr/bin/env python3
"""
PSALM Teeth 按Target Count分组的提示词鲁棒性评估

功能：
1. 遍历测试集中的所有多目标样本（combo + group）
2. 按 target_count 分组统计
3. 在每个 target_count 内，按提示词类型分类统计
4. 输出详细结果和汇总统计

作者：Claude Code
日期：2026-01-25
"""

import argparse
import json
import os
import sys
from pathlib import Path
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
from tqdm import tqdm
import cv2
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import binary_erosion, distance_transform_edt

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from psalm.model.builder import load_pretrained_model
from psalm.utils import disable_torch_init
from psalm import conversation as conversation_lib
from psalm.constants import (
    IGNORE_INDEX, IMAGE_TOKEN_INDEX, SEG_TOKEN_INDEX,
    CLS_TOKEN_INDEX, REGION_TOKEN_INDEX, REFER_TOKEN_INDEX
)
import re


def _get_model_vocab_size(model) -> int:
    """获取模型真实的 embedding vocab 大小（可能与 len(tokenizer) 不一致）。"""
    if hasattr(model, "get_input_embeddings"):
        emb = model.get_input_embeddings()
        if emb is not None and hasattr(emb, "weight"):
            return emb.weight.shape[0]
    if hasattr(model, "get_model"):
        inner = model.get_model()
        if hasattr(inner, "embed_tokens") and hasattr(inner.embed_tokens, "weight"):
            return inner.embed_tokens.weight.shape[0]
    raise RuntimeError("无法获取 model vocab size：未找到 input embeddings")


def _sanitize_token_ids(
    token_ids: torch.Tensor,
    *,
    model_vocab_size: int,
    unk_token_id: Optional[int],
    allow_negative_tokens: bool,
    allowed_negative_token_ids: Optional[List[int]] = None,
    name: str = "token_ids",
) -> torch.Tensor:
    """在 CPU 上把 token id 约束到模型可接受范围，避免 embedding 越界触发 device-side assert。"""
    if token_ids.dtype != torch.long:
        token_ids = token_ids.to(dtype=torch.long)

    if allow_negative_tokens:
        allowed = allowed_negative_token_ids or []
        if len(allowed) > 0:
            allowed_t = torch.tensor(allowed, dtype=token_ids.dtype, device=token_ids.device)
            is_allowed_neg = (token_ids.unsqueeze(0) == allowed_t.unsqueeze(1)).any(dim=0)
            invalid_neg = (token_ids < 0) & (~is_allowed_neg)
        else:
            invalid_neg = token_ids < 0
        if invalid_neg.any():
            bad = token_ids[invalid_neg][:10].tolist()
            raise ValueError(f"{name} 包含未知负数 token id: {bad}（只允许 {allowed}）")
    else:
        if (token_ids < 0).any():
            bad = token_ids[token_ids < 0][:10].tolist()
            raise ValueError(f"{name} 包含负数 token id: {bad}")

    over = token_ids >= model_vocab_size
    if over.any():
        max_id = int(token_ids.max().item())
        replace_id = None
        if unk_token_id is not None and 0 <= unk_token_id < model_vocab_size:
            replace_id = int(unk_token_id)
        else:
            replace_id = int(model_vocab_size - 1)
        print(
            f"Warning: {name} 超出模型 vocab（model_vocab_size={model_vocab_size}, max_id={max_id}），"
            f"将 >=vocab 的 token 替换为 {replace_id}"
        )
        token_ids = torch.where(over, torch.tensor(replace_id, dtype=token_ids.dtype), token_ids)

    return token_ids


def tokenizer_special_tokens(prompt, tokenizer,
                             image_token_index=IMAGE_TOKEN_INDEX,
                             seg_token_index=SEG_TOKEN_INDEX,
                             cls_token_index=CLS_TOKEN_INDEX,
                             region_token_index=REGION_TOKEN_INDEX,
                             refer_token_index=REFER_TOKEN_INDEX,
                             return_tensors=None):
    """处理特殊 token"""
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


def preprocess_llama2(sources, tokenizer):
    """使用项目内的 LLaVA/Phi 对话格式预处理。

    重要修复 / Important fix:
    - 不能用 `targets = input_ids.copy()`（浅拷贝会让 targets 与 input_ids 共享同一份 tensor），
      否则在 mask labels 时会把 input_ids 写成 IGNORE_INDEX(-100)，最终在 embedding 时触发 CUDA device-side assert。
    - 这里直接对 batch tensor 做 `clone()`，保证 input_ids 仅包含 token id（含负数占位符），labels 才写 IGNORE_INDEX。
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
        [tokenizer_special_tokens(prompt, tokenizer, return_tensors='pt') for prompt in conversations],
        dim=0
    )
    targets = input_ids.clone()

    # Mask 标签（与单目标脚本保持一致）
    sep = "[/INST] "
    for conversation, target in zip(conversations, targets):
        rounds = conversation.split(conv.sep2)

        if getattr(conv, "version", None) == "phi":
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

                if idx > 0:
                    round_len = len(tokenizer_special_tokens(rou, tokenizer)) + 2
                else:
                    round_len = len(tokenizer_special_tokens(rou, tokenizer)) + 1
                if idx > 0:
                    instruction_len = len(tokenizer_special_tokens(parts[0], tokenizer))
                else:
                    instruction_len = len(tokenizer_special_tokens(parts[0], tokenizer)) - 1

                target[cur_len: cur_len + instruction_len] = IGNORE_INDEX
                cur_len += round_len
                idx += 1
            target[cur_len:] = IGNORE_INDEX
        else:
            # 兼容非 phi 模板（保持原先大致策略）
            cur_len = 1
            target[:cur_len] = IGNORE_INDEX
            for rou in rounds:
                if rou == "":
                    continue

                parts = rou.split(sep)
                if len(parts) != 2:
                    break
                parts[0] += sep
                round_len = len(tokenizer_special_tokens(rou, tokenizer))
                instruction_len = len(tokenizer_special_tokens(parts[0], tokenizer)) - 2

                target[cur_len: cur_len + instruction_len] = IGNORE_INDEX
                cur_len += round_len
            target[cur_len:] = IGNORE_INDEX

    return dict(
        input_ids=input_ids,
        labels=targets,
    )


def preprocess_referring_instruction(instruction, tokenizer, REFER_token='[SEG]'):
    """预处理引用指令"""
    tokenized = tokenizer.encode(instruction, add_special_tokens=False)
    tokenized = tokenized + [tokenizer.encode(REFER_token, add_special_tokens=False)[0]]
    return torch.tensor(tokenized)



def parse_args():
    parser = argparse.ArgumentParser(description="按Target Count分组评估提示词鲁棒性")
    parser.add_argument("--checkpoint", type=str, required=True, help="模型checkpoint路径")
    parser.add_argument("--json_path", type=str, required=True, help="测试集JSON路径")
    parser.add_argument("--image_folder", type=str, required=True, help="图片文件夹路径")
    parser.add_argument("--mask_config", type=str, required=True, help="Mask配置文件路径")
    parser.add_argument("--output_dir", type=str, required=True, help="输出目录")
    parser.add_argument("--max_samples_per_group", type=int, default=5,
                        help="每个(target_count, prompt_type)组合最多测试样本数，0表示全部")
    parser.add_argument("--sample_types", type=str, default="combo,group",
                        help="要评估的样本类型，逗号分隔，如'combo,group'")
    parser.add_argument("--iou_threshold", type=float, default=0.5, help="IoU阈值")
    return parser.parse_args()


def identify_prompt_info(sample: Dict) -> Dict:
    """识别提示词类型信息"""
    sample_type = sample.get('sample_type')
    prompt_text = sample['instruction'][0]['sent']

    if sample_type == 'group':
        return {
            'sample_type': 'group',
            'group_key': sample.get('group_key'),
            'prompt_format': None
        }

    elif sample_type == 'combo':
        # 识别combo的提示词格式
        if '和' in prompt_text or '与' in prompt_text:
            if 'tooth' in prompt_text:
                prompt_format = 'type6' if '和' in prompt_text else 'type7'
            else:
                prompt_format = 'type8'
        elif 'tooth' in prompt_text.lower():
            prompt_format = 'type2' if ' and ' in prompt_text else 'type1'
        elif any(word in prompt_text.lower() for word in ['molar', 'incisor', 'premolar', 'canine']):
            prompt_format = 'type5' if any(abbr in prompt_text for abbr in ['UR', 'UL', 'LR', 'LL']) else 'type4'
        else:
            prompt_format = 'type3'

        return {
            'sample_type': 'combo',
            'group_key': None,
            'prompt_format': prompt_format
        }

    return {
        'sample_type': sample_type,
        'group_key': None,
        'prompt_format': None
    }


def load_model(checkpoint_path: str, mask_config: str):
    """加载模型"""
    print(f"Loading model from {checkpoint_path}...")

    disable_torch_init()

    # 创建简单的args对象用于传递参数
    class ModelArgs:
        def __init__(self):
            self.mask_config = mask_config
            self.version = "llava_phi"
            self.seg_task = "referring"
            self.model_map_name = "psalm"

    model_args = ModelArgs()
    model_args.mask_config = mask_config

    tokenizer, model, image_processor, _ = load_pretrained_model(
        checkpoint_path,
        None,
        "psalm",
        model_args=model_args,
        mask_config=mask_config,
        device='cuda'
    )

    model = model.to(device='cuda', dtype=torch.float).eval()

    # 设置对话模板
    conversation_lib.default_conversation = conversation_lib.conv_templates["llava_phi"]

    print("Model loaded successfully!")
    return {
        'model': model,
        'tokenizer': tokenizer,
        'image_processor': image_processor
    }


def compute_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """计算两个mask的IoU"""
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    if union == 0:
        return 0.0
    return float(intersection / union)


def compute_dice(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """计算 Dice 系数 (F1 Score)"""
    a = mask1.astype(bool)
    b = mask2.astype(bool)
    inter = np.logical_and(a, b).sum()
    denom = a.sum() + b.sum()
    if denom == 0:
        return 0.0
    return float(2.0 * inter / denom)


def _mask_bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """计算二值 mask 的外接 bbox: (min_y, min_x, max_y, max_x)。空 mask 返回 None。"""
    coords = np.argwhere(mask.astype(bool))
    if coords.size == 0:
        return None
    min_y, min_x = coords.min(axis=0)
    max_y, max_x = coords.max(axis=0)
    return int(min_y), int(min_x), int(max_y), int(max_x)


def compute_giou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """计算 Generalized IoU (GIoU)，使用 mask 的外接矩形。"""
    a = mask1.astype(bool)
    b = mask2.astype(bool)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    iou = inter / union

    bbox_a = _mask_bbox(a)
    bbox_b = _mask_bbox(b)
    if bbox_a is None or bbox_b is None:
        return 0.0

    min_y = min(bbox_a[0], bbox_b[0])
    min_x = min(bbox_a[1], bbox_b[1])
    max_y = max(bbox_a[2], bbox_b[2])
    max_x = max(bbox_a[3], bbox_b[3])
    c_area = (max_y - min_y + 1) * (max_x - min_x + 1)
    if c_area <= 0:
        return float(iou)

    giou = iou - (c_area - union) / c_area
    return float(giou)


def compute_ciou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """计算 Complete IoU (CIoU)，使用 mask 的外接矩形。"""
    a = mask1.astype(bool)
    b = mask2.astype(bool)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    iou = inter / union

    bbox_a = _mask_bbox(a)
    bbox_b = _mask_bbox(b)
    if bbox_a is None or bbox_b is None:
        return 0.0

    a_cy = (bbox_a[0] + bbox_a[2]) / 2.0
    a_cx = (bbox_a[1] + bbox_a[3]) / 2.0
    b_cy = (bbox_b[0] + bbox_b[2]) / 2.0
    b_cx = (bbox_b[1] + bbox_b[3]) / 2.0
    center_dist = (a_cy - b_cy) ** 2 + (a_cx - b_cx) ** 2

    min_y = min(bbox_a[0], bbox_b[0])
    min_x = min(bbox_a[1], bbox_b[1])
    max_y = max(bbox_a[2], bbox_b[2])
    max_x = max(bbox_a[3], bbox_b[3])
    c_diag = (max_y - min_y) ** 2 + (max_x - min_x) ** 2
    if c_diag == 0:
        return float(iou)

    a_h = bbox_a[2] - bbox_a[0] + 1
    a_w = bbox_a[3] - bbox_a[1] + 1
    b_h = bbox_b[2] - bbox_b[0] + 1
    b_w = bbox_b[3] - bbox_b[1] + 1

    v = (4.0 / (np.pi ** 2)) * ((np.arctan(a_w / (a_h + 1e-6)) - np.arctan(b_w / (b_h + 1e-6))) ** 2)
    alpha = v / (1.0 - iou + v + 1e-6)
    ciou = iou - center_dist / c_diag - alpha * v
    return float(ciou)


def compute_hd95(mask1: np.ndarray, mask2: np.ndarray) -> Optional[float]:
    """计算 95th percentile Hausdorff Distance (HD95)。

    返回 None 表示其中一个 mask 为空（无法计算）。
    """
    a = mask1.astype(bool)
    b = mask2.astype(bool)
    if a.sum() == 0 or b.sum() == 0:
        return None

    a_erode = binary_erosion(a)
    b_erode = binary_erosion(b)
    a_bd = np.logical_xor(a, a_erode)
    b_bd = np.logical_xor(b, b_erode)
    if a_bd.sum() == 0 or b_bd.sum() == 0:
        return None

    dist_to_b = distance_transform_edt(~b_bd)
    dist_to_a = distance_transform_edt(~a_bd)
    d_ab = dist_to_b[a_bd]
    d_ba = dist_to_a[b_bd]
    if d_ab.size == 0 or d_ba.size == 0:
        return None

    all_dist = np.concatenate([d_ab, d_ba], axis=0)
    return float(np.percentile(all_dist, 95))


def match_masks_hungarian(pred_masks: List[np.ndarray], gt_masks: List[np.ndarray], iou_threshold: float = 0.5) -> Dict:
    """使用匈牙利算法匹配预测mask和GT mask，并计算多种指标。

    匹配目标：最大化 IoU（与 detection_rate 的阈值保持一致）。
    """
    if len(pred_masks) == 0 or len(gt_masks) == 0:
        return {
            'matched_ious': [0.0] * len(gt_masks),
            'matched_dice': [0.0] * len(gt_masks),
            'matched_giou': [0.0] * len(gt_masks),
            'matched_ciou': [0.0] * len(gt_masks),
            'matched_hd95': [None] * len(gt_masks),
            'mean_iou': 0.0,
            'mean_dice': 0.0,
            'mean_giou': 0.0,
            'mean_ciou': 0.0,
            'mean_hd95': None,
            'detection_rate': 0.0
        }

    # 计算IoU矩阵
    iou_matrix = np.zeros((len(gt_masks), len(pred_masks)))
    for i, gt_mask in enumerate(gt_masks):
        for j, pred_mask in enumerate(pred_masks):
            iou_matrix[i, j] = compute_iou(pred_mask, gt_mask)

    # 使用匈牙利算法找到最优匹配
    row_ind, col_ind = linear_sum_assignment(-iou_matrix)

    # 收集匹配结果
    matched_ious: List[float] = []
    matched_dice: List[float] = []
    matched_giou: List[float] = []
    matched_ciou: List[float] = []
    matched_hd95: List[Optional[float]] = []

    row_list = row_ind.tolist()
    col_list = col_ind.tolist()
    for gt_idx in range(len(gt_masks)):
        if gt_idx in row_list:
            pred_idx = col_list[row_list.index(gt_idx)]
            gt_mask = gt_masks[gt_idx]
            pred_mask = pred_masks[pred_idx]
            matched_ious.append(float(iou_matrix[gt_idx, pred_idx]))
            matched_dice.append(compute_dice(pred_mask, gt_mask))
            matched_giou.append(compute_giou(pred_mask, gt_mask))
            matched_ciou.append(compute_ciou(pred_mask, gt_mask))
            matched_hd95.append(compute_hd95(pred_mask, gt_mask))
        else:
            matched_ious.append(0.0)
            matched_dice.append(0.0)
            matched_giou.append(0.0)
            matched_ciou.append(0.0)
            matched_hd95.append(None)

    mean_iou = float(np.mean(matched_ious))
    mean_dice = float(np.mean(matched_dice))
    mean_giou = float(np.mean(matched_giou))
    mean_ciou = float(np.mean(matched_ciou))
    valid_hd95 = [x for x in matched_hd95 if x is not None]
    mean_hd95 = float(np.mean(valid_hd95)) if len(valid_hd95) > 0 else None

    detection_rate = sum(1 for iou in matched_ious if iou >= iou_threshold) / len(gt_masks)

    return {
        'matched_ious': matched_ious,
        'matched_dice': matched_dice,
        'matched_giou': matched_giou,
        'matched_ciou': matched_ciou,
        'matched_hd95': matched_hd95,
        'mean_iou': mean_iou,
        'mean_dice': mean_dice,
        'mean_giou': mean_giou,
        'mean_ciou': mean_ciou,
        'mean_hd95': mean_hd95,
        'detection_rate': detection_rate
    }


def inference_single_sample(model_dict, image_path: str, prompt: str, image_folder: str) -> List[np.ndarray]:
    """对单个样本进行推理，返回预测的masks"""
    # 修复路径：如果image_path已经包含test/前缀，需要正确处理
    if image_path.startswith('test/'):
        # 从image_folder中移除末尾的test/
        if image_folder.endswith('/test'):
            image_folder = image_folder[:-5]
        full_image_path = os.path.join(image_folder, image_path)
    else:
        full_image_path = os.path.join(image_folder, image_path)

    if not os.path.exists(full_image_path):
        print(f"Warning: Image not found: {full_image_path}")
        return []

    try:
        # 获取模型组件
        model = model_dict['model']
        tokenizer = model_dict['tokenizer']
        image_processor = model_dict['image_processor']

        # 加载图片
        image_pil = Image.open(full_image_path).convert('RGB')
        original_height = image_pil.height
        original_width = image_pil.width

        # 构建 data_dict
        data_dict = {
            'file_name': full_image_path,
            'height': original_height,
            'width': original_width,
            'image_id': 0,
        }

        # 使用图像处理器
        if isinstance(image_processor, dict):
            processor = image_processor['instance']
        else:
            processor = image_processor

        data_dict = processor.preprocess(data_dict, mask_format='bitmask')

        # 构建对话
        prefix_inst = 'This is an image <image>, Please doing Referring Segmentation according to the following instruction:'
        sources = [[
            {'from': 'human', 'value': prefix_inst + '\n<refer>'},
            {'from': 'gpt', 'value': '\nSure, the segmentation result is <seg>'}
        ]]

        # 预处理对话文本
        text_dict = preprocess_llama2(sources, tokenizer)
        input_ids = text_dict['input_ids'][0]
        labels = text_dict['labels'][0]

        # 预处理引用指令
        token_refer_id = preprocess_referring_instruction(prompt, tokenizer)

        # 关键：用“模型 embedding 的 vocab 大小”做检查/修复，而不是 len(tokenizer)
        # 常见坑：tokenizer 通过 add_tokens 扩容了，但模型 embedding 没 resize；这会在 embedding 时触发 device-side assert。
        model_vocab_size = _get_model_vocab_size(model)
        unk_token_id = getattr(tokenizer, "unk_token_id", None)
        allowed_neg = [IMAGE_TOKEN_INDEX, SEG_TOKEN_INDEX, CLS_TOKEN_INDEX, REGION_TOKEN_INDEX, REFER_TOKEN_INDEX]
        input_ids = _sanitize_token_ids(
            input_ids,
            model_vocab_size=model_vocab_size,
            unk_token_id=unk_token_id,
            allow_negative_tokens=True,
            allowed_negative_token_ids=allowed_neg,
            name="input_ids",
        )
        token_refer_id = _sanitize_token_ids(
            token_refer_id,
            model_vocab_size=model_vocab_size,
            unk_token_id=unk_token_id,
            allow_negative_tokens=False,
            name="token_refer_id",
        )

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
            'attention_mask': (input_ids != tokenizer.pad_token_id).long().unsqueeze(0).cuda(),
            'images': data_dict['image'].unsqueeze(0).cuda(),
            'seg_info': [{
                'file_name': full_image_path,
                'height': data_dict.get('height', original_height),
                'width': data_dict.get('width', original_width),
                'padding_mask': padding_mask,
                'image_id': data_dict.get('image_id', 0),
            }],
            'token_refer_id': [token_refer_id.cuda()],
            'refer_embedding_indices': [refer_embedding_indices.cuda()],
            'labels': labels.unsqueeze(0).cuda(),
        }

        # 推理
        with torch.no_grad():
            outputs = model.eval_seg(
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask'],
                images=batch['images'].float(),
                seg_info=batch['seg_info'],
                token_refer_id=batch['token_refer_id'],
                refer_embedding_indices=batch['refer_embedding_indices'],
                labels=batch['labels']
            )

        # 提取预测掩码
        if outputs and len(outputs) > 0 and 'instances' in outputs[0]:
            pred_masks = outputs[0]['instances'].pred_masks.cpu().numpy()
            # Resize masks to original image size
            resized_masks = []
            for mask in pred_masks:
                resized_mask = cv2.resize(mask.astype(np.float32), (original_width, original_height),
                                         interpolation=cv2.INTER_LINEAR)
                resized_masks.append(resized_mask > 0.5)
            return resized_masks

    except Exception as e:
        print(f"Error during inference: {e}")
        import traceback
        traceback.print_exc()
        # CUDA 的 device-side assert 一旦触发，当前进程后续所有 CUDA 调用几乎都会继续报错，继续循环只会刷屏。
        # 直接抛出终止，让外层脚本/用户重启进程更符合预期。
        if isinstance(e, RuntimeError) and "device-side assert triggered" in str(e):
            raise
        return []

    return []


def convert_segmentation_to_mask(segmentation: List, height: int, width: int) -> np.ndarray:
    """将COCO格式的segmentation转换为mask"""
    mask = np.zeros((height, width), dtype=np.uint8)

    if isinstance(segmentation, list):
        if isinstance(segmentation[0], list):
            # Polygon format
            for poly in segmentation:
                poly_array = np.array(poly).reshape(-1, 2).astype(np.int32)
                cv2.fillPoly(mask, [poly_array], 1)
        else:
            # RLE format (not implemented)
            pass

    return mask.astype(bool)


def load_and_group_samples(json_path: str, sample_types: List[str], max_samples_per_group: int) -> Dict:
    """加载并分组样本"""
    print(f"Loading samples from {json_path}...")

    with open(json_path, 'r') as f:
        all_samples = json.load(f)

    print(f"Total samples in JSON: {len(all_samples)}")

    # 筛选多目标样本
    multi_samples = [s for s in all_samples if s.get('target_count', 1) > 1 and s.get('sample_type') in sample_types]
    print(f"Multi-target samples ({', '.join(sample_types)}): {len(multi_samples)}")

    # 按(sample_type, target_count, prompt_type)分组
    grouped_samples = defaultdict(list)

    for sample in multi_samples:
        prompt_info = identify_prompt_info(sample)
        sample_type = prompt_info['sample_type']
        target_count = sample.get('target_count', 1)

        if sample_type == 'combo':
            group_key = (sample_type, target_count, prompt_info['prompt_format'])
        elif sample_type == 'group':
            group_key = (sample_type, target_count, prompt_info['group_key'])
        else:
            continue

        grouped_samples[group_key].append(sample)

    # 采样
    if max_samples_per_group > 0:
        print(f"\nApplying sampling: max {max_samples_per_group} samples per group")
        for key in grouped_samples:
            if len(grouped_samples[key]) > max_samples_per_group:
                np.random.seed(42)
                grouped_samples[key] = np.random.choice(
                    grouped_samples[key],
                    max_samples_per_group,
                    replace=False
                ).tolist()

    # 统计
    print(f"\n=== Grouped samples statistics ===")
    print(f"Total groups: {len(grouped_samples)}")

    combo_groups = {k: v for k, v in grouped_samples.items() if k[0] == 'combo'}
    group_groups = {k: v for k, v in grouped_samples.items() if k[0] == 'group'}

    if combo_groups:
        print(f"\nCombo groups: {len(combo_groups)}")
        total_combo_samples = sum(len(v) for v in combo_groups.values())
        print(f"Total combo samples: {total_combo_samples}")

    if group_groups:
        print(f"\nGroup groups: {len(group_groups)}")
        total_group_samples = sum(len(v) for v in group_groups.values())
        print(f"Total group samples: {total_group_samples}")

    return grouped_samples


def evaluate_all_samples(model_dict, grouped_samples: Dict, image_folder: str, iou_threshold: float) -> List[Dict]:
    """评估所有样本"""
    all_results = []

    total_samples = sum(len(samples) for samples in grouped_samples.values())
    print(f"\n=== Starting evaluation ===")
    print(f"Total samples to evaluate: {total_samples}")

    with tqdm(total=total_samples, desc="Evaluating") as pbar:
        for group_key, samples in grouped_samples.items():
            sample_type, target_count, prompt_type = group_key

            for sample in samples:
                # 提取信息
                image_path = sample['image']
                prompt_text = sample['instruction'][0]['sent']
                anns = sample['anns']
                image_info = sample['image_info']
                height = image_info['height']
                width = image_info['width']
                tooth_set = sample.get('tooth_set', [])

                # 构造GT masks
                gt_masks = []
                for ann in anns:
                    mask = convert_segmentation_to_mask(ann['segmentation'], height, width)
                    gt_masks.append(mask)

                # 推理
                try:
                    pred_masks = inference_single_sample(model_dict, image_path, prompt_text, image_folder)
                except Exception as e:
                    print(f"\nError during inference for {image_path}: {e}")
                    pred_masks = []

                # 计算指标
                match_result = match_masks_hungarian(pred_masks, gt_masks, iou_threshold=iou_threshold)

                # 记录结果
                result = {
                    'image_name': os.path.basename(image_path),
                    'sample_type': sample_type,
                    'target_count': target_count,
                    'tooth_ids': ','.join(map(str, tooth_set)),
                    'group_key': prompt_type if sample_type == 'group' else None,
                    'prompt_format': prompt_type if sample_type == 'combo' else None,
                    'prompt_text': prompt_text,
                    'mean_iou': match_result['mean_iou'],
                    'mean_dice': match_result['mean_dice'],
                    'mean_giou': match_result['mean_giou'],
                    'mean_ciou': match_result['mean_ciou'],
                    'mean_hd95': match_result['mean_hd95'],
                    'detection_rate': match_result['detection_rate'],
                    'num_gt_teeth': len(gt_masks),
                    'num_pred_masks': len(pred_masks)
                }

                # 添加每个牙齿的IoU
                for i, iou in enumerate(match_result['matched_ious']):
                    result[f'tooth{i+1}_iou'] = iou
                for i, dice in enumerate(match_result['matched_dice']):
                    result[f'tooth{i+1}_dice'] = dice
                for i, giou in enumerate(match_result['matched_giou']):
                    result[f'tooth{i+1}_giou'] = giou
                for i, ciou in enumerate(match_result['matched_ciou']):
                    result[f'tooth{i+1}_ciou'] = ciou
                for i, hd95 in enumerate(match_result['matched_hd95']):
                    result[f'tooth{i+1}_hd95'] = hd95

                all_results.append(result)
                pbar.update(1)

    return all_results


def generate_summary_statistics(results: List[Dict], output_dir: str):
    """生成汇总统计"""
    df = pd.DataFrame(results)

    # 保存详细结果
    detailed_csv_path = os.path.join(output_dir, 'detailed_results.csv')
    df.to_csv(detailed_csv_path, index=False)
    print(f"\nDetailed results saved to: {detailed_csv_path}")

    # 汇总统计 - Combo
    combo_df = df[df['sample_type'] == 'combo']
    if len(combo_df) > 0:
        combo_summary = combo_df.groupby(['target_count', 'prompt_format']).agg({
            'mean_iou': ['mean', 'std', 'count'],
            'mean_dice': ['mean', 'std'],
            'mean_giou': ['mean', 'std'],
            'mean_ciou': ['mean', 'std'],
            'mean_hd95': ['mean', 'std'],
            'detection_rate': ['mean', 'std']
        }).reset_index()

        combo_summary.columns = [
            'target_count', 'prompt_format',
            'mean_iou_avg', 'mean_iou_std', 'sample_count',
            'mean_dice_avg', 'mean_dice_std',
            'mean_giou_avg', 'mean_giou_std',
            'mean_ciou_avg', 'mean_ciou_std',
            'mean_hd95_avg', 'mean_hd95_std',
            'detection_rate_avg', 'detection_rate_std'
        ]

        combo_csv_path = os.path.join(output_dir, 'summary_combo.csv')
        combo_summary.to_csv(combo_csv_path, index=False)
        print(f"Combo summary saved to: {combo_csv_path}")

        print("\n=== Combo Summary (Top 10) ===")
        print(combo_summary.head(10).to_string(index=False))

    # 汇总统计 - Group
    group_df = df[df['sample_type'] == 'group']
    if len(group_df) > 0:
        group_summary = group_df.groupby(['group_key']).agg({
            'target_count': 'mean',
            'mean_iou': ['mean', 'std', 'count'],
            'mean_dice': ['mean', 'std'],
            'mean_giou': ['mean', 'std'],
            'mean_ciou': ['mean', 'std'],
            'mean_hd95': ['mean', 'std'],
            'detection_rate': ['mean', 'std']
        }).reset_index()

        group_summary.columns = [
            'group_key', 'target_count_avg',
            'mean_iou_avg', 'mean_iou_std', 'sample_count',
            'mean_dice_avg', 'mean_dice_std',
            'mean_giou_avg', 'mean_giou_std',
            'mean_ciou_avg', 'mean_ciou_std',
            'mean_hd95_avg', 'mean_hd95_std',
            'detection_rate_avg', 'detection_rate_std'
        ]

        group_csv_path = os.path.join(output_dir, 'summary_group.csv')
        group_summary.to_csv(group_csv_path, index=False)
        print(f"Group summary saved to: {group_csv_path}")

        print("\n=== Group Summary ===")
        print(group_summary.to_string(index=False))

    # 汇总统计 - 按Target Count
    target_count_summary = df.groupby(['target_count', 'sample_type']).agg({
        'mean_iou': ['mean', 'std', 'count'],
        'mean_dice': ['mean', 'std'],
        'mean_giou': ['mean', 'std'],
        'mean_ciou': ['mean', 'std'],
        'mean_hd95': ['mean', 'std'],
        'detection_rate': ['mean', 'std']
    }).reset_index()

    target_count_summary.columns = [
        'target_count', 'sample_type',
        'mean_iou_avg', 'mean_iou_std', 'sample_count',
        'mean_dice_avg', 'mean_dice_std',
        'mean_giou_avg', 'mean_giou_std',
        'mean_ciou_avg', 'mean_ciou_std',
        'mean_hd95_avg', 'mean_hd95_std',
        'detection_rate_avg', 'detection_rate_std'
    ]

    target_count_csv_path = os.path.join(output_dir, 'summary_by_target_count.csv')
    target_count_summary.to_csv(target_count_csv_path, index=False)
    print(f"Target count summary saved to: {target_count_csv_path}")

    print("\n=== Target Count Summary ===")
    print(target_count_summary.to_string(index=False))

    # 保存JSON
    json_output = {
        'detailed_results': results,
        'combo_summary': combo_summary.to_dict('records') if len(combo_df) > 0 else [],
        'group_summary': group_summary.to_dict('records') if len(group_df) > 0 else [],
        'target_count_summary': target_count_summary.to_dict('records')
    }

    json_path = os.path.join(output_dir, 'results.json')
    with open(json_path, 'w') as f:
        json.dump(json_output, f, indent=2, ensure_ascii=False)
    print(f"JSON results saved to: {json_path}")


def main():
    args = parse_args()

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 解析sample_types
    sample_types = [s.strip() for s in args.sample_types.split(',')]
    print(f"Sample types to evaluate: {sample_types}")

    # 加载并分组样本
    grouped_samples = load_and_group_samples(
        args.json_path,
        sample_types,
        args.max_samples_per_group
    )

    if len(grouped_samples) == 0:
        print("No samples to evaluate!")
        return

    # 加载模型
    model_dict = load_model(args.checkpoint, args.mask_config)

    # 评估所有样本
    results = evaluate_all_samples(
        model_dict,
        grouped_samples,
        args.image_folder,
        args.iou_threshold
    )

    # 生成汇总统计
    generate_summary_statistics(results, args.output_dir)

    print("\n=== Evaluation completed! ===")


if __name__ == "__main__":
    main()
