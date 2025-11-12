#!/usr/bin/env python3
"""
PSALM RefCOCO 测试集评估脚本
支持 RefCOCO / RefCOCO+ / RefCOCOg 的测试集评估
"""

import argparse
import torch
import os
from enum import Enum
import json
from tqdm import tqdm
import numpy as np
from pathlib import Path
import sys

# 添加项目路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from psalm.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, \
    DEFAULT_IM_END_TOKEN, DEFAULT_SEG_TOKEN, SEG_TOKEN_INDEX, CLS_TOKEN_INDEX
from psalm.model.builder import load_pretrained_model
from psalm.utils import disable_torch_init
from psalm.mm_utils import tokenizer_image_token, get_model_name_from_path, KeywordsStoppingCriteria
import cv2
from torch.utils.data import Dataset, DataLoader

from psalm import conversation as conversation_lib
from psalm.train.train_datasets import DataCollatorForCOCODatasetV2, RefCOCO_dataset

from detectron2.data import MetadataCatalog, DatasetCatalog
from pycocotools import mask
from typing import Dict, Optional, Sequence, List
from dataclasses import dataclass, field
import transformers


class Summary(Enum):
    NONE = 0
    AVERAGE = 1
    SUM = 2
    COUNT = 3


class AverageMeter(object):
    """计算并存储平均值和当前值"""

    def __init__(self, name, fmt=":f", summary_type=Summary.AVERAGE):
        self.name = name
        self.fmt = fmt
        self.summary_type = summary_type
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = "{name} {val" + self.fmt + "} ({avg" + self.fmt + "})"
        return fmtstr.format(**self.__dict__)

    def summary(self):
        fmtstr = ""
        if self.summary_type is Summary.NONE:
            fmtstr = ""
        elif self.summary_type is Summary.AVERAGE:
            fmtstr = "{name} {avg:.3f}"
        elif self.summary_type is Summary.SUM:
            fmtstr = "{name} {sum:.3f}"
        elif self.summary_type is Summary.COUNT:
            fmtstr = "{name} {count:.3f}"
        else:
            raise ValueError("invalid summary type %r" % self.summary_type)
        return fmtstr.format(**self.__dict__)


def intersectionAndUnionGPU(output, target, K, ignore_index=255):
    """计算交并比（IoU）"""
    assert output.dim() in [1, 2, 3]
    assert output.shape == target.shape
    output = output.view(-1)
    target = target.view(-1)
    output[target == ignore_index] = ignore_index
    intersection = output[output == target]
    area_intersection = torch.histc(intersection, bins=K, min=0, max=K - 1)
    area_output = torch.histc(output, bins=K, min=0, max=K - 1)
    area_target = torch.histc(target, bins=K, min=0, max=K - 1)
    area_union = area_output + area_target - area_intersection
    return area_intersection, area_union, area_target


def parse_outputs(outputs, gt_mask):
    """解析模型输出"""
    res_list = []
    for output in outputs:
        pred_mask = output['instances'].pred_masks
        pred_mask = pred_mask.cpu().numpy()
        scores = output['instances'].scores.cpu().numpy()
        try:
            pred_cls = output['instances'].pred_classes.cpu().numpy()
        except:
            pred_cls = None
        res = {
            'pred': pred_mask,
            'gt': gt_mask,
            'scores': scores,
            'pred_cls': pred_cls
        }
        res_list.append(res)
    return res_list


def compute_metric(intersection_meter, union_meter, acc_iou_meter, gt_cls, results_list):
    """计算评估指标"""
    pred_list = []
    gt_list = []
    results_list = list(results_list)

    for results in results_list:
        gt = results['gt']
        preds = results['pred']
        scores = results['scores']
        preds = preds.astype(np.uint8)

        # 选择得分最高的mask
        topk_scores, idx = torch.topk(torch.tensor(scores), 1)
        idx = idx.cpu().numpy()
        topk_preds = preds[idx, :]

        if results['pred_cls'] is not None:
            topk_pred_cls = results['pred_cls'][idx]

        max_acc_iou = -1
        max_iou = 0
        max_intersection = 0
        max_union = 0
        max_i = 0

        # topk=1, len(topk_preds)=1
        for i, pred_ in enumerate(topk_preds):
            intersection, union, _ = intersectionAndUnionGPU(
                torch.tensor(pred_).int().cuda().contiguous().clone(),
                torch.tensor(gt).int().cuda().contiguous(), 2, ignore_index=255
            )
            intersection, union = intersection.cpu().numpy(), union.cpu().numpy()
            acc_iou = intersection / (union + 1e-5)
            acc_iou[union == 0] = 1.0  # no-object target
            fore_acc_iou = acc_iou[1]

            if fore_acc_iou > max_acc_iou:
                max_acc_iou = fore_acc_iou
                max_iou = acc_iou
                max_intersection = intersection
                max_union = union
                max_i = i

        intersection_meter.update(max_intersection)
        union_meter.update(max_union)
        acc_iou_meter.update(max_iou, n=1)
        pred_list.append(topk_preds[max_i])
        gt_list.append(gt)

    return pred_list, gt_list


@dataclass
class TestArguments:
    """测试参数配置"""
    checkpoint: str = field(
        default="./checkpoint/PSALM_refcoco/checkpoint-70000",
        metadata={"help": "checkpoint路径"}
    )
    dataset: str = field(
        default="refcoco",
        metadata={"help": "数据集: refcoco, refcoco+, refcocog"}
    )
    split: str = field(
        default="testA",
        metadata={"help": "测试集分割: testA, testB, test"}
    )
    image_folder: str = field(
        default="./datasets/coco/train2017",
        metadata={"help": "图像文件夹路径"}
    )
    output_dir: str = field(
        default="./test/results",
        metadata={"help": "结果输出目录"}
    )
    batch_size: int = field(
        default=1,
        metadata={"help": "批次大小"}
    )
    num_workers: int = field(
        default=4,
        metadata={"help": "数据加载worker数量"}
    )
    mask_config: str = field(
        default="./psalm/mask_config/maskformer2_swin_base_384_bs16_50ep.yaml",
        metadata={"help": "Mask2Former配置文件"}
    )
    model_map_name: str = field(
        default="psalm",
        metadata={"help": "模型名称"}
    )
    version: str = field(
        default="llava_phi",
        metadata={"help": "对话模板版本"}
    )
    seg_task: str = field(
        default="referring",
        metadata={"help": "分割任务类型"}
    )


def get_test_json_path(dataset: str, split: str) -> str:
    """获取测试集JSON路径"""
    base_path = "./datasets/PSALM_data"

    if dataset == "refcoco":
        if split in ["testA", "testB"]:
            return f"{base_path}/refcoco/refcoco_{split}.json"
    elif dataset == "refcoco+":
        if split in ["testA", "testB"]:
            return f"{base_path}/refcoco+/refcoco+_{split}.json"
    elif dataset == "refcocog":
        if split == "test":
            return f"{base_path}/refcocog/refcocog_test.json"

    raise ValueError(f"不支持的数据集/分割组合: {dataset}/{split}")


def main():
    # 解析参数
    parser = transformers.HfArgumentParser(TestArguments)
    args = parser.parse_args_into_dataclasses()[0]

    # 输出配置信息
    print("=" * 60)
    print("PSALM 测试集评估")
    print("=" * 60)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"数据集: {args.dataset}")
    print(f"分割: {args.split}")
    print(f"输出目录: {args.output_dir}")
    print("=" * 60)

    # 获取测试集路径
    json_path = get_test_json_path(args.dataset, args.split)
    print(f"测试集JSON: {json_path}")

    if not os.path.exists(json_path):
        print(f"错误: 测试集文件不存在: {json_path}")
        return

    # 加载测试集统计
    with open(json_path) as f:
        test_data = json.load(f)
    print(f"测试集样本数: {len(test_data)}")
    print("=" * 60)

    # 初始化模型
    disable_torch_init()
    model_path = os.path.expanduser(args.checkpoint)
    model_name = get_model_name_from_path(model_path)

    print("加载模型...")
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path, None, model_name,
        model_args=args,
        mask_config=args.mask_config,
        device='cuda'
    )

    # 准备数据参数
    data_args = argparse.Namespace(
        image_processor=image_processor,
        is_multimodal=True,
        refcoco_image_folder=args.image_folder,
        image_aspect_ratio='square',
        version=args.version,
        segmentation=True,
        seg_task='referring'
    )

    conversation_lib.default_conversation = conversation_lib.conv_templates[args.version]

    # 创建数据集
    print("加载数据集...")
    eval_dataset = RefCOCO_dataset(json_path=json_path, tokenizer=tokenizer, data_args=data_args)
    data_collator = DataCollatorForCOCODatasetV2(tokenizer=tokenizer)
    eval_dataloader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        collate_fn=data_collator,
        num_workers=args.num_workers
    )

    # 注册数据集
    def load_ref_dataset():
        return RefCOCO_dataset(json_path=json_path, tokenizer=tokenizer, data_args=data_args)

    DatasetCatalog.register('refcoco_test_dataset', load_ref_dataset)
    MetadataCatalog.get('refcoco_test_dataset').set(stuff_classes=['object'])

    # 准备模型
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device=device, dtype=torch.float).eval()

    # 初始化评估指标
    intersection_meter = AverageMeter("Intersec", ":6.3f", Summary.SUM)
    union_meter = AverageMeter("Union", ":6.3f", Summary.SUM)
    acc_iou_meter = AverageMeter("gIoU", ":6.3f", Summary.SUM)

    save_list = []

    print("开始评估...")
    with torch.no_grad():
        for idx, inputs in tqdm(enumerate(eval_dataloader), total=len(eval_dataloader)):
            gt = test_data[idx]['anns']
            h, w = test_data[idx]['image_info']['height'], test_data[idx]['image_info']['width']

            # 生成GT mask
            masks = []
            for annotation in gt:
                if isinstance(annotation['segmentation'], list):
                    segm = np.zeros((h, w), dtype=np.uint8)
                    for poly in annotation['segmentation']:
                        poly = np.array(poly, dtype=np.int32).reshape(-1, 2)
                        cv2.fillPoly(segm, [poly], 1)
                    masks.append(segm.astype(np.bool_))
                else:
                    if isinstance(annotation['segmentation']['counts'], list):
                        rle = mask.frPyObjects(annotation['segmentation'], *annotation['segmentation']['size'])
                        segm = mask.decode(rle)
                    else:
                        segm = mask.decode(annotation['segmentation'])
                    masks.append(segm.astype(np.bool_))

            assert len(masks) == 1
            gt_mask = masks[0].astype(np.uint8)

            # 准备输入
            inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
            inputs['token_refer_id'] = [ids.to(device) for ids in inputs['token_refer_id']]

            # 模型推理
            outputs = model.eval_seg(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                images=inputs['images'].float(),
                seg_info=inputs['seg_info'],
                token_refer_id=inputs['token_refer_id'],
                refer_embedding_indices=inputs['refer_embedding_indices'],
                labels=inputs['labels']
            )

            gt_cls = inputs['seg_info'][0]['instances'].gt_classes
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            # 计算指标
            cur_res = parse_outputs(outputs, gt_mask)
            pred, gt_mask_list = compute_metric(
                intersection_meter, union_meter, acc_iou_meter, gt_cls, cur_res
            )
            save_list.append({
                'pred': pred[0],
                'gt': gt_mask_list[0],
                'name': inputs['seg_info'][0]['file_name']
            })

    # 计算最终指标
    iou_class = intersection_meter.sum / (union_meter.sum + 1e-10)
    ciou = iou_class[1]
    giou = acc_iou_meter.avg[1]

    # 输出结果
    print("\n" + "=" * 60)
    print("测试结果")
    print("=" * 60)
    result_msg = f"数据集: {args.dataset}_{args.split}\n"
    result_msg += f"gIoU (Overall IoU): {giou:.4f}\n"
    result_msg += f"cIoU (Mean IoU):    {ciou:.4f}\n"
    print(result_msg)
    print("=" * 60)

    # 保存结果
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 保存指标
    checkpoint_name = os.path.basename(args.checkpoint)
    result_file = output_dir / f"{args.dataset}_{args.split}_{checkpoint_name}.txt"
    with open(result_file, 'w') as f:
        f.write(result_msg)
    print(f"结果已保存到: {result_file}")

    # 保存预测结果（可选）
    pred_file = output_dir / f"{args.dataset}_{args.split}_{checkpoint_name}_predictions.pkl"
    import pickle
    with open(pred_file, 'wb') as f:
        pickle.dump(save_list, f)
    print(f"预测结果已保存到: {pred_file}")
    print("=" * 60)


if __name__ == "__main__":
    main()
