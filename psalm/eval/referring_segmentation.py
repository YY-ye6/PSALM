"""
指代表达分割（Referring Segmentation）评估脚本

该脚本用于评估模型在指代表达分割任务上的性能，主要功能包括：
1. 加载预训练的PSALM模型和RefCOCO数据集
2. 对每个样本进行推理，生成分割掩码
3. 计算IoU指标（gIoU和cIoU）评估模型性能
4. 保存评估结果到文件

主要评估指标：
- gIoU (generalized IoU): 广义交并比，对所有样本的平均IoU
- cIoU (class IoU): 类别交并比，所有样本的交集与并集的比值
"""

import argparse
import torch
import os
from enum import Enum
import json
from tqdm import tqdm
import shortuuid
import numpy as np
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
import torch.distributed as dist
import transformers
import pickle
from pathlib import Path


class Summary(Enum):
    """统计汇总类型枚举"""
    NONE = 0      # 不汇总
    AVERAGE = 1   # 平均值
    SUM = 2       # 求和
    COUNT = 3     # 计数


class AverageMeter(object):
    """
    平均值计算器，用于统计和存储平均值及当前值
    
    支持分布式训练时的指标聚合（all_reduce）
    """

    def __init__(self, name, fmt=":f", summary_type=Summary.AVERAGE):
        """
        初始化平均值计算器
        
        Args:
            name: 指标名称
            fmt: 格式化字符串
            summary_type: 汇总类型（平均值/求和/计数等）
        """
        self.name = name
        self.fmt = fmt
        self.summary_type = summary_type
        self.reset()

    def reset(self):
        """重置所有统计值"""
        self.val = 0      # 当前值
        self.avg = 0      # 平均值
        self.sum = 0      # 总和
        self.count = 0    # 计数

    def update(self, val, n=1):
        """
        更新统计值
        
        Args:
            val: 新的值
            n: 该值对应的样本数量（默认为1）
        """
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def all_reduce(self):
        """
        分布式训练时，对所有进程的统计值进行聚合
        使用all_reduce操作将各进程的sum和count相加
        """
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if isinstance(self.sum, np.ndarray):
            # 如果sum是数组，将其转换为tensor并添加count
            total = torch.tensor(
                self.sum.tolist()
                + [
                    self.count,
                ],
                dtype=torch.float32,
                device=device,
            )
        else:
            # 如果sum是标量，创建包含sum和count的tensor
            total = torch.tensor(
                [self.sum, self.count], dtype=torch.float32, device=device
            )

        # 对所有进程的值进行求和
        dist.all_reduce(total, dist.ReduceOp.SUM, async_op=False)
        if total.shape[0] > 2:
            self.sum, self.count = total[:-1].cpu().numpy(), total[-1].cpu().item()
        else:
            self.sum, self.count = total.tolist()
        self.avg = self.sum / (self.count + 1e-5)

    def __str__(self):
        """返回格式化的字符串表示"""
        fmtstr = "{name} {val" + self.fmt + "} ({avg" + self.fmt + "})"
        return fmtstr.format(**self.__dict__)

    def summary(self):
        """根据summary_type返回汇总字符串"""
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
    """
    在GPU上计算预测和真实标签的交集和并集
    
    Args:
        output: 预测结果，形状为N或N*L或N*H*W，每个值在0到K-1范围内
        target: 真实标签，形状与output相同
        K: 类别数量
        ignore_index: 需要忽略的索引值（默认255）
    
    Returns:
        area_intersection: 每个类别的交集面积
        area_union: 每个类别的并集面积
        area_target: 每个类别的真实标签面积
    """
    assert output.dim() in [1, 2, 3]
    assert output.shape == target.shape
    # 展平为一维
    output = output.view(-1)
    target = target.view(-1)
    # 将目标中需要忽略的位置在输出中也标记为忽略
    output[target == ignore_index] = ignore_index
    # 找到预测和真实标签相同的像素
    intersection = output[output == target]
    # 使用直方图统计每个类别的像素数量
    area_intersection = torch.histc(intersection, bins=K, min=0, max=K - 1)
    area_output = torch.histc(output, bins=K, min=0, max=K - 1)
    area_target = torch.histc(target, bins=K, min=0, max=K - 1)
    # 并集 = 预测面积 + 真实面积 - 交集
    area_union = area_output + area_target - area_intersection
    return area_intersection, area_union, area_target

def parse_outputs(outputs, gt_mask):
    """
    解析模型输出，提取预测掩码、分数和类别信息
    
    Args:
        outputs: 模型输出的列表，每个元素包含instances信息
        gt_mask: 真实标签掩码
    
    Returns:
        res_list: 包含预测结果、真实标签、分数和预测类别的字典列表
    """
    res_list = []
    for output in outputs:
        # 提取预测掩码（多个实例）
        pred_mask = output['instances'].pred_masks
        pred_mask = pred_mask.cpu().numpy()
        # 提取每个实例的置信度分数
        scores = output['instances'].scores.cpu().numpy()
        try:
            # 尝试提取预测类别（如果存在）
            pred_cls = output['instances'].pred_classes.cpu().numpy()
        except:
            pred_cls = None
        res = {
            'pred': pred_mask,      # 预测掩码
            'gt': gt_mask,          # 真实掩码
            'scores': scores,        # 置信度分数
            'pred_cls': pred_cls     # 预测类别
        }
        res_list.append(res)
    return res_list

def compute_metric(intersection_meter, union_meter, acc_iou_meter, gt_cls, results_list):
    """
    计算分割指标（IoU）并更新统计器
    
    Args:
        intersection_meter: 交集统计器
        union_meter: 并集统计器
        acc_iou_meter: IoU统计器
        gt_cls: 真实类别（未使用）
        results_list: 包含预测和真实标签的结果列表
    
    Returns:
        pred_list: 预测掩码列表
        gt_list: 真实掩码列表
    """
    pred_list = []
    gt_list = []
    results_list = list(results_list)
    for results in results_list:
        gt = results['gt']           # 真实掩码
        preds = results['pred']      # 预测掩码（可能有多个实例）
        scores = results['scores']    # 置信度分数
        preds = preds.astype(np.uint8)
        # 选择分数最高的top-1个预测（这里topk=1）
        topk_scores, idx = torch.topk(torch.tensor(scores), 1)
        idx = idx.cpu().numpy()
        topk_preds = preds[idx, :]
        if results['pred_cls'] is not None:
            topk_pred_cls = results['pred_cls'][idx]
        
        # 遍历topk预测，找到IoU最高的
        max_acc_iou = -1
        max_iou = 0
        max_intersection = 0
        max_union = 0
        max_i = 0
        # 这里topk=1，所以len(topk_preds)=1
        for i, pred_ in enumerate(topk_preds):
            # 计算交集和并集
            intersection, union, _ = intersectionAndUnionGPU(
                torch.tensor(pred_).int().cuda().contiguous().clone(), 
                torch.tensor(gt).int().cuda().contiguous(), 
                2,  # 二分类：背景和前景
                ignore_index=255
            )
            intersection, union = intersection.cpu().numpy(), union.cpu().numpy()
            # 计算每个类别的IoU
            acc_iou = intersection / (union + 1e-5)
            acc_iou[union == 0] = 1.0  # 如果并集为0（无目标），IoU设为1.0
            fore_acc_iou = acc_iou[1]   # 前景（类别1）的IoU
            # 记录IoU最高的预测
            if fore_acc_iou > max_acc_iou:
                max_acc_iou = fore_acc_iou
                max_iou = acc_iou
                max_intersection = intersection
                max_union = union
                max_i = i
        # 更新统计器
        intersection_meter.update(max_intersection)
        union_meter.update(max_union)
        acc_iou_meter.update(max_iou, n=1)
        pred_list.append(topk_preds[max_i])
        gt_list.append(gt)

    return pred_list, gt_list






@dataclass
class DataArguments:
    """
    数据参数配置类
    
    用于存储评估所需的所有配置参数，包括模型路径、数据路径、评估设置等
    """
    data_path: str = field(default=None,
                           metadata={"help": "Path to the training data."})
    lazy_preprocess: bool = False  # 是否延迟预处理
    is_multimodal: bool = False    # 是否为多模态模型
    image_folder: Optional[str] = field(default='/path/to/val2017')  # 图像文件夹路径
    model_path: Optional[str] = field(default="/path/to/model")  # 模型检查点路径
    mask_config: Optional[str] = field(default="./psalm/mask_config/maskformer2_swin_base_384_bs16_50ep.yaml")  # 掩码解码器配置文件
    image_aspect_ratio: str = 'square'  # 图像宽高比（square表示正方形）
    image_grid_pinpoints: Optional[str] = field(default=None)  # 图像网格定位点
    json_path: str = '/path/to/coco'  # RefCOCO数据集JSON文件路径
    model_map_name: str = 'psalm'  # 模型映射名称
    version: str = 'llava_phi'  # 对话模板版本
    output_dir: str = './output/panoptic_segmentation'  # 输出目录
    segmentation: bool = True  # 是否进行分割任务
    eval_batch_size: int = 1  # 评估批次大小
    dataloader_num_workers: int = 4  # 数据加载器工作进程数
    seg_task: Optional[str] = field(default="referring")  # 分割任务类型（referring表示指代表达分割）




def evaluation():
    """
    主评估函数
    
    执行完整的指代表达分割评估流程：
    1. 解析命令行参数
    2. 加载预训练模型和数据集
    3. 遍历数据集进行推理
    4. 计算IoU指标
    5. 保存评估结果
    """
    # 解析命令行参数
    parser = transformers.HfArgumentParser(DataArguments)
    data_args = parser.parse_args_into_dataclasses()[0]
    
    # 禁用torch的初始化（避免某些库的自动初始化）
    disable_torch_init()
    
    # 获取模型路径和名称
    model_path = os.path.expanduser(data_args.model_path)
    model_name = get_model_name_from_path(model_path)
    
    # 从JSON路径提取保存后缀（用于结果文件名）
    save_suffix = os.path.basename(data_args.json_path).split('.')[0]
    print(f'save suffix is {save_suffix}')
    print(f'current model is {model_path}')
    
    # 加载预训练模型（包括tokenizer、模型、图像处理器等）
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path, None, model_name, model_args=data_args, 
        mask_config=data_args.mask_config, device='cuda'
    )

    # 设置数据参数
    data_args.image_processor = image_processor
    data_args.is_multimodal = True
    # 设置对话模板
    conversation_lib.default_conversation = conversation_lib.conv_templates[data_args.version]

    # 创建评估数据集和数据加载器
    data_args.refcoco_image_folder = data_args.image_folder
    eval_dataset = RefCOCO_dataset(json_path=data_args.json_path, tokenizer=tokenizer, data_args=data_args)
    data_collator = DataCollatorForCOCODatasetV2(tokenizer=tokenizer)
    dataloader_params = {
        "batch_size": data_args.eval_batch_size,
        "num_workers": data_args.dataloader_num_workers,
    }
    eval_dataloader = DataLoader(
        eval_dataset, 
        batch_size=dataloader_params['batch_size'], 
        collate_fn=data_collator,
        num_workers=dataloader_params['num_workers']
    )

    # 注册数据集到Detectron2的目录（用于兼容性）
    def load_ref_dataset():
        return RefCOCO_dataset(json_path=data_args.json_path, tokenizer=tokenizer, data_args=data_args)

    DatasetCatalog.register('refcoco_dataset', load_ref_dataset)
    MetadataCatalog.get('refcoco_dataset').set(stuff_classes=['object'],)
    
    # 加载真实标签数据（ground truth）
    gt_json_path = data_args.json_path
    with open(gt_json_path) as f:
        gt_data = json.load(f)

    # 设置设备并切换到评估模式
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device=device, dtype=torch.float).eval()
    
    # 初始化统计器和保存列表
    save_list = []
    intersection_meter = AverageMeter("Intersec", ":6.3f", Summary.SUM)  # 交集统计器
    union_meter = AverageMeter("Union", ":6.3f", Summary.SUM)            # 并集统计器
    acc_iou_meter = AverageMeter("gIoU", ":6.3f", Summary.SUM)            # IoU统计器

    # 开始评估循环
    with torch.no_grad():
        for idx, inputs in tqdm(enumerate(eval_dataloader), total=len(eval_dataloader)):
            # 获取当前样本的真实标签
            gt = gt_data[idx]['anns']
            h, w = gt_data[idx]['image_info']['height'], gt_data[idx]['image_info']['width']
            
            # 生成真实掩码（ground truth mask）
            masks = []
            for annotation in gt:
                if isinstance(annotation['segmentation'], list):
                    # 如果是多边形格式，使用fillPoly填充
                    segm = np.zeros((h, w), dtype=np.uint8)
                    for poly in annotation['segmentation']:
                        poly = np.array(poly, dtype=np.int32).reshape(-1, 2)
                        cv2.fillPoly(segm, [poly], 1)
                    masks.append(segm.astype(np.bool_))
                else:
                    # 如果是RLE格式，解码RLE
                    if isinstance(annotation['segmentation']['counts'], list):
                        # 多边形RLE格式
                        rle = mask.frPyObjects(annotation['segmentation'], *annotation['segmentation']['size'])
                        segm = mask.decode(rle)
                    else:
                        # 标准RLE格式
                        segm = mask.decode(annotation['segmentation'])
                    masks.append(segm.astype(np.bool_))
            
            # 确保只有一个掩码（指代表达分割任务中每个样本只有一个目标）
            assert len(masks) == 1
            gt_mask = masks[0].astype(np.uint8)

            # 将输入数据移动到指定设备
            inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
            inputs['token_refer_id'] = [ids.to(device) for ids in inputs['token_refer_id']]
            
            # 模型推理：生成分割结果
            outputs = model.eval_seg(
                input_ids=inputs['input_ids'],                    # 输入token IDs
                attention_mask=inputs['attention_mask'],          # 注意力掩码
                images=inputs['images'].float(),                  # 图像张量
                seg_info=inputs['seg_info'],                      # 分割信息
                token_refer_id=inputs['token_refer_id'],          # 指代token ID
                refer_embedding_indices=inputs['refer_embedding_indices'],  # 指代嵌入索引
                labels=inputs['labels']                           # 标签（用于计算损失，评估时可能不使用）
            )
            
            gt_cls = inputs['seg_info'][0]['instances'].gt_classes
            
            # 同步CUDA操作（确保GPU计算完成）
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            # 解析模型输出
            cur_res = parse_outputs(outputs, gt_mask)
            
            # 计算指标并更新统计器
            pred, gt_mask = compute_metric(
                intersection_meter, union_meter, acc_iou_meter, gt_cls, cur_res
            )
            
            # 保存预测结果和真实标签（用于后续分析或可视化）
            save_list.append({
                'pred': pred[0], 
                'gt': gt_mask[0], 
                'name': inputs['seg_info'][0]['file_name']
            })
    
    # 计算最终指标
    # cIoU: 所有样本的交集总和 / 并集总和（类别级别的IoU）
    iou_class = intersection_meter.sum / (union_meter.sum + 1e-10)
    ciou = iou_class[1]  # 前景类别（类别1）的cIoU
    
    # gIoU: 所有样本IoU的平均值（样本级别的平均IoU）
    giou = acc_iou_meter.avg[1]  # 前景类别（类别1）的gIoU
    
    # 打印评估结果
    msg = "benchmark: {}: giou: {:.4f}, ciou: {:.4f}".format(save_suffix, giou, ciou)
    print(msg)
    
    # 保存结果到文件
    save_path = os.path.join(data_args.model_path, 'pred_pkl')
    Path(save_path).mkdir(parents=True, exist_ok=True)
    with open(os.path.join(save_path, f'pred_{save_suffix}.txt'), 'w') as f:
        f.write(msg)







if __name__ == "__main__":
    """主入口：运行评估函数"""
    evaluation()