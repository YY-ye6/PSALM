#!/usr/bin/env python3
# 指定使用 Python3 解释器执行此脚本
"""
PSALM Teeth 交互式可视化工具
功能：通过控制台输入文本提示，实时生成牙齿分割结果并可视化
使用方法: python vis/interactive_visualize.py --checkpoint ./checkpoint/PSALM_teeth_referring/checkpoint-5000
"""

import cv2  # OpenCV库，用于图像处理和可视化
import numpy as np  # NumPy库，用于数值计算和数组操作
import torch  # PyTorch库，用于深度学习模型推理
import json  # JSON库，用于读取GT标签数据
import os  # 操作系统接口库
import random  # 随机数生成库，用于随机选择图像
import re  # 正则表达式库，用于文本分割和匹配
from pathlib import Path  # 路径处理库，用于文件路径操作
from dataclasses import dataclass, field  # 数据类装饰器，用于定义配置参数
from typing import Optional, List, Dict  # 类型提示库，用于类型注解
import transformers  # HuggingFace Transformers库，用于参数解析
from PIL import Image  # PIL图像库，用于图像加载和格式转换

from psalm.model.builder import load_pretrained_model  # 加载预训练模型
from psalm.utils import disable_torch_init  # 禁用PyTorch初始化
from psalm import conversation as conversation_lib  # 对话模板库
from psalm.constants import (
    IGNORE_INDEX, IMAGE_TOKEN_INDEX, SEG_TOKEN_INDEX,  # 特殊token索引常量
    CLS_TOKEN_INDEX, REGION_TOKEN_INDEX, REFER_TOKEN_INDEX  # 更多特殊token索引
)


@dataclass  # 数据类装饰器，用于定义配置参数类
class InteractiveVisArgs:
    """交互式可视化工具的配置参数类"""
    checkpoint: str = field(  # 模型checkpoint路径参数
        default="./checkpoint/PSALM_teeth_referring/checkpoint-5000",  # 默认checkpoint路径
        metadata={"help": "模型checkpoint路径"}  # 帮助信息
    )
    json_path: str = field(  # GT标签JSON文件路径参数
        default="./datasets/teeth_refcoco/teeth_refcoco_val.json",  # 默认JSON路径
        metadata={"help": "Teeth RefCOCO验证集JSON路径"}  # 帮助信息
    )
    image_folder: str = field(  # 图像文件夹路径参数
        default="/data/liuziye/tooth_datasets/2D/teeth-x-ray/COCO/val",  # 默认图像目录
        metadata={"help": "牙齿X光图像目录"}  # 帮助信息
    )
    mask_config: str = field(  # 掩码解码器配置文件路径参数
        default="./psalm/mask_config/maskformer2_swin_base_384_bs16_50ep.yaml",  # 默认配置路径
        metadata={"help": "掩码解码器配置"}  # 帮助信息
    )
    output_dir: str = field(  # 输出目录路径参数
        default="./vis/output/teeth",  # 默认输出目录
        metadata={"help": "输出目录"}  # 帮助信息
    )
    show_gt: bool = field(  # 是否显示GT标签的布尔参数
        default=True,  # 默认显示GT
        metadata={"help": "在结果中显示GT标签(mask)"}  # 帮助信息
    )
    multi_max_iou: float = field(  # 多目标时最大IoU阈值参数
        default=0.75,  # 默认IoU阈值
        metadata={"help": "多目标时，后续目标与已选mask的最大IoU阈值（用于避免重复选中同一颗牙）"}  # 帮助信息
    )
    show_topk_candidates: int = field(
        default=5,
        metadata={"help": "当有GT时，打印Top-K候选(mask)的 score/IoU 对照，便于定位“差一位”是否由挑选top1导致"}
    )
    show_best_iou_panel: bool = field(
        default=True,
        metadata={"help": "当有GT时，额外展示IoU最高的预测面板（用于判断模型是否“有正确候选但分数不是最高”）"}
    )
    version: str = field(default="llava_phi")  # 对话模板版本参数
    seg_task: str = field(default="referring")  # 分割任务类型参数
    model_map_name: str = field(default="psalm")  # 模型映射名称参数


class InteractiveVisualizer:
    """交互式可视化器类，用于处理用户输入并生成可视化结果"""

    def __init__(self, args):
        """初始化可视化器"""
        self.args = args  # 保存配置参数
        self.output_dir = Path(args.output_dir)  # 将输出目录转换为Path对象
        self.output_dir.mkdir(parents=True, exist_ok=True)  # 创建输出目录（如果不存在）
        self.result_counter = 0  # 结果计数器，用于生成唯一文件名
        self.gt_index = self._load_gt_index(args.json_path) if args.show_gt else {}  # 如果启用GT显示，则加载GT索引

        # 加载模型
        print("\n" + "="*80)  # 打印分隔线
        print("🦷 PSALM Teeth 交互式可视化工具")  # 打印工具标题
        print("="*80)  # 打印分隔线
        print(f"📦 Checkpoint: {args.checkpoint}")  # 打印checkpoint路径
        print(f"📁 输出目录: {args.output_dir}")  # 打印输出目录
        print("="*80 + "\n")  # 打印分隔线和换行

        print("⏳ 正在加载模型...")  # 提示正在加载模型
        disable_torch_init()  # 禁用PyTorch的初始化
        self.tokenizer, self.model, self.image_processor, _ = load_pretrained_model(  # 加载预训练模型和相关组件
            args.checkpoint, None, "psalm",  # checkpoint路径、额外参数、模型名称
            model_args=args, mask_config=args.mask_config, device='cuda'  # 模型参数、掩码配置、设备
        )
        self.model.to(device='cuda', dtype=torch.float).eval()  # 将模型移动到GPU并设置为评估模式
        print("✅ 模型加载完成！\n")  # 提示模型加载完成

        # 设置对话模板
        conversation_lib.default_conversation = conversation_lib.conv_templates[args.version]  # 设置默认对话模板

        # 加载图像列表
        self.image_files = self._load_image_list()  # 加载图像文件列表
        print(f"📸 找到 {len(self.image_files)} 张牙齿X光图像\n")  # 打印找到的图像数量
        if args.show_gt:  # 如果启用GT显示
            print(f"🏷️  GT标签索引: {sum(len(v) for v in self.gt_index.values())} 条 (来自 {args.json_path})\n")  # 打印GT标签数量

    def _load_gt_index(self, json_path: str) -> Dict[str, List[Dict]]:
        """
        构建 GT 索引：image_basename -> [{aliases, polygons, ann_w, ann_h}]
        Build a GT index for fast lookup by (image, target text).
        """
        try:  # 尝试加载JSON文件
            with open(json_path, "r") as f:  # 打开JSON文件
                data = json.load(f)  # 加载JSON数据
        except Exception as e:  # 如果加载失败
            print(f"⚠️  无法加载GT JSON: {json_path} ({e})，将不显示GT标签")  # 打印警告信息
            return {}  # 返回空字典

        if not isinstance(data, list):  # 如果数据不是列表格式
            print(f"⚠️  GT JSON 格式异常（非 list）：{json_path}，将不显示GT标签")  # 打印警告信息
            return {}  # 返回空字典

        def normalize_target(text: str) -> str:  # 定义目标文本标准化函数
            text = text.strip().lower()  # 去除首尾空格并转换为小写
            # 仅保留字母数字，去掉空格/下划线等，便于匹配：tooth 13 / tooth_13 / TOOTH13
            return "".join(ch for ch in text if ch.isalnum())  # 只保留字母和数字字符

        index: Dict[str, List[Dict]] = {}  # 初始化索引字典
        for item in data:  # 遍历JSON数据中的每一项
            try:  # 尝试处理每一项
                image_info = item.get("image_info") or {}  # 获取图像信息，如果不存在则使用空字典
                image_name = (item.get("image") or image_info.get("file_name") or "").strip()  # 获取图像名称
                if not image_name:  # 如果图像名称为空
                    continue  # 跳过该项

                ann_w = int(image_info.get("width", 0) or 0)  # 获取标注宽度
                ann_h = int(image_info.get("height", 0) or 0)  # 获取标注高度
                if ann_w <= 0 or ann_h <= 0:  # 如果宽度或高度无效
                    continue  # 跳过该项

                # 指令同义词集合
                aliases = set()  # 初始化同义词集合
                for ins in (item.get("instruction") or []):  # 遍历指令列表
                    sent = ins.get("sent") if isinstance(ins, dict) else None  # 获取指令文本
                    if sent:  # 如果指令文本存在
                        aliases.add(normalize_target(sent))  # 将标准化后的文本添加到同义词集合
                if not aliases:  # 如果没有同义词
                    continue  # 跳过该项

                # COCO polygon 格式：anns[0].segmentation -> List[List[xy...]]
                anns = item.get("anns") or []  # 获取标注列表
                if not anns:  # 如果标注列表为空
                    continue  # 跳过该项
                seg = anns[0].get("segmentation")  # 获取第一个标注的分割多边形
                if not isinstance(seg, list) or not seg:  # 如果分割数据无效
                    continue  # 跳过该项

                index.setdefault(Path(image_name).name, []).append(  # 将数据添加到索引字典
                    {
                        "aliases": aliases,  # 同义词集合
                        "polygons": seg,  # 多边形数据
                        "ann_w": ann_w,  # 标注宽度
                        "ann_h": ann_h,  # 标注高度
                    }
                )
            except Exception:  # 如果处理过程中出现异常
                continue  # 跳过该项

        return index  # 返回构建好的索引字典

    def _load_image_list(self) -> List[str]:
        """加载图像文件列表"""
        image_folder = Path(self.args.image_folder)  # 将图像文件夹路径转换为Path对象
        extensions = ['.jpg', '.jpeg', '.png']  # 支持的图像文件扩展名列表
        image_files = []  # 初始化图像文件列表
        for ext in extensions:  # 遍历每个扩展名
            image_files.extend(list(image_folder.glob(f'*{ext}')))  # 查找小写扩展名的文件
            image_files.extend(list(image_folder.glob(f'*{ext.upper()}')))  # 查找大写扩展名的文件
        return sorted([str(f) for f in image_files])  # 返回排序后的图像文件路径列表

# 准备模型输入
    def _prepare_input(self, image_path: str, text_prompt: str):
        """准备模型输入"""
        # 加载图像
        image = Image.open(image_path).convert('RGB')  # 打开图像并转换为RGB格式

        # 保存原始尺寸
        original_height = image.height  # 获取原始图像高度
        original_width = image.width  # 获取原始图像宽度

        # 构建 data_dict（类似 RefCOCO_dataset）
        data_dict = {
            'file_name': image_path,  # 图像文件路径
            'height': original_height,  # 图像高度
            'width': original_width,  # 图像宽度
            'image_id': 0,  # 图像ID
        }

        # 使用正确的图像处理器（处理可能是字典的情况）
        if isinstance(self.image_processor, dict):  # 如果图像处理器是字典
            processor = self.image_processor['instance']  # 获取实例处理器
        else:  # 否则
            processor = self.image_processor  # 直接使用图像处理器

        # 预处理图像数据（与 RefCOCO_dataset 保持一致，使用 mask_format）
        data_dict = processor.preprocess(data_dict, mask_format='bitmask')  # 预处理图像数据

        # 构建对话（使用 <refer> 标记）
        conv = conversation_lib.default_conversation.copy()  # 复制默认对话模板
        conv.messages = []  # 清空消息列表

        # 构建引用表达式 prompt（与 RefCOCO_dataset 保持一致）
        # 前缀指令
        prefix_inst = 'This is an image <image>, Please doing Referring Segmentation according to the following instruction:'  
        sources = [[  # 构建对话源
            {'from': 'human', 'value': prefix_inst + '\n<refer>'},  # 人类消息
            {'from': 'gpt', 'value': '\nSure, the segmentation result is <seg>'}  # GPT回复
        ]]

        # 预处理对话文本（使用自定义的 tokenizer_special_tokens 方法）
        text_dict = self._preprocess_llama2(sources, self.tokenizer)  # 预处理LLaMA2格式对话
        input_ids = text_dict['input_ids'][0]  # 获取输入ID
        labels = text_dict['labels'][0]  # 获取标签

        # 预处理引用指令
        """
        将用户输入的引用文本（如 "tooth13"）转换为 token ID 序列,在末尾添加 [SEG] token 作为结束标记
        返回的 token_refer_id 会在模型内部转换为 embedding，并替换对话序列中的 <refer> token 位置
        让模型能够理解用户想要分割的具体目标
        """
        token_refer_id = self._preprocess_referring_instruction(text_prompt)  # 预处理引用指令

        # 标记引用 embedding 位置
        refer_embedding_indices = torch.zeros_like(input_ids)  # 创建与input_ids相同形状的零张量
        refer_embedding_indices[input_ids == REFER_TOKEN_INDEX] = 1  # 标记引用token的位置

        # 准备批次
        # 如果 padding_mask 不存在，创建一个全 False 的 mask（表示没有 padding）
        padding_mask = data_dict.get('padding_mask')  # 获取padding mask
        if padding_mask is None:  # 如果padding mask不存在
            # 创建一个与处理后的图像大小相同的全 False mask
            # 处理后的图像尺寸在 data_dict['image'] 中
            import numpy as np  # 导入numpy（虽然已导入，但为了清晰）
            if 'image' in data_dict and hasattr(data_dict['image'], 'shape'):  # 如果图像存在且有shape属性
                # 图像是 [C, H, W] 格式
                _, proc_h, proc_w = data_dict['image'].shape  # 获取处理后图像的高度和宽度
                padding_mask = np.zeros((proc_h, proc_w), dtype=bool)  # 创建全False的mask
            else:  # 否则
                # 回退到原始图像大小
                padding_mask = np.zeros((original_height, original_width), dtype=bool)  # 使用原始图像大小创建mask

        batch = {  # 构建批次字典
            'input_ids': input_ids.unsqueeze(0).cuda(),  # 输入ID，添加批次维度并移到GPU
            'attention_mask': (input_ids != self.tokenizer.pad_token_id).long().unsqueeze(0).cuda(),  # 注意力mask，标记非padding位置
            'images': data_dict['image'].unsqueeze(0).cuda(),  # 图像数据，添加批次维度并移到GPU
            'seg_info': [{  # 分割信息列表
                'file_name': image_path,  # 图像文件路径
                'height': data_dict.get('height', original_height),  # 图像高度
                'width': data_dict.get('width', original_width),  # 图像宽度
                'padding_mask': padding_mask,  # padding mask
                'image_id': data_dict.get('image_id', 0),  # 图像ID
            }],
            'token_refer_id': [token_refer_id.cuda()],  # 引用token ID，移到GPU "tooth13"
            'refer_embedding_indices': [refer_embedding_indices.cuda()],  # 引用embedding索引，移到GPU
            'labels': labels.unsqueeze(0).cuda(),  # 标签，添加批次维度并移到GPU
        }

        return batch, image  # 返回批次和PIL图像对象


    def _preprocess_referring_instruction(self, instruction, REFER_token='[SEG]'):
        """预处理引用指令（与 RefCOCO_dataset 保持一致）"""
        tokenized = self.tokenizer.encode(instruction, add_special_tokens=False)  # 对指令进行tokenize
        tokenized = tokenized + [self.tokenizer.encode(REFER_token, add_special_tokens=False)[0]]  # 添加引用token
        return torch.tensor(tokenized)  # 返回tokenized结果作为张量

    def _tokenizer_special_tokens(self, prompt, tokenizer,
                                  image_token_index=IMAGE_TOKEN_INDEX,
                                  seg_token_index=SEG_TOKEN_INDEX,
                                  cls_token_index=CLS_TOKEN_INDEX,
                                  region_token_index=REGION_TOKEN_INDEX,
                                  refer_token_index=REFER_TOKEN_INDEX,
                                  return_tensors=None):
        """处理特殊 token（与 RefCOCO_dataset 保持一致）"""
        import re  # 导入正则表达式库（虽然已导入，但为了清晰）
        input_ids = []  # 初始化输入ID列表
        special_token_map = {  # 特殊token映射字典
            '<image>': image_token_index,  # 图像token
            '<seg>': seg_token_index,  # 分割token
            '<cls>': cls_token_index,  # 分类token
            '<region>': region_token_index,  # 区域token
            '<refer>': refer_token_index  # 引用token
        }
        prompt_chunks = re.split('(<image>|<seg>|<cls>|<region>|<refer>)', prompt)  # 按特殊token分割prompt

        for chunk in prompt_chunks:  # 遍历每个chunk
            if chunk in special_token_map:  # 如果是特殊token
                input_ids.append(special_token_map[chunk])  # 添加对应的token索引
            else:  # 否则
                input_ids.extend(tokenizer.encode(chunk, add_special_tokens=False))  # 对普通文本进行tokenize

        if return_tensors is not None:  # 如果需要返回张量
            if return_tensors == 'pt':  # 如果是PyTorch张量
                return torch.tensor(input_ids, dtype=torch.long).squeeze()  # 返回张量并去除单维度
            raise ValueError(f'Unsupported tensor type: {return_tensors}')  # 抛出不支持的错误
        else:  # 否则
            return input_ids  # 返回列表

#！！！对话格式化
    def _preprocess_llama2(self, sources, tokenizer):
        """使用 LLaMA2 格式预处理对话（简化版）"""
        conv = conversation_lib.default_conversation.copy()  # 复制默认对话模板
        roles = {"human": conv.roles[0], "gpt": conv.roles[1]}  # 定义角色映射

        # 应用 prompt 模板
        conversations = []  # 初始化对话列表
        for i, source in enumerate(sources):  # 遍历每个源
            if roles[source[0]["from"]] != conv.roles[0]:  # 如果第一个消息不是人类角色
                source = source[1:]  # 跳过第一个消息

            conv.messages = []  # 清空消息列表
            for j, sentence in enumerate(source):  # 遍历每个句子
                role = roles[sentence["from"]]  # 获取角色
                assert role == conv.roles[j % 2], f"{i}"  # 断言角色顺序正确
                conv.append_message(role, sentence["value"])  # 添加消息
            conversations.append(conv.get_prompt())  # 获取格式化后的prompt
        
        """
        将用户输入部分标记为 IGNORE_INDEX（不计算损失）
        保留模型回复部分（计算损失）
        处理 padding 部分（不计算损失）
        """
        # Tokenize 对话文本
        input_ids = torch.stack(  # 堆叠所有tokenized结果
            [self._tokenizer_special_tokens(prompt, tokenizer, return_tensors='pt')  # 对每个prompt进行tokenize
             for prompt in conversations], dim=0)  # 在第0维堆叠

        targets = input_ids.clone()  # 克隆输入ID作为目标

        # Mask 标签
        sep = "[/INST] "  # 分隔符
        for conversation, target in zip(conversations, targets):  # 遍历对话和目标
            total_len = int(target.ne(tokenizer.pad_token_id).sum())  # 计算非padding的总长度

            rounds = conversation.split(conv.sep2)  # 按分隔符分割对话轮次

            if conv.version == 'phi':  # 如果是phi版本
                cur_len = 0  # 当前长度
                target[:cur_len] = IGNORE_INDEX  # 将前面的标签设为忽略索引
                idx = 0  # 索引
                for i, rou in enumerate(rounds):  # 遍历每轮对话
                    if rou == "":  # 如果轮次为空
                        continue  # 跳过

                    parts = rou.split(sep)  # 按分隔符分割
                    if len(parts) != 2:  # 如果分割结果不是两部分
                        break  # 跳出循环
                    parts[0] += sep  # 第一部分加上分隔符

                    if idx > 0:  # 如果不是第一轮
                        round_len = len(self._tokenizer_special_tokens(rou, tokenizer)) + 2  # 计算轮次长度
                    else:  # 否则
                        round_len = len(self._tokenizer_special_tokens(rou, tokenizer)) + 1  # 计算轮次长度
                    if idx > 0:  # 如果不是第一轮
                        instruction_len = len(self._tokenizer_special_tokens(parts[0], tokenizer))  # 计算指令长度
                    else:  # 否则
                        instruction_len = len(self._tokenizer_special_tokens(parts[0], tokenizer)) - 1  # 计算指令长度

                    target[cur_len: cur_len + instruction_len] = IGNORE_INDEX  # 将指令部分设为忽略索引

                    cur_len += round_len  # 更新当前长度
                    idx += 1  # 更新索引
                target[cur_len:] = IGNORE_INDEX  # 将剩余部分设为忽略索引
            else:  # 否则（非phi版本）
                cur_len = 1  # 当前长度从1开始
                target[:cur_len] = IGNORE_INDEX  # 将前面的标签设为忽略索引
                for i, rou in enumerate(rounds):  # 遍历每轮对话
                    if rou == "":  # 如果轮次为空
                        continue  # 跳过

                    parts = rou.split(sep)  # 按分隔符分割
                    if len(parts) != 2:  # 如果分割结果不是两部分
                        break  # 跳出循环
                    parts[0] += sep  # 第一部分加上分隔符
                    round_len = len(self._tokenizer_special_tokens(rou, tokenizer))  # 计算轮次长度
                    instruction_len = len(self._tokenizer_special_tokens(parts[0], tokenizer)) - 2  # 计算指令长度

                    target[cur_len: cur_len + instruction_len] = IGNORE_INDEX  # 将指令部分设为忽略索引

                    cur_len += round_len  # 更新当前长度
                target[cur_len:] = IGNORE_INDEX  # 将剩余部分设为忽略索引

        return dict(  # 返回字典
            input_ids=input_ids,  # 输入ID
            labels=targets,  # 标签
        )


    def _overlay_mask(self, image, mask, alpha=0.5, color=(0, 255, 0)):
        """在图像上叠加半透明掩码（仅在 mask 区域做 alpha blend）"""
        mask_bool = mask.astype(bool)  # 将mask转换为布尔类型
        if not np.any(mask_bool):  # 如果mask全为False
            return image  # 直接返回原图

        # 仅对 mask 区域做融合，避免整体 addWeighted 导致颜色对比度被稀释。
        out = image.copy()  # 复制原图
        out_f = out.astype(np.float32)  # 转换为浮点型
        color_f = np.array(color, dtype=np.float32)  # 将颜色转换为浮点型数组
        out_f[mask_bool] = out_f[mask_bool] * (1.0 - alpha) + color_f * alpha  # 在mask区域进行alpha混合
        return np.clip(out_f, 0, 255).astype(np.uint8)  # 裁剪到0-255范围并转换回uint8

    def _compute_iou(self, mask_a: np.ndarray, mask_b: np.ndarray) -> float:
        """计算两个二值 mask 的 IoU（Intersection over Union）"""
        a = mask_a.astype(bool)  # 将mask_a转换为布尔类型
        b = mask_b.astype(bool)  # 将mask_b转换为布尔类型
        inter = np.logical_and(a, b).sum()  # 计算交集
        union = np.logical_or(a, b).sum()  # 计算并集
        return float(inter / (union + 1e-6))  # 返回IoU值（添加小值避免除零）

    def _topk_indices(self, values: np.ndarray, k: int) -> np.ndarray:
        """
        获取 Top-K 的索引（按 values 降序）。
        Utility: get top-k indices by descending order.
        """
        if values.size == 0:
            return np.array([], dtype=np.int64)
        k = int(max(1, min(k, values.size)))
        return np.argsort(values)[::-1][:k]

    def _get_gt_mask(self, image_path: str, target: str, out_h: int, out_w: int) -> Optional[np.ndarray]:
        """
        根据 image + target 文本，从 teeth_refcoco_val.json 中找对应GT polygon 并栅格化为 mask。
        Find and rasterize GT mask by (image, target text).
        """
        if not self.gt_index:  # 如果GT索引为空
            return None  # 返回None

        def normalize_target(text: str) -> str:  # 定义目标文本标准化函数
            text = text.strip().lower()  # 去除首尾空格并转换为小写
            return "".join(ch for ch in text if ch.isalnum())  # 只保留字母和数字字符

        key = Path(image_path).name  # 获取图像文件名作为键
        candidates = self.gt_index.get(key)  # 从索引中获取候选GT数据
        if not candidates:  # 如果没有候选数据
            return None  # 返回None

        query = normalize_target(target)  # 标准化查询文本
        matched = None  # 初始化匹配结果
        for entry in candidates:  # 遍历候选数据
            if query in entry["aliases"]:  # 如果查询文本在同义词集合中
                matched = entry  # 保存匹配的条目
                break  # 跳出循环

        # 兼容用户输入 "13" 匹配 "tooth13"
        if matched is None and query.isdigit():  # 如果未匹配且查询是纯数字
            query2 = f"tooth{query}"  # 构造新的查询文本
            for entry in candidates:  # 再次遍历候选数据
                if query2 in entry["aliases"] or query in entry["aliases"]:  # 如果匹配
                    matched = entry  # 保存匹配的条目
                    break  # 跳出循环

        if matched is None:  # 如果仍未匹配
            return None  # 返回None

        ann_w = matched["ann_w"]  # 获取标注宽度
        ann_h = matched["ann_h"]  # 获取标注高度
        sx = float(out_w) / float(ann_w)  # 计算X方向缩放比例
        sy = float(out_h) / float(ann_h)  # 计算Y方向缩放比例

        mask = np.zeros((out_h, out_w), dtype=np.uint8)  # 创建全零mask
        for poly in matched["polygons"]:  # 遍历多边形列表
            if not isinstance(poly, list) or len(poly) < 6:  # 如果多边形无效（至少需要3个点，每个点2个坐标）
                continue  # 跳过
            pts = np.array(poly, dtype=np.float32).reshape(-1, 2)  # 将多边形转换为点数组
            pts[:, 0] *= sx  # 缩放X坐标
            pts[:, 1] *= sy  # 缩放Y坐标
            pts = np.round(pts).astype(np.int32)  # 四舍五入并转换为整数
            pts[:, 0] = np.clip(pts[:, 0], 0, out_w - 1)  # 裁剪X坐标到有效范围
            pts[:, 1] = np.clip(pts[:, 1], 0, out_h - 1)  # 裁剪Y坐标到有效范围
            cv2.fillPoly(mask, [pts], 1)  # 填充多边形区域
        return mask  # 返回mask

    def _draw_mask_contour(self, image, mask, color=(0, 255, 0), thickness: int = 2):
        """绘制 mask 轮廓，增强多目标叠加时的可辨识度"""
        mask_u8 = (mask.astype(np.uint8) * 255)  # 将mask转换为0-255范围的uint8
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)  # 查找轮廓
        if contours:  # 如果找到轮廓
            cv2.drawContours(image, contours, -1, color, thickness)  # 绘制轮廓
        return image  # 返回图像

    def _split_multi_targets(self, text_prompt: str) -> List[str]:
        """
        将多目标文本拆分为多个子目标。
        Split multi-target prompt into individual targets.

        支持：and / AND / & / 逗号(,，) / 顿号(、) 等常见连接方式。
        """
        parts = re.split(r"\s*(?:and|&|,|，|、)\s*", text_prompt, flags=re.IGNORECASE)  # 按连接符分割文本
        return [p.strip() for p in parts if p.strip()]  # 去除每个部分的首尾空格并过滤空字符串

    def _add_text(self, image, text, position=(10, 30), font_scale=0.8, color=(255, 255, 255)):
        """添加带黑色背景的文本"""
        # 处理多行文本
        lines = []  # 初始化行列表
        max_width = image.shape[1] - 20  # 计算最大文本宽度
        words = text.split()  # 按空格分割单词
        current_line = []  # 当前行单词列表

        for word in words:  # 遍历每个单词
            test_line = ' '.join(current_line + [word])  # 构造测试行
            text_size = cv2.getTextSize(test_line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)[0]  # 获取文本尺寸
            if text_size[0] <= max_width:  # 如果文本宽度不超过最大宽度
                current_line.append(word)  # 将单词添加到当前行
            else:  # 否则
                if current_line:  # 如果当前行不为空
                    lines.append(' '.join(current_line))  # 将当前行添加到行列表
                current_line = [word]  # 开始新行
        if current_line:  # 如果还有未添加的行
            lines.append(' '.join(current_line))  # 添加到行列表

        # 绘制每一行
        y_offset = position[1]  # 初始Y偏移
        for line in lines:  # 遍历每一行
            text_size = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)[0]  # 获取文本尺寸
            cv2.rectangle(image,  # 绘制黑色背景矩形
                         (position[0]-5, y_offset-text_size[1]-5),  # 左上角坐标
                         (position[0]+text_size[0]+5, y_offset+5),  # 右下角坐标
                         (0, 0, 0), -1)  # 黑色填充
            cv2.putText(image, line, (position[0], y_offset), cv2.FONT_HERSHEY_SIMPLEX,  # 绘制文本
                       font_scale, color, 2, cv2.LINE_AA)  # 字体、大小、颜色、粗细、抗锯齿
            y_offset += text_size[1] + 10  # 更新Y偏移

        return image  # 返回图像

    def visualize(self, text_prompt: str, image_index: Optional[int] = None):
        """执行可视化（支持多目标）"""
        # 检测是否为多目标查询（更鲁棒：and/&/逗号等）
        if len(self._split_multi_targets(text_prompt)) > 1:  # 如果分割后目标数量大于1
            self._visualize_multi_targets(text_prompt, image_index)  # 调用多目标可视化
            return  # 返回

        # 单目标查询（原有逻辑）
        self._visualize_single_target(text_prompt, image_index)  # 调用单目标可视化

    def _visualize_single_target(self, text_prompt: str, image_index: Optional[int] = None):
        """执行单目标可视化"""
        # 选择图像
        if image_index is None:  # 如果未指定图像索引
            image_index = random.randint(0, len(self.image_files) - 1)  # 随机选择图像索引
        elif image_index >= len(self.image_files):  # 如果索引超出范围
            print(f"⚠️  图像索引 {image_index} 超出范围 (0-{len(self.image_files)-1})，使用随机图像")  # 打印警告
            image_index = random.randint(0, len(self.image_files) - 1)  # 随机选择图像索引

        image_path = self.image_files[image_index]  # 获取图像路径
        print(f"\n{'='*80}")  # 打印分隔线
        print(f"🔍 查询: {text_prompt}")  # 打印查询文本
        print(f"📷 图像: {Path(image_path).name} (索引: {image_index})")  # 打印图像信息
        print(f"{'='*80}")  # 打印分隔线

        # 准备输入
        print("⏳ 准备输入数据...")  # 提示准备输入
        batch, pil_image = self._prepare_input(image_path, text_prompt)  # 准备模型输入

        # 推理
        print("🚀 运行模型推理...")  # 提示开始推理
        with torch.no_grad():  # 禁用梯度计算
            outputs = self.model.eval_seg(  # 调用模型的分割评估方法
                input_ids=batch['input_ids'],  # 输入ID
                attention_mask=batch['attention_mask'],  # 注意力mask
                images=batch['images'].float(),  # 图像数据（转换为float）
                seg_info=batch['seg_info'],  # 分割信息
                token_refer_id=batch['token_refer_id'],  # 引用token ID
                refer_embedding_indices=batch['refer_embedding_indices'],  # 引用embedding索引
                labels=batch['labels']  # 标签
            )

        # 读取原图
        image = cv2.imread(image_path)  # 使用OpenCV读取图像
        h, w = image.shape[:2]  # 获取图像高度和宽度

        # 提取预测掩码
        pred_masks = outputs[0]['instances'].pred_masks.cpu().numpy()  # 获取预测mask并转换为numpy数组
        scores = outputs[0]['instances'].scores.cpu().numpy()  # 获取置信度分数并转换为numpy数组

        if len(scores) == 0:  # 如果没有检测到任何目标
            print("⚠️  模型未检测到任何目标")  # 打印警告
            return  # 返回

        # 先把所有候选mask resize到原图尺寸，方便后续统一做 IoU/可视化
        resized_masks = []  # 初始化调整大小后的mask列表
        for m in pred_masks:  # 遍历每个预测mask
            resized_masks.append(
                cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            )
        resized_masks = np.stack(resized_masks, axis=0)  # [N, H, W]

        best_idx = int(np.argmax(scores))  # 找到最高分数的索引
        pred_mask_resized = resized_masks[best_idx]  # top1(score) 的预测mask
        confidence = float(scores[best_idx])  # top1(score) 的置信度

        # GT 标签（如果可用）：在这里提前取出来，用于候选诊断
        gt_mask = None
        if self.args.show_gt:
            gt_mask = self._get_gt_mask(image_path, text_prompt, h, w)

        # 诊断信息：如果有 GT，则计算每个候选与 GT 的 IoU，判断是否“正确候选存在但 top1 选错”
        best_iou_idx = None
        best_iou = None
        if gt_mask is not None and resized_masks.shape[0] > 0:
            ious = np.array([self._compute_iou(resized_masks[i], gt_mask) for i in range(resized_masks.shape[0])])
            best_iou_idx = int(np.argmax(ious))
            best_iou = float(ious[best_iou_idx])

            topk = self._topk_indices(scores, self.args.show_topk_candidates)
            print("\n📌 候选mask诊断（按 score 排序，显示 score 与 IoU）：")
            for rank, idx in enumerate(topk, start=1):
                print(
                    f"  Top{rank}: idx={int(idx):3d}  score={float(scores[idx]):.3f}  IoU={float(ious[idx]):.3f}"
                )
            print(
                f"  BestIoU: idx={best_iou_idx:3d}  score={float(scores[best_iou_idx]):.3f}  IoU={best_iou:.3f}\n"
            )

        # 生成可视化
        # 1. 原图
        original = image.copy()  # 复制原图
        original = self._add_text(original, "Original Image", (10, 30))  # 添加文本标签

        # 2. 预测结果（绿色）- top1(score)
        pred_vis = self._overlay_mask(image.copy(), pred_mask_resized, alpha=0.5, color=(0, 255, 0))  # 叠加预测mask
        pred_vis = self._add_text(pred_vis, f"Prediction Top1 (Conf: {confidence:.3f})", (10, 30))  # 添加文本标签

        # 2.1 可选：IoU最佳候选（用于判断“差一位”是否只是 top1 选错）
        if gt_mask is not None and best_iou_idx is not None and self.args.show_best_iou_panel:
            best_iou_mask = resized_masks[best_iou_idx]
            best_iou_vis = self._overlay_mask(image.copy(), best_iou_mask, alpha=0.5, color=(255, 0, 255))
            best_iou_vis = self._add_text(
                best_iou_vis,
                f"Prediction BestIoU (IoU: {best_iou:.3f}, Conf: {float(scores[best_iou_idx]):.3f})",
                (10, 30),
            )
        else:
            best_iou_vis = None

        # 3. GT 标签（如果可用）
        panels = [original, pred_vis]  # 初始化面板列表
        if best_iou_vis is not None:
            panels.append(best_iou_vis)
        if self.args.show_gt:  # 如果启用GT显示
            if gt_mask is not None:  # 如果GT mask存在
                gt_vis = self._overlay_mask(image.copy(), gt_mask, alpha=0.55, color=(0, 165, 255))  # 叠加GT mask
                gt_vis = self._draw_mask_contour(gt_vis, gt_mask, color=(0, 165, 255), thickness=2)  # 绘制轮廓
                gt_vis = self._add_text(gt_vis, "Ground Truth", (10, 30))  # 添加文本标签
                panels.append(gt_vis)  # 添加到面板列表

        # 3. 横向拼接
        comparison = np.hstack(panels)  # 横向拼接所有面板

        # 添加查询文本
        text = f"Query: {text_prompt}"  # 构造查询文本
        comparison = self._add_text(comparison, text, (10, h-20), font_scale=0.9, color=(255, 255, 0))  # 添加查询文本

        # 保存
        self.result_counter += 1  # 增加结果计数器
        # 使用安全的文件名
        safe_prompt = "".join(c if c.isalnum() else "_" for c in text_prompt[:30])  # 生成安全的文件名
        save_path = self.output_dir / f"interactive_{self.result_counter:04d}_{safe_prompt}.jpg"  # 构造保存路径
        cv2.imwrite(str(save_path), comparison)  # 保存图像

        print(f"✅ 推理完成！")  # 打印完成信息
        print(f"   - 置信度: {confidence:.3f}")  # 打印置信度
        print(f"   - 检测到 {len(scores)} 个候选区域")  # 打印候选区域数量
        print(f"   - 保存至: {save_path}")  # 打印保存路径
        print(f"{'='*80}\n")  # 打印分隔线

    def _visualize_multi_targets(self, text_prompt: str, image_index: Optional[int] = None):
        """执行多目标可视化（分割 "and" 并分别推理）"""
        # 选择图像
        if image_index is None:  # 如果未指定图像索引
            image_index = random.randint(0, len(self.image_files) - 1)  # 随机选择图像索引
        elif image_index >= len(self.image_files):  # 如果索引超出范围
            print(f"⚠️  图像索引 {image_index} 超出范围 (0-{len(self.image_files)-1})，使用随机图像")  # 打印警告
            image_index = random.randint(0, len(self.image_files) - 1)  # 随机选择图像索引

        image_path = self.image_files[image_index]  # 获取图像路径

        # 分割多个目标（兼容不同连接符/大小写）
        targets = self._split_multi_targets(text_prompt)  # 分割多目标文本

        print(f"\n{'='*80}")  # 打印分隔线
        print(f"🔍 多目标查询: {text_prompt}")  # 打印多目标查询文本
        print(f"📷 图像: {Path(image_path).name} (索引: {image_index})")  # 打印图像信息
        print(f"🎯 检测到 {len(targets)} 个目标: {', '.join(targets)}")  # 打印目标列表
        print(f"{'='*80}")  # 打印分隔线

        # 读取原图（用于后续可视化）
        image = cv2.imread(image_path)  # 使用OpenCV读取图像
        h, w = image.shape[:2]  # 获取图像高度和宽度

        # 为每个目标分别推理
        all_masks = []  # 初始化所有mask列表
        all_confidences = []  # 初始化所有置信度列表
        all_gt_masks = []  # 初始化所有GT mask列表

        # 定义不同的颜色（BGR格式）
        colors = [
            (0, 255, 0),      # 绿色
            (255, 0, 0),      # 蓝色
            (0, 0, 255),      # 红色
            (255, 255, 0),    # 青色
            (255, 0, 255),    # 品红
            (0, 255, 255),    # 黄色
        ]

        for i, target in enumerate(targets):  # 遍历每个目标
            print(f"\n⏳ 处理目标 {i+1}/{len(targets)}: {target}")  # 打印处理进度

            try:  # 尝试处理每个目标
                # 准备输入
                batch, pil_image = self._prepare_input(image_path, target)  # 准备模型输入

                # 推理
                with torch.no_grad():  # 禁用梯度计算
                    outputs = self.model.eval_seg(  # 调用模型的分割评估方法
                        input_ids=batch['input_ids'],  # 输入ID
                        attention_mask=batch['attention_mask'],  # 注意力mask
                        images=batch['images'].float(),  # 图像数据（转换为float）
                        seg_info=batch['seg_info'],  # 分割信息
                        token_refer_id=batch['token_refer_id'],  # 引用token ID
                        refer_embedding_indices=batch['refer_embedding_indices'],  # 引用embedding索引
                        labels=batch['labels']  # 标签
                    )

                # 提取预测掩码
                pred_masks = outputs[0]['instances'].pred_masks.cpu().numpy()  # 获取预测mask并转换为numpy数组
                scores = outputs[0]['instances'].scores.cpu().numpy()  # 获取置信度分数并转换为numpy数组

                if len(scores) == 0:  # 如果没有检测到任何目标
                    print(f"   ⚠️  未检测到目标")  # 打印警告
                    all_masks.append(None)  # 添加None到mask列表
                    all_confidences.append(0.0)  # 添加0.0到置信度列表
                    all_gt_masks.append(self._get_gt_mask(image_path, target, h, w) if self.args.show_gt else None)  # 添加GT mask（如果启用）
                    continue  # 继续下一个目标

                # 调整所有候选掩码到原图尺寸，用于后续多目标"去重"选择
                resized_masks = []  # 初始化调整大小后的mask列表
                for m in pred_masks:  # 遍历每个预测mask
                    resized_masks.append(  # 添加到列表
                        cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)  # 调整大小
                    )

                # 多目标场景下：避免不同 target 选到同一个区域（如果候选里存在其它可选区域）
                order = scores.argsort()[::-1]  # 按分数降序排序索引
                chosen_idx = int(order[0])  # 初始选择最高分的索引
                chosen_iou = 0.0  # 初始IoU值
                if all_masks and any(m is not None for m in all_masks):  # 如果已有mask且存在非None的mask
                    prev_union = None  # 初始化之前的并集
                    for pm in all_masks:  # 遍历已有mask
                        if pm is None:  # 如果mask为None
                            continue  # 跳过
                        prev_union = pm.astype(bool) if prev_union is None else np.logical_or(prev_union, pm.astype(bool))  # 计算并集
                    if prev_union is not None:  # 如果并集存在
                        for idx in order:  # 遍历排序后的索引
                            cand = resized_masks[int(idx)]  # 获取候选mask
                            iou = self._compute_iou(cand, prev_union.astype(np.uint8))  # 计算IoU
                            if iou <= float(self.args.multi_max_iou):  # 如果IoU小于等于阈值
                                chosen_idx = int(idx)  # 更新选择的索引
                                chosen_iou = float(iou)  # 更新IoU值
                                break  # 跳出循环
                        else:  # 如果循环正常结束（未找到低重叠的候选）
                            # 没找到低重叠的候选，只能退回最高分
                            chosen_iou = float(self._compute_iou(resized_masks[chosen_idx], prev_union.astype(np.uint8)))  # 计算最高分的IoU

                pred_mask_resized = resized_masks[chosen_idx]  # 获取选择的mask
                confidence = float(scores[chosen_idx])  # 获取置信度
                if chosen_iou > float(self.args.multi_max_iou):  # 如果IoU超过阈值
                    print(f"   ⚠️  与已选mask重叠较大 (IoU={chosen_iou:.3f})，模型可能未区分该目标")  # 打印警告

                all_masks.append(pred_mask_resized)  # 添加mask到列表
                all_confidences.append(confidence)  # 添加置信度到列表
                all_gt_masks.append(self._get_gt_mask(image_path, target, h, w) if self.args.show_gt else None)  # 添加GT mask（如果启用）

                print(f"   ✅ 检测成功 (置信度: {confidence:.3f})")  # 打印成功信息

            except Exception as e:  # 如果出现异常
                print(f"   ❌ 推理失败: {str(e)}")  # 打印错误信息
                all_masks.append(None)  # 添加None到mask列表
                all_confidences.append(0.0)  # 添加0.0到置信度列表
                all_gt_masks.append(self._get_gt_mask(image_path, target, h, w) if self.args.show_gt else None)  # 添加GT mask（如果启用）

        # 生成多目标可视化
        print(f"\n🎨 生成多目标可视化...")  # 打印提示信息

        # 1. 原图
        original = image.copy()  # 复制原图
        original = self._add_text(original, "Original Image", (10, 30))  # 添加文本标签

        # 2. 单独分割结果（每个目标一列）
        individual_results = []  # 初始化单独结果列表
        for i, (target, mask, conf) in enumerate(zip(targets, all_masks, all_confidences)):  # 遍历每个目标
            if mask is not None:  # 如果mask存在
                color = colors[i % len(colors)]  # 获取颜色
                result = self._overlay_mask(image.copy(), mask, alpha=0.55, color=color)  # 叠加mask
                result = self._draw_mask_contour(result, mask, color=color, thickness=2)  # 绘制轮廓
                result = self._add_text(result, f"{target} (Conf: {conf:.3f})", (10, 30))  # 添加文本标签
            else:  # 否则
                result = image.copy()  # 复制原图
                result = self._add_text(result, f"{target} (Not Found)", (10, 30))  # 添加未找到文本
            individual_results.append(result)  # 添加到结果列表

        # 3. 合并分割结果（所有目标叠加在一起）
        combined = image.copy()  # 复制原图
        legend_y = 30  # 图例Y坐标
        for i, (target, mask, conf) in enumerate(zip(targets, all_masks, all_confidences)):  # 遍历每个目标
            if mask is not None:  # 如果mask存在
                color = colors[i % len(colors)]  # 获取颜色
                # 多目标叠加时提高 alpha，并额外绘制轮廓，保证每个目标在同一张图里更"显眼"。
                combined = self._overlay_mask(combined, mask, alpha=0.65, color=color)  # 叠加mask
                combined = self._draw_mask_contour(combined, mask, color=color, thickness=3)  # 绘制轮廓
                # 添加图例
                color_name = ['Green', 'Blue', 'Red', 'Cyan', 'Magenta', 'Yellow'][i % len(colors)]  # 获取颜色名称
                combined = self._add_text(combined, f"{color_name}: {target} ({conf:.3f})",  # 添加图例文本
                                        (10, legend_y), font_scale=0.7)  # 设置位置和字体大小
                legend_y += 35  # 更新图例Y坐标

        # 3b. 合并 GT 标签（如果可用）
        combined_gt = None  # 初始化合并GT
        if self.args.show_gt and any(m is not None for m in all_gt_masks):  # 如果启用GT显示且存在GT mask
            combined_gt = image.copy()  # 复制原图
            legend_y = 30  # 图例Y坐标
            for i, (target, gt_mask) in enumerate(zip(targets, all_gt_masks)):  # 遍历每个目标
                if gt_mask is None:  # 如果GT mask不存在
                    continue  # 跳过
                color = colors[i % len(colors)]  # 获取颜色
                combined_gt = self._overlay_mask(combined_gt, gt_mask, alpha=0.65, color=color)  # 叠加GT mask
                combined_gt = self._draw_mask_contour(combined_gt, gt_mask, color=color, thickness=3)  # 绘制轮廓
                color_name = ['Green', 'Blue', 'Red', 'Cyan', 'Magenta', 'Yellow'][i % len(colors)]  # 获取颜色名称
                combined_gt = self._add_text(combined_gt, f"{color_name}: {target}",  # 添加图例文本
                                             (10, legend_y), font_scale=0.7)  # 设置位置和字体大小
                legend_y += 35  # 更新图例Y坐标

        # 4. 拼接所有结果
        # 第一行：原图 + 各个单独结果
        top_row = [original] + individual_results  # 构造第一行
        # 第二行：合并结果（居中，占据相同宽度）
        combined_resized = combined  # 合并结果（未调整大小）

        # 横向拼接第一行
        first_row = np.hstack(top_row)  # 横向拼接第一行

        # 如果有多个目标，第二行显示合并结果
        if len(targets) > 1:  # 如果目标数量大于1
            # 不做拉伸 resize（会稀释颜色/导致 mask 不明显）；改为在画布上居中 padding。
            target_width = first_row.shape[1]  # 获取目标宽度
            if target_width <= w:  # 如果目标宽度小于等于原图宽度
                combined_wide = combined_resized  # 直接使用合并结果
            else:  # 否则
                combined_wide = np.zeros((h, target_width, 3), dtype=combined_resized.dtype)  # 创建画布
                left = (target_width - w) // 2  # 计算左边距
                combined_wide[:, left:left + w] = combined_resized  # 将合并结果居中放置
            combined_wide = self._add_text(combined_wide, "Combined Result (All Targets)",  # 添加文本标签
                                          (10, h-50), font_scale=1.0, color=(255, 255, 0))  # 设置位置和样式

            rows = [first_row, combined_wide]  # 初始化行列表
            if combined_gt is not None:  # 如果合并GT存在
                if target_width <= w:  # 如果目标宽度小于等于原图宽度
                    gt_wide = combined_gt  # 直接使用合并GT
                else:  # 否则
                    gt_wide = np.zeros((h, target_width, 3), dtype=combined_gt.dtype)  # 创建画布
                    left = (target_width - w) // 2  # 计算左边距
                    gt_wide[:, left:left + w] = combined_gt  # 将合并GT居中放置
                gt_wide = self._add_text(gt_wide, "Ground Truth (All Targets)",  # 添加文本标签
                                         (10, h-50), font_scale=1.0, color=(255, 255, 0))  # 设置位置和样式
                rows.append(gt_wide)  # 添加到行列表

            # 纵向拼接
            comparison = np.vstack(rows)  # 纵向拼接所有行
        else:  # 否则（只有一个目标）
            comparison = first_row  # 直接使用第一行

        # 添加查询文本
        text = f"Multi-Target Query: {text_prompt}"  # 构造查询文本
        comparison = self._add_text(comparison, text, (10, comparison.shape[0]-20),  # 添加查询文本
                                   font_scale=0.9, color=(255, 255, 0))  # 设置位置和样式

        # 保存
        self.result_counter += 1  # 增加结果计数器
        safe_prompt = "".join(c if c.isalnum() or c == '_' else "_" for c in text_prompt[:40])  # 生成安全的文件名
        save_path = self.output_dir / f"interactive_{self.result_counter:04d}_MULTI_{safe_prompt}.jpg"  # 构造保存路径
        cv2.imwrite(str(save_path), comparison)  # 保存图像

        print(f"\n✅ 多目标可视化完成！")  # 打印完成信息
        print(f"   - 总目标数: {len(targets)}")  # 打印总目标数
        print(f"   - 成功检测: {sum(1 for m in all_masks if m is not None)}/{len(targets)}")  # 打印成功检测数
        valid_confidences = [c for c in all_confidences if c > 0]  # 获取有效置信度列表
        avg_confidence = float(np.mean(valid_confidences)) if valid_confidences else 0.0  # 计算平均置信度
        print(f"   - 平均置信度: {avg_confidence:.3f}")  # 打印平均置信度
        print(f"   - 保存至: {save_path}")  # 打印保存路径
        print(f"{'='*80}\n")  # 打印分隔线

    def run(self):
        """运行交互式循环"""
        print("\n" + "🎮 " + "="*76)  # 打印标题分隔线
        print("欢迎使用 PSALM Teeth 交互式可视化工具！")  # 打印欢迎信息
        print("="*80)  # 打印分隔线
        print("\n📝 使用说明:")  # 打印使用说明标题
        print("  1️⃣  输入文本提示词，例如:")  # 打印说明1
        print("      - 单目标: tooth13, upper right canine, 21, UR canine")  # 打印单目标示例
        print("      - 多目标: tooth41 and tooth43, 13 and 16 and 21")  # 打印多目标示例
        print("  2️⃣  按回车使用随机图像，或输入 'img:N' 指定图像索引")  # 打印说明2
        print("  3️⃣  输入 'list' 查看所有可用图像")  # 打印说明3
        print("  4️⃣  输入 'quit' 或 'exit' 退出程序")  # 打印说明4
        print("\n💡 提示:")  # 打印提示标题
        print("  - 使用 'and' 连接多个目标可同时分割多颗牙齿")  # 打印提示1
        print("  - 多目标查询会分别推理并用不同颜色显示")  # 打印提示2
        print("="*80 + "\n")  # 打印分隔线

        while True:  # 无限循环
            try:  # 尝试执行
                # 获取用户输入
                user_input = input("🦷 请输入文本提示 (或 'quit' 退出): ").strip()  # 获取用户输入并去除首尾空格

                if not user_input:  # 如果输入为空
                    print("⚠️  请输入有效的文本提示\n")  # 打印警告
                    continue  # 继续循环

                # 检查退出命令
                if user_input.lower() in ['quit', 'exit', 'q']:  # 如果是退出命令
                    print("\n👋 感谢使用！再见！")  # 打印告别信息
                    print(f"📊 总共生成了 {self.result_counter} 个可视化结果")  # 打印结果统计
                    print(f"📁 结果保存在: {self.output_dir}\n")  # 打印保存路径
                    break  # 跳出循环

                # 检查列表命令
                if user_input.lower() == 'list':  # 如果是列表命令
                    print(f"\n📋 可用图像列表 (共 {len(self.image_files)} 张):")  # 打印列表标题
                    for i, img_path in enumerate(self.image_files[:20]):  # 遍历前20张图像
                        print(f"   [{i:3d}] {Path(img_path).name}")  # 打印图像索引和名称
                    if len(self.image_files) > 20:  # 如果图像数量超过20
                        print(f"   ... 还有 {len(self.image_files) - 20} 张图像")  # 打印剩余数量
                    print()  # 打印空行
                    continue  # 继续循环

                # 检查是否指定图像索引
                image_index = None  # 初始化图像索引
                if user_input.lower().startswith('img:'):  # 如果输入以'img:'开头
                    try:  # 尝试解析
                        parts = user_input.split(':', 1)  # 按冒号分割
                        if len(parts) == 2:  # 如果分割成两部分
                            image_index = int(parts[1].strip())  # 解析图像索引
                            print(f"将使用随机图像...")  # 打印提示（这里似乎有bug，应该是"将使用指定图像"）
                            user_input = input("请输入文本提示: ").strip()  # 再次获取用户输入
                            if not user_input:  # 如果输入为空
                                print("请输入有效的文本提示\n")  # 打印警告
                                continue  # 继续循环
                    except ValueError:  # 如果解析失败
                        print("无效的图像索引格式，将使用随机图像")  # 打印警告

                # 执行可视化
                self.visualize(user_input, image_index)  # 调用可视化方法

            except KeyboardInterrupt:  # 如果用户按下Ctrl+C
                print("\n\n 检测到中断信号，退出程序...")  # 打印中断信息
                print(f"总共生成了 {self.result_counter} 个可视化结果")  # 打印结果统计
                print(f"结果保存在: {self.output_dir}\n")  # 打印保存路径
                break  # 跳出循环
            except Exception as e:  # 如果出现其他异常
                print(f"发生错误: {str(e)}")  # 打印错误信息
                import traceback  # 导入traceback模块
                traceback.print_exc()  # 打印完整堆栈跟踪
                print()  # 打印空行


def main():
    """主函数"""
    parser = transformers.HfArgumentParser(InteractiveVisArgs)  # 创建参数解析器
    args = parser.parse_args_into_dataclasses()[0]  # 解析命令行参数

    # 创建并运行可视化器
    visualizer = InteractiveVisualizer(args)  # 创建可视化器实例
    visualizer.run()  # 运行交互式循环


if __name__ == "__main__":  # 如果作为主程序运行
    main()  # 调用主函数
