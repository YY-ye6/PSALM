#!/usr/bin/env python3
"""
PSALM Teeth 交互式可视化工具
功能：通过控制台输入文本提示，实时生成牙齿分割结果并可视化
使用方法: python vis/interactive_visualize.py --checkpoint ./checkpoint/PSALM_teeth_referring/checkpoint-5000
"""

import cv2
import numpy as np
import torch
import json
import os
import random
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List, Dict
import transformers
from PIL import Image

from psalm.model.builder import load_pretrained_model
from psalm.utils import disable_torch_init
from psalm import conversation as conversation_lib
from psalm.constants import (
    IGNORE_INDEX, IMAGE_TOKEN_INDEX, SEG_TOKEN_INDEX,
    CLS_TOKEN_INDEX, REGION_TOKEN_INDEX, REFER_TOKEN_INDEX
)


@dataclass
class InteractiveVisArgs:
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
    mask_config: str = field(
        default="./psalm/mask_config/maskformer2_swin_base_384_bs16_50ep.yaml",
        metadata={"help": "掩码解码器配置"}
    )
    output_dir: str = field(
        default="./vis/output/teeth",
        metadata={"help": "输出目录"}
    )
    version: str = field(default="llava_phi")
    seg_task: str = field(default="referring")
    model_map_name: str = field(default="psalm")


class InteractiveVisualizer:
    """交互式可视化器"""

    def __init__(self, args):
        self.args = args
        self.output_dir = Path(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.result_counter = 0

        # 加载模型
        print("\n" + "="*80)
        print("🦷 PSALM Teeth 交互式可视化工具")
        print("="*80)
        print(f"📦 Checkpoint: {args.checkpoint}")
        print(f"📁 输出目录: {args.output_dir}")
        print("="*80 + "\n")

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

        # 加载图像列表
        self.image_files = self._load_image_list()
        print(f"📸 找到 {len(self.image_files)} 张牙齿X光图像\n")

    def _load_image_list(self) -> List[str]:
        """加载图像文件列表"""
        image_folder = Path(self.args.image_folder)
        extensions = ['.jpg', '.jpeg', '.png']
        image_files = []
        for ext in extensions:
            image_files.extend(list(image_folder.glob(f'*{ext}')))
            image_files.extend(list(image_folder.glob(f'*{ext.upper()}')))
        return sorted([str(f) for f in image_files])

    def _prepare_input(self, image_path: str, text_prompt: str):
        """准备模型输入"""
        # 加载图像
        image = Image.open(image_path).convert('RGB')

        # 保存原始尺寸
        original_height = image.height
        original_width = image.width

        # 构建 data_dict（类似 RefCOCO_dataset）
        data_dict = {
            'file_name': image_path,
            'height': original_height,
            'width': original_width,
            'image_id': 0,
        }

        # 使用正确的图像处理器（处理可能是字典的情况）
        if isinstance(self.image_processor, dict):
            processor = self.image_processor['instance']
        else:
            processor = self.image_processor

        # 预处理图像数据（与 RefCOCO_dataset 保持一致，使用 mask_format）
        data_dict = processor.preprocess(data_dict, mask_format='bitmask')

        # 构建对话（使用 <refer> 标记）
        conv = conversation_lib.default_conversation.copy()
        conv.messages = []

        # 构建引用表达式 prompt（与 RefCOCO_dataset 保持一致）
        prefix_inst = 'This is an image <image>, Please doing Referring Segmentation according to the following instruction:'
        sources = [[
            {'from': 'human', 'value': prefix_inst + '\n<refer>'},
            {'from': 'gpt', 'value': '\nSure, the segmentation result is <seg>'}
        ]]

        # 预处理对话文本（使用自定义的 tokenizer_special_tokens 方法）
        text_dict = self._preprocess_llama2(sources, self.tokenizer)
        input_ids = text_dict['input_ids'][0]
        labels = text_dict['labels'][0]

        # 预处理引用指令
        token_refer_id = self._preprocess_referring_instruction(text_prompt)

        # 标记引用 embedding 位置
        refer_embedding_indices = torch.zeros_like(input_ids)
        refer_embedding_indices[input_ids == REFER_TOKEN_INDEX] = 1

        # 准备批次
        # 如果 padding_mask 不存在，创建一个全 False 的 mask（表示没有 padding）
        padding_mask = data_dict.get('padding_mask')
        if padding_mask is None:
            # 创建一个与处理后的图像大小相同的全 False mask
            # 处理后的图像尺寸在 data_dict['image'] 中
            import numpy as np
            if 'image' in data_dict and hasattr(data_dict['image'], 'shape'):
                # 图像是 [C, H, W] 格式
                _, proc_h, proc_w = data_dict['image'].shape
                padding_mask = np.zeros((proc_h, proc_w), dtype=bool)
            else:
                # 回退到原始图像大小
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
        """预处理引用指令（与 RefCOCO_dataset 保持一致）"""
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
        """处理特殊 token（与 RefCOCO_dataset 保持一致）"""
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
        """使用 LLaMA2 格式预处理对话（简化版）"""
        conv = conversation_lib.default_conversation.copy()
        roles = {"human": conv.roles[0], "gpt": conv.roles[1]}

        # 应用 prompt 模板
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

        # Tokenize 对话文本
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

    def _overlay_mask(self, image, mask, alpha=0.5, color=(0, 255, 0)):
        """在图像上叠加半透明掩码"""
        overlay = image.copy()
        mask_bool = mask.astype(bool)
        overlay[mask_bool] = color
        return cv2.addWeighted(image, 1-alpha, overlay, alpha, 0)

    def _add_text(self, image, text, position=(10, 30), font_scale=0.8, color=(255, 255, 255)):
        """添加带黑色背景的文本"""
        # 处理多行文本
        lines = []
        max_width = image.shape[1] - 20
        words = text.split()
        current_line = []

        for word in words:
            test_line = ' '.join(current_line + [word])
            text_size = cv2.getTextSize(test_line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)[0]
            if text_size[0] <= max_width:
                current_line.append(word)
            else:
                if current_line:
                    lines.append(' '.join(current_line))
                current_line = [word]
        if current_line:
            lines.append(' '.join(current_line))

        # 绘制每一行
        y_offset = position[1]
        for line in lines:
            text_size = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)[0]
            cv2.rectangle(image,
                         (position[0]-5, y_offset-text_size[1]-5),
                         (position[0]+text_size[0]+5, y_offset+5),
                         (0, 0, 0), -1)
            cv2.putText(image, line, (position[0], y_offset), cv2.FONT_HERSHEY_SIMPLEX,
                       font_scale, color, 2, cv2.LINE_AA)
            y_offset += text_size[1] + 10

        return image

    def visualize(self, text_prompt: str, image_index: Optional[int] = None):
        """执行可视化"""
        # 选择图像
        if image_index is None:
            image_index = random.randint(0, len(self.image_files) - 1)
        elif image_index >= len(self.image_files):
            print(f"⚠️  图像索引 {image_index} 超出范围 (0-{len(self.image_files)-1})，使用随机图像")
            image_index = random.randint(0, len(self.image_files) - 1)

        image_path = self.image_files[image_index]
        print(f"\n{'='*80}")
        print(f"🔍 查询: {text_prompt}")
        print(f"📷 图像: {Path(image_path).name} (索引: {image_index})")
        print(f"{'='*80}")

        # 准备输入
        print("⏳ 准备输入数据...")
        batch, pil_image = self._prepare_input(image_path, text_prompt)

        # 推理
        print("🚀 运行模型推理...")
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

        # 读取原图
        image = cv2.imread(image_path)
        h, w = image.shape[:2]

        # 提取预测掩码
        pred_masks = outputs[0]['instances'].pred_masks.cpu().numpy()
        scores = outputs[0]['instances'].scores.cpu().numpy()

        if len(scores) == 0:
            print("⚠️  模型未检测到任何目标")
            return

        best_idx = np.argmax(scores)
        pred_mask = pred_masks[best_idx]
        confidence = scores[best_idx]

        # 调整掩码大小
        pred_mask_resized = cv2.resize(pred_mask.astype(np.uint8), (w, h),
                                      interpolation=cv2.INTER_NEAREST)

        # 生成可视化
        # 1. 原图
        original = image.copy()
        original = self._add_text(original, "Original Image", (10, 30))

        # 2. 预测结果（绿色）
        pred_vis = self._overlay_mask(image.copy(), pred_mask_resized, alpha=0.5, color=(0, 255, 0))
        pred_vis = self._add_text(pred_vis, f"Prediction (Conf: {confidence:.3f})", (10, 30))

        # 3. 横向拼接
        comparison = np.hstack([original, pred_vis])

        # 添加查询文本
        text = f"Query: {text_prompt}"
        comparison = self._add_text(comparison, text, (10, h-20), font_scale=0.9, color=(255, 255, 0))

        # 保存
        self.result_counter += 1
        # 使用安全的文件名
        safe_prompt = "".join(c if c.isalnum() else "_" for c in text_prompt[:30])
        save_path = self.output_dir / f"interactive_{self.result_counter:04d}_{safe_prompt}.jpg"
        cv2.imwrite(str(save_path), comparison)

        print(f"✅ 推理完成！")
        print(f"   - 置信度: {confidence:.3f}")
        print(f"   - 检测到 {len(scores)} 个候选区域")
        print(f"   - 保存至: {save_path}")
        print(f"{'='*80}\n")

    def run(self):
        """运行交互式循环"""
        print("\n" + "🎮 " + "="*76)
        print("欢迎使用 PSALM Teeth 交互式可视化工具！")
        print("="*80)
        print("\n📝 使用说明:")
        print("  1️⃣  输入文本提示词，例如: tooth13, upper right canine, 21, UR canine")
        print("  2️⃣  按回车使用随机图像，或输入 'img:N' 指定图像索引")
        print("  3️⃣  输入 'list' 查看所有可用图像")
        print("  4️⃣  输入 'quit' 或 'exit' 退出程序")
        print("="*80 + "\n")

        while True:
            try:
                # 获取用户输入
                user_input = input("🦷 请输入文本提示 (或 'quit' 退出): ").strip()

                if not user_input:
                    print("⚠️  请输入有效的文本提示\n")
                    continue

                # 检查退出命令
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("\n👋 感谢使用！再见！")
                    print(f"📊 总共生成了 {self.result_counter} 个可视化结果")
                    print(f"📁 结果保存在: {self.output_dir}\n")
                    break

                # 检查列表命令
                if user_input.lower() == 'list':
                    print(f"\n📋 可用图像列表 (共 {len(self.image_files)} 张):")
                    for i, img_path in enumerate(self.image_files[:20]):  # 只显示前20张
                        print(f"   [{i:3d}] {Path(img_path).name}")
                    if len(self.image_files) > 20:
                        print(f"   ... 还有 {len(self.image_files) - 20} 张图像")
                    print()
                    continue

                # 检查是否指定图像索引
                image_index = None
                if user_input.lower().startswith('img:'):
                    try:
                        parts = user_input.split(':', 1)
                        if len(parts) == 2:
                            image_index = int(parts[1].strip())
                            print(f"ℹ️  将使用随机图像...")
                            user_input = input("🦷 请输入文本提示: ").strip()
                            if not user_input:
                                print("⚠️  请输入有效的文本提示\n")
                                continue
                    except ValueError:
                        print("⚠️  无效的图像索引格式，将使用随机图像")

                # 执行可视化
                self.visualize(user_input, image_index)

            except KeyboardInterrupt:
                print("\n\n👋 检测到中断信号，退出程序...")
                print(f"📊 总共生成了 {self.result_counter} 个可视化结果")
                print(f"📁 结果保存在: {self.output_dir}\n")
                break
            except Exception as e:
                print(f"❌ 发生错误: {str(e)}")
                import traceback
                traceback.print_exc()
                print()


def main():
    parser = transformers.HfArgumentParser(InteractiveVisArgs)
    args = parser.parse_args_into_dataclasses()[0]

    # 创建并运行可视化器
    visualizer = InteractiveVisualizer(args)
    visualizer.run()


if __name__ == "__main__":
    main()
