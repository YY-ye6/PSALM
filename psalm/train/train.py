# Adopted from https://github.com/lm-sys/FastChat. Below is the original copyright:
# Adopted from tatsu-lab@stanford_alpaca. Below is the original copyright:
#    Copyright 2023 Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.
# ↑ 版权与许可证声明。告知该文件基于 Apache-2.0 许可，允许使用与修改，但需保留声明。

from psalm.train.train_datasets import *  # 导入 PSALM 训练数据集相关的所有公开对象（类/函数/常量等）

from psalm.mask_config.config import Config  # 导入自定义 Config 类，用于读取/合并掩码模型（Mask2Former等）配置
from fvcore.common.config import CfgNode     # 导入 fvcore 的配置节点，支持 from YAML 读取、合并、层级访问

import warnings  # Python 标准库：控制与过滤警告
warnings.filterwarnings('ignore')  # 关闭/忽略运行时警告，避免训练日志被警告信息淹没

local_rank = None  # 全局变量：记录当前进程的本地 rank（分布式训练时用）

def print_trainable_parm(model,prefix):
    # 遍历模型的所有子模块，打印可训练（requires_grad=True）的模块名，调试/确认冻结参数是否生效
    for name, module in model.named_modules():
        print_flag = False  # 标志位：只打印一次模块名
        for p in module.parameters():
            if p.requires_grad == True:  # 若该模块内存在需要梯度的参数
                print(f'{prefix}:  {name}')  # 打印带前缀的模块名
                print_flag = True
                break  # 跳出参数循环，避免重复打印同一模块

def get_mask_config(config='./psalm/mask_config/maskformer2_swin_base_384_bs16_50ep.yaml'):
    # 读取掩码解码器（如 Mask2Former）的 YAML 配置，并与 base 配置合并后返回统一的 Config 对象
    cfg_coco = Config.fromfile(config)  # 使用自定义 Config 解析 YAML -> 对象
    cfg_base = CfgNode.load_yaml_with_base(config, allow_unsafe=True)  # 用 fvcore 读取，支持基类引用
    cfg_base.update(cfg_coco.__dict__.items())  # 将自定义 Config 的字段覆盖进 fvcore 的配置节点
    cfg = cfg_base
    cfg = Config(cfg)  # 再包装回自定义 Config，便于统一访问/下游模块兼容
    return cfg

def print_dtype(model,prefix,dtype):
    # 检查并打印不符合期望 dtype 的参数（定位混合精度/量化不一致问题）
    for name,p in model.named_parameters():
        if p.dtype != dtype:
            print(f'{prefix}: {name}')  # 打印参数名
            print(p.dtype)             # 打印该参数实际 dtype

def rank0_print(*args):
    # 仅在 local_rank==0 时打印（分布式时避免多进程重复输出）
    if local_rank == 0:
        print(*args)

from dataclasses import dataclass, field  # dataclass 用于参数容器
from typing import Optional, Sequence, Dict  # 类型注解
import os, pathlib, logging  # 常用库：路径与日志
import torch  # PyTorch
import transformers  # Hugging Face Transformers 工具链
from psalm.model.language_model.llava_phi import PSALM  # 导入 PSALM 主模型类
from psalm.train.llava_trainer import LLaVATrainer  # 自定义 Trainer，兼容多模态与 RLHF 风格训练
from psalm import conversation as conversation_lib  # 对话模板（如 vicuna 格式）
from psalm.constants import IGNORE_INDEX  # 训练时忽略标签用的索引（常设为 -100 等）
# ↑ 以上导入确保下文函数可用（原文件中没显式给出，若你工程中路径不同，请按实际修正）

@dataclass
class ModelArguments:
    # 模型相关的命令行/配置参数（由 HfArgumentParser 解析）
    model_name_or_path: Optional[str] = field(default="facebook/opt-125m")  # 文本基座模型路径或 HF 名称
    version: Optional[str] = field(default="v0")  # 对话模板版本（映射到 conversation_lib）
    freeze_backbone: bool = field(default=False)  # 是否冻结 LLM 主干
    train_backbone: bool = field(default=False)   # 是否训练视觉主干（如 ViT/Swin）
    tune_mm_mlp_adapter: bool = field(default=False)  # 是否仅训练多模态投影头（Adapter）
    vision_tower: Optional[str] = field(default=None) # 视觉骨干或权重路径（Swin/ViT/Mask2Former等）
    mm_vision_select_layer: Optional[int] = field(default=-1)  # 取视觉特征的层（-1 为最后一层）
    pretrain_mm_mlp_adapter: Optional[str] = field(default=None)  # 预训练好的多模态投影头权重
    mm_use_im_start_end: bool = field(default=False)  # 是否在文本中使用图像起止 special token
    mm_use_im_patch_token: bool = field(default=True) # 是否使用图像 patch token（如 LLaVA 方式）
    mm_vision_select_feature: Optional[str] = field(default="patch")  # 视觉特征类型（patch/global等）
    with_norm: bool = field(default=True)         # 投影/融合是否带 Norm
    with_layernorm: bool = field(default=False)   # 是否使用 LayerNorm（与 with_norm 可分场景）
    skip_init_vision: bool = field(default=False) # 是否跳过视觉模块的初始化
    with_sam: bool = field(default=False)         # 是否集成 SAM（可选）
    with_swin: bool = field(default=False)        # 是否使用 Swin 作为骨干
    with_teacher: bool = field(default=False)     # 是否启用教师模型（蒸馏）
    swin_type: Optional[str] = field(default="base")        # Swin 规格（tiny/small/base/large）
    projector_outdim: Optional[int] = field(default=2048)   # 多模态投影头输出维度
    mm_projector_type: Optional[str] = field(default="swin_conv")  # 投影头类型
    model_version: Optional[str] = field(default="v1")      # 自定义模型版本号
    load_mask2former: bool = field(default=True)            # 是否加载 Mask2Former 解码器权重
    seg_task: Optional[str] = field(default="panoptic")     # 分割任务类型（panoptic/instance/semantic）
    mask_config: Optional[str] = field(default="./psalm/mask_config/maskformer2_swin_base_384_bs16_50ep.yaml")  # 掩码配置文件
    dino_path: Optional[str] = field(default=None)          # 可选 DINO 权重路径（若用于特征抽取）

@dataclass
class DataArguments:
    # 数据与数据增强/混合策略相关参数
    data_path: str = field(default=None,
                           metadata={"help": "Path to the training data."})  # 未直接使用，保留通用接口
    lazy_preprocess: bool = False           # 是否延迟预处理（节省内存/加速启动）
    is_multimodal: bool = False             # 标记是否为多模态数据（图文）
    image_folder: Optional[str] = field(default=None)  # 统一图像根目录（部分数据集使用）
    refcoco_image_folder: Optional[str] = "/path/to/refer_seg/images/mscoco/images/train2014"  # RefCOCO 图像目录
    refcoco_categories_json: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Optional COCO-format json containing `categories` for RefCOCO-style datasets. "
                "If provided (e.g. teeth_coco/annotations/train.json), the loader will build "
                "category-id mapping from it instead of using the hard-coded COCO80 ids."
            )
        },
    )
    image_first: bool = field(default=True)  # 构造样本时是否图像在前（影响拼接策略）
    seg_last: bool = field(default=True)     # 多任务时是否把分割任务放在批次切换的末尾
    instruction_version: str = 'v1'          # 指令数据版本
    image_aspect_ratio: str = 'square'       # 训练时对图像长宽比的处理策略（square/pad/crop）
    image_grid_pinpoints: Optional[str] = field(default=None)  # 图像网格化切点（高分辨率折中）
    json_path: str = '/path/to/instruction_segmentation_train.json'  # 指令分割数据 json（语义与掩码）
    instance_json_path: str = '/path/to/instruction_segmentation_train.json'  # 实例分割 json（若区分）
    lvis_json_path: str = '/path/to/lvis_instance_train.json'  # LVIS 实例分割
    lvis_categories_path: str = '/path/to/lvis_instance_categories.json'  # LVIS 类别列表
    region_json_path: str = '/path/to/visual_prompt_segmentation_train.json'  # 交互/区域提示分割
    panoptic_json_path: str = "/path/to/coco"   # COCO 全景分割根目录（含 panoptic/annotations）
    ref_coco_path: str = '/path/to/refcoco/refcoco_train.json'     # RefCOCO 训练集
    ref_coco_plus_path: str = '/path/to/refcoco+/refcoco+_train.json'  # RefCOCO+ 训练集
    ref_coco_g_path: str = '/path/to/refcocog/refcocog_train.json' # RefCOCOg 训练集
    mmconv_path: str = '/path/to/llava_1_5'     # LLaVA 指令多模态数据根目录
    data_ratio: str = '1||1||1||1'              # 四类数据集的混合比例（字符串，后续按 || 切分并转 int）
    fix_dataset_len: int = 0                    # 固定数据长度（>0 时用于迭代长度裁剪/重复）
    segmentation: bool = True                   # 是否包含分割任务（影响数据构造）

@dataclass
class TrainingArguments(transformers.TrainingArguments):
    # 训练相关参数，继承 HF 的 TrainingArguments 并扩展
    cache_dir: Optional[str] = field(default=None)      # HF 缓存目录
    optim: str = field(default="adamw_torch")           # 优化器类型
    remove_unused_columns: bool = field(default=False)  # 不自动删 dataset 中未用列（自定义 collator 需要保留）
    freeze_mm_mlp_adapter: bool = field(default=False)  # 是否冻结多模态投影头
    mpt_attn_impl: Optional[str] = field(default="triton")  # 注意力实现（如 triton），部分模型会用
    model_max_length: int = field(
        default=512,
        metadata={
            "help":
                "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )  # 文本最大长度（右填充/截断）
    double_quant: bool = field(
        default=True,
        metadata={"help": "Compress the quantization statistics through double quantization."}
    )  # 量化相关（bnb/qlora 等场景）
    quant_type: str = field(
        default="nf4",
        metadata={"help": "Quantization data type to use. Should be one of `fp4` or `nf4`."}
    )  # 量化类型
    bits: int = field(
        default=16,
        metadata={"help": "How many bits to use."}
    )  # 训练/推理精度位宽（16/8/4 等；与 fp16/bf16 配置相关）
    lora_enable: bool = False       # 是否启用 LoRA
    lora_r: int = 64                # LoRA rank
    lora_alpha: int = 16            # LoRA scaling
    lora_dropout: float = 0.05      # LoRA dropout
    lora_weight_path: str = ""      # 载入已有 LoRA 权重路径
    lora_bias: str = "none"         # LoRA bias 策略（none/all/lora_only）
    dataloader_drop_last: bool = True  # DataLoader 最后一个不足批是否丢弃（对 DP/DS 有帮助）
    ref_consistency_weight: float = field(default=0.05)   # Ref一致性损失权重 λ
    ref_consistency_momentum: float = field(default=0.9)  # 原型EMA动量
    ref_consistency_warmup_steps: int = field(default=1000)  # 一致性损失线性warmup步数

def maybe_zero_3(param, ignore_status=False, name=None):
    # 在 DeepSpeed ZeRO-3 下安全提取参数到 CPU（用于保存/聚合 state_dict）
    from deepspeed import zero
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
    if hasattr(param, "ds_id"):  # 若参数被 ZeRO 分片管理
        if param.ds_status == ZeroParamStatus.NOT_AVAILABLE:
            if not ignore_status:
                logging.warning(f"{name}: param.ds_status != ZeroParamStatus.NOT_AVAILABLE: {param.ds_status}")
        with zero.GatheredParameters([param]):  # 临时聚合该参数的所有分片
            param = param.data.detach().cpu().clone()  # 拷贝到 CPU，避免后续修改影响原参数
    else:
        param = param.detach().cpu().clone()  # 非 ZeRO 情况直接拷贝到 CPU
    return param

# Borrowed from peft.utils.get_peft_model_state_dict
def get_peft_state_maybe_zero_3(named_params, bias):
    # 从命名参数中过滤出 LoRA（以及可选 bias）相关权重，并在 ZeRO-3 下安全取出
    if bias == "none":
        to_return = {k: t for k, t in named_params if "lora_" in k}
    elif bias == "all":
        to_return = {k: t for k, t in named_params if "lora_" in k or "bias" in k}
    elif bias == "lora_only":
        to_return = {}
        maybe_lora_bias = {}
        lora_bias_names = set()
        for k, t in named_params:
            if "lora_" in k:
                to_return[k] = t
                bias_name = k.split("lora_")[0] + "bias"  # 推断对应的 bias 参数名
                lora_bias_names.add(bias_name)
            elif "bias" in k:
                maybe_lora_bias[k] = t
        for k, t in maybe_lora_bias:
            if bias_name in lora_bias_names:
                to_return[bias_name] = t
    else:
        raise NotImplementedError  # 未支持的 bias 选项
    to_return = {k: maybe_zero_3(v, name=k) for k, v in to_return.items()}  # 统一搬到 CPU
    return to_return

def get_peft_state_non_lora_maybe_zero_3(named_params, require_grad_only=True):
    # 获取非 LoRA 参数（例如部分微调权重），可选仅返回 requires_grad=True 的
    to_return = {k: t for k, t in named_params if "lora_" not in k}
    if require_grad_only:
        to_return = {k: t for k, t in to_return.items() if t.requires_grad}
    to_return = {k: maybe_zero_3(v, ignore_status=True).cpu() for k, v in to_return.items()}  # 全搬 CPU
    return to_return

def get_mm_adapter_state_maybe_zero_3(named_params, keys_to_match):
    # 获取多模态 adapter 中 key 名包含任意 keys_to_match 的参数（如 'mm_projector'）
    to_return = {k: t for k, t in named_params if any(key_match in k for key_match in keys_to_match)}
    to_return = {k: maybe_zero_3(v, ignore_status=True).cpu() for k, v in to_return.items()}
    return to_return

def find_all_linear_names(model):
    # 返回模型中所有 torch.nn.Linear 模块的末级名字集合（用于 LoRA 指定模块）
    cls = torch.nn.Linear
    lora_module_names = set()
    for name, module in model.named_modules():
        if isinstance(module, cls):
            names = name.split('.')
            lora_module_names.add(names[0] if len(names) == 1 else names[-1])
    if 'lm_head' in lora_module_names:  # LLM 输出头通常不做 LoRA
        lora_module_names.remove('lm_head')
    return list(lora_module_names)

def safe_save_model_for_hf_trainer(trainer: transformers.Trainer,
                                   output_dir: str):
    """收集 state_dict 并安全落盘（兼容 ZeRO、仅保存 Adapter 等情况）"""

    if getattr(trainer.args, "tune_mm_mlp_adapter", False):
        # 仅保存多模态 Adapter（如 mm_projector）
        keys_to_match = ['mm_projector']
        if getattr(trainer.args, "use_im_start_end", False):
            keys_to_match.extend(['embed_tokens', 'embed_in'])  # 若图像起止 token 也在适配器中

        weight_to_save = get_mm_adapter_state_maybe_zero_3(trainer.model.named_parameters(), keys_to_match)
        trainer.model.config.save_pretrained(output_dir)  # 保存 config（供后续加载）

        current_folder = output_dir.split('/')[-1]
        parent_folder = os.path.dirname(output_dir)
        if trainer.args.local_rank == 0 or trainer.args.local_rank == -1:
            if current_folder.startswith('checkpoint-'):
                mm_projector_folder = os.path.join(parent_folder, "mm_projector")
                os.makedirs(mm_projector_folder, exist_ok=True)
                torch.save(weight_to_save, os.path.join(mm_projector_folder, f'{current_folder}.bin'))  # 分 checkpoint 存
            else:
                torch.save(weight_to_save, os.path.join(output_dir, f'mm_projector.bin'))  # 常规定名
        return

    if trainer.deepspeed:
        torch.cuda.synchronize()  # 与 GPU 同步，确保参数状态稳定
        trainer.save_model(output_dir)  # 交由 HF/DS 自己保存（处理分片）
        return

    state_dict = trainer.model.state_dict()  # 普通情形：直接取全量 state_dict
    if trainer.args.should_save:
        cpu_state_dict = {
            key: value.cpu()
            for key, value in state_dict.items()
        }  # 搬到 CPU 以减少 GPU 占用与兼容性
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)  # 调用内部保存逻辑

def smart_tokenizer_and_embedding_resize(
        special_tokens_dict: Dict,
        tokenizer: transformers.PreTrainedTokenizer,
        model: transformers.PreTrainedModel,
):
    """在 tokenizer 中新增特殊 token，并相应地调整模型词嵌入大小与初始化策略。
    注意：这是未对齐 64 倍数的“简单版”（某些模型可能希望 embedding dim 可被 64 整除）。
    """
    num_new_tokens = tokenizer.add_special_tokens(special_tokens_dict)  # 增加 special tokens
    model.resize_token_embeddings(len(tokenizer))  # 扩展模型的 embedding 表

    if num_new_tokens > 0:
        input_embeddings = model.get_input_embeddings().weight.data
        output_embeddings = model.get_output_embeddings().weight.data

        input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(
            dim=0, keepdim=True)
        output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(
            dim=0, keepdim=True)

        # 将新 token 的 embedding 初始化为原有 embedding 的均值，避免训练初期不稳定
        input_embeddings[-num_new_tokens:] = input_embeddings_avg
        output_embeddings[-num_new_tokens:] = output_embeddings_avg

def _tokenize_fn(strings: Sequence[str],
                 tokenizer: transformers.PreTrainedTokenizer) -> Dict:
    """对一批字符串做 tokenize，返回 input_ids/labels 及其有效长度（去 pad 后）。"""
    tokenized_list = [
        tokenizer(
            text,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ) for text in strings
    ]
    input_ids = labels = [
        tokenized.input_ids[0] for tokenized in tokenized_list
    ]  # 这里 labels 初始与 input_ids 相同（自回归训练）
    input_ids_lens = labels_lens = [
        tokenized.input_ids.ne(tokenizer.pad_token_id).sum().item()
        for tokenized in tokenized_list
    ]  # 统计每条序列非 pad 的长度
    return dict(
        input_ids=input_ids,
        labels=labels,
        input_ids_lens=input_ids_lens,
        labels_lens=labels_lens,
    )

def _mask_targets(target, tokenized_lens, speakers):
    # 按轮次对话结构屏蔽人类部分标签，仅让模型对 AI 回复部分计算损失
    # cur_idx = 0
    cur_idx = tokenized_lens[0]  # 第一段通常为系统/提示词，直接忽略
    tokenized_lens = tokenized_lens[1:]
    target[:cur_idx] = IGNORE_INDEX  # 设置为忽略
    for tokenized_len, speaker in zip(tokenized_lens, speakers):
        if speaker == "human":
            target[cur_idx + 2:cur_idx + tokenized_len] = IGNORE_INDEX  # 人类发言整段忽略（+2 跳过起始标记）
        cur_idx += tokenized_len  # 游标后移到下一段

def _add_speaker_and_signal(header, source, get_conversation=True):
    """为每一轮对话增加发言者标识与起止符号，拼接成完整对话文本。"""
    BEGIN_SIGNAL = "### "  # 每条消息的起始标记
    END_SIGNAL = "\n"      # 行结束
    conversation = header  # 从给定的头部（如系统提示）开始
    for sentence in source:
        from_str = sentence["from"]
        if from_str.lower() == "human":
            from_str = conversation_lib.default_conversation.roles[0]  # 统一映射为模板中的“用户”角色名
        elif from_str.lower() == "gpt":
            from_str = conversation_lib.default_conversation.roles[1]  # 统一映射为模板中的“助手”角色名
        else:
            from_str = 'unknown'  # 未知角色
        sentence["value"] = (BEGIN_SIGNAL + from_str + ": " +
                             sentence["value"] + END_SIGNAL)  # 组装“### 角色: 内容\n”
        if get_conversation:
            conversation += sentence["value"]  # 累加到整体对话
    conversation += BEGIN_SIGNAL  # 末尾再预留一个 BEGIN_SIGNAL，方便继续接内容
    return conversation

def make_unify_datamodule(tokenizer, data_args, training_args):
    # 构建统一数据模块：按 data_ratio 混合多种数据集，并返回给 Trainer
    data_ratio = data_args.data_ratio
    data_ratio = data_ratio.split('||')           # 形如 "1||1||1||1"
    data_ratio = [int(data_) for data_ in data_ratio]  # 转成整数列表

    # 下面这些数据集类来自 psalm.train.train_datasets（通过开头 import *）
    # 只初始化 data_ratio > 0 的数据集，避免不必要的文件加载和错误
    datasets = []

    if data_ratio[0] > 0:
        panoptic_path = data_args.panoptic_json_path
        # 兼容两种格式：
        # 1) COCO panoptic 根目录（含 annotations/panoptic_train2017.json） -> COCO_panoptic_dataset_random
        # 2) 实例分割 json（如 teeth_instance/instance_train_psalm.json） -> COCO_instance_dataset
        if os.path.isfile(panoptic_path) and panoptic_path.endswith(".json"):
            panoptic_coco_dataset = COCO_instance_dataset(
                json_path=panoptic_path,
                tokenizer=tokenizer,
                data_args=data_args,
            )
        elif os.path.isdir(panoptic_path):
            panoptic_coco_dataset = COCO_panoptic_dataset_random(
                json_path=panoptic_path,
                tokenizer=tokenizer,
                data_args=data_args,
            )
        else:
            raise FileNotFoundError(
                "Invalid panoptic_json_path. Expect a COCO panoptic root directory "
                "(with annotations/panoptic_train2017.json) or an instance json file, "
                f"got: {panoptic_path}"
            )
        datasets.extend([panoptic_coco_dataset] * data_ratio[0])

    if data_ratio[1] > 0:
        referring_json_path = [data_args.ref_coco_path, data_args.ref_coco_plus_path, data_args.ref_coco_g_path]
        refcoco_dataset = RefCOCO_dataset(json_path=referring_json_path, tokenizer=tokenizer, data_args=data_args)  # RefCOCO 系列
        datasets.extend([refcoco_dataset] * data_ratio[1])

    if data_ratio[2] > 0:
        region_coco_dataset = COCO_interactive_dataset(json_path=data_args.region_json_path, tokenizer=tokenizer,
                                                                 data_args=data_args)  # 交互式区域分割（视觉提示）
        datasets.extend([region_coco_dataset] * data_ratio[2])

    if data_ratio[3] > 0:
        mm_conv_json = os.path.join(data_args.mmconv_path,'LLaVA-Instruct-150K/llava_v1_5_mix665k_onlyMM_filtered.json')  # LLaVA 多模态对话
        mm_conv_dataset = MM_Conv_Dataset(data_path=mm_conv_json, tokenizer=tokenizer,
                                                                 data_args=data_args)
        datasets.extend([mm_conv_dataset] * data_ratio[3])

    # 按比例重复拼接不同任务的数据集（简单但有效的混合采样方式）
    print(f'the dataset ratio is: {data_ratio}')

    # 你可以把 16 改为你想要的频率，代表每多少个样本切换一次任务（单 batch 任务均匀化）
    train_dataset = UnifyDatasetSingleDatasetForBatch(datasets,data_ratio,16,fix_dataset_len=data_args.fix_dataset_len)
    print(f'total unify dataset number is {len(train_dataset)}')

    data_collator = DataCollatorForCOCODatasetV2(tokenizer=tokenizer)  # 自定义 collator：打包 batch、拼接图文等
    return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)  # 交给 Trainer

def train():
    global local_rank  # 允许在函数内修改全局变量

    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments))  # 使用 HF 的参数解析器绑定三个 dataclass
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()  # 从命令行解析为三个对象
    local_rank = training_args.local_rank  # 保存本地 rank
    compute_dtype = (torch.float16 if training_args.fp16 else (torch.bfloat16 if training_args.bf16 else torch.float32))
    # ↑ 确定计算精度：优先 fp16，其次 bf16，否则 fp32

    mask_cfg = get_mask_config(config=model_args.mask_config)  # 读取 Mask2Former 等解码配置
    mask_cfg.MODEL.MASK_FORMER.SEG_TASK = model_args.seg_task  # 设置任务类型（panoptic/instance/semantic）
    bnb_model_from_pretrained_args = {}  # 预留 bitsandbytes 加载参数（如 4/8bit 量化）

    print('using model PSALM')
    # if not training_args.bf16:
    model = PSALM.from_pretrained(
        model_args.model_name_or_path,
        mask_decoder_cfg=mask_cfg,
        add_cross_attn=True,             # 为 LLM 注入跨模态交互（cross-attn）
        cache_dir=training_args.cache_dir,
        **bnb_model_from_pretrained_args
                )  # 从 HF 或本地路径加载基座模型并挂载分割解码器
    if not model.is_train_mask_decode:
        mask2former_ckpt = model_args.vision_tower if model_args.load_mask2former else None  # 可指定外部 Mask2Former 权重
        model.initial_mask_module(mask2former_ckpt)  # 初始化掩码分割模块（未训练场景）

    model.config.use_cache = False  # 训练阶段关闭 KV cache（节省显存/防止梯度问题）
    model.config.ref_consistency_weight = training_args.ref_consistency_weight
    model.config.ref_consistency_momentum = training_args.ref_consistency_momentum
    model.config.ref_consistency_warmup_steps = training_args.ref_consistency_warmup_steps

    if model_args.freeze_backbone:
        model.model.requires_grad_(False)  # 冻结 LLM 主干（仅训练多模态/解码部分）

    if training_args.gradient_checkpointing:
        # 启用梯度检查点：以计算换显存，降低峰值显存占用
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()  # 一些模型需手动打开 inputs 的 grad
        else:
            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)
            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)  # 给 embedding 输出加 require_grad

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,  # 多数指令数据更稳妥用 slow tokenizer（避免某些边界差异）
    )

    if tokenizer.pad_token is None:
        # 有些基座没有 pad_token，这里动态补上并调整 embedding
        smart_tokenizer_and_embedding_resize(
            special_tokens_dict=dict(pad_token="[PAD]"),
            tokenizer=tokenizer,
            model=model,
        )
    if model_args.version in conversation_lib.conv_templates:
        conversation_lib.default_conversation = conversation_lib.conv_templates[model_args.version]  # 选择指定模板
    else:
        conversation_lib.default_conversation = conversation_lib.conv_templates["vicuna_v1"]  # 兜底模板

    if model_args.vision_tower is not None:
        # 初始化视觉模块（例如加载 Swin/ViT、设置特征提取层等）
        model.get_model().initialize_vision_modules(
            model_args=model_args,
            fsdp=training_args.fsdp
        )

        vision_tower = model.get_vision_tower()  # 抽取视觉骨干对象（封装）
        vision_tower.to(dtype=torch.float16 if training_args.fp16 else (torch.bfloat16 if training_args.bf16 else torch.float32), device=training_args.device)
        data_args.image_processor = vision_tower.image_processor  # 记录图像预处理器到 data_args，供 dataset/collator 使用
        data_args.is_multimodal = True  # 标记数据为多模态

        model.config.image_aspect_ratio = data_args.image_aspect_ratio  # 写入到 model 配置（推理/保存一致）
        model.config.image_grid_pinpoints = data_args.image_grid_pinpoints

        model.config.tune_mm_mlp_adapter = training_args.tune_mm_mlp_adapter = model_args.tune_mm_mlp_adapter
        if model_args.tune_mm_mlp_adapter:
            model.requires_grad_(False)  # 先整体冻结
            for p in model.get_model().mm_projector.parameters():
                p.requires_grad = True   # 只打开多模态投影头参数（Adapter tuning）
        if not model_args.train_backbone:
            model.model.vision_tower.requires_grad_(False)  # 不训练视觉 backbone（如只训解码器/投影头）

        model.config.freeze_mm_mlp_adapter = training_args.freeze_mm_mlp_adapter
        if training_args.freeze_mm_mlp_adapter:
            for p in model.get_model().mm_projector.parameters():
                p.requires_grad = False  # 若指定冻结 adapter，则全部关掉

        model.config.mm_use_im_start_end = data_args.mm_use_im_start_end = model_args.mm_use_im_start_end
        training_args.use_im_start_end = model_args.mm_use_im_start_end
        model.config.mm_use_im_patch_token = model_args.mm_use_im_patch_token
        model.initialize_vision_tokenizer(model_args, tokenizer=tokenizer)  # 注入与图像 token 相关的词表/特殊符号

    tokenizer.add_tokens("[SEG]")  # 为分割任务增加一个特殊 token（例如作为触发/占位）
    model.resize_token_embeddings(len(tokenizer))  # 扩展 embedding 尺寸
    model.get_special_token(SEG=tokenizer("[SEG]", return_tensors='pt', add_special_tokens=False)['input_ids'], EOS=tokenizer.eos_token_id)
    # ↑ 让模型记录特殊 token 的 id（如 SEG/EOS），便于生成或解析时使用

    data_module = make_unify_datamodule(tokenizer=tokenizer, data_args=data_args, training_args=training_args)  # 构造数据模块
    training_args.dataloader_drop_last = True  # 再次确保丢弃不满批（对分布式更稳）

    trainer = LLaVATrainer(model=model,
                           tokenizer=tokenizer,
                           args=training_args,
                           **data_module)  # 实例化自定义 Trainer

    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        trainer.train(resume_from_checkpoint=True)  # 若输出目录已有 checkpoint，则自动断点续训
    else:
        trainer.train()  # 否则从头训练
    trainer.save_state()  # 保存 Trainer 状态（优化器/调度器/随机态等）

    model.config.use_cache = True  # 训练结束后恢复 cache（推理更快）

    if training_args.lora_enable:
        # 若启用 LoRA，分别保存 LoRA 权重与非 LoRA 可训练权重，便于组合加载
        state_dict = get_peft_state_maybe_zero_3(
            model.named_parameters(), training_args.lora_bias
        )
        non_lora_state_dict = get_peft_state_non_lora_maybe_zero_3(
            model.named_parameters()
        )
        if training_args.local_rank == 0 or training_args.local_rank == -1:
            model.config.save_pretrained(training_args.output_dir)  # 保存配置
            model.save_pretrained(training_args.output_dir, state_dict=state_dict)  # 仅保存 LoRA 参数（PEFT 方式）
            torch.save(non_lora_state_dict, os.path.join(training_args.output_dir, 'non_lora_trainables.bin'))  # 另存非 LoRA 可训练参数
    else:
        # 不用 LoRA 就按常规模型保存策略（含 ZeRO 适配等）
        safe_save_model_for_hf_trainer(trainer=trainer,
                                       output_dir=training_args.output_dir)

if __name__ == "__main__":
    train()  # 作为脚本运行时，执行训练主流程
