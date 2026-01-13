"""
对话管理模块 (Conversation Management Module)

该模块提供了对话历史管理的核心功能，支持多种对话格式和分隔符样式。
主要用于多模态大语言模型（如LLaVA、Vicuna等）的对话提示生成和格式化。

主要功能：
1. 定义不同的对话分隔符样式（SeparatorStyle）
2. 管理对话历史（Conversation类）
3. 支持图像处理和格式化
4. 提供多种预定义的对话模板
"""

import dataclasses
from enum import auto, Enum
from typing import List, Tuple


class SeparatorStyle(Enum):
    """
    分隔符样式枚举类 (Separator Style Enumeration)
    
    定义了不同的对话分隔符样式，用于格式化对话提示文本：
    - SINGLE: 单一分隔符样式（如 "###"）
    - TWO: 双分隔符样式（交替使用两个分隔符）
    - MPT: MPT模型专用分隔符样式
    - PLAIN: 纯文本样式（无角色标识）
    - LLAMA_2: LLaMA-2模型专用分隔符样式
    """
    SINGLE = auto()      # 单一分隔符样式
    TWO = auto()         # 双分隔符样式
    MPT = auto()         # MPT模型样式
    PLAIN = auto()       # 纯文本样式
    LLAMA_2 = auto()     # LLaMA-2模型样式


@dataclasses.dataclass
class Conversation:
    """
    对话历史管理类 (Conversation History Management Class)
    
    用于管理和格式化对话历史，支持多种对话格式和图像处理。
    主要功能包括：
    - 生成格式化的提示文本
    - 管理对话消息和角色
    - 处理图像输入和格式化
    - 转换为不同格式（字典、Gradio格式等）
    
    属性说明：
        system: 系统提示文本，定义AI助手的角色和行为
        roles: 角色列表，通常包含用户和助手两个角色，如 ["USER", "ASSISTANT"]
        messages: 消息列表，每个消息为 [角色, 消息内容] 或 [角色, (消息, 图像, 处理模式)]
        offset: 消息偏移量，用于跳过初始的示例消息
        sep_style: 分隔符样式，决定如何格式化对话
        sep: 主分隔符字符串，用于分隔对话片段
        sep2: 辅助分隔符字符串，用于双分隔符样式
        version: 版本标识，用于区分不同的对话格式变体
        skip_next: 跳过下一个消息的标志（用于某些特殊处理场景）
    """
    system: str                                    # 系统提示文本
    roles: List[str]                              # 角色列表（如 ["USER", "ASSISTANT"]）
    messages: List[List[str]]                      # 消息列表，格式为 [角色, 消息内容] 或 [角色, (消息, 图像, 处理模式)]
    offset: int                                   # 消息偏移量，用于跳过初始示例消息
    sep_style: SeparatorStyle = SeparatorStyle.SINGLE  # 分隔符样式
    sep: str = "###"                              # 主分隔符
    sep2: str = None                              # 辅助分隔符（用于双分隔符样式）
    version: str = "Unknown"                     # 版本标识

    skip_next: bool = False                       # 跳过下一个消息的标志

    def get_prompt(self):
        """
        生成格式化的对话提示文本 (Generate Formatted Conversation Prompt)
        
        根据当前的分隔符样式（sep_style）将对话历史格式化为模型可接受的提示文本。
        支持多种格式：SINGLE、TWO、MPT、LLAMA_2、PLAIN。
        
        对于包含图像的消息，会进行特殊处理：
        - 如果版本包含'mmtag'，会使用特殊的图像标签格式
        - 否则会在消息前添加 "<image>" 标记
        
        返回:
            str: 格式化后的完整提示文本
        """
        messages = self.messages
        # 处理包含图像的第一条消息
        if len(messages) > 0 and type(messages[0][1]) is tuple:
            messages = self.messages.copy()
            init_role, init_msg = messages[0].copy()
            # 移除消息中的 <image> 标记（图像会单独处理）
            init_msg = init_msg[0].replace("<image>", "").strip()
            if 'mmtag' in self.version:
                # mmtag版本：使用特殊的图像标签格式
                messages[0] = (init_role, init_msg)
                messages.insert(0, (self.roles[0], "<Image><image></Image>"))
                messages.insert(1, (self.roles[1], "Received."))
            else:
                # 标准版本：在消息前添加 <image> 标记
                messages[0] = (init_role, "<image>\n" + init_msg)

        # SINGLE样式：使用单一分隔符，格式为 "系统提示###角色: 消息###角色: 消息###"
        if self.sep_style == SeparatorStyle.SINGLE:
            ret = self.system + self.sep
            for role, message in messages:
                if message:
                    # 如果消息是元组（包含图像），只提取文本部分
                    if type(message) is tuple:
                        message, _, _ = message
                    ret += role + ": " + message + self.sep
                else:
                    ret += role + ":"
        # TWO样式：交替使用两个分隔符，格式为 "系统提示 角色: 消息</s>角色: 消息 "
        elif self.sep_style == SeparatorStyle.TWO:
            seps = [self.sep, self.sep2]
            ret = self.system + seps[0]
            for i, (role, message) in enumerate(messages):
                if message:
                    if type(message) is tuple:
                        message, _, _ = message
                    # 交替使用两个分隔符
                    ret += role + ": " + message + seps[i % 2]
                else:
                    ret += role + ":"
        # MPT样式：MPT模型专用格式，角色已包含在消息中
        elif self.sep_style == SeparatorStyle.MPT:
            ret = self.system + self.sep
            for role, message in messages:
                if message:
                    if type(message) is tuple:
                        message, _, _ = message
                    ret += role + message + self.sep
                else:
                    ret += role
        # LLAMA_2样式：LLaMA-2模型专用格式，使用特殊标签
        elif self.sep_style == SeparatorStyle.LLAMA_2:
            wrap_sys = lambda msg: f"<<SYS>>\n{msg}\n<</SYS>>\n\n"  # 系统提示包装函数
            wrap_inst = lambda msg: f"[INST] {msg} [/INST]"          # 指令包装函数
            ret = ""

            for i, (role, message) in enumerate(messages):
                if i == 0:
                    # 第一条消息必须是用户消息且非空
                    assert message, "first message should not be none"
                    assert role == self.roles[0], "first message should come from user"
                if message:
                    if type(message) is tuple:
                        message, _, _ = message
                    # 第一条消息前添加系统提示
                    if i == 0: message = wrap_sys(self.system) + message
                    # 偶数索引（用户消息）使用 [INST] 标签包装
                    if i % 2 == 0:
                        message = wrap_inst(message)
                        ret += self.sep + message
                    else:
                        # 奇数索引（助手回复）直接添加消息和结束标记
                        ret += " " + message + " " + self.sep2
                else:
                    ret += ""
            ret = ret.lstrip(self.sep)  # 移除开头的分隔符
        # PLAIN样式：纯文本格式，不显示角色，只显示消息内容
        elif self.sep_style == SeparatorStyle.PLAIN:
            seps = [self.sep, self.sep2]
            ret = self.system
            for i, (role, message) in enumerate(messages):
                if message:
                    if type(message) is tuple:
                        message, _, _ = message
                    # 只添加消息内容，不添加角色
                    ret += message + seps[i % 2]
                else:
                    ret += ""
        else:
            raise ValueError(f"Invalid style: {self.sep_style}")

        return ret

    def append_message(self, role, message):
        """
        添加消息到对话历史 (Append Message to Conversation History)
        
        参数:
            role: 消息角色（如 "USER" 或 "ASSISTANT"）
            message: 消息内容，可以是字符串或元组 (消息文本, 图像对象, 图像处理模式)
        """
        self.messages.append([role, message])

    def get_images(self, return_pil=False):
        """
        从对话历史中提取并处理图像 (Extract and Process Images from Conversation History)
        
        遍历对话消息，提取用户消息中的图像，并进行预处理：
        1. 根据图像处理模式进行预处理（填充、裁剪、调整大小）
        2. 根据宽高比调整图像尺寸（保持宽高比，限制在400-800像素范围内）
        3. 转换为PIL图像对象或Base64编码字符串
        
        参数:
            return_pil: 如果为True，返回PIL图像对象列表；如果为False，返回Base64编码字符串列表
        
        返回:
            List: 处理后的图像列表（PIL对象或Base64字符串）
        """
        images = []
        # 从offset位置开始遍历消息（跳过初始示例消息）
        for i, (role, msg) in enumerate(self.messages[self.offset:]):
            # 只处理偶数索引的消息（通常是用户消息，包含图像）
            if i % 2 == 0:
                if type(msg) is tuple:
                    import base64
                    from io import BytesIO
                    from PIL import Image
                    msg, image, image_process_mode = msg
                    
                    # 根据图像处理模式进行预处理
                    if image_process_mode == "Pad":
                        # 填充模式：将图像填充为正方形
                        def expand2square(pil_img, background_color=(122, 116, 104)):
                            """将图像填充为正方形，背景色为灰色"""
                            width, height = pil_img.size
                            if width == height:
                                return pil_img
                            elif width > height:
                                # 宽度大于高度，在上下填充
                                result = Image.new(pil_img.mode, (width, width), background_color)
                                result.paste(pil_img, (0, (width - height) // 2))
                                return result
                            else:
                                # 高度大于宽度，在左右填充
                                result = Image.new(pil_img.mode, (height, height), background_color)
                                result.paste(pil_img, ((height - width) // 2, 0))
                                return result
                        image = expand2square(image)
                    elif image_process_mode == "Crop":
                        # 裁剪模式：不做处理（保持原样）
                        pass
                    elif image_process_mode == "Resize":
                        # 调整大小模式：调整为336x336
                        image = image.resize((336, 336))
                    else:
                        raise ValueError(f"Invalid image_process_mode: {image_process_mode}")
                    
                    # 根据宽高比调整图像尺寸，保持宽高比
                    max_hw, min_hw = max(image.size), min(image.size)
                    aspect_ratio = max_hw / min_hw
                    max_len, min_len = 800, 400  # 最大和最小边长限制
                    # 计算最短边长度（考虑宽高比和限制）
                    shortest_edge = int(min(max_len / aspect_ratio, min_len, min_hw))
                    longest_edge = int(shortest_edge * aspect_ratio)
                    W, H = image.size
                    # 根据原始图像的宽高关系确定新尺寸
                    if H > W:
                        H, W = longest_edge, shortest_edge
                    else:
                        H, W = shortest_edge, longest_edge
                    image = image.resize((W, H))
                    
                    # 根据返回类型决定返回格式
                    if return_pil:
                        images.append(image)
                    else:
                        # 转换为Base64编码字符串
                        buffered = BytesIO()
                        image.save(buffered, format="PNG")
                        img_b64_str = base64.b64encode(buffered.getvalue()).decode()
                        images.append(img_b64_str)
        return images

    def to_gradio_chatbot(self):
        """
        转换为Gradio聊天机器人格式 (Convert to Gradio Chatbot Format)
        
        将对话历史转换为Gradio Chatbot组件所需的格式：
        - 格式为 [[用户消息, 助手回复], ...]
        - 图像会被转换为Base64编码的HTML img标签
        - 文本消息会与图像分开显示
        
        返回:
            List[List[str, str]]: Gradio格式的对话列表，每个元素为 [用户消息, 助手回复]
        """
        ret = []
        for i, (role, msg) in enumerate(self.messages[self.offset:]):
            if i % 2 == 0:
                # 处理用户消息（偶数索引）
                if type(msg) is tuple:
                    # 如果消息包含图像
                    import base64
                    from io import BytesIO
                    msg, image, image_process_mode = msg
                    # 调整图像尺寸（与get_images方法相同的逻辑）
                    max_hw, min_hw = max(image.size), min(image.size)
                    aspect_ratio = max_hw / min_hw
                    max_len, min_len = 800, 400
                    shortest_edge = int(min(max_len / aspect_ratio, min_len, min_hw))
                    longest_edge = int(shortest_edge * aspect_ratio)
                    W, H = image.size
                    if H > W:
                        H, W = longest_edge, shortest_edge
                    else:
                        H, W = shortest_edge, longest_edge
                    image = image.resize((W, H))
                    # 转换为JPEG格式的Base64字符串
                    buffered = BytesIO()
                    image.save(buffered, format="JPEG")
                    img_b64_str = base64.b64encode(buffered.getvalue()).decode()
                    # 创建HTML img标签
                    img_str = f'<img src="data:image/png;base64,{img_b64_str}" alt="user upload image" />'
                    ret.append([img_str, None])  # 添加图像消息
                    # 移除消息中的<image>标记，如果有文本内容则添加文本消息
                    msg = msg.replace('<image>', '').strip()
                    if len(msg) > 0:
                        ret.append([msg, None])
                else:
                    # 纯文本消息
                    ret.append([msg, None])
            else:
                # 处理助手回复（奇数索引），添加到最后一个用户消息的回复位置
                ret[-1][-1] = msg
        return ret

    def copy(self):
        """
        深拷贝对话对象 (Deep Copy Conversation Object)
        
        创建一个新的Conversation对象，包含当前对象的所有属性。
        消息列表会被深拷贝，避免修改原对象。
        
        返回:
            Conversation: 新的对话对象副本
        """
        return Conversation(
            system=self.system,
            roles=self.roles,
            messages=[[x, y] for x, y in self.messages],  # 深拷贝消息列表
            offset=self.offset,
            sep_style=self.sep_style,
            sep=self.sep,
            sep2=self.sep2,
            version=self.version)

    def dict(self):
        """
        转换为字典格式 (Convert to Dictionary Format)
        
        将对话对象转换为字典，便于序列化（如保存为JSON）。
        如果消息包含图像，会提取图像元组中的文本部分。
        
        返回:
            dict: 包含对话所有属性的字典
        """
        if len(self.get_images()) > 0:
            # 如果包含图像，提取图像元组中的文本部分
            return {
                "system": self.system,
                "roles": self.roles,
                "messages": [[x, y[0] if type(y) is tuple else y] for x, y in self.messages],
                "offset": self.offset,
                "sep": self.sep,
                "sep2": self.sep2,
            }
        # 不包含图像，直接返回消息
        return {
            "system": self.system,
            "roles": self.roles,
            "messages": self.messages,
            "offset": self.offset,
            "sep": self.sep,
            "sep2": self.sep2,
        }


# ============================================================================
# 预定义的对话模板 (Predefined Conversation Templates)
# ============================================================================

# Vicuna v0 对话模板：使用单一分隔符样式
conv_vicuna_v0 = Conversation(
    system="A chat between a curious human and an artificial intelligence assistant. "
           "The assistant gives helpful, detailed, and polite answers to the human's questions.",
    roles=("Human", "Assistant"),
    messages=(
        ("Human", "What are the key differences between renewable and non-renewable energy sources?"),
        ("Assistant",
            "Renewable energy sources are those that can be replenished naturally in a relatively "
            "short amount of time, such as solar, wind, hydro, geothermal, and biomass. "
            "Non-renewable energy sources, on the other hand, are finite and will eventually be "
            "depleted, such as coal, oil, and natural gas. Here are some key differences between "
            "renewable and non-renewable energy sources:\n"
            "1. Availability: Renewable energy sources are virtually inexhaustible, while non-renewable "
            "energy sources are finite and will eventually run out.\n"
            "2. Environmental impact: Renewable energy sources have a much lower environmental impact "
            "than non-renewable sources, which can lead to air and water pollution, greenhouse gas emissions, "
            "and other negative effects.\n"
            "3. Cost: Renewable energy sources can be more expensive to initially set up, but they typically "
            "have lower operational costs than non-renewable sources.\n"
            "4. Reliability: Renewable energy sources are often more reliable and can be used in more remote "
            "locations than non-renewable sources.\n"
            "5. Flexibility: Renewable energy sources are often more flexible and can be adapted to different "
            "situations and needs, while non-renewable sources are more rigid and inflexible.\n"
            "6. Sustainability: Renewable energy sources are more sustainable over the long term, while "
            "non-renewable sources are not, and their depletion can lead to economic and social instability.\n")
    ),
    offset=2,
    sep_style=SeparatorStyle.SINGLE,
    sep="###",
)

# Vicuna v1 对话模板：使用双分隔符样式，角色为大写
conv_vicuna_v1 = Conversation(
    system="A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the user's questions.",
    roles=("USER", "ASSISTANT"),
    version="v1",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.TWO,
    sep=" ",
    sep2="</s>",
)

# LLaMA-2 对话模板：使用LLaMA-2专用格式，包含安全提示
conv_llama_2 = Conversation(
    system="""You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe.  Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.

If a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information.""",
    roles=("USER", "ASSISTANT"),
    version="llama_v2",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.LLAMA_2,
    sep="<s>",
    sep2="</s>",
)

# LLaVA LLaMA-2 对话模板：多模态视觉语言助手，使用LLaMA-2格式
conv_llava_llama_2 = Conversation(
    system="You are a helpful language and vision assistant. "
           "You are able to understand the visual content that the user provides, "
           "and assist the user with a variety of tasks using natural language.",
    roles=("USER", "ASSISTANT"),
    version="llama_v2",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.LLAMA_2,
    sep="<s>",
    sep2="</s>",
)

# MPT 对话模板：MPT模型专用格式
conv_mpt = Conversation(
    system="""<|im_start|>system
A conversation between a user and an LLM-based AI assistant. The assistant gives helpful and honest answers.""",
    roles=("<|im_start|>user\n", "<|im_start|>assistant\n"),
    version="mpt",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.MPT,
    sep="<|im_end|>",
)

# LLaVA Plain 对话模板：纯文本格式，无系统提示和角色标识
conv_llava_plain = Conversation(
    system="",
    roles=("", ""),
    messages=(
    ),
    offset=0,
    sep_style=SeparatorStyle.PLAIN,
    sep="\n",
)

# LLaVA v0 对话模板：使用单一分隔符样式
conv_llava_v0 = Conversation(
    system="A chat between a curious human and an artificial intelligence assistant. "
           "The assistant gives helpful, detailed, and polite answers to the human's questions.",
    roles=("Human", "Assistant"),
    messages=(
    ),
    offset=0,
    sep_style=SeparatorStyle.SINGLE,
    sep="###",
)

# LLaVA v0 mmtag 对话模板：使用mmtag图像标签格式
conv_llava_v0_mmtag = Conversation(
    system="A chat between a curious user and an artificial intelligence assistant. "
           "The assistant is able to understand the visual content that the user provides, and assist the user with a variety of tasks using natural language."
           "The visual content will be provided with the following format: <Image>visual content</Image>.",
    roles=("Human", "Assistant"),
    messages=(
    ),
    offset=0,
    sep_style=SeparatorStyle.SINGLE,
    sep="###",
    version="v0_mmtag",
)

# LLaVA v1 对话模板：使用双分隔符样式
conv_llava_v1 = Conversation(
    system="A chat between a curious human and an artificial intelligence assistant. "
           "The assistant gives helpful, detailed, and polite answers to the human's questions.",
    roles=("USER", "ASSISTANT"),
    version="v1",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.TWO,
    sep=" ",
    sep2="</s>",
)

# LLaVA v1 mmtag 对话模板：v1版本 + mmtag图像标签格式
conv_llava_v1_mmtag = Conversation(
    system="A chat between a curious user and an artificial intelligence assistant. "
           "The assistant is able to understand the visual content that the user provides, and assist the user with a variety of tasks using natural language."
           "The visual content will be provided with the following format: <Image>visual content</Image>.",
    roles=("USER", "ASSISTANT"),
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.TWO,
    sep=" ",
    sep2="</s>",
    version="v1_mmtag",
)

# LLaVA OPT 对话模板：OPT模型专用格式
conv_llava_opt = Conversation(
    system="You are a helpful language and vision assistant. "
           "You are able to understand the visual content that the user provides, "
           "and assist the user with a variety of tasks using natural language.",
    roles=("USER", "ASSISTANT"),
    version="opt",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.LLAMA_2,
    sep="<s>",
    sep2="</s>",
)

# LLaVA Phi 对话模板：Phi模型专用格式，使用endoftext标记
conv_llava_phi = Conversation(
    system="You are a helpful language and vision assistant. "
           "You are able to understand the visual content that the user provides, "
           "and assist the user with a variety of tasks using natural language.",
    roles=("USER", "ASSISTANT"),
    version="phi",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.LLAMA_2,
    sep="<|endoftext|>",
    sep2="<|endoftext|>",
)

# ============================================================================
# 默认对话和模板字典 (Default Conversation and Template Dictionary)
# ============================================================================

# 默认对话模板
default_conversation = conv_vicuna_v0

# 对话模板字典：通过名称快速访问不同的对话模板
conv_templates = {
    "default": conv_vicuna_v0,
    "v0": conv_vicuna_v0,
    "v1": conv_vicuna_v1,
    "vicuna_v1": conv_vicuna_v1,
    "llama_2": conv_llama_2,

    "plain": conv_llava_plain,
    "v0_plain": conv_llava_plain,
    "llava_v0": conv_llava_v0,
    "v0_mmtag": conv_llava_v0_mmtag,
    "llava_v1": conv_llava_v1,
    "v1_mmtag": conv_llava_v1_mmtag,
    "llava_llama_2": conv_llava_llama_2,

    "mpt": conv_mpt,
    "opt-iml-1.3b": conv_llava_opt,
    "llava_phi": conv_llava_phi
}


# ============================================================================
# 测试代码 (Test Code)
# ============================================================================

if __name__ == "__main__":
    # 测试：打印默认对话模板的提示文本
    print(default_conversation.get_prompt())
