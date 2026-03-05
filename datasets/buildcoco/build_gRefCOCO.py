# 导入需要的Python库
import json  # 用于处理JSON格式数据（读取和写入JSON文件）
import pickle  # 用于处理pickle格式数据（读取二进制序列化文件）
import os  # 用于处理文件路径和系统操作
from tqdm import tqdm  # 用于显示循环的进度条，方便观察处理进度

# 定义构建引用表达式数据集的函数
# 参数说明：
#   instance_path: 实例标注文件（包含图像和对象标注信息）的路径
#   refs_path: 引用表达式文件（包含文本描述和对应对象ID）的路径
#   split: 数据集划分（如'train'/'val'/'testA'，用于筛选特定划分的数据）
#   save_path: 处理后的数据保存路径
def build_referring_dataset(instance_path, refs_path, split, save_path):
    # 检查输入文件路径是否存在，若不存在则抛出错误提示
    assert os.path.exists(instance_path), f'路径不存在: {instance_path}'
    assert os.path.exists(refs_path), f'路径不存在: {refs_path}'

    # 读取实例标注文件（JSON格式）
    with open(instance_path) as f:
        instance = json.load(f)  # 加载JSON数据到字典，包含'images'和'annotations'键
    # 读取引用表达式文件（pickle格式，二进制读取）
    with open(refs_path, 'rb') as f:
        refs = pickle.load(f)  # 加载pickle数据，包含所有引用表达式样本

    # 提取实例数据中的图像信息和对象标注信息
    images = instance['images']  # 所有图像的元数据（如ID、文件名、尺寸等）
    annotations = instance['annotations']  # 所有对象的标注信息（如ID、边界框、所属图像ID等）

    # 构建图像ID到图像信息的映射字典（方便快速查询）
    img_id2info = {}
    for image in images:
        # 键为图像ID，值为该图像的完整信息（如'file_name'、'width'、'height'等）
        img_id2info[image['id']] = image
    # 构建对象标注ID到标注信息的映射字典（方便快速查询）
    anno_id2info = {}
    for annotation in annotations:
        # 键为标注ID，值为该对象的完整标注（如'bbox'、'segmentation'、'image_id'等）
        anno_id2info[annotation['id']] = annotation

    # 存储处理后的输出数据
    outputs = []
    # 用于生成新的图像ID（从0开始递增，避免原ID可能的混乱）
    new_img_id = 0
    # 遍历所有引用表达式样本，并用tqdm显示进度
    for sample in tqdm(refs):
        # 筛选出当前划分（如'train'）的样本，非目标划分则跳过
        if sample['split'] != split:
            continue
        # 处理特殊情况：引用表达式对应的对象ID包含-1（通常表示无目标或无效目标）
        if -1 in sample['ann_id']:
            # 提取样本中的图像文件名
            image = sample['file_name']
            # 提取原图像ID（用于查询图像信息）
            image_id = sample['image_id']
            # 通过图像ID查询图像的详细信息（如尺寸）
            image_info = img_id2info[image_id]
            # 提取引用表达式文本（句子列表）
            instruction = sample['sentences']
            # 提取对象ID列表（包含-1，无需处理具体标注）
            ann_ids = sample['ann_id']
            # 空列表存储对象标注（因包含-1，无有效标注）
            anns = []
            # 构建当前样本的处理结果字典
            result = {
                'image': image,  # 图像文件名
                'image_info': image_info,  # 图像详细信息
                'instruction': instruction,  # 引用表达式文本
                'new_img_id': new_img_id,  # 新生成的图像ID
                'anns': anns  # 空对象标注列表（因含-1）
            }
            # 将结果添加到输出列表
            outputs.append(result)
            # 更新新图像ID（递增）
            new_img_id += 1
            # 跳过后续处理，进入下一个样本
            continue
        # 处理正常情况：引用表达式对应有效对象ID（无-1）
        # 提取图像文件名
        image = sample['file_name']
        # 提取原图像ID
        image_id = sample['image_id']
        # 查询图像详细信息
        image_info = img_id2info[image_id]
        # 提取引用表达式文本
        instruction = sample['sentences']
        # 提取有效对象ID列表
        ann_ids = sample['ann_id']
        # 根据对象ID列表查询对应的标注信息（生成标注列表）
        anns = [anno_id2info[id] for id in ann_ids]
        # 构建当前样本的处理结果字典
        result = {
            'image': image,  # 图像文件名
            'image_info': image_info,  # 图像详细信息
            'instruction': instruction,  # 引用表达式文本
            'new_img_id': new_img_id,  # 新生成的图像ID
            'anns': anns  # 有效对象的标注信息列表
        }
        # 将结果添加到输出列表
        outputs.append(result)
        # 更新新图像ID
        new_img_id += 1

    # 将处理后的所有样本写入JSON文件（保存到指定路径）
    with open(save_path, 'w') as f:
        json.dump(outputs, f)
    # 打印保存信息，包括路径和样本总数
    print(f'已保存至 {save_path}。总样本数: {len(outputs)}。')

# 主程序入口（当脚本直接运行时执行）
if __name__ == '__main__':
    # 数据集根目录（需根据实际环境修改）
    root_path = 'datasets/refer_seg'
    # 目标数据集名称（此处为grefcoco）
    datasets = 'grefcoco'
    # 需要处理的数据集划分（训练集、验证集、测试集A、测试集B）
    splits = ['train', 'val', 'testA', 'testB']

    # 遍历每个划分，分别处理并保存
    for split in splits:
        # 实例标注文件路径（拼接根目录、数据集名、实例文件名）
        instance_path = os.path.join(root_path, datasets, 'instances.json')
        # 引用表达式文件路径（拼接根目录、数据集名、grefcoco的引用文件名）
        refs_path = os.path.join(root_path, datasets, 'grefs(unc).json')
        # 处理后的数据保存路径（按划分命名，如'train_psalm.json'）
        save_path = os.path.join(root_path, datasets, f'{split}_psalm.json')
        # 打印当前处理的数据集和划分信息
        print(f'正在处理 gRefCOCO: {split}...')

        # 调用函数处理当前划分的数据
        build_referring_dataset(instance_path, refs_path, split, save_path)