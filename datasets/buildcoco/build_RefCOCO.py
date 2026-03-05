import json       # 用于读取和写入 JSON 文件（保存结构化数据）
import pickle     # 用于读取 .p 文件（Python 序列化对象）
import os         # 用于路径拼接和文件系统操作
from tqdm import tqdm  # 用于显示进度条，方便查看处理进度


def build_referring_dataset(instance_path, refs_path, split, save_path):
    """
    功能：将 ReferCOCO/RefCOCO+/RefCOCOg 数据集中的标注（instances.json + refs.p）
         整理为统一格式 JSON 文件，以便后续模型训练或分析。
    参数：
        instance_path : str  —— COCO 风格的 instance 标注文件路径（例如 datasets/refcoco/instances.json）
        refs_path     : str  —— 指向存储引用关系的 .p 文件路径（如 refs(unc).p）
        split         : str  —— 数据划分名（train / val / testA / testB）
        save_path     : str  —— 最终保存输出 JSON 文件的路径
    """

    # ----------- 基本路径检查，防止路径错误或文件缺失 -----------
    assert os.path.exists(instance_path), f'Path not found: {instance_path}'
    assert os.path.exists(refs_path), f'Path not found: {refs_path}'

    # ----------- 读取 COCO 实例标注文件 -----------
    # 该文件通常包含两个主要字段：images 和 annotations
    with open(instance_path) as f:
        instance = json.load(f)  # 加载 JSON 文件为 Python 字典

    # ----------- 读取 RefCOCO 引用标注文件 -----------
    # refs.p 文件是 pickle 格式，内部是一个列表，每个元素为一个“指代样本”
    with open(refs_path, 'rb') as f:
        refs = pickle.load(f)

    # ----------- 提取 COCO 图像与标注信息 -----------
    images = instance['images']           # 包含所有图像的基本信息（id、file_name、height、width 等）
    annotations = instance['annotations'] # 包含所有目标（物体实例）的标注框和 mask 信息

    # ----------- 建立图像 ID 到图像信息的映射字典 -----------
    img_id2info = {}
    for image in images:
        # 例如：img_id2info[12345] = {'id': 12345, 'file_name': '00000012345.jpg', ...}
        img_id2info[image['id']] = image

    # ----------- 建立标注 ID 到标注信息的映射字典 -----------
    anno_id2info = {}
    for annotation in annotations:
        # 例如：anno_id2info[67890] = {'id': 67890, 'image_id': 12345, 'bbox': [...], 'category_id': 18, ...}
        anno_id2info[annotation['id']] = annotation

    # ----------- 初始化输出数据列表 -----------
    outputs = []       # 用于存储处理后的样本，每个样本是一个 dict
    new_img_id = 0     # 自定义新的图片编号（因为部分 split 可能筛选后不连续）

    # ----------- 遍历所有引用样本（RefCOCO 数据的核心）-----------
    for sample in tqdm(refs):
        # 每个 sample 是一个 dict，例如：
        # {
        #   'sentences': [{'sent_id': 1, 'raw': 'the man wearing red'}, ...],
        #   'ann_id': 67890,
        #   'image_id': 12345,
        #   'split': 'train'
        # }

        # 跳过与当前 split 不匹配的数据样本
        if sample['split'] != split:
            continue

        # 根据 sample 的 ann_id 获取对应的目标标注（bbox、segmentation、类别等）
        sample_annotation = anno_id2info[sample['ann_id']]

        # 根据 sample 的 image_id 获取对应的图像信息（文件名、尺寸等）
        sample_image = img_id2info[sample['image_id']]

        # ----------- 整理输出格式 -----------
        # 每个样本包含：
        # - image: 图像文件名
        # - image_info: 原始 COCO 图像信息（包含 width/height/id 等）
        # - instruction: 自然语言描述句子（sentences 字段）
        # - anns: 对应目标标注（列表形式，为兼容多个目标情况）
        # - new_img_id: 为该样本分配的新编号
        outputs.append(
            {
                'image': sample_image['file_name'],
                'image_info': sample_image,
                'instruction': sample['sentences'],
                'anns': [sample_annotation],
                'new_img_id': new_img_id,
            }
        )
        new_img_id += 1  # 每处理一个样本递增编号

    # ----------- 保存结果为 JSON 文件 -----------
    with open(save_path, 'w') as f:
        json.dump(outputs, f)  # 将 outputs 列表序列化为 JSON 文件
    print(f'Saving at {save_path}. Total sample: {len(outputs)}.')
    # 打印保存路径及样本总数


# ======================== 主程序入口 ========================
if __name__ == '__main__':
    # 根目录路径，根据你本地的实际情况修改
    root_path = 'datasets/refer_seg'

    # 数据集名称列表：RefCOCO / RefCOCO+ / RefCOCOg
    datasets = ['refcoco', 'refcoco+', 'refcocog']

    # 默认划分列表：RefCOCO 与 RefCOCO+ 拥有 train/val/testA/testB 四个划分
    splits = ['train', 'val', 'testA', 'testB']

    # ----------- 遍历每个数据集 -----------
    for dataset in datasets:

        # RefCOCOg 数据集的划分略有不同（没有 testA/testB）
        if dataset == 'refcocog':
            splits = ['train', 'val', 'test']

        # ----------- 遍历当前数据集的每个划分 -----------
        for split in splits:
            # instance.json 文件路径
            instance_path = os.path.join(root_path, f'{dataset}', 'instances.json')

            # 根据数据集名称选择不同的引用文件：
            #   refcoco/refcoco+ 使用 UNC 标注（refs(unc).p）
            #   refcocog 使用 UMD 标注（refs(umd).p）
            if dataset == 'refcocog':
                refs_name = 'refs(umd).p'
            else:
                refs_name = 'refs(unc).p'

            # 拼接引用文件路径
            refs_path = os.path.join(root_path, f'{dataset}', refs_name)

            # 拼接保存路径（输出文件名例如 train_psalm.json）
            save_path = os.path.join(root_path, f'{dataset}', f'{split}_psalm.json')

            # 打印当前处理进度信息
            print(f'Processing {dataset}: {split}...')

            # 调用核心函数进行数据转换与保存
            build_referring_dataset(instance_path, refs_path, split, save_path)

    # 所有数据集与划分处理完成后打印结束提示
    print(f'Done')
