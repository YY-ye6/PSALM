"""
COCO实例分割数据集转换脚本
功能：将COCO格式的实例分割标注文件转换为PSALM模型训练所需的格式
输出：每个图像与指令配对，包含相关的标注信息（边界框、分割掩码等）
"""

import json
from pycocotools.coco import COCO
from tqdm import tqdm
import concurrent.futures

if __name__ == '__main__':
    # 定义指令和对应的类别列表
    # 键：指令文本（用于指导模型进行分割任务）
    # 值：该指令对应的所有COCO类别名称列表（80个类别）
    instrutions = {
        'Please segment all of objects in this image': [
            'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
            'train', 'truck', 'boat', 'traffic light', 'fire hydrant',
            'stop sign', 'parking meter', 'bench', 'bird', 'cat',
            'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear',
            'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag',
            'tie', 'suitcase', 'frisbee', 'skis', 'snowboard',
            'sports ball', 'kite', 'baseball bat', 'baseball glove',
            'skateboard', 'surfboard', 'tennis racket', 'bottle',
            'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl',
            'banana', 'apple', 'sandwich', 'orange', 'broccoli',
            'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
            'couch', 'potted plant', 'bed', 'dining table', 'toilet',
            'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
            'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book',
            'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
        ]
    }
    
    # COCO数据集的类别ID列表（共80个类别，注意ID不连续）
    # 这些ID对应COCO数据集中实际使用的类别ID
    coco_class_ids = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17,
        18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34,
        35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49,
        50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
        64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81,
        82, 84, 85, 86, 87, 88, 89, 90
    ]
    
    # 创建COCO类别ID到连续ID的映射字典（当前代码中未使用）
    coco_id_to_cont_id = {coco_id: cont_id for cont_id, coco_id in enumerate(coco_class_ids)}

    # 处理训练集和验证集
    splits = ['train','val']
    for split in splits:
        # 输入：COCO格式的标注文件路径
        coco_path = 'datasets/coco/annotations/instances_{}2017.json'.format(split)
        print(coco_path)
        
        # 输出：PSALM格式的数据集文件路径
        output_file = 'datasets/coco/instance_{}_psalm.json'.format(split)
        
        # 加载COCO标注文件
        coco = COCO(coco_path)

        # 初始化自定义数据集列表
        custom_dataset = []
        
        # 提取所有指令中涉及的所有类别名称（去重）
        all_classes = set(class_name for classes in instrutions.values() for class_name in classes)

        # 为转换后的数据集分配新的图像ID（从0开始）
        new_img_id = 0

        # 遍历COCO数据集中的每一张图像
        for img_id in tqdm(coco.imgs):
            # 获取图像的基本信息（文件名、宽高、ID等）
            img_info = coco.imgs[img_id]

            # 为当前图像构建类别到标注的映射字典
            # 键：类别名称，值：该类别在当前图像中的所有标注列表
            class_to_anns = {}
            for class_name in all_classes:
                masks = []  # 未使用的变量
                # 根据类别名称获取对应的类别ID
                cat_id = coco.getCatIds(catNms=[class_name])
                # 获取当前图像中该类别的所有标注ID
                ann_ids = coco.getAnnIds(imgIds=img_id, catIds=cat_id)
                # 加载标注信息（包含边界框、分割掩码等）
                anns = coco.loadAnns(ann_ids)

                # 如果该类别在当前图像中存在标注，则保存到字典中
                if anns:
                    class_to_anns[class_name] = anns

            # 遍历每个指令及其对应的类别列表
            for instruction, classes in instrutions.items():
                # 检查当前图像中是否存在该指令对应的任何类别
                if any(class_name in class_to_anns for class_name in classes):
                    # 如果存在匹配的类别，创建包含标注的数据集条目
                    custom_dataset.append({
                        'image': img_info['file_name'],  # 图像文件名
                        'image_info': img_info,  # 图像的完整信息（宽、高、ID等）
                        'instruction': instruction,  # 指令文本
                        'new_img_id': new_img_id,  # 新的图像ID
                        # 收集所有匹配类别的标注信息
                        'anns': [ann for class_name in classes if class_name in class_to_anns for ann in
                                 class_to_anns[class_name]],
                        # 收集所有匹配类别的名称（每个标注对应一个类别名称）
                        'mask_classes': [class_name for class_name in classes if class_name in class_to_anns for mask in
                                         class_to_anns[class_name]],
                        # 收集所有匹配类别的ID（每个标注对应一个类别ID）
                        'mask_classes_id': [coco.getCatIds(catNms=[class_name]) for class_name in classes if
                                            class_name in class_to_anns for mask in class_to_anns[class_name]]
                    })
                    new_img_id += 1
                else:
                    # 如果图像中不存在匹配的类别，仍然创建条目但标注为空
                    # 这样可以确保每个图像都有对应的数据集条目
                    custom_dataset.append({
                        'image': img_info['file_name'],
                        'image_info': img_info,
                        'instruction': instruction,
                        'new_img_id': new_img_id,
                        'anns': [],  # 空标注列表
                        'mask_classes': [],  # 空类别列表
                        'mask_classes_id': []  # 空类别ID列表
                    })
                    new_img_id += 1

        # 将转换后的数据集保存为JSON文件
        with open(output_file, 'w') as f:
            json.dump(custom_dataset, f, indent=2)

        # 打印保存信息
        print('dataset save in {}, max new_img_id: {}'.format(output_file,new_img_id))
