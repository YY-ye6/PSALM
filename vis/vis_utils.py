"""
可视化辅助工具函数
提供用于生成分割掩码可视化的各种实用函数
"""

import cv2
import numpy as np
from typing import Tuple, List, Optional
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb


class ColorPalette:
    """颜色调色板"""

    @staticmethod
    def get_color_map(num_colors=256):
        """生成区分度高的颜色映射"""
        colors = []
        for i in range(num_colors):
            hue = i / num_colors
            saturation = 0.9
            value = 0.9
            rgb = hsv_to_rgb([hue, saturation, value])
            bgr = tuple(int(x * 255) for x in rgb[::-1])
            colors.append(bgr)
        return colors

    @staticmethod
    def get_distinct_colors(n=20):
        """获取N种视觉上区分度高的颜色（BGR格式）"""
        colors = [
            (0, 255, 0),      # 绿色
            (0, 0, 255),      # 红色
            (255, 0, 0),      # 蓝色
            (0, 255, 255),    # 黄色
            (255, 0, 255),    # 品红
            (255, 255, 0),    # 青色
            (128, 0, 255),    # 紫色
            (0, 128, 255),    # 橙色
            (255, 128, 0),    # 浅蓝
            (0, 255, 128),    # 春绿
            (128, 255, 0),    # 黄绿
            (255, 0, 128),    # 玫红
            (64, 64, 255),    # 暗红
            (64, 255, 64),    # 亮绿
            (255, 64, 64),    # 浅红
            (192, 192, 0),    # 橄榄绿
            (192, 0, 192),    # 紫罗兰
            (0, 192, 192),    # 暗青
            (128, 128, 128),  # 灰色
            (255, 255, 255),  # 白色
        ]
        while len(colors) < n:
            colors.extend(colors)
        return colors[:n]


class MaskVisualizer:
    """掩码可视化工具类"""

    def __init__(self, alpha=0.5, mask_color=(0, 255, 0), line_thickness=3):
        self.alpha = alpha
        self.mask_color = mask_color
        self.line_thickness = line_thickness

    def overlay_mask(self, image: np.ndarray, mask: np.ndarray,
                     color: Optional[Tuple[int, int, int]] = None,
                     alpha: Optional[float] = None) -> np.ndarray:
        """
        在图像上叠加半透明掩码

        Args:
            image: 原始图像 (H, W, 3)
            mask: 二值掩码 (H, W)
            color: BGR颜色元组，默认使用self.mask_color
            alpha: 透明度，默认使用self.alpha

        Returns:
            叠加后的图像
        """
        if color is None:
            color = self.mask_color
        if alpha is None:
            alpha = self.alpha

        overlay = image.copy()
        mask_bool = mask.astype(bool)
        overlay[mask_bool] = color
        result = cv2.addWeighted(image, 1 - alpha, overlay, alpha, 0)
        return result

    def overlay_multiple_masks(self, image: np.ndarray,
                               masks: List[np.ndarray],
                               colors: Optional[List[Tuple[int, int, int]]] = None,
                               alpha: float = 0.5) -> np.ndarray:
        """
        在图像上叠加多个掩码，每个掩码使用不同颜色

        Args:
            image: 原始图像
            masks: 掩码列表
            colors: 颜色列表，如果为None则自动生成
            alpha: 透明度

        Returns:
            叠加后的图像
        """
        if colors is None:
            colors = ColorPalette.get_distinct_colors(len(masks))

        result = image.copy()
        for mask, color in zip(masks, colors):
            result = self.overlay_mask(result, mask, color, alpha)
        return result

    def draw_contour(self, image: np.ndarray, mask: np.ndarray,
                     color: Tuple[int, int, int] = (0, 0, 255),
                     thickness: Optional[int] = None) -> np.ndarray:
        """
        绘制掩码边缘轮廓

        Args:
            image: 原始图像
            mask: 二值掩码
            color: 轮廓颜色（BGR）
            thickness: 线条粗细

        Returns:
            绘制了轮廓的图像
        """
        if thickness is None:
            thickness = self.line_thickness

        result = image.copy()
        mask_uint8 = mask.astype(np.uint8)
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(result, contours, -1, color, thickness)
        return result

    def draw_filled_contour(self, image: np.ndarray, mask: np.ndarray,
                           fill_color: Tuple[int, int, int] = (0, 255, 0),
                           border_color: Tuple[int, int, int] = (0, 0, 255),
                           alpha: float = 0.5,
                           border_thickness: int = 2) -> np.ndarray:
        """
        绘制带边缘的填充掩码

        Args:
            image: 原始图像
            mask: 二值掩码
            fill_color: 填充颜色
            border_color: 边缘颜色
            alpha: 填充透明度
            border_thickness: 边缘厚度

        Returns:
            处理后的图像
        """
        # 先填充
        result = self.overlay_mask(image, mask, fill_color, alpha)
        # 再绘制边缘
        result = self.draw_contour(result, mask, border_color, border_thickness)
        return result

    def create_side_by_side(self, images: List[np.ndarray],
                           titles: Optional[List[str]] = None,
                           gap: int = 10,
                           title_height: int = 40) -> np.ndarray:
        """
        将多张图像横向拼接，可选添加标题

        Args:
            images: 图像列表
            titles: 标题列表
            gap: 图像间隔（像素）
            title_height: 标题区域高度

        Returns:
            拼接后的图像
        """
        if not images:
            return np.array([])

        # 确保所有图像高度一致
        max_height = max(img.shape[0] for img in images)
        resized_images = []
        for img in images:
            if img.shape[0] != max_height:
                # 等比例缩放
                scale = max_height / img.shape[0]
                new_width = int(img.shape[1] * scale)
                resized = cv2.resize(img, (new_width, max_height))
                resized_images.append(resized)
            else:
                resized_images.append(img)

        # 添加标题区域
        if titles:
            titled_images = []
            for img, title in zip(resized_images, titles):
                # 创建标题区域
                title_area = np.ones((title_height, img.shape[1], 3), dtype=np.uint8) * 240
                # 添加文字
                text_size = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
                text_x = (img.shape[1] - text_size[0]) // 2
                text_y = (title_height + text_size[1]) // 2
                cv2.putText(title_area, title, (text_x, text_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                # 拼接标题和图像
                titled_img = np.vstack([title_area, img])
                titled_images.append(titled_img)
            resized_images = titled_images

        # 添加间隔并横向拼接
        final_images = []
        for i, img in enumerate(resized_images):
            final_images.append(img)
            if i < len(resized_images) - 1:
                # 添加间隔
                gap_img = np.ones((img.shape[0], gap, 3), dtype=np.uint8) * 255
                final_images.append(gap_img)

        result = np.hstack(final_images)
        return result

    def add_text_with_background(self, image: np.ndarray, text: str,
                                 position: Tuple[int, int] = (10, 30),
                                 font_scale: float = 0.8,
                                 text_color: Tuple[int, int, int] = (255, 255, 255),
                                 bg_color: Tuple[int, int, int] = (0, 0, 0),
                                 thickness: int = 2,
                                 padding: int = 5) -> np.ndarray:
        """
        在图像上添加带背景的文本

        Args:
            image: 原始图像
            text: 文本内容
            position: 文本位置（左下角）
            font_scale: 字体大小
            text_color: 文字颜色
            bg_color: 背景颜色
            thickness: 字体粗细
            padding: 背景边距

        Returns:
            添加了文本的图像
        """
        result = image.copy()
        font = cv2.FONT_HERSHEY_SIMPLEX

        # 获取文本尺寸
        (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)

        # 绘制背景矩形
        x, y = position
        cv2.rectangle(result,
                     (x - padding, y - text_height - padding),
                     (x + text_width + padding, y + baseline + padding),
                     bg_color, -1)

        # 绘制文本
        cv2.putText(result, text, position, font, font_scale, text_color, thickness, cv2.LINE_AA)

        return result

    def add_legend(self, image: np.ndarray,
                  labels: List[str],
                  colors: List[Tuple[int, int, int]],
                  position: str = 'top-right',
                  box_size: int = 20,
                  padding: int = 10,
                  font_scale: float = 0.6) -> np.ndarray:
        """
        在图像上添加图例

        Args:
            image: 原始图像
            labels: 标签列表
            colors: 颜色列表
            position: 位置 ('top-right', 'top-left', 'bottom-right', 'bottom-left')
            box_size: 颜色框大小
            padding: 边距
            font_scale: 字体大小

        Returns:
            添加了图例的图像
        """
        result = image.copy()
        h, w = image.shape[:2]

        # 计算图例尺寸
        max_text_width = max(cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                            font_scale, 1)[0][0] for label in labels)
        legend_width = box_size + padding + max_text_width + 2 * padding
        legend_height = len(labels) * (box_size + padding) + padding

        # 确定图例位置
        if position == 'top-right':
            x_start, y_start = w - legend_width - padding, padding
        elif position == 'top-left':
            x_start, y_start = padding, padding
        elif position == 'bottom-right':
            x_start, y_start = w - legend_width - padding, h - legend_height - padding
        else:  # bottom-left
            x_start, y_start = padding, h - legend_height - padding

        # 绘制图例背景
        cv2.rectangle(result,
                     (x_start, y_start),
                     (x_start + legend_width, y_start + legend_height),
                     (255, 255, 255), -1)
        cv2.rectangle(result,
                     (x_start, y_start),
                     (x_start + legend_width, y_start + legend_height),
                     (0, 0, 0), 2)

        # 绘制每个图例项
        for i, (label, color) in enumerate(zip(labels, colors)):
            y_offset = y_start + padding + i * (box_size + padding)

            # 绘制颜色框
            cv2.rectangle(result,
                         (x_start + padding, y_offset),
                         (x_start + padding + box_size, y_offset + box_size),
                         color, -1)
            cv2.rectangle(result,
                         (x_start + padding, y_offset),
                         (x_start + padding + box_size, y_offset + box_size),
                         (0, 0, 0), 1)

            # 绘制文本
            text_x = x_start + padding * 2 + box_size
            text_y = y_offset + box_size - 5
            cv2.putText(result, label, (text_x, text_y),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 1, cv2.LINE_AA)

        return result


def compute_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """
    计算两个掩码的IoU（Intersection over Union）

    Args:
        pred_mask: 预测掩码 (H, W)
        gt_mask: 真实掩码 (H, W)

    Returns:
        IoU值 (0.0 - 1.0)
    """
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()

    if union == 0:
        return 1.0 if intersection == 0 else 0.0

    return float(intersection / union)


def compute_dice(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """
    计算Dice系数

    Args:
        pred_mask: 预测掩码
        gt_mask: 真实掩码

    Returns:
        Dice系数 (0.0 - 1.0)
    """
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    pred_sum = pred_mask.sum()
    gt_sum = gt_mask.sum()

    if pred_sum + gt_sum == 0:
        return 1.0 if intersection == 0 else 0.0

    return float(2 * intersection / (pred_sum + gt_sum))


def resize_mask(mask: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """
    调整掩码大小（使用最近邻插值保持二值性质）

    Args:
        mask: 输入掩码
        target_size: 目标尺寸 (width, height)

    Returns:
        调整后的掩码
    """
    return cv2.resize(mask.astype(np.uint8), target_size, interpolation=cv2.INTER_NEAREST)


def create_colorful_mask_visualization(mask: np.ndarray, num_instances: int) -> np.ndarray:
    """
    为实例分割掩码创建彩色可视化

    Args:
        mask: 实例掩码，每个像素值代表实例ID (H, W)
        num_instances: 实例数量

    Returns:
        彩色可视化图像 (H, W, 3)
    """
    colors = ColorPalette.get_distinct_colors(num_instances + 1)
    h, w = mask.shape
    colored_mask = np.zeros((h, w, 3), dtype=np.uint8)

    for instance_id in range(1, num_instances + 1):
        colored_mask[mask == instance_id] = colors[instance_id]

    return colored_mask
