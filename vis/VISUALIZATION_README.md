# PSALM RefCOCO 可视化工具使用指南

本工具用于快速验证 PSALM RefCOCO 训练结果，生成分割掩码可视化图像。

## 功能特性

- ✅ 支持多种可视化模式（叠加、轮廓、对比）
- ✅ 自动计算 IoU 指标
- ✅ 显示指代表达式和置信度
- ✅ 批量处理并保存结果
- ✅ 生成详细的评估报告

## 快速开始

### 方法1: 使用快速启动脚本（推荐）

```bash
# 可视化最新的 checkpoint，生成 50 张图像
bash scripts/visualize.sh checkpoint-50000 50

# 可视化 checkpoint-54611，生成 100 张图像
bash scripts/visualize.sh checkpoint-54611 100

# 在 RefCOCO+ 验证集上测试
bash scripts/visualize.sh checkpoint-50000 50 refcoco+_val
```

### 方法2: 直接运行 Python 脚本

```bash
python visualize_refcoco_results.py \
    --checkpoint ./checkpoint/PSALM_refcoco/checkpoint-50000 \
    --json_path ./datasets/PSALM_data/refcoco/refcoco_val.json \
    --num_samples 50
```

## 参数说明

### 主要参数

| 参数 | 类型 | 默认值 | 说明 |
|-----|------|--------|------|
| `--checkpoint` | str | checkpoint-50000 | 模型 checkpoint 路径 |
| `--json_path` | str | refcoco_val.json | RefCOCO 验证集 JSON 路径 |
| `--image_folder` | str | ./datasets/coco/train2017 | COCO 图像目录 |
| `--num_samples` | int | 50 | 可视化的样本数量 |
| `--output_dir` | str | ./visualizations | 输出目录 |

### 可视化模式

使用 `--modes` 参数指定（逗号分隔，无空格）：

- **overlay**: 半透明掩码叠加在原图上
- **mask**: 纯掩码图（黑白）
- **contour**: 绘制掩码边缘轮廓
- **comparison**: 对比图（原图 | 预测 | GT）

```bash
# 同时生成三种模式
--modes overlay,contour,comparison

# 仅生成叠加效果
--modes overlay
```

### 可视化效果参数

| 参数 | 类型 | 默认值 | 说明 |
|-----|------|--------|------|
| `--show_text` | bool | True | 是否显示文本标注 |
| `--alpha` | float | 0.5 | 掩码透明度 (0.0-1.0) |
| `--mask_color` | str | "0,255,0" | 掩码颜色（BGR格式，绿色） |
| `--contour_color` | str | "0,0,255" | 轮廓颜色（BGR格式，红色） |
| `--show_gt` | bool | True | 是否显示 GT 掩码 |
| `--confidence_threshold` | float | 0.0 | 最低置信度阈值 |

## 完整使用示例

### 示例1: 基础可视化

```bash
python visualize_refcoco_results.py \
    --checkpoint ./checkpoint/PSALM_refcoco/checkpoint-50000 \
    --num_samples 50
```

### 示例2: 自定义颜色和透明度

```bash
python visualize_refcoco_results.py \
    --checkpoint ./checkpoint/PSALM_refcoco/checkpoint-50000 \
    --num_samples 100 \
    --alpha 0.6 \
    --mask_color "255,0,0" \
    --contour_color "0,255,255" \
    --modes overlay,contour
```

### 示例3: 高置信度预测

```bash
python visualize_refcoco_results.py \
    --checkpoint ./checkpoint/PSALM_refcoco/checkpoint-50000 \
    --num_samples 100 \
    --confidence_threshold 0.7 \
    --modes overlay,comparison
```

### 示例4: 在不同数据集上测试

```bash
# RefCOCO 验证集
bash scripts/visualize.sh checkpoint-50000 50 refcoco_val

# RefCOCO+ 验证集
bash scripts/visualize.sh checkpoint-50000 50 refcoco+_val

# RefCOCOg 验证集
bash scripts/visualize.sh checkpoint-50000 50 refcocog_val
```

## 输出结果

### 目录结构

```
visualizations/checkpoint-50000/
├── overlay/                 # 叠加半透明掩码
│   ├── 00000.jpg
│   ├── 00001.jpg
│   └── ...
├── contour/                # 边缘轮廓
│   ├── 00000.jpg
│   └── ...
├── comparison/             # 对比图（原图|预测|GT）
│   ├── 00000.jpg
│   └── ...
└── metrics.txt             # 评估指标统计
```

### 指标文件示例

`metrics.txt` 包含以下信息：

```
RefCOCO Visualization Metrics
==================================================
Checkpoint: ./checkpoint/PSALM_refcoco/checkpoint-50000
Dataset: ./datasets/PSALM_data/refcoco/refcoco_val.json
Number of samples: 50

Mean IoU: 0.7234
Median IoU: 0.7456
Std IoU: 0.1523
Min IoU: 0.3421
Max IoU: 0.9678

IoU Distribution:
  IoU >= 0.5: 45/50 (90.0%)
  IoU >= 0.6: 42/50 (84.0%)
  IoU >= 0.7: 35/50 (70.0%)
  IoU >= 0.8: 18/50 (36.0%)
  IoU >= 0.9: 5/50 (10.0%)
```

## 可视化效果说明

### 1. Overlay 模式（叠加）

- 在原图上叠加半透明绿色掩码
- 显示指代表达式和 IoU 分数
- 适合快速查看分割效果

### 2. Contour 模式（轮廓）

- 仅绘制掩码边缘红色轮廓
- 保留原图细节
- 适合检查边界准确性

### 3. Comparison 模式（对比）

- 三栏对比：原图 | 预测（绿色） | GT（红色）
- 便于直观比较预测与真实标注
- 底部显示完整的指代表达式

## 进阶使用

### 批量比较多个 Checkpoint

```bash
# 创建对比脚本
for ckpt in checkpoint-40000 checkpoint-45000 checkpoint-50000; do
    bash scripts/visualize.sh $ckpt 50
done

# 查看结果
ls -d visualizations/checkpoint-*/metrics.txt
```

### 筛选特定类型的样本

修改 `visualize_refcoco_results.py` 添加过滤逻辑：

```python
# 示例：只可视化 IoU < 0.5 的困难样本
if iou >= 0.5:
    continue
```

### 生成视频演示

```bash
# 使用 ffmpeg 将图像合成视频
cd visualizations/checkpoint-50000/overlay
ffmpeg -framerate 2 -pattern_type glob -i '*.jpg' \
    -c:v libx264 -pix_fmt yuv420p output.mp4
```

## 常见问题

### Q1: 报错 "Could not read image"

**原因**: 图像路径不正确

**解决**:
```bash
# 检查图像目录是否正确
ls ./datasets/coco/train2017/*.jpg | head -5

# 或者检查是否在 val2017
--image_folder ./datasets/coco/val2017
```

### Q2: 显存不足

**解决**:
```bash
# 减少 batch size（默认为1，已是最小）
# 或者减少可视化样本数量
--num_samples 10
```

### Q3: 生成速度慢

**解决**:
```bash
# 仅生成必要的可视化模式
--modes overlay

# 减少样本数量
--num_samples 20
```

### Q4: 文本显示不完整

**解决**: 修改 `visualize_refcoco_results.py` 中的文本截断长度：

```python
# 第 262 行附近
text_line2 = referring_text[:80] + "..."  # 改为更大的值，如 120
```

## 辅助工具

### vis_utils.py

提供可复用的可视化函数：

```python
from vis_utils import MaskVisualizer, ColorPalette, compute_iou

# 创建可视化器
visualizer = MaskVisualizer(alpha=0.5, mask_color=(0, 255, 0))

# 叠加掩码
result = visualizer.overlay_mask(image, mask)

# 绘制轮廓
result = visualizer.draw_contour(image, mask)

# 计算 IoU
iou = compute_iou(pred_mask, gt_mask)
```

## 最佳实践

1. **快速验证**: 先用 50 张图像验证，查看 `metrics.txt`
2. **全面评估**: 使用 500-1000 张图像进行完整评估
3. **错误分析**: 使用 `comparison` 模式查看预测与 GT 差异
4. **定期检查**: 每隔几千步可视化一次，跟踪训练进度

## 参考资料

- PSALM 项目主页: [链接]
- RefCOCO 数据集: https://github.com/lichengunc/refer
- 更多可视化示例: `./examples/visualizations/`

## 许可证

本工具遵循 PSALM 项目的许可证协议。
