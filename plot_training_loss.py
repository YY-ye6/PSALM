#!/usr/bin/env python3
"""
训练Loss可视化脚本
分析并绘制RefCOCO训练过程中的各项Loss趋势图
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path

# 设置中文字体支持
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial']
matplotlib.rcParams['axes.unicode_minus'] = False

# 设置绘图风格
plt.style.use('seaborn-v0_8-darkgrid')

def smooth_curve(data, window=50):
    """使用滑动平均平滑曲线"""
    if len(data) < window:
        return data
    cumsum = np.cumsum(np.insert(data, 0, 0))
    return (cumsum[window:] - cumsum[:-window]) / window

def plot_losses():
    """绘制训练Loss趋势图"""

    # 读取数据
    print("📖 正在读取Loss数据...")
    total_loss = np.loadtxt('/tmp/total_loss.txt')
    loss_mask = np.loadtxt('/tmp/loss_mask.txt')
    loss_dice = np.loadtxt('/tmp/loss_dice.txt')
    loss_seg = np.loadtxt('/tmp/loss_seg_class.txt')

    print(f"✅ 数据读取完成:")
    print(f"   - Total Loss: {len(total_loss)} 个样本")
    print(f"   - Mask Loss: {len(loss_mask)} 个样本")
    print(f"   - Dice Loss: {len(loss_dice)} 个样本")
    print(f"   - SEG Class Loss: {len(loss_seg)} 个样本")

    # 创建figure和subplots
    fig = plt.figure(figsize=(20, 12))

    # ==================== 1. 总体Loss趋势 ====================
    ax1 = plt.subplot(2, 3, 1)
    steps = np.arange(len(total_loss)) * 10  # 每10步记录一次
    ax1.plot(steps, total_loss, alpha=0.3, color='blue', linewidth=0.5, label='原始数据')

    # 平滑曲线
    smoothed = smooth_curve(total_loss, window=50)
    steps_smooth = np.arange(len(smoothed)) * 10 + 50 * 10 // 2  # 调整起始位置
    ax1.plot(steps_smooth, smoothed, color='blue', linewidth=2, label='平滑曲线 (窗口=50)')

    ax1.set_xlabel('训练步数', fontsize=12)
    ax1.set_ylabel('Loss值', fontsize=12)
    ax1.set_title('总体Loss趋势 (Total Loss)', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 添加统计信息
    ax1.text(0.02, 0.98, f'初始: {total_loss[:100].mean():.2f}\n'
                          f'最终: {total_loss[-100:].mean():.2f}\n'
                          f'下降: {(total_loss[:100].mean() - total_loss[-100:].mean()) / total_loss[:100].mean() * 100:.1f}%',
             transform=ax1.transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
             fontsize=10)

    # ==================== 2. Mask Loss趋势 ====================
    ax2 = plt.subplot(2, 3, 2)
    steps_detail = np.arange(len(loss_mask))
    # 每隔100个点采样一次以减少数据量
    sample_rate = 100
    sampled_steps = steps_detail[::sample_rate]
    sampled_mask = loss_mask[::sample_rate]

    ax2.plot(sampled_steps, sampled_mask, alpha=0.3, color='green', linewidth=0.5, label='采样数据')

    # 平滑曲线
    window = 1000
    smoothed_mask = smooth_curve(loss_mask, window=window)
    steps_smooth_detail = np.arange(len(smoothed_mask)) + window // 2
    ax2.plot(steps_smooth_detail, smoothed_mask, color='green', linewidth=2, label='平滑曲线 (窗口=1000)')

    ax2.set_xlabel('训练步数', fontsize=12)
    ax2.set_ylabel('Loss值', fontsize=12)
    ax2.set_title('掩码Loss趋势 (Mask Loss)', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 添加统计信息
    ax2.text(0.02, 0.98, f'初始: {loss_mask[:1000].mean():.2f}\n'
                          f'最终: {loss_mask[-10000:].mean():.2f}\n'
                          f'下降: {(loss_mask[:1000].mean() - loss_mask[-10000:].mean()) / loss_mask[:1000].mean() * 100:.1f}%',
             transform=ax2.transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5),
             fontsize=10)

    # ==================== 3. Dice Loss趋势 ====================
    ax3 = plt.subplot(2, 3, 3)
    sampled_dice = loss_dice[::sample_rate]

    ax3.plot(sampled_steps, sampled_dice, alpha=0.3, color='red', linewidth=0.5, label='采样数据')

    # 平滑曲线
    smoothed_dice = smooth_curve(loss_dice, window=window)
    steps_smooth_dice = np.arange(len(smoothed_dice)) + window // 2
    ax3.plot(steps_smooth_dice, smoothed_dice, color='red', linewidth=2, label='平滑曲线 (窗口=1000)')

    ax3.set_xlabel('训练步数', fontsize=12)
    ax3.set_ylabel('Loss值', fontsize=12)
    ax3.set_title('Dice Loss趋势', fontsize=14, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 添加统计信息
    ax3.text(0.02, 0.98, f'初始: {loss_dice[:1000].mean():.2f}\n'
                          f'最终: {loss_dice[-10000:].mean():.2f}\n'
                          f'下降: {(loss_dice[:1000].mean() - loss_dice[-10000:].mean()) / loss_dice[:1000].mean() * 100:.1f}%',
             transform=ax3.transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5),
             fontsize=10)

    # ==================== 4. SEG Class Loss趋势 ====================
    ax4 = plt.subplot(2, 3, 4)
    sampled_seg = loss_seg[::sample_rate]

    ax4.plot(sampled_steps, sampled_seg, alpha=0.3, color='purple', linewidth=0.5, label='采样数据')

    # 平滑曲线
    smoothed_seg = smooth_curve(loss_seg, window=window)
    steps_smooth_seg = np.arange(len(smoothed_seg)) + window // 2
    ax4.plot(steps_smooth_seg, smoothed_seg, color='purple', linewidth=2, label='平滑曲线 (窗口=1000)')

    ax4.set_xlabel('训练步数', fontsize=12)
    ax4.set_ylabel('Loss值', fontsize=12)
    ax4.set_title('分割分类Loss趋势 (SEG Class Loss)', fontsize=14, fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    # 添加统计信息
    ax4.text(0.02, 0.98, f'初始: {loss_seg[:1000].mean():.2f}\n'
                          f'最终: {loss_seg[-10000:].mean():.2f}\n'
                          f'下降: {(loss_seg[:1000].mean() - loss_seg[-10000:].mean()) / loss_seg[:1000].mean() * 100:.1f}%',
             transform=ax4.transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='plum', alpha=0.5),
             fontsize=10)

    # ==================== 5. 所有Loss对比 ====================
    ax5 = plt.subplot(2, 3, 5)

    # 归一化以便对比
    def normalize(data):
        return (data - data.min()) / (data.max() - data.min())

    # 找到最短的数据长度，统一裁剪
    min_length = min(len(loss_mask), len(loss_dice), len(loss_seg))
    loss_mask_trim = loss_mask[:min_length]
    loss_dice_trim = loss_dice[:min_length]
    loss_seg_trim = loss_seg[:min_length]

    # 归一化并平滑
    norm_mask_smooth = smooth_curve(normalize(loss_mask_trim), window=window)
    norm_dice_smooth = smooth_curve(normalize(loss_dice_trim), window=window)
    norm_seg_smooth = smooth_curve(normalize(loss_seg_trim), window=window)
    steps_norm_smooth = np.arange(len(norm_mask_smooth)) + window // 2

    ax5.plot(steps_norm_smooth, norm_mask_smooth,
             color='green', linewidth=2, label='Mask Loss (归一化)', alpha=0.8)
    ax5.plot(steps_norm_smooth, norm_dice_smooth,
             color='red', linewidth=2, label='Dice Loss (归一化)', alpha=0.8)
    ax5.plot(steps_norm_smooth, norm_seg_smooth,
             color='purple', linewidth=2, label='SEG Class Loss (归一化)', alpha=0.8)

    ax5.set_xlabel('训练步数', fontsize=12)
    ax5.set_ylabel('归一化Loss值 [0, 1]', fontsize=12)
    ax5.set_title('各Loss组件对比 (归一化)', fontsize=14, fontweight='bold')
    ax5.legend()
    ax5.grid(True, alpha=0.3)

    # ==================== 6. Loss分布箱线图 ====================
    ax6 = plt.subplot(2, 3, 6)

    # 分段统计
    segments = 5
    segment_size = len(total_loss) // segments
    loss_segments = []
    labels = []

    for i in range(segments):
        start = i * segment_size
        end = (i + 1) * segment_size if i < segments - 1 else len(total_loss)
        loss_segments.append(total_loss[start:end])
        epoch_range = f'{i*0.7:.1f}-{(i+1)*0.7:.1f}'
        labels.append(f'Epoch\n{epoch_range}')

    bp = ax6.boxplot(loss_segments, labels=labels, patch_artist=True,
                     boxprops=dict(facecolor='lightblue', alpha=0.7),
                     medianprops=dict(color='red', linewidth=2),
                     whiskerprops=dict(linewidth=1.5),
                     capprops=dict(linewidth=1.5))

    ax6.set_ylabel('Loss值', fontsize=12)
    ax6.set_title('不同训练阶段Loss分布', fontsize=14, fontweight='bold')
    ax6.grid(True, alpha=0.3, axis='y')

    # 整体标题
    fig.suptitle('RefCOCO 训练Loss趋势分析\n训练日志: train_refcoco_20251106_210123.log',
                 fontsize=16, fontweight='bold', y=0.995)

    plt.tight_layout(rect=[0, 0, 1, 0.99])

    # 保存图片
    output_path = Path('/data/liuziye/PSALM/training_loss_analysis.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\n✅ 图片已保存到: {output_path}")

    # 同时保存为PDF格式（高质量）
    pdf_path = Path('/data/liuziye/PSALM/training_loss_analysis.pdf')
    plt.savefig(pdf_path, dpi=300, bbox_inches='tight', facecolor='white', format='pdf')
    print(f"✅ PDF已保存到: {pdf_path}")

    # 显示图片（如果在支持GUI的环境中）
    try:
        plt.show()
    except:
        print("⚠️  当前环境不支持图形显示，但图片已成功保存")

def print_summary():
    """打印训练总结"""
    print("\n" + "="*60)
    print("📊 训练Loss统计摘要")
    print("="*60)

    total_loss = np.loadtxt('/tmp/total_loss.txt')
    loss_mask = np.loadtxt('/tmp/loss_mask.txt')
    loss_dice = np.loadtxt('/tmp/loss_dice.txt')
    loss_seg = np.loadtxt('/tmp/loss_seg_class.txt')

    metrics = [
        ('总体Loss (Total)', total_loss),
        ('掩码Loss (Mask)', loss_mask),
        ('Dice Loss', loss_dice),
        ('分割分类Loss (SEG)', loss_seg)
    ]

    for name, data in metrics:
        init_mean = data[:1000].mean() if len(data) > 1000 else data[:len(data)//10].mean()
        final_mean = data[-10000:].mean() if len(data) > 10000 else data[-len(data)//10:].mean()
        reduction = (init_mean - final_mean) / init_mean * 100

        print(f"\n{name}:")
        print(f"  初始均值: {init_mean:.4f}")
        print(f"  最终均值: {final_mean:.4f}")
        print(f"  下降幅度: {reduction:.2f}%")
        print(f"  当前最小值: {data.min():.4f}")
        print(f"  当前最大值: {data.max():.4f}")

    print("\n" + "="*60)

if __name__ == "__main__":
    print("🚀 开始绘制训练Loss趋势图...")
    print("="*60)

    # 检查数据文件是否存在
    required_files = [
        '/tmp/total_loss.txt',
        '/tmp/loss_mask.txt',
        '/tmp/loss_dice.txt',
        '/tmp/loss_seg_class.txt'
    ]

    missing_files = [f for f in required_files if not Path(f).exists()]
    if missing_files:
        print("❌ 错误: 以下数据文件缺失:")
        for f in missing_files:
            print(f"   - {f}")
        print("\n请先运行数据提取命令生成这些文件")
        exit(1)

    # 打印统计摘要
    print_summary()

    # 绘制图表
    print("\n🎨 正在生成可视化图表...")
    plot_losses()

    print("\n✨ 完成! 训练Loss分析图已生成")
    print("="*60)
