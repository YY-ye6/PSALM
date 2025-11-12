#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Training Loss Visualization Script
Analyze and plot various loss trends during RefCOCO training
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path

# Set plot style
plt.style.use('seaborn-v0_8-darkgrid')
matplotlib.rcParams['font.family'] = 'DejaVu Sans'

def smooth_curve(data, window=50):
    """Smooth curve using moving average"""
    if len(data) < window:
        return data
    cumsum = np.cumsum(np.insert(data, 0, 0))
    return (cumsum[window:] - cumsum[:-window]) / window

def plot_losses():
    """Plot training loss trends"""

    # Load data
    print("Reading loss data...")
    total_loss = np.loadtxt('/tmp/total_loss.txt')
    loss_mask = np.loadtxt('/tmp/loss_mask.txt')
    loss_dice = np.loadtxt('/tmp/loss_dice.txt')
    loss_seg = np.loadtxt('/tmp/loss_seg_class.txt')

    print(f"Data loaded successfully:")
    print(f"   - Total Loss: {len(total_loss)} samples")
    print(f"   - Mask Loss: {len(loss_mask)} samples")
    print(f"   - Dice Loss: {len(loss_dice)} samples")
    print(f"   - SEG Class Loss: {len(loss_seg)} samples")

    # Create figure and subplots
    fig = plt.figure(figsize=(20, 12))

    # ==================== 1. Total Loss Trend ====================
    ax1 = plt.subplot(2, 3, 1)
    steps = np.arange(len(total_loss)) * 10  # Logged every 10 steps
    ax1.plot(steps, total_loss, alpha=0.3, color='blue', linewidth=0.5, label='Raw Data')

    # Smoothed curve
    smoothed = smooth_curve(total_loss, window=50)
    steps_smooth = np.arange(len(smoothed)) * 10 + 50 * 10 // 2  # Adjust starting position
    ax1.plot(steps_smooth, smoothed, color='blue', linewidth=2, label='Smoothed (window=50)')

    ax1.set_xlabel('Training Steps', fontsize=12)
    ax1.set_ylabel('Loss Value', fontsize=12)
    ax1.set_title('Total Loss Trend', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Add statistics
    ax1.text(0.02, 0.98, f'Initial: {total_loss[:100].mean():.2f}\n'
                          f'Final: {total_loss[-100:].mean():.2f}\n'
                          f'Reduction: {(total_loss[:100].mean() - total_loss[-100:].mean()) / total_loss[:100].mean() * 100:.1f}%',
             transform=ax1.transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
             fontsize=10)

    # ==================== 2. Mask Loss Trend ====================
    ax2 = plt.subplot(2, 3, 2)
    steps_detail = np.arange(len(loss_mask))
    # Sample every 100 points to reduce data volume
    sample_rate = 100
    sampled_steps = steps_detail[::sample_rate]
    sampled_mask = loss_mask[::sample_rate]

    ax2.plot(sampled_steps, sampled_mask, alpha=0.3, color='green', linewidth=0.5, label='Sampled Data')

    # Smoothed curve
    window = 1000
    smoothed_mask = smooth_curve(loss_mask, window=window)
    steps_smooth_detail = np.arange(len(smoothed_mask)) + window // 2
    ax2.plot(steps_smooth_detail, smoothed_mask, color='green', linewidth=2, label='Smoothed (window=1000)')

    ax2.set_xlabel('Training Steps', fontsize=12)
    ax2.set_ylabel('Loss Value', fontsize=12)
    ax2.set_title('Mask Loss Trend', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Add statistics
    ax2.text(0.02, 0.98, f'Initial: {loss_mask[:1000].mean():.2f}\n'
                          f'Final: {loss_mask[-10000:].mean():.2f}\n'
                          f'Reduction: {(loss_mask[:1000].mean() - loss_mask[-10000:].mean()) / loss_mask[:1000].mean() * 100:.1f}%',
             transform=ax2.transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5),
             fontsize=10)

    # ==================== 3. Dice Loss Trend ====================
    ax3 = plt.subplot(2, 3, 3)
    sampled_dice = loss_dice[::sample_rate]

    ax3.plot(sampled_steps, sampled_dice, alpha=0.3, color='red', linewidth=0.5, label='Sampled Data')

    # Smoothed curve
    smoothed_dice = smooth_curve(loss_dice, window=window)
    steps_smooth_dice = np.arange(len(smoothed_dice)) + window // 2
    ax3.plot(steps_smooth_dice, smoothed_dice, color='red', linewidth=2, label='Smoothed (window=1000)')

    ax3.set_xlabel('Training Steps', fontsize=12)
    ax3.set_ylabel('Loss Value', fontsize=12)
    ax3.set_title('Dice Loss Trend', fontsize=14, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # Add statistics
    ax3.text(0.02, 0.98, f'Initial: {loss_dice[:1000].mean():.2f}\n'
                          f'Final: {loss_dice[-10000:].mean():.2f}\n'
                          f'Reduction: {(loss_dice[:1000].mean() - loss_dice[-10000:].mean()) / loss_dice[:1000].mean() * 100:.1f}%',
             transform=ax3.transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5),
             fontsize=10)

    # ==================== 4. SEG Class Loss Trend ====================
    ax4 = plt.subplot(2, 3, 4)
    sampled_seg = loss_seg[::sample_rate]

    ax4.plot(sampled_steps, sampled_seg, alpha=0.3, color='purple', linewidth=0.5, label='Sampled Data')

    # Smoothed curve
    smoothed_seg = smooth_curve(loss_seg, window=window)
    steps_smooth_seg = np.arange(len(smoothed_seg)) + window // 2
    ax4.plot(steps_smooth_seg, smoothed_seg, color='purple', linewidth=2, label='Smoothed (window=1000)')

    ax4.set_xlabel('Training Steps', fontsize=12)
    ax4.set_ylabel('Loss Value', fontsize=12)
    ax4.set_title('SEG Class Loss Trend', fontsize=14, fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    # Add statistics
    ax4.text(0.02, 0.98, f'Initial: {loss_seg[:1000].mean():.2f}\n'
                          f'Final: {loss_seg[-10000:].mean():.2f}\n'
                          f'Reduction: {(loss_seg[:1000].mean() - loss_seg[-10000:].mean()) / loss_seg[:1000].mean() * 100:.1f}%',
             transform=ax4.transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='plum', alpha=0.5),
             fontsize=10)

    # ==================== 5. All Losses Comparison ====================
    ax5 = plt.subplot(2, 3, 5)

    # Normalize for comparison
    def normalize(data):
        return (data - data.min()) / (data.max() - data.min())

    # Find shortest data length and trim uniformly
    min_length = min(len(loss_mask), len(loss_dice), len(loss_seg))
    loss_mask_trim = loss_mask[:min_length]
    loss_dice_trim = loss_dice[:min_length]
    loss_seg_trim = loss_seg[:min_length]

    # Normalize and smooth
    norm_mask_smooth = smooth_curve(normalize(loss_mask_trim), window=window)
    norm_dice_smooth = smooth_curve(normalize(loss_dice_trim), window=window)
    norm_seg_smooth = smooth_curve(normalize(loss_seg_trim), window=window)
    steps_norm_smooth = np.arange(len(norm_mask_smooth)) + window // 2

    ax5.plot(steps_norm_smooth, norm_mask_smooth,
             color='green', linewidth=2, label='Mask Loss (normalized)', alpha=0.8)
    ax5.plot(steps_norm_smooth, norm_dice_smooth,
             color='red', linewidth=2, label='Dice Loss (normalized)', alpha=0.8)
    ax5.plot(steps_norm_smooth, norm_seg_smooth,
             color='purple', linewidth=2, label='SEG Class Loss (normalized)', alpha=0.8)

    ax5.set_xlabel('Training Steps', fontsize=12)
    ax5.set_ylabel('Normalized Loss [0, 1]', fontsize=12)
    ax5.set_title('Loss Components Comparison (Normalized)', fontsize=14, fontweight='bold')
    ax5.legend()
    ax5.grid(True, alpha=0.3)

    # ==================== 6. Loss Distribution Boxplot ====================
    ax6 = plt.subplot(2, 3, 6)

    # Segment statistics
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

    ax6.set_ylabel('Loss Value', fontsize=12)
    ax6.set_title('Loss Distribution Across Training Stages', fontsize=14, fontweight='bold')
    ax6.grid(True, alpha=0.3, axis='y')

    # Overall title
    fig.suptitle('RefCOCO Training Loss Trend Analysis\nLog: train_refcoco_20251106_210123.log',
                 fontsize=16, fontweight='bold', y=0.995)

    plt.tight_layout(rect=[0, 0, 1, 0.99])

    # Save figure
    output_path = Path('/data/liuziye/PSALM/training_loss_analysis.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\nImage saved to: {output_path}")

    # Also save as PDF (high quality)
    pdf_path = Path('/data/liuziye/PSALM/training_loss_analysis.pdf')
    plt.savefig(pdf_path, dpi=300, bbox_inches='tight', facecolor='white', format='pdf')
    print(f"PDF saved to: {pdf_path}")

    # Show plot (if in GUI environment)
    try:
        plt.show()
    except:
        print("Current environment does not support GUI display, but images saved successfully")

def print_summary():
    """Print training summary"""
    print("\n" + "="*60)
    print("Training Loss Statistics Summary")
    print("="*60)

    total_loss = np.loadtxt('/tmp/total_loss.txt')
    loss_mask = np.loadtxt('/tmp/loss_mask.txt')
    loss_dice = np.loadtxt('/tmp/loss_dice.txt')
    loss_seg = np.loadtxt('/tmp/loss_seg_class.txt')

    metrics = [
        ('Total Loss', total_loss),
        ('Mask Loss', loss_mask),
        ('Dice Loss', loss_dice),
        ('SEG Class Loss', loss_seg)
    ]

    for name, data in metrics:
        init_mean = data[:1000].mean() if len(data) > 1000 else data[:len(data)//10].mean()
        final_mean = data[-10000:].mean() if len(data) > 10000 else data[-len(data)//10:].mean()
        reduction = (init_mean - final_mean) / init_mean * 100

        print(f"\n{name}:")
        print(f"  Initial mean: {init_mean:.4f}")
        print(f"  Final mean: {final_mean:.4f}")
        print(f"  Reduction: {reduction:.2f}%")
        print(f"  Current min: {data.min():.4f}")
        print(f"  Current max: {data.max():.4f}")

    print("\n" + "="*60)

if __name__ == "__main__":
    print("Starting training loss trend visualization...")
    print("="*60)

    # Check if data files exist
    required_files = [
        '/tmp/total_loss.txt',
        '/tmp/loss_mask.txt',
        '/tmp/loss_dice.txt',
        '/tmp/loss_seg_class.txt'
    ]

    missing_files = [f for f in required_files if not Path(f).exists()]
    if missing_files:
        print("ERROR: Missing data files:")
        for f in missing_files:
            print(f"   - {f}")
        print("\nPlease run data extraction commands first to generate these files")
        exit(1)

    # Print statistics summary
    print_summary()

    # Plot charts
    print("\nGenerating visualization charts...")
    plot_losses()

    print("\nComplete! Training loss analysis charts generated")
    print("="*60)
