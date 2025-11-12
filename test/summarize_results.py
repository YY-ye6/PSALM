#!/usr/bin/env python3
"""
汇总所有测试集评估结果
"""

import os
import re
from pathlib import Path
from collections import defaultdict


def parse_result_file(file_path):
    """解析单个结果文件"""
    with open(file_path, 'r') as f:
        content = f.read()

    # 提取数据集名称和指标
    dataset_match = re.search(r'数据集:\s*(\S+)', content)
    giou_match = re.search(r'gIoU.*?:\s*([\d.]+)', content)
    ciou_match = re.search(r'cIoU.*?:\s*([\d.]+)', content)

    if dataset_match and giou_match and ciou_match:
        return {
            'dataset': dataset_match.group(1),
            'gIoU': float(giou_match.group(1)),
            'cIoU': float(ciou_match.group(1))
        }
    return None


def main():
    results_dir = Path("./test/results")

    # 查找所有结果文件
    result_files = list(results_dir.glob("*.txt"))

    if not result_files:
        print("❌ 未找到任何结果文件")
        print(f"请确保在 {results_dir} 目录下有评估结果")
        return

    # 解析所有结果
    all_results = []
    for file_path in sorted(result_files):
        result = parse_result_file(file_path)
        if result:
            all_results.append(result)

    if not all_results:
        print("❌ 无法解析结果文件")
        return

    # 打印汇总
    print("=" * 80)
    print("PSALM 测试集评估结果汇总")
    print("=" * 80)
    print()

    # 分类别统计
    refcoco_results = []
    refcoco_plus_results = []
    refcocog_results = []

    print("📊 各测试集详细结果:")
    print("-" * 80)
    print(f"{'数据集':<25} {'gIoU':>12} {'cIoU':>12}")
    print("-" * 80)

    for result in all_results:
        dataset = result['dataset']
        giou = result['gIoU']
        ciou = result['cIoU']

        print(f"{dataset:<25} {giou:>12.4f} {ciou:>12.4f}")

        # 分类
        if 'refcoco_test' in dataset and 'refcoco+' not in dataset and 'refcocog' not in dataset:
            refcoco_results.append(result)
        elif 'refcoco+_test' in dataset:
            refcoco_plus_results.append(result)
        elif 'refcocog_test' in dataset:
            refcocog_results.append(result)

    print("-" * 80)
    print()

    # 分类别平均
    print("📈 分类别平均结果:")
    print("-" * 80)
    print(f"{'类别':<25} {'gIoU':>12} {'cIoU':>12} {'测试集数量':>12}")
    print("-" * 80)

    def calc_avg(results):
        if not results:
            return 0, 0
        avg_giou = sum(r['gIoU'] for r in results) / len(results)
        avg_ciou = sum(r['cIoU'] for r in results) / len(results)
        return avg_giou, avg_ciou

    if refcoco_results:
        avg_giou, avg_ciou = calc_avg(refcoco_results)
        print(f"{'RefCOCO':<25} {avg_giou:>12.4f} {avg_ciou:>12.4f} {len(refcoco_results):>12}")

    if refcoco_plus_results:
        avg_giou, avg_ciou = calc_avg(refcoco_plus_results)
        print(f"{'RefCOCO+':<25} {avg_giou:>12.4f} {avg_ciou:>12.4f} {len(refcoco_plus_results):>12}")

    if refcocog_results:
        avg_giou, avg_ciou = calc_avg(refcocog_results)
        print(f"{'RefCOCOg':<25} {avg_giou:>12.4f} {avg_ciou:>12.4f} {len(refcocog_results):>12}")

    print("-" * 80)
    print()

    # 总体平均
    print("🎯 总体平均结果:")
    print("-" * 80)

    total_giou = sum(r['gIoU'] for r in all_results) / len(all_results)
    total_ciou = sum(r['cIoU'] for r in all_results) / len(all_results)

    print(f"{'所有测试集平均':<25} {total_giou:>12.4f} {total_ciou:>12.4f} {len(all_results):>12}")
    print("-" * 80)
    print()

    print("=" * 80)
    print("✅ 结果汇总完成")
    print("=" * 80)

    # 保存汇总结果
    summary_file = results_dir / "summary.txt"
    with open(summary_file, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("PSALM 测试集评估结果汇总\n")
        f.write("=" * 80 + "\n\n")

        f.write("各测试集详细结果:\n")
        f.write("-" * 80 + "\n")
        f.write(f"{'数据集':<25} {'gIoU':>12} {'cIoU':>12}\n")
        f.write("-" * 80 + "\n")

        for result in all_results:
            f.write(f"{result['dataset']:<25} {result['gIoU']:>12.4f} {result['cIoU']:>12.4f}\n")

        f.write("-" * 80 + "\n\n")

        f.write("分类别平均结果:\n")
        f.write("-" * 80 + "\n")

        if refcoco_results:
            avg_giou, avg_ciou = calc_avg(refcoco_results)
            f.write(f"{'RefCOCO':<25} {avg_giou:>12.4f} {avg_ciou:>12.4f}\n")

        if refcoco_plus_results:
            avg_giou, avg_ciou = calc_avg(refcoco_plus_results)
            f.write(f"{'RefCOCO+':<25} {avg_giou:>12.4f} {avg_ciou:>12.4f}\n")

        if refcocog_results:
            avg_giou, avg_ciou = calc_avg(refcocog_results)
            f.write(f"{'RefCOCOg':<25} {avg_giou:>12.4f} {avg_ciou:>12.4f}\n")

        f.write("-" * 80 + "\n\n")

        f.write("总体平均结果:\n")
        f.write("-" * 80 + "\n")
        f.write(f"{'所有测试集平均':<25} {total_giou:>12.4f} {total_ciou:>12.4f}\n")
        f.write("-" * 80 + "\n")

    print(f"\n汇总结果已保存到: {summary_file}")


if __name__ == "__main__":
    main()
