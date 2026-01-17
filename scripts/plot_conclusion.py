#!/usr/bin/env python3
"""Plot conclusion_time_s from JSON results.

Usage:
  python scripts/plot_conclusion.py --input test_collab_bandwidth_results.json --output conclusion_time.png
"""
import argparse
import json
import os

import matplotlib.pyplot as plt


def load_results(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='test_collab_bandwidth_results.json')
    parser.add_argument('--output', default='conclusion_time.png')
    args = parser.parse_args()

    data = load_results(args.input)
    if not isinstance(data, list) or len(data) == 0:
        raise SystemExit('输入 JSON 必须是包含若干记录的数组')

    # 提取并按带宽排序
    rows = [(float(r.get('bandwidth_MBps', i)), float(r.get('conclusion_time_s', 0.0))) for i, r in enumerate(data)]
    rows.sort(key=lambda x: x[0])
    bandwidths = [r[0] for r in rows]
    times = [r[1] for r in rows]

    plt.figure(figsize=(8, 4.5))
    plt.plot(bandwidths, times, marker='o', linestyle='-', color='tab:blue', label='edge-cloud')
    plt.scatter(bandwidths, times, color='tab:orange')
    plt.grid(alpha=0.3)
    plt.xlabel('Bandwidth (MB/s)')
    plt.ylabel('latency (s)')
    plt.title('Conclusion Time vs Bandwidth')

    # 叠加：纯端（常数 3.211s）和纯云 (0.5 + 153 MB / bw)
    extra_bw = list(range(1, 14))
    edge_const = [3.211] * len(extra_bw)
    cloud_times = [0.5 + 153.0 / float(b) for b in extra_bw]

    plt.plot(extra_bw, edge_const, linestyle='--', color='tab:green', marker='s', label='pure edge')
    # plt.plot(extra_bw, cloud_times, linestyle='-.', color='tab:red', marker='^', label='pure cloud')
    plt.legend()

    # 标注最小结论时间点
    # min_idx = int(times.index(min(times)))
    # plt.annotate(f"min={times[min_idx]:.3f}s",
    #              xy=(bandwidths[min_idx], times[min_idx]),
    #              xytext=(bandwidths[min_idx], times[min_idx] + (max(times)-min(times)) * 0.05 if max(times)>min(times) else times[min_idx]+0.1),
    #              arrowprops=dict(arrowstyle='->', color='gray'))

    out_dir = os.path.dirname(args.output)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    plt.tight_layout()
    plt.savefig(args.output, dpi=200)
    print(f'保存图像到: {args.output}')


if __name__ == '__main__':
    main()
