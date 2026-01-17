import argparse
import json
import multiprocessing
import os
from pathlib import Path

import collab_infer


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--input", required=True, help="视频文件或图片目录")
	parser.add_argument("--input-type", choices=["video", "images"], default=None)
	parser.add_argument("--partition", type=int, default=3, choices=[0,1,2,3,4,5])

	parser.add_argument("--config", type=str, default="configs/config_gloss_free.yaml")
	parser.add_argument("--checkpoint", type=str, default="out/Gloss-Free/best_checkpoint.pth")
	parser.add_argument("--device", type=str, default="cpu")
	parser.add_argument("--output", type=str, default="test_collab_bandwidth_results.json")
	args = parser.parse_args()

	p = Path(args.input)
	if not p.exists():
		raise FileNotFoundError(f"输入路径不存在: {args.input}")
	input_type = args.input_type if args.input_type else ("images" if p.is_dir() else "video")

	# 初始化模型（只做一次）
	model, tokenizer, config = collab_infer.edge_init(args.config, args.checkpoint, device=args.device)

	# 解析带宽列表（MB/s）
	bandwidths = [i for i in range(1, 20, 1)]  # 0, 10, 20, ..., 100 MB/s

	results = []
	for bw in bandwidths:
		print(f"\n=== 测试带宽 {bw} MB/s ===")
		bw_value = multiprocessing.Value("d", bw)

		res = collab_infer.edge_infer_once(
			model,
			tokenizer,
			config,
			ip="10.58.0.20",
			port=9002,
			input_path=str(p),
			input_type=input_type,
			device=args.device,
			partition=args.partition,  # will be overridden when auto_partition=True
			enable_bandwidth_monitor=False,
			auto_partition=True,  # use virtual bandwidth to auto-select partition
			cloud_device="cuda",
			bandwidth_value=bw_value,
		)

		# res 应为包含 total_latency_ms 与 approx_bytes 的字典
		total_latency_ms = float(res.get("total_latency_ms", 0.0))
		approx_bytes = int(res.get("approx_bytes", 0))

		# 结论时间 = 真实时间(秒) + 数据传输时间(秒)
		data_size_mb = approx_bytes / (1024.0 * 1024.0)
		conclusion_time_s = (total_latency_ms / 1000.0) + (data_size_mb / bw if bw > 0 else float("inf"))

		entry = {
			"bandwidth_MBps": bw,
			"total_latency_ms": total_latency_ms,
			"approx_bytes": approx_bytes,
			"data_size_MB": data_size_mb,
			"conclusion_time_s": conclusion_time_s,
			"translated_text": res.get("translated_text", ""),
		}
		results.append(entry)

	# 写入 JSON
	out_path = Path(args.output)
	with out_path.open("w", encoding="utf-8") as f:
		json.dump(results, f, ensure_ascii=False, indent=2)

	print(f"\n结果已写入: {out_path}")


if __name__ == "__main__":
	main()

