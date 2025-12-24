
from predictor import output_shapes, predict_latency
def tensor_bytes(shape, dtype_bytes=4):
    """
    根据 shape 计算 tensor 所占字节数（默认 float32）
    """
    numel = 1
    for d in shape:
        numel *= d
    return numel * dtype_bytes

def find_best_partition_point(
    T,
    H,
    W,
    bandwidth_MBps,
    cpu_device="cpu",
    gpu_device="cuda",
):
    """
    遍历所有划分点，寻找最低总时延的划分策略

    Returns:
        best_idx, best_latency, detail_list
    """

    STAGES = [
        "resnet",
        "temporal_conv",
        "sign_embedding",
        "mbart_encoder",
        "mbart_decoder",
    ]

    shapes = output_shapes(T, H, W)

    results = []
 
    for i in range(len(STAGES) + 1):
        # -----------------------
        # 1. CPU latency
        # -----------------------
        cpu_latency = 0.0
        for s in STAGES[:i]:
            cpu_latency += predict_latency(
                device=cpu_device,
                stage=s,
                T=T,
                H=H,
                W=W
            )

        # -----------------------
        # 2. GPU latency
        # -----------------------
        gpu_latency = 0.0
        for s in STAGES[i:]:
            gpu_latency += predict_latency(
                device=gpu_device,
                stage=s,
                T=T,
                H=H,
                W=W
            )

        # -----------------------
        # 3. Transmission latency
        # -----------------------
        if i == 0:
            # 全 GPU：原始视频 [T, 3, H, W]，float32
            data_bytes = T * 3 * H * W * 4
        elif i == len(STAGES):
            # 全 CPU：无传输
            data_bytes = 0
        else:
            # 中间层输出
            stage_name = STAGES[i - 1]
            data_bytes = tensor_bytes(shapes[stage_name])

        transmission_latency = (
            data_bytes / 1024 / 1024
        ) / bandwidth_MBps if data_bytes > 0 else 0.0

        total_latency = cpu_latency + transmission_latency + gpu_latency

        results.append({
            "partition_idx": i,
            "cpu_latency": cpu_latency,
            "gpu_latency": gpu_latency,
            "transmission_latency": transmission_latency,
            "total_latency": total_latency,
            "transmission_MB": data_bytes / 1024 / 1024,
        })

    # -----------------------
    # 4. 选择最优
    # -----------------------
    best = min(results, key=lambda x: x["total_latency"])

    return best["partition_idx"], best["total_latency"], results



# best_idx, best_lat, details = find_best_partition_point(
#     T=200,
#     H=224,
#     W=224,
#     bandwidth_MBps=20.0,   # 模拟 20 MB/s
# )

# print(f"Best partition point: {best_idx}")
# print(f"Best total latency: {best_lat:.6f} s")

# for d in details:
#     print(d)

