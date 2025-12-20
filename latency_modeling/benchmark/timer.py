import torch
import time

def measure_latency(forward_fn, device, warmup=1, repeat=2):
    if device == "cuda":
        torch.cuda.synchronize()

    # warmup
    for _ in range(warmup):
        forward_fn()

    if device == "cuda":
        torch.cuda.synchronize()

    start = time.time()
    for _ in range(repeat):
        forward_fn()
    t=(time.time() - start) / repeat
    if device == "cuda":
        torch.cuda.synchronize()

    return t
