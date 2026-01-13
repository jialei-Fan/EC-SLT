
from predictor import output_shapes, predict_latency
import json
import re
from pathlib import Path

def tensor_bytes(shape, dtype_bytes=4):
    """
    根据 shape 计算 tensor 所占字节数（默认 float32）
    """
    numel = 1
    for d in shape:
        numel *= d
    return numel * dtype_bytes

import re

def parse_polynomial_equation(equation_str):
    """
    解析多项式方程字符串，提取系数和变量
    """
    # 统一处理符号：将 " + -" 替换为 " - "，将 " + +" 替换为 " + "
    equation_str = re.sub(r'\s+\+\s+-\s+', ' - ', equation_str)
    equation_str = re.sub(r'\s+\+\s+\+\s+', ' + ', equation_str)

    # 移除前缀，如 "Size_MB = "
    eq = equation_str.split('=')[1].strip()

    # 匹配每一项：系数 + 可选 * 变量组合
    term_pattern = re.compile(r'([+-]?\s*\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:\s*\*\s*(?:[^+\-\s]+(?:\s*[^+\-\s]+)*))*)(?=\s*[+-]|\s*$)')
    matches = term_pattern.findall(eq)

    parsed_terms = []
    for term in matches:
        term = term.strip()
        if ' * ' in term:
            coef_str, var_part = term.split(' * ', 1)
        else:
            coef_str = term
            var_part = ''
        
        coef = float(coef_str.replace(' ', ''))
        var_list = []
        
        if var_part:
            vars_split = var_part.split()
            for v in vars_split:
                if '^' in v:
                    var_name, exp_str = v.split('^')
                    exp = int(exp_str)
                else:
                    var_name = v
                    exp = 1
                var_list.append((var_name, exp))
        
        parsed_terms.append({'coef': coef, 'vars': var_list})

    return parsed_terms

def calculate_value(parsed_terms, H, W, T, qf):
    values = {'H': H, 'W': W, 'T': T, 'qf': qf}
    total = 0.0
    for term in parsed_terms:
        term_val = term['coef']
        for var, exp in term['vars']:
            if var not in values:
                raise ValueError(f"未知变量: {var}")
            term_val *= values[var] ** exp
        total += term_val
    return total
def utility(x):
    latency = x["total_latency"]
    bleu = qf2bleu4.get(x["qf"], qf2bleu4[100])
    return latency * qf2bleu4[100] / bleu

qf2bleu4 = {
    100: 20.82,
     90: 20.71,
     80: 20.75,
     70: 20.40,
     60: 20.36,
     50: 20.81,
     40: 21.08,
     30: 20.59,
     20: 20.02,
     10: 20.49,
}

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

    # 加载 JPEG 回归数据
    jpeg_path = Path(__file__).parent / "compression" / "results" / "jpeg_regression.json"
    with open(jpeg_path, 'r') as f:
        jpeg_data = json.load(f)
    
    size_coefficients = parse_polynomial_equation(jpeg_data['Size_MB']['equation'])
    encode_coefficients = parse_polynomial_equation(jpeg_data['Encode_ms']['equation'])
    decode_coefficients = parse_polynomial_equation(jpeg_data['Decode_ms']['equation'])

    results = []
 
    for i in range(len(STAGES) + 1):
        if i == 0:
            # 全 GPU，遍历 qf
            for qf in range(10, 101, 10):
                if qf == 100:
                    # 不压缩
                    data_bytes = T * 3 * H * W * 4
                    encode_ms = 0.0
                    decode_ms = 0.0
                else:
                    # 计算压缩后的 size, encode, decode
                    size_MB = calculate_value(size_coefficients, H, W, T, qf)
                    encode_ms = calculate_value(encode_coefficients, H, W, T, qf)
                    decode_ms = calculate_value(decode_coefficients, H, W, T, qf)
                    data_bytes = size_MB * 1024 * 1024
                
                transmission_latency = data_bytes / 1024 / 1024 / bandwidth_MBps
                
                gpu_latency = sum(predict_latency(gpu_device, s, T, H, W) for s in STAGES)
                
                total_latency = encode_ms / 1000 + transmission_latency + decode_ms / 1000 + gpu_latency
                
                results.append({
                    "partition_idx": i,
                    "qf": qf,
                    "cpu_latency": 0.0,
                    "gpu_latency": gpu_latency,
                    "transmission_latency": transmission_latency,
                    "encode_ms": encode_ms,
                    "decode_ms": decode_ms,
                    "total_latency": total_latency,
                    "transmission_MB": data_bytes / 1024 / 1024,
                })
        else:
            # CPU latency
            cpu_latency = sum(predict_latency(cpu_device, s, T, H, W) for s in STAGES[:i])
            
            # GPU latency
            gpu_latency = sum(predict_latency(gpu_device, s, T, H, W) for s in STAGES[i:])
            
            # Transmission latency
            if i == len(STAGES):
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
                "qf": None,
                "cpu_latency": cpu_latency,
                "gpu_latency": gpu_latency,
                "transmission_latency": transmission_latency,
                "encode_ms": 0.0,
                "decode_ms": 0.0,
                "total_latency": total_latency,
                "transmission_MB": data_bytes / 1024 / 1024,
            })
    
    # 选择最优
    best = min(results, key=lambda x: utility(x))
    
    return best["partition_idx"], best["total_latency"], results



# best_idx, best_lat, details = find_best_partition_point(
#     T=200,
#     H=224,
#     W=224,
#     bandwidth_MBps=10.0,   # 模拟 20 MB/s
# )

# print(f"Best partition point: {best_idx}")
# print(f"Best total latency: {best_lat:.6f} s")

# best = min(details, key=lambda x: x["total_latency"])
# if best["qf"] is not None:
#     print(f"Best qf: {best['qf']}")

# for d in details:
#     print(d)

