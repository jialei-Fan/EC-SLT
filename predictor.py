import json
import re
from pathlib import Path

def temporal_length(T):
    return max(1, int((T - 12) // 4))

def output_shapes(T, H, W):
    return {
        "resnet": (1, T, 512),
        "temporal_conv": (1, temporal_length(T), 1024),
        "sign_embedding": (1, temporal_length(T), 1024),
        "mbart_encoder": (1, temporal_length(T), 1024),
        "mbart_decoder": (1, 8, 2454),
    }


def parse_equation(equation_str):
    """
    解析回归方程字符串，提取系数
    
    Args:
        equation_str: 方程字符串，例如 "latency = 1.868e-03 + 5.275e-07·T + 5.047e-08·HW + 3.449e-07·T^2"
    
    Returns:
        dict: 包含各项系数的字典
            {
                'intercept': float,
                'T': float,
                'HW': float,
                'T^2': float,
                'T HW': float,
                'HW^2': float
            }
    """
    # 移除 "latency = " 前缀
    equation_str = equation_str.replace("latency = ", "").strip()
    
    # 初始化系数字典
    coefficients = {
        'intercept': 0.0,
        'T': 0.0,
        'HW': 0.0,
        'T^2': 0.0,
        'T HW': 0.0,
        'HW^2': 0.0
    }
    
    # 统一处理：将 " + -" 替换为 " - "，将 " + +" 替换为 " + "
    equation_str = re.sub(r'\s+\+\s+-\s+', ' - ', equation_str)
    equation_str = re.sub(r'\s+\+\s+\+\s+', ' + ', equation_str)
    
    # 使用正则表达式匹配所有项（包括符号、数字、变量）
    # 模式：可选的 +/- 符号，科学计数法数字，可选的 · 符号，可选的变量名
    pattern = r'([+-]?)\s*([\d.e+-]+)\s*·?\s*([T^2HW\s]*)'
    
    for match in re.finditer(pattern, equation_str):
        sign_str = match.group(1)
        coef_str = match.group(2)
        var_str = match.group(3).strip() if match.group(3) else ''
        
        # 确定符号：如果 sign_str 是 '-' 则为负，否则为正
        sign = -1 if sign_str == '-' else 1
        
        # 解析系数
        try:
            coef_value = float(coef_str) * sign
        except ValueError:
            continue
        
        # 确定变量类型并更新系数
        if not var_str or var_str == '':
            coefficients['intercept'] = coef_value
        elif var_str == 'T':
            coefficients['T'] = coef_value
        elif var_str == 'HW':
            coefficients['HW'] = coef_value
        elif var_str == 'T^2':
            coefficients['T^2'] = coef_value
        elif var_str == 'HW^2':
            coefficients['HW^2'] = coef_value
        elif 'T' in var_str and 'HW' in var_str:
            coefficients['T HW'] = coef_value
    
    return coefficients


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


def predict_latency(device, stage, T, H=None, W=None):
    """
    根据设备类型、模块类别和输入参数预测延迟
    
    Args:
        device: 设备类型，'cuda' 或 'cpu'
        stage: 模块类别，'resnet', 'temporal_conv', 'sign_embedding', 'mbart_encoder', 'mbart_decoder'
        T: 时间维度（帧数）
        H: 高度（可选，resnet 需要）
        W: 宽度（可选，resnet 需要）
    
    Returns:
        float: 预测的延迟（秒）
    """
    # 确定 JSON 文件路径
    base_path = Path(__file__).parent / "latency_modeling" / "results" / device / "regression"
    json_file = base_path / f"{stage}_regression.json"
    
    if not json_file.exists():
        raise FileNotFoundError(f"回归文件不存在: {json_file}")
    
    # 读取 JSON 文件
    with open(json_file, 'r', encoding='utf-8') as f:
        regression_data = json.load(f)
    
    # 获取方程字符串
    equation_str = regression_data.get("equation", "")
    if not equation_str:
        raise ValueError(f"JSON 文件中没有找到方程: {json_file}")
    
    # 解析方程
    coefficients = parse_equation(equation_str)
    
    # 计算 HW（如果需要）
    HW = None
    if H is not None and W is not None:
        HW = H * W
    
    # 计算延迟
    latency = coefficients['intercept']
    latency += coefficients['T'] * T
    if HW is not None:
        latency += coefficients['HW'] * HW
    latency += coefficients['T^2'] * (T ** 2)
    if HW is not None:
        latency += coefficients['T HW'] * T * HW
        latency += coefficients['HW^2'] * (HW ** 2)
    
    # 确保延迟不为负（某些输入可能超出训练范围）
    # 如果为负，返回一个很小的正值作为警告
    if latency < 0:
        import warnings
        warnings.warn(f"预测延迟为负值 ({latency:.6f} 秒)，可能是输入超出训练范围。返回 0.0。")
        return 0.0
    
    return latency


