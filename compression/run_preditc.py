import torch
from PIL import Image
import io
import numpy as np
import time
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import os
import json
from pathlib import Path
from tqdm import tqdm

# ---------------- 配置参数空间 ----------------
H_list = []
W_list = []
T_list = []
Q_list = []
for i in range(32, 225, 16):
    H_list.append(i)
for i in range(32, 225, 16):
    W_list.append(i)
for i in range(24, 257, 8):
    T_list.append(i)
for q in range(20, 101, 20):
    Q_list.append(q)

device_decode = 'cuda' if torch.cuda.is_available() else 'cpu'

# ---------------- 路径设置 ----------------
script_dir = Path(__file__).parent
results_dir = script_dir / "results"
results_dir.mkdir(parents=True, exist_ok=True)
csv_path = results_dir / "jpeg_experiment_results.csv"
png_path = results_dir / "jpeg_size_curve.png"
json_path = results_dir / "jpeg_regression.json"
# ---------------------------------------------

results = []

total_iterations = len(H_list) * len(W_list) * len(T_list) * len(Q_list)
print(f"开始实验测量，总共 {total_iterations} 次迭代...")

with tqdm(total=total_iterations) as pbar:
    for H in H_list:
        for W in W_list:
            for T in T_list:
                for Q in Q_list:
                    # 生成随机视频张量
                    video = torch.rand((T, 3, H, W))

                    # 压缩测量（CPU）
                    encode_times = []
                    frame_bytes_list = []
                    for i in range(T):
                        frame = (video[i].permute(1,2,0).numpy() * 255).astype(np.uint8)
                        img = Image.fromarray(frame)
                        buf = io.BytesIO()
                        t0 = time.time()
                        img.save(buf, format='JPEG', quality=Q)
                        t1 = time.time()
                        encode_times.append(t1 - t0)
                        frame_bytes_list.append(buf.getvalue())

                    total_size = sum(len(b) for b in frame_bytes_list) / 1024 / 1024  # MB
                    avg_encode = np.mean(encode_times) * 1000  # ms/frame

                    # 解压测量（GPU）
                    decode_times = []
                    for b in frame_bytes_list:
                        t0 = time.time()
                        img = Image.open(io.BytesIO(b)).convert('RGB')
                        tensor = torch.tensor(np.array(img), device=device_decode) / 255.0
                        t1 = time.time()
                        decode_times.append(t1 - t0)
                    avg_decode = np.mean(decode_times) * 1000  # ms/frame

                    results.append([H,W,T,Q,total_size,avg_encode,avg_decode])
                    pbar.update(1)

# 保存 CSV
df = pd.DataFrame(results, columns=['H','W','T','Q','Size_MB','Encode_ms','Decode_ms'])
df.to_csv(csv_path, index=False)
print(f"实验结果已保存到 {csv_path}")

# ---------------- 拟合多项式回归 ----------------
X = df[['H','W','T','Q']].values
y_size = df['Size_MB'].values
y_enc = df['Encode_ms'].values
y_dec = df['Decode_ms'].values

degree = 2
poly = PolynomialFeatures(degree=degree, include_bias=True)

def fit_and_get_equation(X, y, feature_names, target_name):
    model = Pipeline([
        ("poly", PolynomialFeatures(degree=degree, include_bias=True)),
        ("lr", LinearRegression())
    ])
    model.fit(X, y)
    y_pred = model.predict(X)
    
    r2 = r2_score(y, y_pred)
    mse = mean_squared_error(y, y_pred)
    mae = mean_absolute_error(y, y_pred)
    
    poly_step = model.named_steps["poly"]
    lr = model.named_steps["lr"]
    feature_names_out = poly_step.get_feature_names_out(feature_names)
    
    equation_terms = []
    for coef, name in zip(lr.coef_, feature_names_out):
        if abs(coef) > 1e-8:
            equation_terms.append(f"{coef:.3e} * {name}")
    
    equation = f"{target_name} = {lr.intercept_:.3e} + " + " + ".join(equation_terms)
    
    return {
        "equation": equation,
        "metrics": {
            "r2": float(r2),
            "mse": float(mse),
            "mae": float(mae)
        }
    }

feature_names = ['H', 'W', 'T', 'qf']  # qf for quality factor

result_size = fit_and_get_equation(X, y_size, feature_names, "Size_MB")
result_enc = fit_and_get_equation(X, y_enc, feature_names, "Encode_ms")
result_dec = fit_and_get_equation(X, y_dec, feature_names, "Decode_ms")

regression_results = {
    "model": "Polynomial Regression",
    "degree": degree,
    "Size_MB": result_size,
    "Encode_ms": result_enc,
    "Decode_ms": result_dec
}

with open(json_path, "w") as f:
    json.dump(regression_results, f, indent=2)

print(f"\n回归结果已保存到 {json_path}")
print("\n=== 回归方程 ===")
print(result_size["equation"])
print(result_enc["equation"])
print(result_dec["equation"])

# ---------------- 绘制预测曲线 ----------------
# 示例：Q=50固定，Size_MB vs T
plt.figure(figsize=(7,5))
for H in H_list:
    for W in W_list:
        subset = df[(df['H']==H) & (df['W']==W) & (df['Q']==50)]
        plt.plot(subset['T'], subset['Size_MB'], marker='o', label=f"H={H},W={W}")
plt.xlabel("Frames T")
plt.ylabel("Compressed Size (MB)")
plt.title("JPEG Size vs Frames (Q=50)")
plt.legend()
plt.grid(True)
plt.savefig(png_path)
plt.show()

print(f"图像已保存到 {png_path}")
