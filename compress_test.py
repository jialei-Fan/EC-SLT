import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import mean_squared_error as mse
import os

# ===== 参数 =====
input_img_path = "images0001.png"
output_dir = "jpeg_results"
jpeg_qualities = [10, 20, 30, 40, 50, 70, 90]

os.makedirs(output_dir, exist_ok=True)

# ===== 读取原图 =====
img = Image.open(input_img_path).convert("RGB")
img_np = np.array(img)

psnr_list = []
mse_list = []

# ===== 循环不同 JPEG 质量 =====
for q in jpeg_qualities:
    compressed_path = os.path.join(output_dir, f"jpeg_q{q}.jpg")

    # JPEG 压缩
    img.save(compressed_path, format="JPEG", quality=q)

    # 再解压
    img_dec = Image.open(compressed_path).convert("RGB")
    img_dec_np = np.array(img_dec)

    # 计算指标
    mse_value = mse(img_np, img_dec_np)
    psnr_value = psnr(img_np, img_dec_np)

    mse_list.append(mse_value)
    psnr_list.append(psnr_value)

    print(f"Q={q:>3} | MSE={mse_value:8.2f} | PSNR={psnr_value:6.2f} dB")

print("All images saved to:", output_dir)
