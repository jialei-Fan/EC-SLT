import os
import sys
from pathlib import Path
import torch
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import json

# 添加项目根目录
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from models import gloss_free_model
from transformers import MBartTokenizer
import yaml
from hpman.m import _

# ---------------------------
# Shape benchmark function
# --------------------------- 
def fit_temporal_length(df, save_path=None):
    """
    从 benchmark 的 DataFrame 中拟合 temporal length 回归
    """
    # 只看 temporal_conv
    df_t = df[df["stage"] == "temporal_conv"].copy()

    # 解析 shape "(1, T', 1024)"
    df_t["T_out"] = df_t["shape"].apply(
        lambda s: int(s.strip("()").split(",")[1])
    )

    T_in = df_t["T"].values.reshape(-1, 1)
    T_out = df_t["T_out"].values

    # -------- 线性回归 --------
    reg = LinearRegression()
    reg.fit(T_in, T_out)

    a = float(reg.coef_[0])
    b = float(reg.intercept_)
    r2 = reg.score(T_in, T_out)

    result = {
        "model": "T_out = a * T + b",
        "a": a,
        "b": b,
        "r2": r2,
        "note": "实际使用时建议取 floor 或 round"
    }

    print("\n[Temporal Length Regression]")
    print(f"T_out ≈ {a:.4f} * T + {b:.4f}, R² = {r2:.4f}")

    if save_path is not None:
        with open(save_path, "w") as f:
            json.dump(result, f, indent=2)

    return a, b, r2

def benchmark_shapes(model, T_list, resolution_list, device="cuda"):
    """
    对 gloss_free_model 各层在不同 T 和 (H,W) 下的输出 shape 进行记录
    返回 DataFrame: [T, H, W, stage, shape]
    """
    records = []

    model.eval()
    model.to(device)

    with torch.no_grad():
        for T in T_list:
            for H, W in resolution_list:
                B = 1

                # ===== 正确的 ResNet 输入 =====
                frames = torch.randn(T, 3, H, W, device=device)
                lengths = [T]

                # -------- ResNet --------
                resnet_out = model.backbone.conv_2d(frames, lengths)
                records.append({
                    "T": T, "H": H, "W": W,
                    "stage": "resnet",
                    "shape": str(tuple(resnet_out.shape))  # [B, T, 512]
                })

                # -------- TemporalConv --------
                temporal_out = model.backbone.conv_1d(resnet_out)
                records.append({
                    "T": T, "H": H, "W": W,
                    "stage": "temporal_conv",
                    "shape": str(tuple(temporal_out.shape))  # [B, T', 1024]
                })

                # -------- Sign Embedding --------
                sign_emb_out = model.sign_emb(temporal_out)
                records.append({
                    "T": T, "H": H, "W": W,
                    "stage": "sign_embedding",
                    "shape": str(tuple(sign_emb_out.shape))  # [B, T', 1024]
                })

                # -------- MBART Encoder Input --------
                inputs_embeds = model.embed_scale * sign_emb_out
                records.append({
                    "T": T, "H": H, "W": W,
                    "stage": "mbart_encoder_input",
                    "shape": str(tuple(inputs_embeds.shape))
                })

                # -------- MBART Decoder --------
                dummy_ids = torch.randint(
                    0, model.mbart.config.vocab_size,
                    (B, 8), device=device
                )
                dummy_attention = torch.ones_like(dummy_ids)

                out_logits = model.mbart(
                    inputs_embeds=inputs_embeds,
                    attention_mask=torch.ones(B, inputs_embeds.shape[1], device=device),
                    decoder_input_ids=dummy_ids,
                    decoder_attention_mask=dummy_attention,
                    return_dict=True
                ).logits

                records.append({
                    "T": T, "H": H, "W": W,
                    "stage": "mbart_decoder",
                    "shape": str(tuple(out_logits.shape))  # [B, L, vocab]
                })

                print(f"T={T}, H={H}, W={W}, MBART Decoder output: {out_logits.shape}")

    df = pd.DataFrame(records)
    return df
def temporal_length(T):
    return max(1, int((T - 12) // 4))

def output_shapes(T, H, W):
    return {
        "resnet": (1, T, 512),
        "temporal_conv": (1, temporal_length(T), 1024),
        "sign_embedding": (1, temporal_length(T), 1024),
        "mbart_encoder_input": (1, temporal_length(T), 1024),
        "mbart_decoder": (1, 8, 2454),
    }

# ---------------------------
# Example usage
# ---------------------------
if __name__ == "__main__":
    # 配置文件路径
    config_path = "./configs/config_gloss_free.yaml"
    checkpoint_path = "out/Gloss-Free/best_checkpoint.pth"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # load config
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    class Args:
        device = device
    args = Args()

    # load model
    model = gloss_free_model(config, args)
    if checkpoint_path is not None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        if "model" in checkpoint:
            model.load_state_dict(checkpoint["model"], strict=False)
        else:
            model.load_state_dict(checkpoint, strict=False)

    model.to(device).eval()

    # T / resolution sweep
    T_list = list(range(20, 128, 4))  
    # resolution_list = [(32, 32), (64, 64), (128, 128)]
    resolution_list = [(32, 32)]
    df_shapes = benchmark_shapes(model, T_list, resolution_list, device=device)
    reg_json = Path("./latency_modeling/results") / "temporal_length_regression.json"
    a, b, r2 = fit_temporal_length(df_shapes, save_path=reg_json)
    # 保存 CSV
    save_path = Path("./latency_modeling/results") / f"shapes_{device}1.csv"
    os.makedirs(save_path.parent, exist_ok=True)
    df_shapes.to_csv(save_path, index=False)
    print(f"Saved shape benchmark to {save_path}")
