import os
import sys
from pathlib import Path

# 添加项目根目录到 Python 路径，以便导入 models 等模块
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import torch
from benchmark.sweep import sweep_T_HW, sweep_T_only    
from transformers import MBartTokenizer
import argparse
import yaml
from stages import (
    resnet_stage,
    temporal_conv_stage,
    sign_embedding_stage,
    mbart_encoder_stage,
    mbart_decoder_stage,
)
from hpman.m import _
from models import gloss_free_model   # 你原来的模型文件
def load_gfslt_model(
    config,
    args,
    checkpoint_path=None,
    device="cuda",
    embed_dim=1024,
):
    """
    支持 CPU / GPU 的模型加载（用于 benchmark / latency）
    ⚠ 不保证 CPU 上可完整 generate，仅用于 forward latency
    """

    # tokenizer（benchmark 实际不用，但保持一致性）
    tokenizer = MBartTokenizer.from_pretrained(
        config["model"]["tokenizer"],
        src_lang="de_DE",
        tgt_lang="de_DE",
    )

    # 创建模型（注意：这里不 .cuda()）
    model = gloss_free_model(config, args, embed_dim=embed_dim)

    # 加载 checkpoint
    if checkpoint_path is not None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        if "model" in checkpoint:
            model.load_state_dict(checkpoint["model"], strict=False)
        else:
            model.load_state_dict(checkpoint, strict=False)

    # 统一设备迁移
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA 不可用")
        model = model.cuda()
    elif device == "cpu":
        model = model.cpu()
    else:
        raise ValueError(f"Unsupported device: {device}")

    model.eval()
    return model, tokenizer
def parse_args():
    parser = argparse.ArgumentParser("GFSLT latency benchmark")
    parser.add_argument("--config", type=str, default="./configs/config_gloss_free.yaml")
    parser.add_argument("--checkpoint", type=str, default="out/Gloss-Free/best_checkpoint.pth")
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    return parser.parse_args()


def main():
    args_cli = parse_args()

    # hpman（必须）- 解析项目根目录
    _.parse_file(project_root)

    # load config
    with open(args_cli.config, "r", encoding="utf-8") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    # 路径修正（与你 inference 保持一致）
    if "homedata" in config["model"]["tokenizer"]:
        config["model"]["tokenizer"] = "./pretrain_models/MBart_trimmed"
        config["model"]["transformer"] = "./pretrain_models/MBart_trimmed"
        config["model"]["visual_encoder"] = "./pretrain_models/mytran"

    # dummy args（模型需要）
    class Args:
        device = args_cli.device

    args = Args()

    # load model
    model, tokenizer = load_gfslt_model(
        config=config,
        args=args,
        checkpoint_path=args_cli.checkpoint,
        device=args_cli.device,
    )

    # output dir - 使用 latency_modeling 文件夹下的绝对路径
    latency_modeling_dir = Path(__file__).resolve().parent
    save_root = latency_modeling_dir / "results" / args_cli.device
    os.makedirs(save_root / "raw", exist_ok=True)

    # sweep params
    
    T_list = []
    for i in range(24, 256, 8):
        T_list.append(i)
    resolution_list = []
    for i in range(32, 128, 16):
        for j in range(32, 128, 16):
            resolution_list.append((i, j))  
    T_list2 = []
    for i in range(20, 1024, 4):
        T_list2.append(i)
   
    stages = {
        "resnet": resnet_stage.build(model),
    }
    stages2 = {
        # "temporal_conv": temporal_conv_stage.build(model),
        "sign_embedding": sign_embedding_stage.build(model),
        "mbart_encoder": mbart_encoder_stage.build(model),
        "mbart_decoder": mbart_decoder_stage.build(model),
    }
    # run benchmark
    for name, fn in stages.items():
        print(f"\n=== [{args_cli.device.upper()}] Stage: {name} ===")
        df = sweep_T_HW(fn, T_list, resolution_list, args_cli.device, name, save_root=str(save_root))
    # for name, fn in stages2.items():
    #     print(f"\n=== [{args_cli.device.upper()}] Stage: {name} ===")
    #     df = sweep_T_only(fn, T_list2, args_cli.device, name, save_root=str(save_root))
        # CSV 已在 sweep_T_HW 中保存，这里不需要再次保存


if __name__ == "__main__":
    main()