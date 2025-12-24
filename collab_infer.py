#!/usr/bin/env python3
"""
GFSLT-VLP 端云协同推理脚本

- 边缘端：负责视频加载与预处理 + 视觉骨干(ResNet+TemporalConv) + sign_emb 编码，得到输入特征 embeddings
- 云   端：只负责 MBART 解码生成文本

用法示例：
  # 启动云端服务
  python collab_infer.py cloud --ip 0.0.0.0 --port 9002 --config configs/config_gloss_free.yaml --checkpoint out/Gloss-Free/best_checkpoint.pth
      

  # 启动边缘端推理（图片目录）
  python collab_infer.py edge --ip 10.58.0.20 --port 9002 \\
      --input /path/to/frames_dir --input-type images \\
      --config ./configs/config_gloss_free.yaml --checkpoint /path/to/model.pth

  # 启动边缘端推理（视频文件）
  python collab_infer.py edge --ip 10.58.0.20 --port 9002 --input test_video.mp4 --input-type video --config configs/config_gloss_free.yaml --checkpoint out/Gloss-Free/best_checkpoint.pth
             
"""
from net import net_utils
import argparse
import pickle
import socket
import struct
import time
from pathlib import Path
import multiprocessing
import time

import torch
import yaml
from transformers import MBartTokenizer
from transformers.modeling_outputs import BaseModelOutput

from hpman.m import _

from models import gloss_free_model
from definition import *
import utils as utils

# 导入带宽监测模块
from net.monitor_server import MonitorServer
from net.monitor_client import MonitorClient

# 导入自动划分模块
from deployment import find_best_partition_point

from torchvision import transforms
from torch.nn.utils.rnn import pad_sequence
import cv2
import numpy as np
from PIL import Image


# ========================== 通用 socket 工具 ==========================


def recv_exact(conn, n: int) -> bytes:
    """从 conn 中读取恰好 n 字节，连接被中断则抛异常。"""
    data = bytearray()
    while len(data) < n:
        packet = conn.recv(n - len(data))
        if not packet:
            raise RuntimeError("connection broken while receiving")
        data.extend(packet)
    return bytes(data)


def send_short_data(conn, obj, msg: str = "msg", show: bool = True):
    """
    发送短消息（pickle），4 字节长度前缀 + 双向 OK 确认。
    """
    payload = pickle.dumps(obj)
    conn.sendall(struct.pack("!I", len(payload)))
    if recv_exact(conn, 2) != b"OK":
        raise RuntimeError("did not receive OK for short length")
    conn.sendall(payload)
    if recv_exact(conn, 2) != b"OK":
        raise RuntimeError("did not receive OK after short payload")
    if show:
        print(f"[send_short] {msg} ({len(payload)} bytes)")


def get_short_data(conn):
    """接收短消息（配合 send_short_data）。"""
    raw_len = recv_exact(conn, 4)
    length = struct.unpack("!I", raw_len)[0]
    conn.sendall(b"OK")
    payload = recv_exact(conn, length)
    conn.sendall(b"OK")
    return pickle.loads(payload)


def send_data(conn, obj, msg: str = "payload", show: bool = True):
    """
    发送大数据（pickle），8 字节长度前缀 + 双向 OK 确认。
    """
    payload = pickle.dumps(obj)
    total = len(payload)
    conn.sendall(struct.pack("!Q", total))
    if recv_exact(conn, 2) != b"OK":
        raise RuntimeError("did not receive OK for length")
    sent = 0
    chunk = 65536
    while sent < total:
        conn.sendall(payload[sent: sent + chunk])
        sent += chunk
    if recv_exact(conn, 2) != b"OK":
        raise RuntimeError("did not receive OK after payload")
    if show:
        print(f"[send_data] {msg} ({total} bytes) sent")


def get_data(conn):
    """
    接收大数据，返回 (对象, 传输耗时ms)。
    """
    raw_len = recv_exact(conn, 8)
    total = struct.unpack("!Q", raw_len)[0]
    conn.sendall(b"OK")
    received = 0
    chunks = []
    cost_ms = 0.0
    chunk = 65536
    while received < total:
        to_read = min(chunk, total - received)
        start = time.perf_counter()
        packet = recv_exact(conn, to_read if to_read > 0 else 1)
        end = time.perf_counter()
        cost_ms += (end - start) * 1000.0
        chunks.append(packet)
        received += len(packet)
    conn.sendall(b"OK")
    payload = b"".join(chunks)
    return pickle.loads(payload), cost_ms


# ========================== 视频加载 & 预处理（复用 inference.py 逻辑） ==========================


def load_video_from_images(image_dir, max_length=300, input_size=224, resize=256):
    """
    从图片目录加载视频帧，返回 [T, 3, H, W] 和长度。
    """
    image_dir = Path(image_dir)
    image_paths = sorted(
        [str(p) for p in image_dir.glob("*.png")]
        + [str(p) for p in image_dir.glob("*.jpg")]
        + [str(p) for p in image_dir.glob("*.jpeg")]
    )
    if len(image_paths) == 0:
        raise ValueError(f"在 {image_dir} 中没有找到图片文件")

    if len(image_paths) > max_length:
        indices = np.linspace(0, len(image_paths) - 1, max_length, dtype=int)
        image_paths = [image_paths[i] for i in indices]

    data_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    crop_rect, resize_size = utils.data_augmentation(
        resize=(resize, resize), crop_size=input_size, is_train=False
    )

    imgs = torch.zeros(len(image_paths), 3, input_size, input_size)
    batch_image = []
    for img_path in image_paths:
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"无法读取图片: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)
        batch_image.append(img)

    for i, img in enumerate(batch_image):
        img = img.resize(resize_size)
        img = data_transform(img).unsqueeze(0)
        imgs[i, :, :, :] = img[:, :, crop_rect[1] : crop_rect[3], crop_rect[0] : crop_rect[2]]

    return imgs, len(image_paths)


def load_video_from_file(video_path, max_length=300, input_size=224, resize=256):
    """
    从视频文件加载帧，返回 [T, 3, H, W] 和长度。
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件: {video_path}")

    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()

    if len(frames) == 0:
        raise ValueError("视频文件中没有帧")

    if len(frames) > max_length:
        indices = np.linspace(0, len(frames) - 1, max_length, dtype=int)
        frames = [frames[i] for i in indices]

    data_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    crop_rect, resize_size = utils.data_augmentation(
        resize=(resize, resize), crop_size=input_size, is_train=False
    )

    imgs = torch.zeros(len(frames), 3, input_size, input_size)
    batch_image = []
    for frame in frames:
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)
        batch_image.append(img)

    for i, img in enumerate(batch_image):
        img = img.resize(resize_size)
        img = data_transform(img).unsqueeze(0)
        imgs[i, :, :, :] = img[:, :, crop_rect[1] : crop_rect[3], crop_rect[0] : crop_rect[2]]

    return imgs, len(frames)


def preprocess_video_for_model(imgs, length, max_length=300, input_size=224):
    """
    与原始 inference.py 中一致的 padding & mask 逻辑。
    返回：
      padded_video: [T_padded, 3, H, W]
      video_length: padding 后长度
      attention_mask: [L]（单视频）
    """
    left_pad = 8
    right_pad_size = int(np.ceil(length / 4.0)) * 4 - length + 8

    padded_video = torch.cat(
        (
            imgs[0:1].expand(left_pad, -1, -1, -1),
            imgs,
            imgs[-1:].expand(right_pad_size, -1, -1, -1),
        ),
        dim=0,
    )

    video_length = int(np.ceil(length / 4.0) * 4 + 16)
    padded_video = padded_video[:video_length]

    src_length_batch = torch.tensor([video_length])
    new_src_lengths = (((src_length_batch - 5 + 1) / 2) - 5 + 1) / 2
    new_src_lengths = new_src_lengths.long()

    mask_gen = []
    for i in new_src_lengths:
        tmp = torch.ones([i.item()]) + 7
        mask_gen.append(tmp)
    mask_gen = pad_sequence(mask_gen, padding_value=PAD_IDX, batch_first=True)
    attention_mask = (mask_gen != PAD_IDX).long()

    return padded_video, video_length, attention_mask[0]


# ========================== 模型加载（共享） ==========================


def load_gfslt_model_and_tokenizer(config_path, checkpoint_path, device="cuda"):
    """
    按照 GFSLT-VLP 的 inference.py 方式加载模型 + tokenizer。
    """
    # 解析 hpman 配置（与 inference.py 保持一致）
    _.parse_file(Path(__file__).resolve().parent)

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    # 如果使用默认配置，修正预训练路径（照抄 inference.py）
    if "homedata" in config["model"]["tokenizer"]:
        config["model"]["tokenizer"] = "./pretrain_models/MBart_trimmed"
        config["model"]["transformer"] = "./pretrain_models/MBart_trimmed"
        config["model"]["visual_encoder"] = "./pretrain_models/mytran"

    tokenizer = MBartTokenizer.from_pretrained(
        config["model"]["tokenizer"], src_lang="de_DE", tgt_lang="de_DE"
    )

    print("[common] 正在创建 GFSLT-VLP 模型...")
    model = gloss_free_model(config, args=None, embed_dim=1024)

    if checkpoint_path:
        print(f"[common] 正在从 {checkpoint_path} 加载权重...")
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        if "model" in ckpt:
            ret = model.load_state_dict(ckpt["model"], strict=True)
        else:
            ret = model.load_state_dict(ckpt, strict=True)
        print("[common] 权重加载完成")
        if ret.missing_keys:
            print(f"[common] 警告：缺失 {len(ret.missing_keys)} 个 keys")
        if ret.unexpected_keys:
            print(f"[common] 警告：意外 {len(ret.unexpected_keys)} 个 keys")

    # 根据 device 把模型移动到对应设备；若 CUDA 不可用则自动退回 CPU
    if device == "cuda" and not torch.cuda.is_available():
        print("[common] 警告：CUDA 不可用，自动切换到 CPU。")
        device = "cpu"

    if device not in ["cuda", "cpu"]:
        raise ValueError(f"不支持的 device 类型：{device}（仅支持 'cuda' 或 'cpu'）")

    model = model.to(device)
    print(f"[common] 模型已移动到 {device}")

    model.eval()
    return model, tokenizer, config


# ========================== 云端流程：只做 MBART 生成 ==========================


def cloud_loop(ip, port, config_path, checkpoint_path, device="cuda", sock_timeout=60.0, enable_bandwidth_monitor=True, monitor_port=9922):
    """
    云端：接收端侧送来的 visual + temporal 编码之后的 embeddings，调用 MBART 生成文本。
    
    Args:
        ip: 服务端 IP 地址
        port: 服务端端口
        config_path: 配置文件路径
        checkpoint_path: 模型检查点路径
        device: 设备类型 (cuda/cpu)
        sock_timeout: Socket 超时时间
        enable_bandwidth_monitor: 是否启用带宽监测
        monitor_port: 带宽监测服务端口
    """
    # 启动带宽监测服务端（如果启用，在后台持续运行）
    monitor_ser = None
    if enable_bandwidth_monitor:
        print(f"[cloud] 启动带宽监测服务端 (端口 {monitor_port})...")
        monitor_ser = MonitorServer(ip=ip, port=monitor_port)
        monitor_ser.daemon = True  # 设置为守护进程，主进程退出时自动终止
        monitor_ser.start()
        print("[cloud] 带宽监测服务端已启动（后台运行）")
    
    print("[cloud] 启动中，正在加载模型...")
    model, tokenizer, config = load_gfslt_model_and_tokenizer(
        config_path, checkpoint_path, device=device
    )

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((ip, port))
    sock.listen(8)
    print(f"[cloud] listening on {ip}:{port}")

    while True:
        conn, client = sock.accept()
        print(f"[cloud] connected: {client}")
        conn.settimeout(sock_timeout)
        try:
            # handshake
            handshake = get_short_data(conn)
            if handshake != "collab_v1":
                print("[cloud] invalid handshake, closing.")
                conn.close()
                continue

            # 接收特征 payload
            payload, transfer_ms = get_data(conn)
            print(f"[cloud] received feature payload, transfer {transfer_ms:.2f} ms")

            stage = payload.get("stage", 3)
            max_new_tokens = payload.get("max_new_tokens", 150)
            num_beams = payload.get("num_beams", 4)

            # 通用 attention_mask 处理
            attention_mask = payload["attention_mask"]  # [L] 或 [1, L]
            if attention_mask.dim() == 1:
                attention_mask = attention_mask.unsqueeze(0)
            if device == "cuda":
                attention_mask = attention_mask.cuda()

            backbone = model.backbone

            with torch.no_grad():
                # ===== stage 0: 从 Video Frames 开始（云端跑完整模型） =====
                if stage == 0:
                    video = payload["video"]  # [T, 3, H, W]
                    video_length = payload["video_length"]
                    if device == "cuda":
                        video = video.cuda()
                    src_length_batch = torch.tensor([video_length], device=video.device)

                    feat_resnet = backbone.conv_2d(video, src_length_batch)
                    feat_temporal = backbone.conv_1d(feat_resnet)
                    sign_emb = model.sign_emb(feat_temporal)
                    sign_emb = model.embed_scale * sign_emb

                    encoder_outputs = model.mbart.model.encoder(
                        inputs_embeds=sign_emb,
                        attention_mask=attention_mask,
                        return_dict=True,
                    )

                # ===== stage 1: 从 ResNet-18 输出开始 =====
                elif stage == 1:
                    feat_resnet = payload["feat_resnet"]
                    if device == "cuda":
                        feat_resnet = feat_resnet.cuda()
                    feat_temporal = backbone.conv_1d(feat_resnet)
                    sign_emb = model.sign_emb(feat_temporal)
                    sign_emb = model.embed_scale * sign_emb

                    encoder_outputs = model.mbart.model.encoder(
                        inputs_embeds=sign_emb,
                        attention_mask=attention_mask,
                        return_dict=True,
                    )

                # ===== stage 2: 从 Temporal Conv 输出开始 =====
                elif stage == 2:
                    feat_temporal = payload["feat_temporal"]
                    if device == "cuda":
                        feat_temporal = feat_temporal.cuda()
                    sign_emb = model.sign_emb(feat_temporal)
                    sign_emb = model.embed_scale * sign_emb

                    encoder_outputs = model.mbart.model.encoder(
                        inputs_embeds=sign_emb,
                        attention_mask=attention_mask,
                        return_dict=True,
                    )

                # ===== stage 3: 从 Sign Embedding 输出开始 =====
                elif stage == 3:
                    sign_emb = payload["sign_emb"]
                    if device == "cuda":
                        sign_emb = sign_emb.cuda()

                    encoder_outputs = model.mbart.model.encoder(
                        inputs_embeds=sign_emb,
                        attention_mask=attention_mask,
                        return_dict=True,
                    )

                # ===== stage 4: 从 MBART Encoder 输出开始 =====
                elif stage == 4:
                    encoder_hidden = payload["encoder_hidden"]
                    if device == "cuda":
                        encoder_hidden = encoder_hidden.cuda()
                    encoder_outputs = BaseModelOutput(last_hidden_state=encoder_hidden)

                else:
                    raise ValueError(f"无效的 stage 参数: {stage}")

                # 统一在云端完成 Decoder + 生成文本
                output_ids = model.mbart.generate(
                    encoder_outputs=encoder_outputs,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    num_beams=num_beams,
                    decoder_start_token_id=tokenizer.lang_code_to_id["de_DE"],
                )

            translated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

            result = {
                "translated_text": translated_text,
                "transfer_ms": transfer_ms,
            }
            send_short_data(conn, result, msg="result")
            print("[cloud] result sent, closing connection.")
        except Exception as e:
            print(f"[cloud] error: {e}")
        finally:
            conn.close()


# ========================== 边缘端流程：视觉编码 + 发送特征 ==========================


def edge_init(config_path, checkpoint_path, device="cuda"):
    """
    初始化并返回模型、tokenizer、config（仅做一次）。
    """
    print("[edge] 正在加载模型（用于前半段/完整推理）...")
    model, tokenizer, config = load_gfslt_model_and_tokenizer(
        config_path, checkpoint_path, device=device
    )
    return model, tokenizer, config


def edge_infer_once(
    model,
    tokenizer,
    config,
    ip,
    port,
    input_path,
    input_type,
    device="cuda",
    max_length=300,
    input_size=224,
    resize=256,
    max_new_tokens=150,
    num_beams=4,
    partition=3,
    enable_bandwidth_monitor=True,
    monitor_port=9922,
    auto_partition=False,
    cloud_device="cuda",
    bandwidth_value=None,
):
    """
    在已初始化模型的前提下执行一次完整的端侧推理并（若需要）将中间结果发送到云端。
    """
    # 动态读取带宽测量值（由外部的 MonitorClient 更新）
    measured_bandwidth = (
        bandwidth_value.value if bandwidth_value is not None and getattr(bandwidth_value, "value", 0) > 0 else 20.0
    )

    # 1) 加载视频
    print(f"[edge] 正在加载视频: {input_path}")
    if input_type == "images":
        video_tensor, length = load_video_from_images(
            input_path, max_length=max_length, input_size=input_size, resize=resize
        )
    else:
        video_tensor, length = load_video_from_file(
            input_path, max_length=max_length, input_size=input_size, resize=resize
        )
    print(f"[edge] 视频加载完成，共 {length} 帧")

    # 2) 预处理（padding + mask）
    preprocess_start_time = time.perf_counter()
    print("[edge] 正在预处理视频...")
    padded_video, video_length, attention_mask = preprocess_video_for_model(
        video_tensor, length, max_length=max_length, input_size=input_size
    )

    # 3) 自动选择最佳划分点（如果启用）
    if auto_partition:
        if measured_bandwidth is None or measured_bandwidth <= 0:
            measured_bandwidth = 20
        print(f"[edge] 正在根据带宽 ({measured_bandwidth:.2f} MB/s) 和视频参数自动选择最佳划分点...")
        T = video_length
        H = input_size
        W = input_size
        cpu_device = device
        gpu_device = cloud_device
        best_partition_idx, best_latency, details = find_best_partition_point(
            T=T,
            H=H,
            W=W,
            bandwidth_MBps=measured_bandwidth,
            cpu_device=cpu_device,
            gpu_device=gpu_device,
        )
        partition = best_partition_idx
        print(f"[edge] 自动选择的最佳划分点: partition={partition}")
        print(f"[edge] 预测总延迟: {best_latency*1000:.2f} ms")
    else:
        print(f"[edge] 使用手动指定的划分点: partition={partition}")

    # 3) 构造 src_input（与 inference.py 中 translate_video 一致）
    src_input = {
        "input_ids": padded_video,  # [T, 3, H, W]
        "attention_mask": attention_mask.unsqueeze(0),  # [1, L]
        "src_length_batch": torch.tensor([video_length]),
        "new_src_length_batch": torch.tensor([attention_mask.shape[0]]),
    }

    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA 不可用，但模型需要在 CUDA 上运行。")
        src_input["input_ids"] = src_input["input_ids"].cuda()
        src_input["attention_mask"] = src_input["attention_mask"].cuda()
        src_input["src_length_batch"] = src_input["src_length_batch"].cuda()
        src_input["new_src_length_batch"] = src_input["new_src_length_batch"].cuda()

    backbone = model.backbone
    preprocess_end_time = time.perf_counter()
    print(f"[edge] 预处理完成，耗时: {(preprocess_end_time - preprocess_start_time)*1000:.2f} ms")

    total_start_time = time.perf_counter()

    # ===== partition == 5: 完全本地推理，不走端云 =====
    if partition == 5:
        print("[edge] partition=5，本地执行完整 GFSLT-VLP 推理，不上传到云端。")
        with torch.no_grad():
            output_ids = model.mbart.generate(
                **{
                    "inputs_embeds": model.share_forward(src_input)[0],
                    "attention_mask": src_input["attention_mask"],
                    "max_new_tokens": max_new_tokens,
                    "num_beams": num_beams,
                    "decoder_start_token_id": tokenizer.lang_code_to_id["de_DE"],
                }
            )
        translated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        print("\n" + "=" * 50)
        print("本地推理结果:")
        print(translated_text)
        print("=" * 50 + "\n")
        total_latency = time.perf_counter() - total_start_time
        print(f"[edge][TOTAL] 端到端总运行时间: {total_latency*1000:.2f} ms")
        return translated_text

    # ===== 其余情况：根据 partition 决定上传哪一阶段的中间结果 =====
    with torch.no_grad():
        if partition == 0:
            payload = {
                "stage": 0,
                "video": padded_video.cpu(),
                "video_length": video_length,
                "attention_mask": attention_mask.cpu(),
                "max_new_tokens": max_new_tokens,
                "num_beams": num_beams,
            }
            approx_bytes = padded_video.numpy().nbytes
            print(
                f"[edge][stage-0] 上传 Video Frames，shape={tuple(padded_video.shape)}, "
                f"size≈{approx_bytes / 1024 / 1024:.3f} MB"
            )

        elif partition == 1:
            feat_resnet = backbone.conv_2d(
                src_input["input_ids"], src_input["src_length_batch"]
            )
            payload = {
                "stage": 1,
                "feat_resnet": feat_resnet.detach().cpu(),
                "attention_mask": src_input["attention_mask"].detach().cpu(),
                "max_new_tokens": max_new_tokens,
                "num_beams": num_beams,
            }
            approx_bytes = feat_resnet.detach().cpu().numpy().nbytes
            print(
                f"[edge][stage-1] 上传 ResNet 输出，shape={tuple(feat_resnet.shape)}, "
                f"size≈{approx_bytes / 1024 / 1024:.3f} MB"
            )

        elif partition == 2:
            feat_resnet = backbone.conv_2d(
                src_input["input_ids"], src_input["src_length_batch"]
            )
            feat_temporal = backbone.conv_1d(feat_resnet)
            payload = {
                "stage": 2,
                "feat_temporal": feat_temporal.detach().cpu(),
                "attention_mask": src_input["attention_mask"].detach().cpu(),
                "max_new_tokens": max_new_tokens,
                "num_beams": num_beams,
            }
            approx_bytes = feat_temporal.detach().cpu().numpy().nbytes
            print(
                f"[edge][stage-2] 上传 TemporalConv 输出，shape={tuple(feat_temporal.shape)}, "
                f"size≈{approx_bytes / 1024 / 1024:.3f} MB"
            )

        elif partition == 3:
            inputs_embeds, attn_mask_model = model.share_forward(src_input)
            payload = {
                "stage": 3,
                "sign_emb": inputs_embeds.detach().cpu(),
                "attention_mask": attn_mask_model.detach().cpu(),
                "max_new_tokens": max_new_tokens,
                "num_beams": num_beams,
            }
            approx_bytes = inputs_embeds.detach().cpu().numpy().nbytes
            print(
                f"[edge][stage-3] 上传 Sign Embedding，shape={tuple(inputs_embeds.shape)}, "
                f"size≈{approx_bytes / 1024 / 1024:.3f} MB"
            )

        elif partition == 4:
            inputs_embeds, attn_mask_model = model.share_forward(src_input)
            encoder_outputs = model.mbart.model.encoder(
                inputs_embeds=inputs_embeds,
                attention_mask=attn_mask_model.cuda(),
                return_dict=True,
            )
            encoder_hidden = encoder_outputs.last_hidden_state
            payload = {
                "stage": 4,
                "encoder_hidden": encoder_hidden.detach().cpu(),
                "attention_mask": attn_mask_model.detach().cpu(),
                "max_new_tokens": max_new_tokens,
                "num_beams": num_beams,
            }
            approx_bytes = encoder_hidden.detach().cpu().numpy().nbytes
            print(
                f"[edge][stage-4] 上传 Encoder 输出，shape={tuple(encoder_hidden.shape)}, "
                f"size≈{approx_bytes / 1024 / 1024:.3f} MB"
            )

        else:
            raise ValueError(f"无效的 partition 参数: {partition}")

    # 5) 发送到云端
    print(f"[edge] connecting to cloud {ip}:{port} ...")
    conn = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    conn.connect((ip, port))
    try:
        send_short_data(conn, "collab_v1", msg="handshake")
        send_data(conn, payload, msg="feature_payload", show=False)
        result = get_short_data(conn)
    finally:
        conn.close()

    translated_text = result.get("translated_text", "")
    print("\n" + "=" * 50)
    print("端云协同翻译结果:")
    print(translated_text)
    print("=" * 50 + "\n")
    total_latency = time.perf_counter() - total_start_time
    print(f"[edge][TOTAL] 端到端总运行时间: {total_latency*1000:.2f} ms")
    return translated_text


# def edge_run(
#     ip,
#     port,
#     input_path,
#     input_type,
#     config_path,
#     checkpoint_path,
#     device="cuda",
#     max_length=300,
#     input_size=224,
#     resize=256,
#     max_new_tokens=150,
#     num_beams=4,
#     partition=3,
#     enable_bandwidth_monitor=True,
#     monitor_port=9922,
#     auto_partition=False,
#     cloud_device="cuda",
#     bandwidth_value=None,
# ):
#     """
#     边缘端：根据 partition 参数决定执行到哪一阶段，然后把中间结果上传到云端。

#     划分阶段（partition）：
#         0: 端只执行视频加载+预处理（Video Frames），云执行 ResNet 之后所有部分
#         1: 端执行到 ResNet-18，云执行其后所有部分
#         2: 端执行到 Temporal Conv，云执行其后所有部分
#         3: 端执行到 Sign Embedding Projection，云执行 Encoder + Decoder（默认，与之前实现等价）
#         4: 端执行到 MBART Encoder，云只执行 Decoder
#         5: 端执行完整模型，直接本地生成文本（不走端云协同，仅用于对照或测试）
    
#     Args:
#         enable_bandwidth_monitor: 是否启用带宽监测
#         monitor_port: 带宽监测服务端口
#         auto_partition: 是否根据带宽自动选择 partition（如果启用，会忽略 partition 参数）
#         cloud_device: 云端设备类型（用于自动划分计算）
#     """
#     # 启动带宽监测客户端（如果启用）
#     bandwidth_value = None
#     monitor_cli = None
#     measured_bandwidth = 20.0  # 默认带宽
#     if enable_bandwidth_monitor:
#         print(f"[edge] 启动带宽监测客户端 (连接 {ip}:{monitor_port})...")
#         bandwidth_value = multiprocessing.Value('d', 0.0)
#         monitor_cli = MonitorClient(ip=ip, bandwidth_value=bandwidth_value, port=monitor_port)
#         monitor_cli.start()  # 启动后台定时测量
#         # 不 join，让它持续运行
#         measured_bandwidth = bandwidth_value.value if bandwidth_value.value > 0 else 20.0
#         bandwidth_value.value if bandwidth_value is not None and bandwidth_value.value > 0 else 20.0

#     print("[edge] 正在加载模型（用于前半段/完整推理）...")
#     model, tokenizer, config = load_gfslt_model_and_tokenizer(
#         config_path, checkpoint_path, device=device
#     )

#     # 1) 加载视频
#     print(f"[edge] 正在加载视频: {input_path}")
#     if input_type == "images":
#         video_tensor, length = load_video_from_images(
#             input_path, max_length=max_length, input_size=input_size, resize=resize
#         )
#     else:
#         video_tensor, length = load_video_from_file(
#             input_path, max_length=max_length, input_size=input_size, resize=resize
#         )
#     print(f"[edge] 视频加载完成，共 {length} 帧")

#     # 2) 预处理（padding + mask）
#     print("[edge] 正在预处理视频...")
#     padded_video, video_length, attention_mask = preprocess_video_for_model(
#         video_tensor, length, max_length=max_length, input_size=input_size
#     )
    
#     # 3) 自动选择最佳划分点（如果启用）
#     if auto_partition:
#         if measured_bandwidth is None or measured_bandwidth <= 0:
#            measured_bandwidth=20
#         print(f"[edge] 正在根据带宽 ({measured_bandwidth:.2f} MB/s) 和视频参数自动选择最佳划分点...")
#         # 使用预处理后的 video_length 作为 T，input_size 作为 H 和 W
#         T = video_length
#         H = input_size
#         W = input_size
        
#         # 确定设备类型
#         # 边缘端使用 device 参数指定的设备（通常是 CPU）
#         # 云端使用 cloud_device 参数指定的设备（通常是 CUDA）
#         cpu_device = device  # 边缘端设备
#         gpu_device = cloud_device  # 云端设备
        
#         best_partition_idx, best_latency, details = find_best_partition_point(
#             T=T,
#             H=H,
#             W=W,
#             bandwidth_MBps=measured_bandwidth,
#             cpu_device=cpu_device,
#             gpu_device=gpu_device,
#         )
        
#         partition = best_partition_idx
#         print(f"[edge] 自动选择的最佳划分点: partition={partition}")
#         print(f"[edge] 预测总延迟: {best_latency*1000:.2f} ms")
#         # print(f"[edge] 划分详情:")
#         # for d in details:
#         #     print(f"  partition={d['partition_idx']}: "
#         #             f"CPU={d['cpu_latency']*1000:.2f}ms, "
#         #             f"传输={d['transmission_latency']*1000:.2f}ms, "
#         #             f"GPU={d['gpu_latency']*1000:.2f}ms, "
#         #             f"总计={d['total_latency']*1000:.2f}ms")
#     else:
#         print(f"[edge] 使用手动指定的划分点: partition={partition}")

#     # 3) 构造 src_input（与 inference.py 中 translate_video 一致）
#     src_input = {
#         "input_ids": padded_video,  # [T, 3, H, W]
#         "attention_mask": attention_mask.unsqueeze(0),  # [1, L]
#         "src_length_batch": torch.tensor([video_length]),
#         "new_src_length_batch": torch.tensor([attention_mask.shape[0]]),
#     }

#     if device == "cuda":
#         if not torch.cuda.is_available():
#             raise RuntimeError("CUDA 不可用，但模型需要在 CUDA 上运行。")
#         src_input["input_ids"] = src_input["input_ids"].cuda()
#         src_input["attention_mask"] = src_input["attention_mask"].cuda()
#         src_input["src_length_batch"] = src_input["src_length_batch"].cuda()
#         src_input["new_src_length_batch"] = src_input["new_src_length_batch"].cuda()

#     backbone = model.backbone
#     total_start_time = time.perf_counter()
#     # ===== partition == 5: 完全本地推理，不走端云 =====
#     if partition == 5:
#         print("[edge] partition=5，本地执行完整 GFSLT-VLP 推理，不上传到云端。")
#         with torch.no_grad():
#             output_ids = model.mbart.generate(
#                 **{
#                     "inputs_embeds": model.share_forward(src_input)[0],
#                     "attention_mask": src_input["attention_mask"],
#                     "max_new_tokens": max_new_tokens,
#                     "num_beams": num_beams,
#                     "decoder_start_token_id": tokenizer.lang_code_to_id["de_DE"],
#                 }
#             )
#         translated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
#         print("\n" + "=" * 50)
#         print("本地推理结果:")
#         print(translated_text)
#         print("=" * 50 + "\n")
#         total_latency = time.perf_counter() - total_start_time
#         print(
#             f"[edge][TOTAL] 端到端总运行时间: {total_latency*1000:.2f} ms"
#         )
#         return translated_text

#     # ===== 其余情况：根据 partition 决定上传哪一阶段的中间结果 =====
#     with torch.no_grad():
#         # stage 0: 只上传预处理后的视频帧
#         if partition == 0:
#             payload = {
#                 "stage": 0,
#                 "video": padded_video.cpu(),
#                 "video_length": video_length,
#                 "attention_mask": attention_mask.cpu(),
#                 "max_new_tokens": max_new_tokens,
#                 "num_beams": num_beams,
#             }
#             approx_bytes = padded_video.numpy().nbytes
#             print(
#                 f"[edge][stage-0] 上传 Video Frames，shape={tuple(padded_video.shape)}, "
#                 f"size≈{approx_bytes / 1024 / 1024:.3f} MB"
#             )

#         # stage 1: 上传 ResNet-18 输出
#         elif partition == 1:
#             feat_resnet = backbone.conv_2d(
#                 src_input["input_ids"], src_input["src_length_batch"]
#             )
#             payload = {
#                 "stage": 1,
#                 "feat_resnet": feat_resnet.detach().cpu(),
#                 "attention_mask": src_input["attention_mask"].detach().cpu(),
#                 "max_new_tokens": max_new_tokens,
#                 "num_beams": num_beams,
#             }
#             approx_bytes = feat_resnet.detach().cpu().numpy().nbytes
#             print(
#                 f"[edge][stage-1] 上传 ResNet 输出，shape={tuple(feat_resnet.shape)}, "
#                 f"size≈{approx_bytes / 1024 / 1024:.3f} MB"
#             )

#         # stage 2: 上传 Temporal Conv 输出
#         elif partition == 2:
#             feat_resnet = backbone.conv_2d(
#                 src_input["input_ids"], src_input["src_length_batch"]
#             )
#             feat_temporal = backbone.conv_1d(feat_resnet)
#             payload = {
#                 "stage": 2,
#                 "feat_temporal": feat_temporal.detach().cpu(),
#                 "attention_mask": src_input["attention_mask"].detach().cpu(),
#                 "max_new_tokens": max_new_tokens,
#                 "num_beams": num_beams,
#             }
#             approx_bytes = feat_temporal.detach().cpu().numpy().nbytes
#             print(
#                 f"[edge][stage-2] 上传 TemporalConv 输出，shape={tuple(feat_temporal.shape)}, "
#                 f"size≈{approx_bytes / 1024 / 1024:.3f} MB"
#             )

#         # stage 3: 上传 Sign Embedding 输出（等价于之前的 share_forward）
#         elif partition == 3:
#             inputs_embeds, attn_mask_model = model.share_forward(src_input)
#             payload = {
#                 "stage": 3,
#                 "sign_emb": inputs_embeds.detach().cpu(),
#                 "attention_mask": attn_mask_model.detach().cpu(),
#                 "max_new_tokens": max_new_tokens,
#                 "num_beams": num_beams,
#             }
#             approx_bytes = inputs_embeds.detach().cpu().numpy().nbytes
#             print(
#                 f"[edge][stage-3] 上传 Sign Embedding，shape={tuple(inputs_embeds.shape)}, "
#                 f"size≈{approx_bytes / 1024 / 1024:.3f} MB"
#             )

#         # stage 4: 上传 MBART Encoder 输出
#         elif partition == 4:
#             inputs_embeds, attn_mask_model = model.share_forward(src_input)
#             encoder_outputs = model.mbart.model.encoder(
#                 inputs_embeds=inputs_embeds,
#                 attention_mask=attn_mask_model.cuda(),
#                 return_dict=True,
#             )
#             encoder_hidden = encoder_outputs.last_hidden_state
#             payload = {
#                 "stage": 4,
#                 "encoder_hidden": encoder_hidden.detach().cpu(),
#                 "attention_mask": attn_mask_model.detach().cpu(),
#                 "max_new_tokens": max_new_tokens,
#                 "num_beams": num_beams,
#             }
#             approx_bytes = encoder_hidden.detach().cpu().numpy().nbytes
#             print(
#                 f"[edge][stage-4] 上传 Encoder 输出，shape={tuple(encoder_hidden.shape)}, "
#                 f"size≈{approx_bytes / 1024 / 1024:.3f} MB"
#             )

#         else:
#             raise ValueError(f"无效的 partition 参数: {partition}")

#     # 5) 发送到云端
#     print(f"[edge] connecting to cloud {ip}:{port} ...")
#     conn = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
#     conn.connect((ip, port))
#     try:
#         send_short_data(conn, "collab_v1", msg="handshake")
#         send_data(conn, payload, msg="feature_payload", show=False)
#         result = get_short_data(conn)
#     finally:
#         conn.close()

#     translated_text = result.get("translated_text", "")
#     print("\n" + "=" * 50)
#     print("端云协同翻译结果:")
#     print(translated_text)
#     print("=" * 50 + "\n")
#     total_latency = time.perf_counter() - total_start_time
#     print(
#             f"[edge][TOTAL] 端到端总运行时间: {total_latency*1000:.2f} ms"
#         )
#     # 终止带宽监测进程
#     if monitor_cli is not None:
#         monitor_cli.terminate()
#         monitor_cli.join()
#     return translated_text


# ========================== CLI 入口 ==========================


def parse_args():
    parser = argparse.ArgumentParser("GFSLT-VLP 端云协同推理")
    sub = parser.add_subparsers(dest="role", required=True)

    cloud = sub.add_parser("cloud", help="启动云端服务")
    cloud.add_argument("--ip", type=str, default="0.0.0.0")
    cloud.add_argument("--port", type=int, default=9002)
    cloud.add_argument(
        "--config",
        type=str,
        default="configs/config_gloss_free.yaml",
        help="GFSLT-VLP 配置文件路径",
    )
    cloud.add_argument(
        "--checkpoint",
        type=str,
        default="out/Gloss-Free/best_checkpoint.pth",
        
    )
    cloud.add_argument("--device", type=str, default="cuda")
    cloud.add_argument("--sock-timeout", type=float, default=60.0)
    cloud.add_argument("--enable-bandwidth-monitor", action="store_true", default=True, help="启用带宽监测")
    cloud.add_argument("--disable-bandwidth-monitor", dest="enable_bandwidth_monitor", action="store_false", help="禁用带宽监测")
    cloud.add_argument("--monitor-port", type=int, default=9922, help="带宽监测服务端口")

    edge = sub.add_parser("edge", help="启动边缘端推理")
    edge.add_argument("--ip", type=str, default="10.58.0.20")
    edge.add_argument("--port", type=int, default=9002)
    edge.add_argument(
        "--input",
        type=str,
        required=False,
        default=None,
        help="输入视频路径（图片目录或视频文件）。如果省略，程序启动后进入交互式模式。",
    )
    edge.add_argument(
        "--input-type",
        type=str,
        default="video",
        choices=["images", "video"],
        help="输入类型：images(图片目录) 或 video(视频文件)",
    )
    edge.add_argument(
        "--config",
        type=str,
        default="configs/config_gloss_free.yaml",
        help="GFSLT-VLP 配置文件路径",
    )
    edge.add_argument(
        "--checkpoint",
        type=str,
        default="out/Gloss-Free/best_checkpoint.pth",
    )
    edge.add_argument("--device", type=str, default="cpu")
    edge.add_argument("--max-length", type=int, default=300)
    edge.add_argument("--input-size", type=int, default=224)
    edge.add_argument("--resize", type=int, default=256)
    edge.add_argument("--max-new-tokens", type=int, default=150)
    edge.add_argument("--num-beams", type=int, default=4)
    edge.add_argument(
        "--partition",
        type=int,
        default=5,
        choices=[0, 1, 2, 3, 4, 5],
        help=(
            "模型划分阶段："
            "0=端执行到Video Frames; "
            "1=端执行到ResNet-18; "
            "2=端执行到TemporalConv; "
            "3=端执行到Sign Embedding; "
            "4=端执行到MBART Encoder; "
            "5=端执行完整GFSLT-VLP（本地推理，不走端云）。"
        ),
    )
    edge.add_argument("--enable-bandwidth-monitor", action="store_true", default=True, help="启用带宽监测")
    edge.add_argument("--disable-bandwidth-monitor", dest="enable_bandwidth_monitor", action="store_false", help="禁用带宽监测")
    edge.add_argument("--monitor-port", type=int, default=9922, help="带宽监测服务端口")
    edge.add_argument("--auto-partition", action="store_true", default=True, help="根据带宽自动选择最佳 partition（启用时会忽略 --partition 参数）")
    edge.add_argument("--no-auto-partition", action="store_false", dest="auto_partition", help="关闭自动划分")

    edge.add_argument("--cloud-device", type=str, default="cuda", choices=["cpu", "cuda"], help="云端设备类型（用于自动划分计算）")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.role == "cloud":
        cloud_loop(
            args.ip,
            args.port,
            args.config,
            args.checkpoint,
            device=args.device,
            sock_timeout=args.sock_timeout,
            enable_bandwidth_monitor=args.enable_bandwidth_monitor,
            monitor_port=args.monitor_port,
        )
    elif args.role == "edge":
        bandwidth_value = multiprocessing.Value('d', 0)

        monitor_proc = None
        if args.enable_bandwidth_monitor:
            print("[edge] 启动带宽监测进程 (连接 {args.ip}:{args.monitor_port})...")
            monitor_proc = MonitorClient(
                ip=args.ip,
                port=args.monitor_port,
                bandwidth_value=bandwidth_value,
                interval=5
            )
            monitor_proc.daemon = True  # 设置为守护进程
            monitor_proc.start()

        try:
            # 1) 先初始化模型（只做一次）
            model, tokenizer, config = edge_init(args.config, args.checkpoint, device=args.device)

            print("[edge] 交互式推理已就绪。输入视频路径或图片目录，输入 'quit' 退出。")
            while True:
                try:
                    # 如果用户通过 --input 提供路径，则用一次后清空以便之后进入交互模式
                    input_path = args.input
                    if not input_path:
                        input_path = input("请输入视频文件路径或图片目录（quit 退出）: ").strip()
                        if input_path.lower() in ("quit", "q", "exit"):
                            print("[edge] 退出交互式推理。")
                            break

                    # 检查路径是否存在
                    from pathlib import Path
                    p = Path(input_path)
                    if not p.exists():
                        print("[edge] 路径不存在，请重试。")
                        args.input = None
                        continue

                    # 自动识别 input_type（目录 -> images，否则视为 video）
                    input_type = "images" if p.is_dir() else "video"

                    # 调用一次推理（edge_infer_once 不会重复加载模型或启动监控进程）
                    edge_infer_once(
                        model,
                        tokenizer,
                        config,
                        args.ip,
                        args.port,
                        input_path,
                        input_type,
                        device=args.device,
                        max_length=args.max_length,
                        input_size=args.input_size,
                        resize=args.resize,
                        max_new_tokens=args.max_new_tokens,
                        num_beams=args.num_beams,
                        partition=args.partition,
                        enable_bandwidth_monitor=args.enable_bandwidth_monitor,
                        monitor_port=args.monitor_port,
                        auto_partition=args.auto_partition,
                        cloud_device=args.cloud_device,
                        bandwidth_value=bandwidth_value,
                    )

                    # 仅若最开始通过 --input 提供了路径，使用一次后清空以便进入交互提示
                    args.input = None

                except KeyboardInterrupt:
                    print("[edge] 收到中断，退出交互式推理。")
                    break
                except Exception as e:
                    print(f"[edge] 单次推理出错: {e}")
                    # 根据需要选择继续循环还是退出；这里退出以便排查
                    break
        finally:
            if monitor_proc is not None:
                monitor_proc.terminate()  # 强制终止守护进程
                monitor_proc.join(timeout=1)  # 最多等待1秒



