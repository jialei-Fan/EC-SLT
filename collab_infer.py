#!/usr/bin/env python3
"""
GFSLT-VLP 端云协同推理脚本

- 边缘端：负责视频加载与预处理 + 视觉骨干(ResNet+TemporalConv) + sign_emb 编码，得到输入特征 embeddings
- 云   端：只负责 MBART 解码生成文本

用法示例：
  # 启动云端服务
  python collab_infer.py cloud --ip 0.0.0.0 --port 9002 --config configs/config_gloss_free.yaml --checkpoint out/Gloss-Free/best_checkpoint.pth
      

  # 启动边缘端推理（图片目录）
  python collab_infer.py edge --ip 10.58.102.18 --port 9002 \\
      --input /path/to/frames_dir --input-type images \\
      --config ./configs/config_gloss_free.yaml --checkpoint /path/to/model.pth

  # 启动边缘端推理（视频文件）
  python collab_infer.py edge --ip 10.58.102.18 --port 9002 --input test_video.mp4 --input-type video --config configs/config_gloss_free.yaml --checkpoint out/Gloss-Free/best_checkpoint.pth
             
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
import tempfile
import os
import av
import io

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


def calculate_smart_timeout(approx_bytes, udp_stats,  max_timeout=5):
    """
    根据UDP带宽、传输包大小和丢包率计算智能超时时间。
    基本时间 = 包大小 / 带宽
    超时因子 = 1 + 丢包率 * 10 (简单调节)
    超时时间 = 基本时间 * 超时因子，限制在[min_timeout, max_timeout]
    """
    # print(f"[DEBUG] calculate_smart_timeout: approx_bytes={approx_bytes}, udp_stats={udp_stats}")
    if not udp_stats or 'error' in udp_stats:
        # print(f"[DEBUG] No valid udp_stats, returning default timeout 5.0")
        return 5.0  # 默认超时
    
    bandwidth_mbps = udp_stats.get('receive_bandwidth_mbps', 0)
    print("读取到的带宽为；"+str(bandwidth_mbps))
    if bandwidth_mbps <= 0:
        # print(f"[DEBUG] Invalid bandwidth {bandwidth_mbps}, returning default timeout 5.0")
        return 5.0
    
    # 基本时间（秒）：字节 / (Mbps * 1e6 / 8)
    base_time = approx_bytes / (bandwidth_mbps * 1e6 / 8)
    # print(f"[DEBUG] base_time calculated: {base_time:.4f} s")
    
    loss_rate = udp_stats.get('loss_rate', 0)
    # 超时因子：丢包率越大，因子越大
    factor = 1.2 + loss_rate * 2
    # print(f"[DEBUG] loss_rate={loss_rate}, factor={factor}")
    
    timeout = base_time * factor
    # 限制范围
    timeout = min(timeout, max_timeout)
    # print(f"[DEBUG] final timeout: {timeout:.2f} s")
    return timeout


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


# def load_video_from_file(video_path, max_length=300, input_size=224, resize=256):
#     """
#     从视频文件加载帧，返回 [T, 3, H, W] 和长度。
#     """
#     cap = cv2.VideoCapture(video_path)
#     if not cap.isOpened():
#         raise ValueError(f"无法打开视频文件: {video_path}")

#     frames = []
#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break
#         frames.append(frame)
#     cap.release()

#     if len(frames) == 0:
#         raise ValueError("视频文件中没有帧")

#     if len(frames) > max_length:
#         indices = np.linspace(0, len(frames) - 1, max_length, dtype=int)
#         frames = [frames[i] for i in indices]

#     data_transform = transforms.Compose(
#         [
#             transforms.ToTensor(),
#             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
#         ]
#     )

#     crop_rect, resize_size = utils.data_augmentation(
#         resize=(resize, resize), crop_size=input_size, is_train=False
#     )

#     imgs = torch.zeros(len(frames), 3, input_size, input_size)
#     batch_image = []
#     for frame in frames:
#         img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         img = Image.fromarray(img)
#         batch_image.append(img)

#     for i, img in enumerate(batch_image):
#         img = img.resize(resize_size)
#         img = data_transform(img).unsqueeze(0)
#         imgs[i, :, :, :] = img[:, :, crop_rect[1] : crop_rect[3], crop_rect[0] : crop_rect[2]]

#     return imgs, len(frames)
def load_video_from_file(video_path, max_length=300, input_size=224, resize=256):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        raise ValueError("无法获取视频帧数")

    # 均匀采样索引
    if total_frames > max_length:
        indices = np.linspace(0, total_frames - 1, max_length, dtype=int)
        index_set = set(indices.tolist())
    else:
        index_set = None

    crop_rect, resize_size = utils.data_augmentation(
        resize=(resize, resize),
        crop_size=input_size,
        is_train=False,
    )

    frames_tensor = []

    i = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if index_set is not None and i not in index_set:
            i += 1
            continue

        # BGR -> RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # resize
        frame = cv2.resize(frame, resize_size, interpolation=cv2.INTER_LINEAR)

        # crop
        x1, y1, x2, y2 = crop_rect
        frame = frame[y1:y2, x1:x2]

        # numpy -> torch
        tensor = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0

        # normalize
        tensor = (tensor - torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)) / \
                 torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

        frames_tensor.append(tensor)
        i += 1

    cap.release()

    if len(frames_tensor) == 0:
        raise ValueError("视频中没有有效帧")

    imgs = torch.stack(frames_tensor, dim=0)
    return imgs, imgs.shape[0]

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


def cloud_loop(ip, port, config_path, checkpoint_path, device="cuda", sock_timeout=60.0, enable_bandwidth_monitor=True, monitor_port=9922, enable_udp=False, udp_port=9003, udp_timeout=5):
    """
    云端：接收端侧送来的 visual + temporal 编码之后的 embeddings，调用 MBART 生成文本。
    
    Args:
        ip: 服务端 IP 地址
        port: 服务端端口（TCP）
        config_path: 配置文件路径
        checkpoint_path: 模型检查点路径
        device: 设备类型 (cuda/cpu)
        sock_timeout: Socket 超时时间
        enable_bandwidth_monitor: 是否启用带宽监测
        monitor_port: 带宽监测服务端口
        enable_udp: 是否启用UDP有损传输
        udp_port: UDP服务端口
        udp_timeout: UDP接收超时时间（秒），默认5秒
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
    
    # 如果启用UDP，创建UDP接收socket
    udp_sock = None
    if enable_udp:
        udp_sock = net_utils.get_udp_socket_server(ip, udp_port)
        print(f"[cloud] UDP server listening on {ip}:{udp_port}")

    while True:
        conn, client = sock.accept()
        print(f"[cloud] connected: {client}")
        conn.settimeout(sock_timeout)
        try:
            # handshake
            handshake = get_short_data(conn)
            use_udp = False
            udp_timeout_dynamic = udp_timeout  # 默认
            if isinstance(handshake, dict):
                if handshake.get("handshake") == "collab_v1_udp":
                    use_udp = True
                    udp_timeout_dynamic = handshake.get("udp_timeout", udp_timeout)
                else:
                    print("[cloud] invalid handshake dict, closing.")
                    conn.close()
                    continue
            elif handshake == "collab_v1":
                use_udp = False
            elif handshake == "collab_v1_udp":  # 兼容旧版
                use_udp = True
            else:
                print("[cloud] invalid handshake, closing.")
                conn.close()
                continue
            
            # ===== 接收特征 payload =====
            # 说明：只有端→云的payload传输受enable_udp影响
            #      云→端的result返回永远使用TCP（可靠传输）
            if use_udp:
                if not enable_udp:
                    print("[cloud] warning: client requested UDP but UDP is not enabled, using fallback mode.")
                    print("[cloud] client will still receive result via TCP.")
                try:
                    # print(f"[DEBUG] Starting UDP receive with timeout={udp_timeout_dynamic}")
                    payload, transfer_ms, lost_packets = net_utils.recv_data_udp(udp_sock, timeout=udp_timeout_dynamic)
                    print(f"[cloud] received feature payload via UDP, transfer {transfer_ms:.2f} ms, lost packets: {lost_packets}, timeout: {udp_timeout_dynamic:.2f}s")
                except Exception as e:
                    # print(f"[DEBUG] UDP receive exception: {e}")
                    print(f"[cloud] UDP receive failed: {e}, falling back to TCP.")
                    # 发送错误给端侧
                    error_result = {"error": "UDP transmission failed"}
                    send_short_data(conn, error_result, msg="error_result")
                    conn.close()
                    continue
            else:
                payload, transfer_ms = get_data(conn)
                print(f"[cloud] received feature payload via TCP, transfer {transfer_ms:.2f} ms")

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

            decode_start = time.perf_counter()
            with torch.no_grad():
                # ===== stage 0: 从 Video Frames 开始（云端跑完整模型） =====
                if stage == 0:
                    if "frame_bytes_list" in payload:
                        # 逐帧解码 JPEG
                        frame_bytes_list = payload["frame_bytes_list"]
                        video_length = payload["video_length"]
                        frames = []
                        for bytes_data in frame_bytes_list:
                            buf = io.BytesIO(bytes_data)
                            img = Image.open(buf)
                            frame = np.array(img)  # [H, W, 3] RGB
                            frames.append(frame)
                        # 转换为 torch.Tensor [T, 3, H, W]，归一化
                        video = torch.stack([torch.from_numpy(frame).permute(2, 0, 1).float() / 255 for frame in frames])
                        # 应用 ImageNet 归一化
                        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
                        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
                        video = (video - mean) / std
                        if device == "cuda":
                            video = video.cuda()
                        src_length_batch = torch.tensor([video_length], device=video.device)
                    else:
                        # 直接使用上传的张量
                        video = payload["video"]
                        video_length = payload["video_length"]
                        if device == "cuda":
                            video = video.cuda()
                        src_length_batch = torch.tensor([video_length], device=video.device)

                    decode_end = time.perf_counter()
                    if "frame_bytes_list" in payload:
                        decode_time = (decode_end - decode_start) * 1000
                        print(f"[cloud] 解压耗时: {decode_time:.2f} ms")
                    else:
                        decode_start = decode_end  # no decode

                    cloud_compute_start = time.perf_counter()
                    feat_resnet = backbone.conv_2d(video, src_length_batch)
                    feat_temporal = backbone.conv_1d(feat_resnet)
                    sign_emb = model.sign_emb(feat_temporal)
                    sign_emb = model.embed_scale * sign_emb

                    encoder_outputs = model.mbart.model.encoder(
                        inputs_embeds=sign_emb,
                        attention_mask=attention_mask,
                        return_dict=True,
                    )
                    cloud_compute_end = time.perf_counter()
                    cloud_compute_time = (cloud_compute_end - cloud_compute_start) * 1000
                    print(f"[cloud] 云侧运行耗时: {cloud_compute_time:.2f} ms")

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
                generate_start = time.perf_counter()
                output_ids = model.mbart.generate(
                    encoder_outputs=encoder_outputs,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    num_beams=num_beams,
                    decoder_start_token_id=tokenizer.lang_code_to_id["de_DE"],
                )
                generate_end = time.perf_counter()
                generate_time = (generate_end - generate_start) * 1000
                print(f"[cloud] 生成文本耗时: {generate_time:.2f} ms")

            translated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

            result = {
                "translated_text": translated_text,
                "transfer_ms": transfer_ms,
            }
            # ===== 云→端：返回结果永远使用TCP（可靠传输） =====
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
    enable_compression=False,
    compression_qf=36,
    enable_udp=False,
    udp_port=9003,
):
    """
    在已初始化模型的前提下执行一次完整的端侧推理并（若需要）将中间结果发送到云端。
    支持TCP和UDP两种传输模式。
    """
    # 动态读取带宽测量值（由外部的 MonitorClient 更新）
    tcp_bandwidth = 0.0
    udp_stats = None
    if enable_bandwidth_monitor:
        print("[edge] 正在测量TCP和UDP带宽...")
        monitor_cli = MonitorClient(ip=ip, bandwidth_value=bandwidth_value, port=monitor_port, interval=20)
        tcp_bandwidth, udp_stats = monitor_cli.measure_bandwidths()
        print(f"[edge] TCP带宽: {tcp_bandwidth:.2f} MB/s")
        if udp_stats and 'error' not in udp_stats:
            print(f"[edge] UDP带宽: {udp_stats.get('receive_bandwidth_mbps', 0):.2f} Mbps")
            print(f"[edge] UDP丢包率: {udp_stats.get('loss_rate', 0)*100:.2f}%")
            print(f"[edge] UDP网络质量: {udp_stats.get('network_quality', 'unknown')}")
    
    measured_bandwidth = tcp_bandwidth if tcp_bandwidth > 0 else 20.0

    # 1) 加载视频
    load_start = time.perf_counter()
    print(f"[edge] 正在加载视频: {input_path}")
    if input_type == "images":
        video_tensor, length = load_video_from_images(
            input_path, max_length=max_length, input_size=input_size, resize=resize
        )
    else:
        video_tensor, length = load_video_from_file(
            input_path, max_length=max_length, input_size=input_size, resize=resize
        )
    load_end = time.perf_counter()
    print(f"[edge] 视频加载完成，共 {length} 帧，耗时: {(load_end - load_start)*1000:.2f} ms")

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
                # 获取最佳配置的qf，如果有则启用压缩
        best = min(details, key=lambda x: x["total_latency"])
        if best["qf"] is not None:
            enable_compression = True
            compression_qf = best["qf"]
            print(f"[edge] 自动选择启用压缩，qf={compression_qf}")
        else:
            enable_compression = False
            print("[edge] 自动选择不启用压缩")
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
    approx_bytes=0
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
        transfer_ms = 0
        return {
            "translated_text": translated_text,
            "total_latency_ms": total_latency * 1000,
            "approx_bytes": int(approx_bytes),
            "transfer_ms": transfer_ms,
        }

    # ===== 其余情况：根据 partition 决定上传哪一阶段的中间结果 =====
    edge_compute_start = time.perf_counter()
    with torch.no_grad():
        if partition == 0:
            if enable_compression and compression_qf < 100 :
                # 逐帧压缩为 JPEGco
                compress_start = time.perf_counter()
                frame_bytes_list = []
                mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
                quality = compression_qf  # QP 0 -> quality 100, QP 50 -> quality 0 -> 1
                for i in range(padded_video.shape[0]):
                    frame_tensor = padded_video[i]  # [3, H, W]
                    frame_tensor = frame_tensor * std + mean
                    frame_tensor = torch.clamp(frame_tensor, 0, 1)
                    frame = (frame_tensor * 255).byte().permute(1, 2, 0).numpy()  # [H, W, 3] uint8 RGB
                    img = Image.fromarray(frame)
                    buf = io.BytesIO()
                    img.save(buf, format='JPEG', quality=quality)
                    frame_bytes_list.append(buf.getvalue())
                compress_end = time.perf_counter()
                compress_time = (compress_end - compress_start) * 1000
                print(f"[edge] 压缩耗时: {compress_time:.2f} ms")
                payload = {
                    "stage": 0,
                    "frame_bytes_list": frame_bytes_list,
                    "video_length": video_length,
                    "attention_mask": attention_mask.cpu(),
                    "max_new_tokens": max_new_tokens,
                    "num_beams": num_beams,
                }
                approx_bytes = sum(len(b) for b in frame_bytes_list)
                print(
                    f"[edge][stage-0] 上传 JPEG 压缩帧 quality={quality})，原始 shape={tuple(padded_video.shape)}, "
                    f"压缩后 size≈{approx_bytes / 1024 / 1024:.3f} MB"
                )
            else:
                # 不压缩，直接上传张量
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
                    f"[edge][stage-0] 上传原始视频帧，shape={tuple(padded_video.shape)}, "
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

    edge_compute_end = time.perf_counter()
    edge_compute_time = (edge_compute_end - edge_compute_start) * 1000
    if enable_compression and partition == 0 and compression_qf < 100:
        edge_compute_time -= compress_time
    print(f"[edge] 端侧运行耗时: {edge_compute_time:.2f} ms")

    # 计算智能UDP超时时间
    smart_timeout = calculate_smart_timeout(approx_bytes, udp_stats)
    print(f"[edge] 计算智能UDP超时时间: {smart_timeout:.2f} s")

    # 5) 发送到云端（运作说明：端→云用UDP/TCP，云→端永远TCP）
    print(f"[edge] connecting to cloud {ip}:{port} ...")
    conn = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    conn.connect((ip, port))
    try:
        if enable_udp:
            # ===== 端→云：使用UDP有损传输 =====
            # print(f"[DEBUG] Sending UDP handshake with smart_timeout={smart_timeout}")
            send_short_data(conn, {"handshake": "collab_v1_udp", "udp_timeout": smart_timeout}, msg="handshake")
            # 创建UDP socket发送数据
            udp_sock = net_utils.get_udp_socket_client(ip, udp_port)
            try:
                # print(f"[DEBUG] Starting UDP data send, approx_bytes={approx_bytes}")
                net_utils.send_data_udp(udp_sock, payload, ip, udp_port, msg="feature_payload via UDP")
                # print(f"[DEBUG] UDP data send completed")
            finally:
                udp_sock.close()
            # 云→端：接收结果（永远TCP）
            result = get_short_data(conn)
        else:
            # ===== 端→云：使用TCP可靠传输 =====
            send_short_data(conn, "collab_v1", msg="handshake")
            send_data(conn, payload, msg="feature_payload", show=False)
            # 云→端：接收结果（永远TCP）
            result = get_short_data(conn)
    finally:
        conn.close()

    transfer_ms = result.get("transfer_ms", 0)
    print(f"[edge] 传输耗时: {transfer_ms:.2f} ms")

    translated_text = result.get("translated_text", "")
    print("\n" + "=" * 50)
    print("端云协同翻译结果:")
    print(translated_text)
    print("=" * 50 + "\n")
    total_latency = time.perf_counter() - total_start_time
    print(f"[edge][TOTAL] 端到端总运行时间: {total_latency*1000:.2f} ms")
    return {
        "translated_text": translated_text,
        "total_latency_ms": total_latency * 1000,
        "approx_bytes": int(approx_bytes),
        "transfer_ms": transfer_ms,
    }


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
    cloud.add_argument("--enable-udp", action="store_true", default=True, help="启用UDP有损传输支持")
    cloud.add_argument("--udp-port", type=int, default=9003, help="UDP服务端口")
    cloud.add_argument("--udp-timeout", type=int, default=0.5, help="UDP接收超时时间(秒)，默认0.5秒")

    edge = sub.add_parser("edge", help="启动边缘端推理")
    edge.add_argument("--ip", type=str, default="10.58.102.18")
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
    edge.add_argument("--enable-compression", action="store_true", default=False, help="启用 JPEG 压缩上传视频帧（仅在 partition=0 时有效）")
    edge.add_argument("--compression-qf", type=int, default=80, help="JPEG 压缩 Qf 值 (1-100, 越低压缩越强，默认 80")
    edge.add_argument("--enable-udp", action="store_true", default=True, help="启用UDP有损传输")
    edge.add_argument("--udp-port", type=int, default=9003, help="UDP远端端口")
    edge.add_argument("--udp-timeout", type=int, default=0.5, help="UDP远端超时时间(秒)，默认5秒")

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
            enable_udp=args.enable_udp,
            udp_port=args.udp_port,
            udp_timeout=args.udp_timeout,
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
                interval=20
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
                        enable_compression=args.enable_compression,
                        compression_qf=args.compression_qf,
                        enable_udp=args.enable_udp,
                        udp_port=args.udp_port,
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



