
import argparse
import pickle
import socket
import struct
import time
from pathlib import Path

import torch
import yaml
from transformers import MBartTokenizer
from transformers.modeling_outputs import BaseModelOutput

from hpman.m import _

from models import gloss_free_model
from definition import *
import utils as utils

from torchvision import transforms
from torch.nn.utils.rnn import pad_sequence
import cv2
import numpy as np
from PIL import Image
import platform
import speedtest as spt
# ========================== 通用 socket 工具 ==========================
def get_socket_server(ip, port, max_client_num=10):
    """
    为服务端 - 云端设备创建一个socket 用来等待客户端连接
    :param ip: 云端设备机器的ip
    :param port: socket的网络端口
    :param max_client_num: 最大可连接的用户数
    :return: 创建好的socket
    """
    socket_server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)  # 创建socket

    # 判断使用的是什么平台
    sys_platform = platform.platform().lower()
    if "windows" in sys_platform:
        socket_server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # windows
    else:
        socket_server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1) # macos or linux

    socket_server.bind((ip, port))  # 绑定端口号
    socket_server.listen(max_client_num)  # 打开监听
    return socket_server


def get_socket_client(ip, port):
    """
    客户端(边端设备)创建一个socket 用于连接云端设备
    :param ip: 要连接的云端设备机器的ip
    :param port: 云端设备socket的端口
    :return: 创建好的连接
    """
    conn = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    conn.connect((ip, port))
    return conn


def close_conn(conn):
    """
    边端设备 终止conn连接
    :param conn: conn连接
    :return: 终止连接
    """
    conn.close()



def close_socket(p):
    """
    云端设备 关闭socket
    :param p: socket
    :return:关闭连接
    """
    p.close()


def wait_client(p):
    """
    等待一次conn连接
    :param p: socket
    :return:
    """
    conn, client = p.accept()
    print(f"successfully connection :{conn}")
    return conn,client
# 把以下内容替换/添加到 net_utils.py （或你存放这些函数的模块）
import struct
import pickle
import time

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

def get_bandwidth():
    """
    获取当前的网络带宽
    :return: 网络带宽 MB/s
    """
    print("正在获取网络带宽，wait...")
    spd = spt.Speedtest(secure=True)
    spd.get_best_server()

    # download = int(spd.download() / 1024 / 1024)
    upload = int(spd.upload() / 1024 / 1024)

    # print(f'当前下载速度为：{str(download)} MB/s')
    print(f'当前上传速度为：{str(upload)} MB/s')
    return upload


def get_speed(network_type,bandwidth):
    """
    根据speed_type获取网络带宽
    :param network_type: 3g lte or wifi
    :param bandwidth 对应的网络速度 3g单位为KB/s lte和wifi单位为MB/s
    :return: 带宽速度 单位：Bpms bytes_per_ms 单位毫秒内可以传输的字节数
    """
    transfer_from_MB_to_B = 1024 * 1024
    transfer_from_KB_to_B = 1024

    if network_type == "3g":
        return bandwidth * transfer_from_KB_to_B / 1000
    elif network_type == "lte" or network_type == "wifi":
        return bandwidth * transfer_from_MB_to_B / 1000
    else:
        raise RuntimeError(f"目前不支持network type - {network_type}")


def create_server(p):
    """
    使用socket 建立一个 server - 循环等待客户端发来请求
    一般仅在测试的时候进行使用
    :param p: socket连接
    :return: None
    """
    while True:
        conn, client = p.accept()  # 接收到客户端的请求
        print(f"connect with client :{conn} successfully ")

        sum_time = 0.0
        # 收发消息
        data = [conn.recv(1)]  # 为了更准确地记录时间，先获取长度为1的消息，之后开启计时
        while True:
            start_time = time.perf_counter()  # 记录开始时间
            packet = conn.recv(1024)
            end_time = time.perf_counter()  # 记录结束时间
            transport_time = (end_time - start_time) * 1000
            sum_time += transport_time  # 传输时间累计到sum_time变量中

            data.append(packet)
            if len(packet) < 1024:  # 长度 < 1024 代表所有数据已经被接受
                break

        parse_data = pickle.loads(b"".join(data))  # 发送和接收数据都使用pickle包，所以这里进行解析pickle
        print(f"get all data come from :{conn} successfully ")

        if torch.is_tensor(parse_data):  # 主要对tensor数据进行数据大小的衡量
            total_num = 1
            for num in parse_data.shape:
                total_num += num
            data_size = total_num * 4
        else:
            data_size = 0.0

        print(f"data size(bytes) : {data_size} \t transfer time : {sum_time:.3} ms")
        print("=====================================")
        conn.send("yes".encode("UTF-8"))  # 接收到所有请求后回复client
        conn.close()


def show_speed(data_size,actual_latency,speed_Bpms):
    """
    用于比较：
    （1）iperf真实带宽 和 预测带宽
    （2）真实传输时延 和 根据公式计算得出的的预测传输时延
    一般只有测试的时候会使用
    :param data_size: 数据大小 - bytes
    :param actual_latency: 实际传输时延
    :param speed_Bpms: iperf获取的真实带宽
    :return: 展示比较 应该是差不多的比较结果
    """
    print(f"actual speed : {speed_Bpms:.3f} B/ms")  # iperf获取的带宽
    print(f"predicted speed : {(data_size/actual_latency):.3f} B/ms")  # 通过数据大小和真实传输时间计算的带宽

    print(f"actual latency for {data_size} bytes : {actual_latency:.3f} ms")  # 实际记录的时延
    print(f"predicted latency for {data_size} bytes : {(data_size / speed_Bpms):.3f} ms")  # 通过iperf带宽预测的时延


# ========================== UDP 有损传输工具 ==========================

def send_data_udp(udp_sock, obj, ip, port, msg: str = "payload", chunk_size: int = 60000, show: bool = True):
    """
    使用UDP有损传输发送数据（带序列号用于识别丢失的数据包）。
    
    协议说明：
      - 先通过TCP发送元数据（总字节数、分块数等）
      - 然后通过UDP发送各个数据块，每个块包含：[4B序列号(大端)] + [数据块]
      - 接收方根据序列号识别丢失的数据包，用全0字节替换
    
    Args:
        udp_sock: UDP socket 对象，需要提前套接字已createated
        obj: 要发送的python对象（会被pickle序列化）
        ip: 目标IP地址
        port: 目标UDP端口
        msg: 日志消息前缀
        chunk_size: UDP数据块大小（不包括4B序列号头），默认60KB
        show: 是否打印日志
    
    Returns:
        None
    """
    payload = pickle.dumps(obj)
    total_size = len(payload)
    num_chunks = (total_size + chunk_size - 1) // chunk_size  # 向上取整
    
    if show:
        print(f"[send_udp] {msg} ({total_size} bytes), splitting into {num_chunks} chunks (chunk_size={chunk_size})")
    
    # 发送每个数据块，添加4字节序列号
    for seq_num in range(num_chunks):
        start_idx = seq_num * chunk_size
        end_idx = min(start_idx + chunk_size, total_size)
        chunk_data = payload[start_idx:end_idx]
        
        # 构造数据包：[4B序列号] + [数据块]
        packet = struct.pack("!I", seq_num) + chunk_data
        
        # 发送UDP数据包
        udp_sock.sendto(packet, (ip, port))
    
    if show:
        print(f"[send_udp] {msg} sent {num_chunks} UDP packets to {ip}:{port}")


def recv_data_udp(udp_sock, timeout: int = 5, chunk_size: int = 60000, show: bool = True):
    """
    使用UDP接收数据（处理丢失的数据包）。
    
    协议说明：
      - 接收所有进来的UDP数据包
      - 每个包的格式：[4B序列号(大端)] + [数据块]
      - 根据序列号重建原始数据，缺失的数据块用全0字节替换
    
    Args:
        udp_sock: UDP socket 对象
        timeout: 等待新数据包的超时时间（秒）。单个周期无新数据包时停止接收
        chunk_size: 预期的UDP数据块大小（不包括4B序列号头），默认60KB
        show: 是否打印日志
    
    Returns:
        (反序列化后的对象, 接收耗时ms, 丢失数据包数)
    """
    udp_sock.settimeout(timeout)
    received_chunks = {}
    max_seq_num = -1
    total_size = 0
    lost_count = 0
    end_received = False
    start_time = time.perf_counter()
    
    while True:
        try:
            packet, _ = udp_sock.recvfrom(chunk_size + 4)
            
            # 解析序列号和数据
            if len(packet) < 4:
                continue
            
            seq_num = struct.unpack("!I", packet[:4])[0]
            chunk_data = packet[4:]
            if seq_num == 0xFFFFFFFF:
                end_received = True
                break
            received_chunks[seq_num] = chunk_data
            max_seq_num = max(max_seq_num, seq_num)
            total_size += len(chunk_data)
            
        except socket.timeout:
            # 超时，停止接收
            break
        except Exception as e:
            print(f"[recv_udp] error: {e}")
            break
    
    end_time = time.perf_counter()
    cost_ms = (end_time - start_time) * 1000.0
    
    if max_seq_num < 0:
        raise RuntimeError("[recv_udp] 没有接收到任何UDP数据包")
    
    # 重建数据，缺失的数据包用全0替换
    reconstructed_chunks = []
    for seq_num in range(max_seq_num + 1):
        if seq_num in received_chunks:
            reconstructed_chunks.append(received_chunks[seq_num])
        else:
            # 获取该数据块的大小（最后一个块可能较小，其他都是chunk_size大小）
            if seq_num < max_seq_num:
                lost_chunk_size = chunk_size
            else:
                # 最后一个块的大小需要根据总大小推断
                expected_total = sum(len(c) for c in received_chunks.values())
                lost_chunk_size = chunk_size - (expected_total % chunk_size) if expected_total % chunk_size != 0 else chunk_size
            
            reconstructed_chunks.append(b'\x00' * lost_chunk_size)
            lost_count += 1
    
    payload = b"".join(reconstructed_chunks)
    obj = pickle.loads(payload)
    
    if show:
        print(f"[recv_udp] 接收到 {len(received_chunks)} 个数据包, 丢失 {lost_count} 个, 总耗时 {cost_ms:.2f} ms")
    
    return obj, cost_ms, lost_count


def get_udp_socket_client(ip: str, port: int) -> socket.socket:
    """
    创建一个UDP客户端socket。
    
    Args:
        ip: 目标服务器IP地址
        port: 目标服务器端口
    
    Returns:
        UDP socket 对象
    """
    udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    # UDP通常不需要connect()，但设置上也有好处（可以过滤来自其他地址的数据）
    udp_sock.connect((ip, port))
    return udp_sock


def get_udp_socket_server(ip: str, port: int) -> socket.socket:
    """
    创建一个UDP服务端socket。
    
    Args:
        ip: 绑定的本地IP地址（通常为 0.0.0.0 以接收所有接口）
        port: 绑定的本地端口
    
    Returns:
        UDP socket 对象
    """
    udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    udp_sock.bind((ip, port))
    return udp_sock