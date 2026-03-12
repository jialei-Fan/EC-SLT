#!/usr/bin/env python3
"""
测试UDP有损传输功能的脚本。
演示如何使用UDP发送和接收数据，并处理数据包丢失。
"""

import socket
import struct
import pickle
import torch
import time
import sys
from pathlib import Path

# 导入网络工具
sys.path.insert(0, str(Path(__file__).resolve().parent))
from net import net_utils


def test_udp_server(ip: str = "0.0.0.0", port: int = 9003, timeout: int = 10):
    """
    UDP服务端：接收数据并处理丢失的数据包。
    """
    print(f"[UDP Server] 在 {ip}:{port} 上启动...")
    
    udp_sock = net_utils.get_udp_socket_server(ip, port)
    print(f"[UDP Server] 等待数据...")
    
    try:
        obj, cost_ms, lost_count = net_utils.recv_data_udp(udp_sock, timeout=timeout, chunk_size=60000)
        
        print(f"[UDP Server] 接收成功!")
        print(f"  - 传输耗时: {cost_ms:.2f} ms")
        print(f"  - 丢失数据包: {lost_count}")
        
        if isinstance(obj, dict):
            print(f"  - 接收数据类型: dict")
            for key in list(obj.keys())[:5]:  # 只显示前5个key
                val = obj[key]
                if isinstance(val, torch.Tensor):
                    print(f"    - {key}: Tensor shape={val.shape}")
                else:
                    print(f"    - {key}: {type(val).__name__}")
        else:
            print(f"  - 接收数据类型: {type(obj).__name__}")
            if isinstance(obj, torch.Tensor):
                print(f"    - Tensor shape: {obj.shape}")
        
        return True
    except Exception as e:
        print(f"[UDP Server] 错误: {e}")
        return False
    finally:
        udp_sock.close()


def test_udp_client(ip: str = "127.0.0.1", port: int = 9003):
    """
    UDP客户端：发送测试数据。
    """
    print(f"[UDP Client] 连接到 {ip}:{port}...")
    
    # 创建测试数据
    test_data = {
        "stage": 3,
        "sign_emb": torch.randn(1, 100, 1024),  # 模拟sign embedding
        "attention_mask": torch.ones(1, 100),
        "max_new_tokens": 150,
        "num_beams": 4,
    }
    
    udp_sock = net_utils.get_udp_socket_client(ip, port)
    
    try:
        print(f"[UDP Client] 发送数据...")
        send_start = time.perf_counter()
        net_utils.send_data_udp(udp_sock, test_data, ip, port, msg="test_data")
        send_end = time.perf_counter()
        
        print(f"[UDP Client] 发送完成，耗时: {(send_end - send_start)*1000:.2f} ms")
        return True
    except Exception as e:
        print(f"[UDP Client] 错误: {e}")
        return False
    finally:
        udp_sock.close()


def test_local_udp():
    """
    本地测试：在同一台机器上运行服务端和客户端。
    """
    import threading
    
    print("=" * 60)
    print("本地UDP有损传输测试")
    print("=" * 60)
    
    # 使用线程运行服务端
    server_thread = threading.Thread(
        target=test_udp_server,
        args=("127.0.0.1", 9003, 5)
    )
    server_thread.daemon = True
    server_thread.start()
    
    # 等待服务端启动
    time.sleep(1)
    
    # 运行客户端
    client_success = test_udp_client("127.0.0.1", 9003)
    
    # 等待服务端完成
    server_thread.join(timeout=10)
    
    if client_success:
        print("\n✓ UDP测试完成!")
    else:
        print("\n✗ UDP测试失败!")
    
    print("=" * 60)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "server":
        host = sys.argv[2] if len(sys.argv) > 2 else "0.0.0.0"
        port = int(sys.argv[3]) if len(sys.argv) > 3 else 9003
        test_udp_server(host, port)
    elif len(sys.argv) > 1 and sys.argv[1] == "client":
        host = sys.argv[2] if len(sys.argv) > 2 else "127.0.0.1"
        port = int(sys.argv[3]) if len(sys.argv) > 3 else 9003
        test_udp_client(host, port)
    else:
        # 默认运行本地测试
        test_local_udp()
