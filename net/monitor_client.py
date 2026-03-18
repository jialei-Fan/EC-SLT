import time
import socket
import os
import sys
import torch
import pickle
import struct
from multiprocessing import Process
from apscheduler.schedulers.blocking import BlockingScheduler
import multiprocessing

# ensure project root on sys.path for package imports
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from net import net_utils


class MonitorClient(Process):
    """
        带宽监视器客户端，其工作流程如下：通过定时机制每隔一段时间测量一次
        1. 同时生成TCP和UDP数据并发送给服务端 由服务端记录时间
        2. 获取数据的传输时延 使用进程通信 - 供边缘端进行模型划分
    """
    def __init__(self, ip, bandwidth_value, port=9922, interval=3):
        super(MonitorClient, self).__init__()
        self.ip = ip
        self.bandwidth_value = bandwidth_value
        self.port = port
        self.interval = interval
        self.udp_port = port + 1  # UDP端口为TCP+1

    def test_tcp_bandwidth(self) -> float:
        """TCP带宽测试，返回带宽值"""
        data = torch.rand((1, 3, 224, 224))
        
        while True:
            try:
                conn = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                conn.settimeout(2.0)
                conn.connect((self.ip, self.port))

                # 第一步：发送TCP测试请求
                net_utils.send_short_data(conn, "tcp_test", show=False)
                
                # 第二步：等待服务端"READY"回复
                ready = net_utils.get_short_data(conn)
                if ready != "READY":
                    conn.close()
                    time.sleep(0.5)
                    continue
                
                # 第三步：发送大数据
                net_utils.send_data(conn, data, "data", show=False)
                net_utils.send_short_data(conn, "break", show=False)

                # 第四步：接收带宽结果
                bandwidth_tcp = net_utils.get_short_data(conn)
                if bandwidth_tcp is not None and bandwidth_tcp > 0:
                    self.bandwidth_value.value = bandwidth_tcp
                    print(f"[Monitor] TCP bandwidth: {bandwidth_tcp:.2f} MB/s")
                    net_utils.close_conn(conn)
                    return bandwidth_tcp

            except (ConnectionRefusedError, socket.timeout, ConnectionResetError):
                time.sleep(0.5)
            except Exception as e:
                print(f"[TCP Monitor] error: {e}")
                time.sleep(0.5)
        return 0.0

    def test_udp_bandwidth(self) -> None:
        """UDP带宽测试"""
        # UDP测试：使用握手同步保证数据完整性
        udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        tcp_notify_sock = None
        
        try:
            # print("[DEBUG] Starting UDP bandwidth test")
            # 第一步：通过TCP通知服务端准备UDP测试
            tcp_notify_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            # Use a short timeout for the initial TCP handshake, but allow more time
            # for the server to collect UDP statistics and send them back.
            tcp_notify_sock.settimeout(5.0)
            tcp_notify_sock.connect((self.ip, self.port))
            # print("[DEBUG] TCP notify connection established")F
            
            # 发送UDP测试请求
            net_utils.send_short_data(tcp_notify_sock, "udp_test", show=False)
            # print("[DEBUG] Sent UDP test request")
            
            # 等待服务端回复"READY"
            ready = net_utils.get_short_data(tcp_notify_sock)
            if ready != "READY":
                print(f"[UDP Monitor] Server not ready: {ready}")
                tcp_notify_sock.close()
                return None
            
            # Once the server is ready, the UDP measurement can take several seconds;
            # disable the TCP timeout so we don't disconnect while waiting for stats.
            tcp_notify_sock.settimeout(None)
            
            # print("[DEBUG] Server ready, starting UDP send")
            # 第二步：发送UDP数据
            data = torch.rand((1, 3, 224, 224))
            payload = pickle.dumps(data)
            
            chunk_size = 60000
            num_chunks = (len(payload) + chunk_size - 1) // chunk_size
            
            # 快速发送所有数据块
            for i in range(num_chunks):
                start_idx = i * chunk_size
                end_idx = min(start_idx + chunk_size, len(payload))
                chunk = payload[start_idx:end_idx]
                # 添加序列号和时间戳以便服务端计算
                packet = struct.pack("!I d", i, time.time()) + chunk
                udp_sock.sendto(packet, (self.ip, self.udp_port))
                time.sleep(0.001)  # 间隔1ms
            
            # 发送结束信号
            end_packet = struct.pack("!I", 0xFFFFFFFF) + b""  # 特殊序列号表示结束
            udp_sock.sendto(end_packet, (self.ip, self.udp_port))
            
            print(f"[Monitor] UDP packets sent: {num_chunks} chunks")
            
            # 第三步：等待服务端计算结果
            # print("[DEBUG] Waiting for UDP stats from server (this may take a while)")
            # print(f"[DEBUG] TCP socket timeout is {tcp_notify_sock.gettimeout()} seconds")
            try:
                bandwidth_udp, _ = net_utils.get_data(tcp_notify_sock)  # 接收大数据
                # print(f"[DEBUG] Received UDP stats: {bandwidth_udp}")
                if isinstance(bandwidth_udp, dict):
                    print(f"[Monitor] UDP stats: loss_rate={bandwidth_udp.get('loss_rate', 'N/A')}")
                elif bandwidth_udp is not None and bandwidth_udp > 0:
                    print(f"[Monitor] UDP bandwidth: {bandwidth_udp:.2f} MB/s")
            except socket.timeout as e:
                print(f"[UDP Monitor] error: timed out waiting for stats ({e})")
                bandwidth_udp = None
            except Exception as e:
                print(f"[UDP Monitor] error receiving stats: {e}")
                bandwidth_udp = None
            
            tcp_notify_sock.close()
            
        except Exception as e:
            print(f"[UDP Monitor] error: {e}")
            bandwidth_udp = None
        finally:
            if tcp_notify_sock:
                try:
                    tcp_notify_sock.close()
                except:
                    pass
            udp_sock.close()
        return bandwidth_udp

    def measure_bandwidths(self) -> tuple:
        """同时测量TCP和UDP带宽，返回 (tcp_bandwidth, udp_stats)"""
        tcp_result = [0.0]
        udp_result = [None]
        
        def tcp_thread_func():
            tcp_result[0] = self.test_tcp_bandwidth()
        
        def udp_thread_func():
            udp_result[0] = self.test_udp_bandwidth()
        
        import threading
        tcp_thread = threading.Thread(target=tcp_thread_func, daemon=True)
        udp_thread = threading.Thread(target=udp_thread_func, daemon=True)
        
        tcp_thread.start()
        time.sleep(0.5)  # 让TCP先启动
        udp_thread.start()
        

        tcp_thread.join(timeout=10)
        udp_thread.join(timeout=15)
        return tcp_result[0], udp_result[0]

    def start_client(self):
        """启动客户端带宽测量"""
        self.measure_bandwidths()

    def schedular(self):
        # 使用定时机制 每隔一段时间后监测带宽
        # 创建调度器
        scheduler = BlockingScheduler()

        # 添加任务
        scheduler.add_job(self.start_client, 'interval', seconds=self.interval)
        scheduler.start()


    def run(self) -> None:
        self.schedular()


if __name__ == '__main__':
    ip = "10.58.0.20"
    bandwidth_value = multiprocessing.Value('d', 0.0)
    monitor_cli = MonitorClient(ip=ip, bandwidth_value=bandwidth_value)

    monitor_cli.start()
    monitor_cli.join()
    print(f"[Main] Final measured bandwidth: {bandwidth_value.value:.2f} MB/s")