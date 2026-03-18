import os
import sys
from multiprocessing import Process
import torch
import pickle
import socket
import struct
from apscheduler.schedulers.blocking import BlockingScheduler
import multiprocessing
import time
import threading
# ensure project root on sys.path for package imports
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from net import net_utils

def get_bandwidth(conn):
    """
    通过一次信号传输来计算TCP带宽
    :param conn: 连接好的conn
    :return: 带宽 MB/s
    """
    # 得到传输时延
    _,latency = net_utils.get_data(conn)
    # 计算数据的字节数 Byte 接收数据size固定为[1,3,224,224]
    data_size = 602541
    # 计算带宽 MB/s
    bandwidth = (data_size/1024/1024) / (latency / 1000)
    return bandwidth


def get_bandwidth_udp(udp_sock, timeout=5):
    """
    基于统计的UDP带宽测量，记录每包到达时间、序号、时间戳，统计丢包、抖动、RTT、带宽等
    :param udp_sock: 绑定的UDP socket
    :param timeout: 接收超时时间
    :return: 统计分析字典
    """
    # print(f"[DEBUG] Starting UDP bandwidth measurement with timeout={timeout}")
    import statistics
    udp_sock.settimeout(timeout)
    packet_records = {}
    start_time = None
    end_time = None
    total_received = 0
    while True:
        try:
            data, addr = udp_sock.recvfrom(65536)
            now = time.time()
            if len(data) >= 12:
                seq, ts = struct.unpack("!I d", data[:12])
                chunk = data[12:]
                if seq == 0xFFFFFFFF:
                    end_time = now
                    # print(f"[DEBUG] Received end packet, ending measurement")
                    break
                if start_time is None:
                    start_time = now
                    # print(f"[DEBUG] Started receiving packets at {now}")
                packet_records[seq] = (ts, now, len(chunk))
                total_received += len(chunk)
             
        except socket.timeout:

            break
        except Exception as e:
            break
    if not packet_records:

        return {'error': '未收到任何UDP包'}
    # 统计分析
    seqs = sorted(packet_records.keys())
    send_times = [packet_records[s][0] for s in seqs]
    arrival_times = [packet_records[s][1] for s in seqs]
    sizes = [packet_records[s][2] for s in seqs]
    sent_count = max(seqs) + 1 if seqs else 0
    received_count = len(seqs)
    lost_packets = sent_count - received_count if sent_count > 0 else 0
    loss_rate = lost_packets / sent_count if sent_count > 0 else 0
    # print(f"[DEBUG] Packets: sent={sent_count}, received={received_count}, lost={lost_packets}, loss_rate={loss_rate}")
    # # 接收带宽
    if arrival_times and len(arrival_times) > 1:
        receive_duration = arrival_times[-1] - arrival_times[0]
        total_received_bytes = sum(sizes)
        receive_bandwidth = total_received_bytes / receive_duration if receive_duration > 0 else 0
    else:
        receive_bandwidth = 0

    # 发送带宽
    if send_times and len(send_times) > 1:
        send_duration = send_times[-1] - send_times[0]
        total_sent_bytes = sent_count * sizes[0] if sizes else 0
        send_bandwidth = total_sent_bytes / send_duration if send_duration > 0 else 0
    else:
        send_bandwidth = 0

    # 抖动
    if len(arrival_times) > 2:
        intervals = [arrival_times[i] - arrival_times[i-1] for i in range(1, len(arrival_times))]
        avg_interval = statistics.mean(intervals)
        jitter = statistics.stdev(intervals) if len(intervals) > 1 else 0
    else:
        avg_interval = 0
        jitter = 0
    # print(f"[DEBUG] Jitter: {jitter}")
    # RTT
    rtts = []
    for i, arr in enumerate(arrival_times):
        if i < len(send_times):
            rtt = arr - send_times[i]
            rtts.append(rtt * 1000)
    avg_rtt = statistics.mean(rtts) if rtts else 0
    std_rtt = statistics.stdev(rtts) if len(rtts) > 1 else 0
    # print(f"[DEBUG] RTT: avg={avg_rtt}ms, std={std_rtt}ms")
    # 峰值带宽
    if len(send_times) > 2:
        min_intervals = [min(send_times[i+1] - send_times[i], send_times[i+2] - send_times[i+1]) for i in range(len(send_times)-2)]
        peak_interval = min(min_intervals) if min_intervals else 0.0001
        peak_bandwidth = sizes[0] * 2 / peak_interval if peak_interval > 0 else 0
    else:
        peak_bandwidth = 0
    # print(f"[DEBUG] Peak bandwidth: {peak_bandwidth} B/s")
    # 网络质量
    def assess_network_quality(loss_rate, jitter):
        if loss_rate < 0.01 and jitter < 0.001:
            return 'excellent'
        elif loss_rate < 0.05 and jitter < 0.005:
            return 'good'
        elif loss_rate < 0.10 and jitter < 0.01:
            return 'acceptable'
        else:
            return 'poor'
    results = {
        'sent_packets': sent_count,
        'received_packets': received_count,
        'lost_packets': lost_packets,
        'loss_rate': loss_rate,
        'send_bandwidth_mbps': send_bandwidth / (1024*1024),
        'receive_bandwidth_mbps': receive_bandwidth / (1024*1024),
        'peak_bandwidth_mbps': peak_bandwidth / (1024*1024),
        'avg_interval_ms': avg_interval * 1000,
        'jitter_ms': jitter * 1000,
        'avg_rtt_ms': avg_rtt,
        'std_rtt_ms': std_rtt,
        'network_quality': assess_network_quality(loss_rate, jitter)
    }
    # print(f"[UDP Monitor] 统计: {results}")
    return results


class MonitorServer(Process):
    """
        带宽监视器服务端，其工作流程如下：ip为传入的ip 端口默认为9922
        1. 带宽监视器客户端传来的数据 ： 通过定时机制开启 每隔一段时间开启一次
        2. 记录传输时间需要的传输时延 (ms)
        3. 计算带宽 并将速度转换成单位 MB/s
        4. 将带宽数据返回给客户端
    """
    def __init__(self, ip, port=9922, interval=3):
        super(MonitorServer, self).__init__()
        self.ip = ip
        self.port = port
        self.interval = interval


    def start_server(self) -> None:
        # 创建一个socket服务端
        socket_server = net_utils.get_socket_server(self.ip, self.port)
        # 超过10s没有连接后自动断开 不会一直阻塞等待
        # socket_server.settimeout(10)

        # 等待客户端连接 没有客户端连接的话会一直阻塞并等待
        conn, client = socket_server.accept()

        # 获得传输带宽 MB/s
        bandwidth = get_bandwidth(conn)

        # 插入一个break消息接收 防止数据粘包现象
        net_utils.get_short_data(conn)

        # 将获取的带宽传输到客户端
        net_utils.send_short_data(conn, bandwidth, "bandwidth", show=False)

        # 关闭连接
        net_utils.close_conn(conn)
        net_utils.close_socket(socket_server)


    def schedular(self):
        # 使用定时机制 每隔一段时间后监测带宽
        # 创建调度器
        scheduler = BlockingScheduler()

        # 添加任务
        scheduler.add_job(self.start_server, 'interval', seconds=self.interval)
        scheduler.start()


    def run(self) -> None:
        """同时运行TCP和UDP带宽测量"""
        tcp_socket = net_utils.get_socket_server(self.ip, self.port)
        tcp_socket.settimeout(1.0)
        
        # 创建UDP socket
        udp_socket = net_utils.get_udp_socket_server(self.ip, self.port + 1)  # UDP端口为TCP+1
        
        print(f"[MonitorServer] TCP listening on {self.ip}:{self.port}")
        print(f"[MonitorServer] UDP listening on {self.ip}:{self.port + 1}")
        
        while True:
            try:
                # 尝试接收TCP连接
                try:
                    conn, client = tcp_socket.accept()
                    # 接收请求类型
                    request = net_utils.get_short_data(conn)
                    
                    if request == "udp_test":
                        # ===== UDP带宽测试 =====
                        # 回复"READY"告知客户端可以开始发送UDP数据
                        net_utils.send_short_data(conn, "READY", show=False)
                        # 接收UDP数据并统计
                        try:
                            udp_stats = get_bandwidth_udp(udp_socket, timeout=5)
                        except Exception as e:
                            udp_stats = {'error': f'UDP measurement failed: {e}'}

                        # 通过TCP返回详细统计结果（用pickle序列化）
                        import pickle
                        try:
                            net_utils.send_data(conn, udp_stats, show=False)
                        except Exception as e:
                            print(f"[UDP Monitor] failed to send stats: {e}")
                        # print(f"[UDP Monitor] UDP统计: {udp_stats}")
                        
                    elif request == "tcp_test":
                        # ===== TCP带宽测试 =====
                        # 回复"READY"告知客户端可以开始发送大数据
                        net_utils.send_short_data(conn, "READY", show=False)
                        
                        # 接收TCP数据并计算带宽
                        bandwidth_tcp = get_bandwidth(conn)
                        net_utils.get_short_data(conn)  # 接收 break
                        net_utils.send_short_data(conn, bandwidth_tcp, show=False)
                        print(f"[TCP Monitor] bandwidth: {bandwidth_tcp:.2f} MB/s")
                    
                    else:
                        print(f"[TCP handler] unknown request: {request}")
                    
                    net_utils.close_conn(conn)
                    
                except socket.timeout:
                    pass
                except Exception as e:
                    print(f"[TCP handler] error: {e}")
                    pass
                    
            except KeyboardInterrupt:
                print("[MonitorServer] shutting down...")
                break
            except Exception as e:
                print(f"[monitor_server] error: {e}")
                time.sleep(0.1)

class BandwidthMonitorProcess(multiprocessing.Process):
    def __init__(self, ip, port, bandwidth_value, interval=3):
        super().__init__()
        self.ip = ip
        self.port = port
        self.bandwidth_value = bandwidth_value
        self.interval = interval
        self._stop_event = multiprocessing.Event()

    def run(self):
        while not self._stop_event.is_set():
            try:
                conn = net_utils.get_socket_client(self.ip, self.port)
                bw = get_bandwidth(conn)
                net_utils.send_short_data(conn, "break", show=False)
                bw = net_utils.get_short_data(conn)
                net_utils.close_conn(conn)

                if bw > 0:
                    self.bandwidth_value.value = bw
                    print(f"[bandwidth] updated: {bw:.2f} MB/s")

            except Exception as e:
                print(f"[bandwidth][warn] {e}")

            time.sleep(self.interval)

    def stop(self):
        self._stop_event.set()


if __name__ == '__main__':
    ip = "10.58.0.20"
    monitor_ser = MonitorServer(ip=ip)

    monitor_ser.start()
    monitor_ser.join()
    



