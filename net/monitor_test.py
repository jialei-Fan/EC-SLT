import multiprocessing
import sys
from monitor_server import MonitorServer
from monitor_client import MonitorClient

def calculate_smart_timeout(approx_bytes, udp_stats, max_timeout=30.0):
    """
    根据UDP带宽、传输包大小和丢包率计算智能超时时间。
    基本时间 = 包大小 / 带宽
    超时因子 = 1 + 丢包率 * 10 (简单调节)
    超时时间 = 基本时间 * 超时因子，限制在[min_timeout, max_timeout]
    """
    print(f"[DEBUG] calculate_smart_timeout: approx_bytes={approx_bytes}, udp_stats={udp_stats}")
    if not udp_stats or 'error' in udp_stats:
        print(f"[DEBUG] No valid udp_stats, returning default timeout 5.0")
        return 5.0  # 默认超时
    
    bandwidth_mbps = udp_stats.get('receive_bandwidth_mbps', 0)
    print("读取到的带宽为；"+str(bandwidth_mbps))
    if bandwidth_mbps <= 0:
        print(f"[DEBUG] Invalid bandwidth {bandwidth_mbps}, returning default timeout 5.0")
        return 5.0
    
    # 基本时间（秒）：字节 / (Mbps * 1e6 / 8)
    base_time = approx_bytes / (bandwidth_mbps * 1e6 / 8)
    print(f"[DEBUG] base_time calculated: {base_time:.4f} s")
    
    loss_rate = udp_stats.get('loss_rate', 0)
    # 超时因子：丢包率越大，因子越大
    factor = 1.2 + loss_rate * 2
    print(f"[DEBUG] loss_rate={loss_rate}, factor={factor}")
    
    timeout = base_time * factor
    # 限制范围
    timeout = min(timeout, max_timeout)
    print(f"[DEBUG] final timeout: {timeout:.2f} s")
    return timeout

"""
带宽监测工具使用指南
====================

此工具同时测量TCP和UDP的网络带宽性能。

【方式一】本地测试（同一台机器）
---------------------------------
python monitor_test.py local

输出示例：
[MonitorServer] TCP listening on 127.0.0.1:9922
[MonitorServer] UDP listening on 127.0.0.1:9923
[Monitor] TCP bandwidth: 850.45 MB/s
[Monitor] UDP bandwidth: 920.32 MB/s


【方式二】云端监测 - 只启动服务端
----------------------------------
python monitor_test.py server <ip> <port>

示例：
python monitor_test.py server 10.58.102.18 9922
# 启动MonitorServer在 10.58.102.18:9922 (TCP) 和 10.58.102.18:9923 (UDP)


【方式三】边缘端监测 - 只启动客户端（连接到云端）
--------------------------------------------------
python monitor_test.py client <cloud_ip> <port>

示例：
python monitor_test.py client 10.58.102.18 9922
# MonitorClient连接到云端的10.58.102.18:9922并输出TCP和UDP带宽


【方式四】仅带宽测试（参考collab使用场景）
----------------------------------------
直接运行一次带宽测量，适用于排查collab中带宽判断问题。
python monitor_test.py bandwidth <cloud_ip> <port>

示例：
python monitor_test.py bandwidth 10.58.102.18 9922

【方式五】自定义 - 完整的服务端和客户端
-----------------------------------------
修改脚本中的 server_ip 和 client_ip，然后运行：
python monitor_test.py custom

【方式六】Collab风格测试 - 模拟collab_infer中的monitor逻辑
-----------------------------------------
直接运行一次带宽测量，模拟collab_infer的场景。
python monitor_test.py collab <cloud_ip> <port>

示例：
python monitor_test.py collab 10.58.102.18 9922
"""

def run_local_test():
    """本地测试：在同一台机器上运行Server和Client（模拟 collab_infer 的带宽测量）。"""
    print("=" * 60)
    print("本地带宽测试（TCP + UDP）")
    print("=" * 60)
    
    ip = "127.0.0.1"
    port = 9922
    
    bandwidth_value = multiprocessing.Value('d', 0.0)
    
    print(f"\n[Main] 启动 MonitorServer 在 {ip}:{port} 和 {ip}:{port+1}")
    monitor_ser = MonitorServer(ip=ip, port=port)
    monitor_ser.daemon = True
    monitor_ser.start()
    
    # 等待服务端启动
    import time
    time.sleep(1)
    
    print(f"[Main] 启动 MonitorClient，连接到 {ip}:{port}（带宽测量）")
    # 这里模拟 collab_infer 场景：MonitorClient 启动后定期测量
    monitor_cli = MonitorClient(ip=ip, bandwidth_value=bandwidth_value, port=port, interval=20)
    monitor_cli.daemon = True
    monitor_cli.start()

    try:
        # 运行一段时间后退出
        run_seconds = 20
        print(f"\n[Main] 运行 {run_seconds}s 后停止测量（可 Ctrl-C 终止）\n")
        time.sleep(run_seconds)
    except KeyboardInterrupt:
        print("\n[Main] 手动中断")
    finally:
        monitor_cli.terminate()
        monitor_cli.join(timeout=1)

    print(f"\n[Main] 最终测量结果：TCP 带宽 {bandwidth_value.value:.2f} MB/s")


def run_server_only(ip="0.0.0.0", port=9922):
    """仅启动服务端"""
    print("=" * 60)
    print(f"MonitorServer 启动（监听 {ip}:{port} 和 {ip}:{port+1}）")
    print("=" * 60)
    print(f"\n使用说明：")
    print(f"1. 在边缘端运行: python monitor_test.py client {ip} {port}")
    print(f"2. TCP带宽测量：{ip}:{port}")
    print(f"3. UDP带宽测量：{ip}:{port+1}")
    print("\n等待客户端连接...\n")
    
    monitor_ser = MonitorServer(ip=ip, port=port)
    monitor_ser.start()
    monitor_ser.join()


def run_client_only(cloud_ip="10.58.102.18", port=9922):
    """仅启动客户端（只测量一次带宽）。"""
    print("=" * 60)
    print(f"MonitorClient 启动（连接到云端 {cloud_ip}:{port}）")
    print("=" * 60)
    print(f"\nTCP端口：{cloud_ip}:{port}")
    print(f"UDP端口：{cloud_ip}:{port+1}")

    bandwidth_value = multiprocessing.Value('d', 0.0)

    # 直接进行一次带宽测量，不启动调度器
    monitor_cli = MonitorClient(ip=cloud_ip, bandwidth_value=bandwidth_value, port=port, interval=20)
    tcp_bw, udp_stats = monitor_cli.measure_bandwidths()

    print(f"\n[client-only] 测量完成：")
    print(f"  - TCP 带宽：{tcp_bw:.2f} MB/s")
    if isinstance(udp_stats, dict):
        print(f"  - UDP 带宽：{udp_stats.get('receive_bandwidth_mbps', 0):.2f} Mbps")
        print(f"  - UDP 丢包率：{udp_stats.get('loss_rate', 0)*100:.2f}%")
    else:
        print(f"  - UDP 统计：{udp_stats}")

    # 测试 calculate_smart_timeout
    approx_bytes = 1000000  # 自定义常数，1MB
    timeout = calculate_smart_timeout(approx_bytes, udp_stats)
    print(f"[test] 计算的智能超时时间: {timeout:.2f} s")


def run_collab_test(cloud_ip="10.58.102.18", port=9922):
    """模拟collab_infer中的monitor逻辑进行测试"""
    print("=" * 60)
    print(f"Collab style monitor test（连接到云端 {cloud_ip}:{port}）")
    print("=" * 60)
    
    bandwidth_value = multiprocessing.Value('d', 0.0)
    
    # 动态读取带宽测量值（由外部的 MonitorClient 更新）
    tcp_bandwidth = 0.0
    udp_stats = None
    enable_bandwidth_monitor = True
    monitor_port = port
    if enable_bandwidth_monitor:
        print("[edge] 正在测量TCP和UDP带宽...")
        monitor_cli = MonitorClient(ip=cloud_ip, bandwidth_value=bandwidth_value, port=monitor_port, interval=20)
        tcp_bandwidth, udp_stats = monitor_cli.measure_bandwidths()
        print(f"[edge] TCP带宽: {tcp_bandwidth:.2f} MB/s")
        if udp_stats and 'error' not in udp_stats:
            print(f"[edge] UDP带宽: {udp_stats.get('receive_bandwidth_mbps', 0):.2f} Mbps")
            print(f"[edge] UDP丢包率: {udp_stats.get('loss_rate', 0)*100:.2f}%")
    
    # 自定义包大小常数（模拟collab_infer中的approx_bytes计算）
    approx_bytes = 1000000  # 1MB
    
    # 计算智能UDP超时时间
    smart_timeout = calculate_smart_timeout(approx_bytes, udp_stats)
    print(f"[edge] 计算智能UDP超时时间: {smart_timeout:.2f} s")


if __name__ == '__main__':
    import time
    
    if len(sys.argv) > 1:
        mode = sys.argv[1]
        
        if mode == "local":
            # 本地测试
            run_local_test()
            
        elif mode == "server":
            # 仅启动服务端
            server_ip = sys.argv[2] if len(sys.argv) > 2 else "0.0.0.0"
            server_port = int(sys.argv[3]) if len(sys.argv) > 3 else 9922
            run_server_only(server_ip, server_port)
            
        elif mode == "client":
            # 仅启动客户端
            cloud_ip = sys.argv[2] if len(sys.argv) > 2 else "127.0.0.1"
            cloud_port = int(sys.argv[3]) if len(sys.argv) > 3 else 9922
            run_client_only(cloud_ip, cloud_port)
            
        elif mode == "collab":
            # Collab风格测试
            cloud_ip = sys.argv[2] if len(sys.argv) > 2 else "10.58.102.18"
            cloud_port = int(sys.argv[3]) if len(sys.argv) > 3 else 9922
            run_collab_test(cloud_ip, cloud_port)

        else:
    # 默认：本地测试
            print(__doc__)
    # print("\n按ENTER键启动本地测试...")
    # input()
    # run_local_test()
