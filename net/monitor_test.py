import multiprocessing
from monitor_server import MonitorServer
from monitor_client import MonitorClient

if __name__ == '__main__':
    ip = "10.58.0.20"

    # 创建共享的带宽值（用于进程间通信）
    bandwidth_value = multiprocessing.Value('d', 0.0)

    monitor_ser = MonitorServer(ip=ip)
    monitor_cli = MonitorClient(ip=ip, bandwidth_value=bandwidth_value)

    monitor_ser.start()
    monitor_cli.start()

    monitor_cli.join()
    monitor_ser.join()
    print(f"[Main] Final measured bandwidth: {bandwidth_value.value:.2f} MB/s")
