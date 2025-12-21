import time
import socket
import os
import sys
import torch
import pickle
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
        1. 生成数据并发送给服务端 由服务端记录时间
        2. 获取数据的传输时延 使用进程通信 - 供边缘端进行模型划分
    """
    def __init__(self, ip, bandwidth_value, port=9922, interval=3):
        super(MonitorClient, self).__init__()
        self.ip = ip
        self.bandwidth_value = bandwidth_value
        self.port = port
        self.interval = interval


    def start_client(self) -> None:
        data = torch.rand((1, 3, 224, 224))

        while True:
            try:
                conn = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                conn.settimeout(2.0)   # ★ 防止永久阻塞
                conn.connect((self.ip, self.port))

                net_utils.send_data(conn, data, "data", show=False)
                net_utils.send_short_data(conn, "break", show=False)

                latency = net_utils.get_short_data(conn)
                if latency is not None:
                    self.bandwidth_value.value = latency
                    net_utils.close_conn(conn)
                    break

            except (ConnectionRefusedError, socket.timeout):
                time.sleep(0.5)


    def schedular(self):
        # 使用定时机制 每隔一段时间后监测带宽
        # 创建调度器
        scheduler = BlockingScheduler()

        # 添加任务
        scheduler.add_job(self.start_client, 'interval', seconds=self.interval)
        scheduler.start()


    def run(self) -> None:
        # self.schedular()
        self.start_client()


if __name__ == '__main__':
    ip = "10.58.0.20"
    bandwidth_value = multiprocessing.Value('d', 0.0)
    monitor_cli = MonitorClient(ip=ip, bandwidth_value=bandwidth_value)

    monitor_cli.start()
    monitor_cli.join()
    print(f"[Main] Final measured bandwidth: {bandwidth_value.value:.2f} MB/s")