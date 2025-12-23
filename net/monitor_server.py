import os
import sys
from multiprocessing import Process
import torch
import pickle
import socket
from apscheduler.schedulers.blocking import BlockingScheduler
import multiprocessing
import time
# ensure project root on sys.path for package imports
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from net import net_utils

def get_bandwidth(conn):
    """
    通过一次信号传输来计算带宽
    :param conn: 连接好的conn
    :return: 带宽 MB/s
    """
    # 得到传输时延
    _,latency = net_utils.get_data(conn)
    # print(f"{latency} ms \n")
    # 计算数据的字节数 Byte 接收数据size固定为[1,3,224,224]
    # data_size = 1 * 3 * 224 * 224 * 8

    # x = torch.rand((1, 3, 224, 224))
    # print(len(pickle.dumps(x)))
    # 得到的数据大小为 602541 bytes
    data_size = 602541

    # 计算带宽 MB/s
    bandwidth = (data_size/1024/1024) / (latency / 1000)
    # print(f"monitor server get bandwidth : {bandwidth} MB/s ")
    return bandwidth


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
        socket_server = net_utils.get_socket_server(self.ip, self.port)
        socket_server.settimeout(1.0)  # 1秒超时，避免无限阻塞
        while True:
            try:
                conn, client = socket_server.accept()
                bandwidth = get_bandwidth(conn)
                net_utils.get_short_data(conn)  # 接收 break
                net_utils.send_short_data(conn, bandwidth, "bandwidth", show=False)
                net_utils.close_conn(conn)
            except socket.timeout:
                continue  # 继续循环
            except Exception as e:
                print(f"[monitor_server] error: {e}")
                break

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
    



