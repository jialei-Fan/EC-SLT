#!/usr/bin/env python3
"""
丢包率带宽测试脚本
==================

此脚本用于在Linux环境下模拟网络丢包，并运行带宽测试。

使用方法：
python lossy_bandwidth_test.py --loss-rate 0.05 --ip 127.0.0.1 --port 9922 --mode local

参数：
--loss-rate: 丢包率 (0.0 到 1.0)
--ip: 测试IP
--port: 测试端口
--mode: 测试模式 (local, server, client, custom)
--duration: 测试持续时间 (秒，默认30)

注意：需要root权限运行tc命令。
"""

import argparse
import subprocess
import sys
import time
import os

def setup_packet_loss(interface, loss_rate):
    """使用tc设置丢包率"""
    if loss_rate <= 0:
        return

    loss_percent = loss_rate * 100

    # 删除现有规则
    subprocess.run(['sudo', 'tc', 'qdisc', 'del', 'dev', interface, 'root'], 
                   capture_output=True, text=True)

    # 添加丢包规则
    cmd = [
        'sudo', 'tc', 'qdisc', 'add', 'dev', interface, 'root', 'netem', 
        'loss', f'{loss_percent}%'
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"设置丢包失败: {result.stderr}")
        return False

    print(f"已设置丢包率: {loss_percent}% 在接口 {interface}")
    return True

def cleanup_packet_loss(interface):
    """清理tc规则"""
    subprocess.run(['sudo', 'tc', 'qdisc', 'del', 'dev', interface, 'root'], 
                   capture_output=True, text=True)
    print(f"已清理丢包设置在接口 {interface}")

def get_interface_for_ip(ip):
    """根据IP获取网络接口"""
    if ip == "127.0.0.1" or ip.startswith("localhost"):
        return "lo"  # loopback接口

    # 使用ip route获取
    try:
        result = subprocess.run(['ip', 'route', 'get', ip], 
                               capture_output=True, text=True)
        if result.returncode == 0:
            # 解析输出，如: "192.168.1.1 dev eth0 src 192.168.1.100"
            lines = result.stdout.strip().split()
            if 'dev' in lines:
                dev_index = lines.index('dev')
                return lines[dev_index + 1]
    except:
        pass

    # 默认接口
    return "eth0"

def run_bandwidth_test(loss_rate, ip, port, mode, duration):
    """运行带宽测试"""
    # 获取接口
    interface = get_interface_for_ip(ip)
    print(f"目标IP: {ip}, 接口: {interface}")

    # 设置丢包
    if loss_rate > 0:
        if not setup_packet_loss(interface, loss_rate):
            print("无法设置丢包，退出")
            return

    try:
        # 运行monitor_test.py
        cmd = [sys.executable, 'monitor_test.py', mode]
        if mode in ['server', 'client']:
            cmd.extend([ip, str(port)])

        print(f"运行命令: {' '.join(cmd)}")
        process = subprocess.Popen(cmd)

        # 等待测试完成
        time.sleep(duration)
        process.terminate()
        process.wait()

    finally:
        # 清理丢包设置
        if loss_rate > 0:
            cleanup_packet_loss(interface)

def main():
    parser = argparse.ArgumentParser(description='丢包率带宽测试')
    parser.add_argument('--loss-rate', type=float, default=0.0, 
                       help='丢包率 (0.0-1.0)')
    parser.add_argument('--ip', default='127.0.0.1', 
                       help='测试IP')
    parser.add_argument('--port', type=int, default=9922, 
                       help='测试端口')
    parser.add_argument('--mode', default='local', 
                       choices=['local', 'server', 'client', 'custom'], 
                       help='测试模式')
    parser.add_argument('--duration', type=int, default=30, 
                       help='测试持续时间(秒)')

    args = parser.parse_args()

    if not (0 <= args.loss_rate <= 1):
        print("丢包率必须在0.0到1.0之间")
        return

    print(f"开始丢包率测试: 丢包率={args.loss_rate}, IP={args.ip}, 端口={args.port}, 模式={args.mode}")

    run_bandwidth_test(args.loss_rate, args.ip, args.port, args.mode, args.duration)

if __name__ == '__main__':
    main()