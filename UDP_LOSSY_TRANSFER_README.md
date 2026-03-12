# UDP 有损传输模块 - 使用指南

## ⚡ 快速开始

如果传输耗时过长（例如60秒），**必须指定 `--udp-timeout`** 参数：

```bash
# 云端 - 记得添加 --udp-timeout
python collab_infer.py cloud --ip 0.0.0.0 --port 9002 \
    --enable-udp --udp-port 9003 --udp-timeout 5 \
    --config configs/config_gloss_free.yaml \
    --checkpoint out/Gloss-Free/best_checkpoint.pth

# 边缘端
python collab_infer.py edge --ip <cloud-ip> --port 9002 \
    --enable-udp --udp-port 9003 \
    --input /path/to/video.mp4 --input-type video
```

**关键点**：始终在云端指定 `--udp-timeout 5` （或适当的值），默认为5秒。

## 概述

此文档说明如何使用新增的UDP有损传输功能。与TCP可靠传输相比，UDP允许数据包在网络传输过程中丢失，从而实现更低的往返延迟。本实现通过添加4字节序列号来识别丢失的数据包，并使用全零字节替代丢失的数据块。

## 核心特性

1. **序列号识别丢失数据包**：每个UDP数据包包含4字节（大端格式）的序列号
2. **零替换策略**：丢失的数据包用全零字节替换，而不是重传
3. **无握手开销**：避免TCP的三次握手和确认机制
4. **可选模式**：可通过命令行参数启用/禁用UDP

## 技术细节

### 数据包格式

```
┌─────────────────┬──────────────┐
│  4B 序列号(BE)  │   数据块     │
│   (0, 1, 2...)  │  (0-60KB)    │
└─────────────────┴──────────────┘
```

- **序列号**：大端整数（Big Endian），从0开始递增
- **数据块大小**：默认60KB，可配置以适应不同的网络条件

### 接收端处理流程

```
1. 接收所有UDP数据包
2. 根据序列号建立映射
3. 按序列号顺序重建数据
   - 如果收到对应序列号的数据块→使用该块
   - 如果未收到对应序列号的数据块→用全零字节替换（块大小为60KB）
4. 将重建后的数据解pickle反序列化为Python对象
```

## 使用方法

### 启动云端服务（支持UDP）

```bash
python collab_infer.py cloud \
    --ip 0.0.0.0 \
    --port 9002 \
    --enable-udp \
    --udp-port 9003 \
    --udp-timeout 5 \
    --config configs/config_gloss_free.yaml \
    --checkpoint out/Gloss-Free/best_checkpoint.pth \
    --device cuda
```

**参数说明：**
- `--enable-udp`：启用UDP有损传输支持
- `--udp-port 9003`：UDP服务端口（默认9003）
- `--udp-timeout 5`：UDP接收超时时间（秒，默认5秒）。建议值为5-10秒，避免过长导致传输延迟

### 启动边缘端推理（使用UDP）

```bash
python collab_infer.py edge \
    --ip 10.58.102.18 \
    --port 9002 \
    --enable-udp \
    --udp-port 9003 \
    --input /path/to/video.mp4 \
    --input-type video \
    --partition 3 \
    --config configs/config_gloss_free.yaml \
    --checkpoint out/Gloss-Free/best_checkpoint.pth \
    --device cpu
```

**参数说明：**
- `--enable-udp`：启用UDP有损传输
- `--udp-port 9003`：UDP远端端口（应与云端的udp-port一致）

### 测试UDP功能

```bash
# 本地测试（启动服务端和客户端）
python test_udp_lossy.py

# 或分别启动服务端和客户端：
# 终端1（服务端）
python test_udp_lossy.py server 0.0.0.0 9003

# 终端2（客户端）
python test_udp_lossy.py client 127.0.0.1 9003
```

## 新增API函数

### net_utils.py 中的UDP函数

#### 1. `send_data_udp()`
```python
def send_data_udp(
    udp_sock: socket.socket,
    obj: Any,
    ip: str,
    port: int,
    msg: str = "payload",
    chunk_size: int = 60000,
    show: bool = True
) -> None:
```

**功能**：通过UDP发送Python对象（有序列号）

**参数**：
- `udp_sock`：已创建的UDP socket
- `obj`：要发送的Python对象（会被pickle序列化）
- `ip`：目标IP地址
- `port`：目标UDP端口
- `msg`：日志消息前缀
- `chunk_size`：UDP数据块大小（不含4B序列号头），默认60000字节
- `show`：是否打印日志

**返回**：None

**示例**：
```python
import socket
from net import net_utils

udp_sock = net_utils.get_udp_socket_client("192.168.1.100", 9003)
payload = {"data": torch.randn(1, 100, 1024), "stage": 3}
net_utils.send_data_udp(udp_sock, payload, "192.168.1.100", 9003)
udp_sock.close()
```

#### 2. `recv_data_udp()`
```python
def recv_data_udp(
    udp_sock: socket.socket,
    timeout: int = 5,
    chunk_size: int = 60000,
    show: bool = True
) -> Tuple[Any, float, int]:
```

**功能**：通过UDP接收数据（自动处理包丢失）

**参数**：
- `udp_sock`：已绑定的UDP socket（服务端）
- `timeout`：接收超时时间（秒），单个周期无新包时停止接收
- `chunk_size`：预期的UDP数据块大小（不含4B序列号头），默认60000字节
- `show`：是否打印日志

**返回**：元组 `(对象, 传输耗时ms, 丢失数据包数)`

**示例**：
```python
import socket
from net import net_utils

udp_sock = net_utils.get_udp_socket_server("0.0.0.0", 9003)
payload, cost_ms, lost_count = net_utils.recv_data_udp(udp_sock, timeout=10)
print(f"接收成功，传输耗时{cost_ms:.2f}ms，丢失{lost_count}个包")
udp_sock.close()
```

#### 3. `get_udp_socket_client()`
```python
def get_udp_socket_client(ip: str, port: int) -> socket.socket:
```

**功能**：创建UDP客户端socket

**参数**：
- `ip`：目标服务器IP
- `port`：目标服务器端口

**返回**：UDP socket对象

#### 4. `get_udp_socket_server()`
```python
def get_udp_socket_server(ip: str, port: int) -> socket.socket:
```

**功能**：创建UDP服务端socket

**参数**：
- `ip`：绑定的本地IP（通常为0.0.0.0）
- `port`：绑定的本地端口

**返回**：UDP socket对象

## 性能对比

### TCP vs UDP（有损）

| 特性 | TCP | UDP（有损） |
|------|-----|-----------|
| 可靠性 | ✓ 可靠 | ✗ 允许丢失 |
| 握手 | 3次握手 | 0次握手 |
| 延迟 | 较高 | 较低 |
| 丢包处理 | 重传 | 替换为零 |
| 适用场景 | 高可靠需求 | 低延迟实时应用 |

## 注意事项

1. **网络条件**：UDP有损传输最适合网络状况相对稳定、丢包率较低的场景
2. **数据完整性**：当数据包丢失时，被丢弃的块用0替换，可能对模型推理精度有轻微影响
3. **MTU限制**：确保UDP数据包不超过网络的最大传输单元（通常为1500字节）；当前实现默认60KB，需要支持jumbo frames或在接收端设置socket选项
4. **超时设置** ⭐：
   - 云端接收超时由 `--udp-timeout` 参数控制（默认5秒）
   - 建议值：`--udp-timeout 5` 到 `10`，根据实际网络延迟调整
   - **过长的超时会导致传输延迟增加**（例如60秒会使总传输时间增加60秒）
   - **不要使用TCP的sock_timeout参数**（通常为60秒）作为UDP接收超时
5. **序列号范围**：使用4字节无符号整数（0-4,294,967,295），可支持极大的数据传输

## 调试与日志

### 启用详细日志

所有UDP操作都会在 `show=True` 时打印日志：
- 发送方会显示分块情况和UDP数据包数量
- 接收方会显示接收的包数、丢失的包数和传输耗时

### 日志示例

```
[send_udp] feature_payload via UDP (123456 bytes), splitting into 3 chunks (chunk_size=60000)
[send_udp] feature_payload via UDP sent 3 UDP packets to 192.168.1.100:9003

[recv_udp] 接收到 3 个数据包, 丢失 0 个, 总耗时 45.32 ms
```

## 故障排除

### 问题：接收端收到的数据不完整

**原因**：UDP数据包超过网络MTU被分片或丢失

**解决**：
1. 检查网络MTU设置
2. 减小 `chunk_size` 参数
3. 检查网络丢包情况

### 问题：超时导致传输延迟过长（例如60秒）

**原因**：`--udp-timeout` 参数设置得过大，或者使用了TCP的sock_timeout参数

**症状**：
- 发送方快速完成发送（如数秒内）
- 云端接收方等待很久（60秒左右）
- 日志显示 `[edge] 传输耗时: 60000+ ms`

**解决**：
```bash
# ❌ 错误示例（导致60秒延迟）
python collab_infer.py cloud --enable-udp --sock-timeout 60.0

# ✅ 正确示例（使用短的UDP超时）
python collab_infer.py cloud --enable-udp --udp-timeout 5
```

**建议**：
1. 明确指定 `--udp-timeout` 参数（5-10秒）
2. 不要让UDP使用TCP的长超时
3. 根据网络延迟调整，建议值：
   - 稳定局域网：3-5秒
   - 云间通信：10-15秒
   - 跨域通信：20-30秒

### 问题：数据包丢失过多

**原因**：网络拥塞或不稳定

**解决**：
1. 减少同时传输的数据量
2. 降低传输速率（减小chunk数量）
3. 检查网络健康状况
4. 考虑回退到TCP模式

## 相关文件

- **核心实现**：[net/net_utils.py](net/net_utils.py)
- **使用示例**：[collab_infer.py](collab_infer.py)
- **测试脚本**：[test_udp_lossy.py](test_udp_lossy.py)

## 许可证

与主项目保持一致
