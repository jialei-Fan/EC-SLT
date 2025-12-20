import torch

def build(model):
    def fn(T,  device):
        # TemporalConv (conv_type=2: ['K5', "P2", 'K5', "P2"]) 需要最小输入长度 20
        # ResNet 输出长度等于输入 T，所以当 T < 20 时会导致 TemporalConv 失败
        # 对于 benchmark，我们使用 max(T, 20) 来确保可以正常运行
        # 注意：当 T < 20 时，实际测试的是长度为 20 的输入，而不是 T
        seq_len = max(T, 20)
        x = torch.randn(1, seq_len, 512, device=device)

        def forward():
            return model.backbone.conv_1d(x)

        return forward
    return fn
