import torch

def build(model):
    def fn(T, H, W, device):
        x = torch.randn(T, 3, H, W, device=device)
        lengths = torch.tensor([T], device=device)

        def forward():
            return model.backbone.conv_2d(x, lengths)

        return forward
    return fn
