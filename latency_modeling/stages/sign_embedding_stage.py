import torch

def build(model):
    def fn(T, device):
        x = torch.randn(1, T, 1024, device=device)

        def forward():
            return model.sign_emb(x)

        return forward
    return fn
