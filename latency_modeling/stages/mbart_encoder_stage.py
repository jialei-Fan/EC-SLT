import torch

def build(model):
    def fn(T, device):
        x = torch.randn(1, T, 1024, device=device)
        mask = torch.ones(1, T, device=device)

        def forward():
            return model.mbart.model.encoder(
                inputs_embeds=x,
                attention_mask=mask,
                return_dict=True
            )

        return forward
    return fn
