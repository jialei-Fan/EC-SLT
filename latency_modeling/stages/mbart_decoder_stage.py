import torch

def build(model):
    vocab = model.mbart.model.shared.num_embeddings

    def fn(T, device):
        enc = torch.randn(1, T, 1024, device=device)
        dec_ids = torch.randint(0, vocab, (1, 10), device=device)

        def forward():
            return model.mbart.model.decoder(
                input_ids=dec_ids,
                encoder_hidden_states=enc,
                return_dict=True
            )

        return forward
    return fn
