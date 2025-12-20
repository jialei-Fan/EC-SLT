def temporal_length(T):
    return max(1, int((T - 12) // 4))

def output_shapes(T, H, W):
    return {
        "resnet": (1, T, 512),
        "temporal_conv": (1, temporal_length(T), 1024),
        "sign_embedding": (1, temporal_length(T), 1024),
        "mbart_encoder_input": (1, temporal_length(T), 1024),
        "mbart_decoder": (1, 8, 2454),
    }