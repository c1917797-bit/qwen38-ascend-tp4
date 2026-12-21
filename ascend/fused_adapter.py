"""Inference-only Qwen3.8 TP4 post-convolution GDN inputs."""
import torch

from .adapter import submit


def fused(mixed, alog, a, b, bias):
    n = len(mixed)
    if (n not in (1, 32) or mixed.shape != (n, 2560) or mixed.stride(1) != 1
            or mixed.dtype != torch.bfloat16 or (n > 1 and mixed.stride(0) < 2560)
            or alog.numel() != 12 or alog.dtype != torch.float32
            or bias.numel() != 12 or bias.dtype not in (torch.float32, torch.bfloat16)
            or a.shape != (n, 12) or b.shape != (n, 12)
            or a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16):
        raise ValueError("q38_fused expects BF16 mixed[T,2560], FP32 A_log[12], "
                         "BF16 a/b[T,12], BF16 or FP32 bias[12], T=1 or 32")
    if n == 1 and mixed.stride(0) < 2560:
        # A singleton dimension may have an arbitrary stride.
        mixed = mixed.view(2560).view(1, 2560)
    alog, a, b, bias = (x.contiguous() for x in (alog, a, b, bias))
    packed = mixed.new_empty((n * (2560 + 12),))
    q, k, v, beta = packed.split((512 * n, 512 * n, 1536 * n, 12 * n))
    q, k, v = q.view(1, n, 4, 128), k.view(1, n, 4, 128), v.view(1, n, 12, 128)
    beta = beta.view(1, n, 12)
    g = mixed.new_empty((1, n, 12), dtype=torch.float32)
    spec = (mixed.stride(0) << 8) | int(bias.dtype == torch.float32)
    submit([mixed, alog, a, b, bias, q, k, v, g, beta], [n, spec], 4, 3 if n == 1 else 32)
    return q, k, v, g, beta
