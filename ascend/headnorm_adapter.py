"""Ascend C Q/K normalization and V packing at the fused chunk GDN input."""
import torch

from .adapter import submit


def headnorm(x):
    """Convert contiguous BF16 [20,T,128] to three dense TND tensors.

    Q and K are already L2-normalized on return. Do not normalize them again.
    No activation or gate is read or written outside the supplied QKV tensor.
    """
    if (x.ndim != 3 or x.size(0) != 20 or x.size(2) != 128 or x.size(1) <= 0
            or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 32):
        raise ValueError("headnorm requires aligned contiguous BF16 [20,T,128], T > 0")
    n = x.size(1)
    packed = x.new_empty((n * 2560,))
    q, k, v = (s.view(n, -1, 128)
               for s in packed.split((512 * n, 512 * n, 1536 * n)))
    submit([x, q, k, v], [n], 9, 32)
    return q, k, v
