# SPDX-License-Identifier: Apache-2.0
"""Inference adapter for q38_state v2 loaded by the v17 bridge as obj/state.o.

The caller supplies valid active slot IDs and unique scatter destinations.
As with native state_index, no device-to-host index reads occur on the hot path.
"""
import importlib
import math
import sys
from functools import lru_cache

import torch

from .adapter import batch_memcpy_kernel, submit

_SSM = 12 * 128 * 128
_FP = torch.float32
_BF = torch.bfloat16


def _copy(src, dst, ids, flags, gather):
    if src.ndim < 2 or src.shape[1:] != dst.shape[1:]:
        raise ValueError("state and dense rows must have the same inner shape")
    if ids.ndim != 1 or ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("expected a vector of integer slots")
    n = ids.numel()
    cache, dense = (src, dst) if gather else (dst, src)
    if not 0 < len(cache) < (1 << 31) or len(dense) != n:
        raise ValueError("invalid state cache or dense batch size")
    if ids.device != src.device or dst.device != src.device:
        raise ValueError("state I/O requires one device")
    if gather and (flags is None or flags.dtype != torch.bool or
                   flags.shape != ids.shape or flags.device != src.device):
        raise ValueError("gather flags must be a bool vector matching the slot IDs")
    elements = math.prod(src.shape[1:])
    if cache.dtype == dense.dtype and cache.dtype in (_FP, _BF):
        kind = 0 if gather else 1
    elif cache.dtype == _FP and dense.dtype == _BF and elements == _SSM:
        kind = 3 if gather else 4
    else:
        raise TypeError("conversion requires a 196608-element FP32 cache row and BF16 dense row")
    if n == 0:
        return
    row_bytes = elements * cache.element_size()
    for t in (src, dst):
        size = t.element_size()
        if (not elements or not t[0].is_contiguous() or t.stride(0) < elements or
                t.data_ptr() % 32 or t.stride(0) * size % 32 or elements * size % 32):
            raise ValueError("expected contiguous, non-overlapping rows with 32-byte alignment")
    slots = ids.int().contiguous()
    enabled = flags.contiguous() if gather else slots
    blocks = 32 if row_bytes == _SSM * 4 else min(n, 32)
    submit([src, dst, slots, enabled],
           [row_bytes, n, src.stride(0) * src.element_size(), dst.stride(0) * dst.element_size(), kind],
           2, blocks)


def gather_ssm_states(state, indices, has_initial_state, *, output_dtype=None):
    result = torch.empty((indices.numel(), *state.shape[1:]), device=state.device,
                         dtype=state.dtype if output_dtype is None else output_dtype)
    _copy(state, result, indices, has_initial_state, True)
    return result


def scatter_ssm_states_(state, indices, source):
    _copy(source, state, indices, None, False)


@lru_cache(None)
def pair(name):
    return importlib.import_module(name), sys.modules[__name__]
