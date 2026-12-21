# SPDX-License-Identifier: Apache-2.0
"""Gated RMSNorm after flattening the twelve V heads per rank into rows."""
from functools import partial

from common.op_cases import native_module, norm_inputs, paired, tiled_norm_launch


def _rms(fn, x, weight, z):
    y, mean, rstd = fn(x, weight, None, 1e-6, z=z, norm_before_gate=True, is_rms_norm=True)
    if mean is not None:
        raise ValueError("unexpected mean in gated RMSNorm")
    return y, rstd


def cases():
    from ascend import adapter

    native = native_module(
        "vllm_ascend.ops.triton.layernorm_gated",
        "ecdd125ce32f969e1b1c0e4f8b4e84ee8657332cd02cdcc4c72edd2bff13aff2",
    )
    for t in (1, 32, 31, 128, 3969):
        args = norm_inputs(t, "rms")
        yield paired(
            f"bs{t}" if t in (1, 32) else f"t{t}",
            partial(_rms, native.layer_norm_fwd_npu, *args),
            partial(_rms, adapter.layer_norm_fwd_npu, *args),
            inputs=args, launch=partial(tiled_norm_launch, *args),
        )
