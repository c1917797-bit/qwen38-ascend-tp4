# SPDX-License-Identifier: Apache-2.0
"""Four Q or K heads per TP rank, 128 BF16 channels per head."""
from functools import partial

from common.op_cases import native_module, norm_inputs, paired, tiled_norm_launch


def _case(name, native, adapter, x, variant=None):
    def launch(y):
        if variant == "b":
            adapter.submit([x, y], [1], 6, 4)
        elif variant == "a":
            adapter.submit([x, y], [32], 5, 8)
        else:
            tiled_norm_launch(x, None, None, y, None)

    candidate = (partial(adapter.l2_special, x, variant) if variant
                 else partial(adapter.l2norm_fwd, x))
    return paired(name, partial(native.l2norm_fwd, x), candidate, inputs=(x,), launch=launch)


def cases():
    import torch
    from ascend import adapter

    native = native_module(
        "vllm.third_party.flash_linear_attention.ops.l2norm",
        "520f4513ef4fc97e6b88dc07877cca8e29da0d34e44673fe989e3af002d86381",
    )
    if native.USE_DEFAULT_FLA_NORM:
        raise RuntimeError("Set USE_DEFAULT_FLA_NORM=0 to measure l2norm_fwd_kernel2")

    for t, variant in ((1, "b"), (32, "a")):
        x, = norm_inputs(t, "l2")
        yield _case(f"bs{t}", native, adapter, x, variant)

        # Stress the epsilon and preserve the sign of exact zeros.
        gen = torch.Generator(device="cpu").manual_seed(124 + t)
        edge = torch.randn((1, t, 4, 128), generator=gen, device="cpu").bfloat16()
        edge[0, 0, 0] = 0.0
        edge[0, 0, 1] = -0.0
        edge[0, 0, 2] *= 1e-6
        edge = edge.to("npu")
        yield _case(f"edge{t}", native, adapter, edge, variant)

    # Off-bucket token counts use the general tiled Ascend C path.
    for t in (31, 128, 3969):
        x, = norm_inputs(t, "l2")
        yield _case(f"t{t}", native, adapter, x)
