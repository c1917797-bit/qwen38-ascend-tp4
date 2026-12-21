# SPDX-License-Identifier: Apache-2.0
"""Compare both FP32 log decay and BF16 update gates on twelve V heads."""
from functools import partial

from common.op_cases import native_module, norm_inputs, paired


def _launch(submit, args, g, beta):
    tokens = len(args[1])
    submit([*args, g, beta], [tokens, 0], 3, min(32, (tokens + 3) // 4))


def cases():
    from ascend import adapter

    native = native_module(
        "vllm_ascend.ops.triton.fused_gdn_gating",
        "5587bf3440e64eda125899f5de2d1ab609061e2b5336f847af101ada51d81058",
    )
    for t in (1, 32, 31, 128, 3969):
        args = norm_inputs(t, "gate")
        yield paired(
            f"bs{t}" if t in (1, 32) else f"t{t}",
            partial(native.fused_gdn_gating_patch, *args),
            partial(adapter.fused_gdn_gating_patch, *args),
            inputs=args, launch=partial(_launch, adapter.submit, args),
        )
