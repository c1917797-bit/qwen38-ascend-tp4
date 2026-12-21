# SPDX-License-Identifier: Apache-2.0
"""Scatter from padded dense rows into independent, non-overlapping cache slots."""
from math import prod

from common.op_cases import Case, compare, native_module, state_inputs


def _case(modules, label, shape, raw, selected, dense_dtype, gen):
    import torch

    batch, width = len(selected), prod(shape)
    ids = selected.to(torch.int64 if label == "tail32" else torch.int32).to("npu")
    dense = torch.randn((batch, width + 64), generator=gen, device="cpu",
                        dtype=torch.float32).to(dense_dtype)
    dense[:, :width:6144] = -0.0
    dense[:, width - 1] = 0.0
    dense[:, width:] = 53.0
    source_buffer = dense.to("npu")
    source = source_buffer[:, :width].view(batch, *shape)
    expected = raw.clone()
    expected[selected, :width] = dense[:, :width].to(raw.dtype)
    # Distinguish every missing write, even where both rows contain signed zero.
    raw[selected, :width] = -32768.0

    def bind(module, storage):
        target = storage[:, :width].view(len(raw), *shape)

        def run():
            module.scatter_ssm_states_(target, ids, source)
            return storage
        return run

    initial = raw.to("npu")
    a, b = initial.clone(), initial.clone()
    baseline, candidate = bind(modules[0], a), bind(modules[1], b)

    def check():
        # A second check after timing must detect a missing write as well.
        a.copy_(initial)
        b.copy_(initial)
        compare(expected, baseline())
        checks = compare(expected, candidate())
        compare(dense, source_buffer)
        return dict(checks, written_elements=batch * width, output_guard_errors=0,
                    guard_elements=raw.numel() - batch * width)

    return Case(label, baseline, candidate, check)


def cases():
    from ascend import state_adapter

    native = native_module(
        "vllm_ascend.ops.triton.mamba.state_index",
        "03debd381d4101279fff9f9cf8216ccc2b92666e2246427519a0f57fea8d7d66",
    )
    for inputs in state_inputs():
        yield _case((native, state_adapter), *inputs)
