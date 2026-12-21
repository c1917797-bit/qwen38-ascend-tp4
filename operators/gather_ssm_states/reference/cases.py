# SPDX-License-Identifier: Apache-2.0
"""Gather rows by shuffled slot ID, including an untimed disabled-slot probe."""
from functools import partial
from math import prod

from common.op_cases import Case, compare, guarded, native_module, state_inputs


def _case(modules, label, shape, raw, selected, dense_dtype, gen):
    import torch

    batch, width = len(selected), prod(shape)
    cache = raw.to("npu")
    state = cache[:, :width].view(len(raw), *shape)
    expected = raw[selected, :width].to(dense_dtype).view(batch, *shape)

    def bind(index):
        ids, flags = index.to("npu"), (index >= 0).to("npu")
        return tuple(partial(m.gather_ssm_states, state, ids, flags, output_dtype=dense_dtype)
                     for m in modules)

    active = selected.to(torch.int64 if label == "tail32" else torch.int32)
    baseline, candidate = bind(active)

    def check():
        # A disabled slot must return zeros without dereferencing index -1.
        masked = active.clone()
        masked[::2] = -1
        zeros = expected.clone()
        zeros[::2] = 0
        for run in bind(masked):
            compare(zeros, run())
        compare(expected, baseline())
        actual = candidate()
        checks = compare(expected, actual)
        ids, flags = active.to("npu"), (active >= 0).to("npu")
        guarded(actual, lambda out: modules[1]._copy(state, out, ids, flags, True))
        compare(raw, cache)
        return dict(checks, disabled_slots=(batch + 1) // 2, output_guard_errors=0)

    return Case(label, baseline, candidate, check)


def cases():
    from ascend import state_adapter

    native = native_module(
        "vllm_ascend.ops.triton.mamba.state_index",
        "03debd381d4101279fff9f9cf8216ccc2b92666e2246427519a0f57fea8d7d66",
    )
    for inputs in state_inputs():
        yield _case((native, state_adapter), *inputs)
