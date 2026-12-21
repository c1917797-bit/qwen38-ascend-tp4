# SPDX-License-Identifier: Apache-2.0
"""AddRMSNorm for BF16 residual streams, width 5120, epsilon 1e-6."""

from common.op_cases import Case, compare


def _case(torch, native, op, n):
    # Reuse the release's deterministic bit-gate stimulus, including exact
    # cancellation, a large residual, and an odd final row when n == 513.
    gen = torch.Generator(device="cpu").manual_seed(100 * n + 19)

    def rnd(*shape):
        return torch.randn(*shape, device="cpu", generator=gen).bfloat16()

    a_cpu, b_cpu = rnd(n, 5120), rnd(n, 5120)
    b_cpu[0] = -a_cpu[0]
    b_cpu[1].mul_(64)
    b_cpu[-1].mul_(1 / 256)
    a, b = a_cpu.npu(), b_cpu.npu()
    gamma = 1.0 + rnd(5120).npu()
    gamma_cpu = gamma.cpu()

    def baseline():
        # The inference layer consumes only the normalized and residual
        # streams. Native reciprocal RMS is an auxiliary return value.
        y, _, residual = native(a, b, gamma, None, 1e-6)
        return y, residual

    def candidate():
        # Match the functional contract of the native call. No output
        # allocation is hoisted out of just one of the measured paths.
        y, residual = torch.empty_like(a), torch.empty_like(b)
        op(a, b, gamma, y, residual, 2, 1e-6)
        return y, residual

    def check():
        expected = baseline()
        actual = candidate()
        for group in (expected, actual):
            if any(t.shape != a.shape or t.dtype != torch.bfloat16 for t in group):
                raise ValueError("unexpected AddRMSNorm output")
        result = compare(expected, actual)
        # Use separate guarded slices outside the timed region, as stale
        # output buffers could otherwise hide a partial tail store.
        slab = torch.full((2, n + 2, 5120), 15, dtype=a.dtype, device=a.device)
        y, residual = slab[0, 1:-1], slab[1, 1:-1]
        op(a, b, gamma, y, residual, 2, 1e-6)
        compare(expected, (y, residual))
        for i in (0, 1):
            if not (slab[i, 0].cpu().eq(15).all() and slab[i, -1].cpu().eq(15).all()):
                raise ValueError("AddRMSNorm output guard overwritten")
        for before, after in ((a_cpu, a), (b_cpu, b), (gamma_cpu, gamma)):
            if not torch.equal(before.view(torch.int16), after.cpu().view(torch.int16)):
                raise ValueError("AddRMSNorm input mutation")
        return {**result, "output_guard_errors": 0, "input_mutations": 0}

    return Case(f"rows{n}", baseline, candidate, check)


def cases():
    import torch
    import vllm_ascend.vllm_ascend_C  # noqa: F401
    from vllm_ascend.utils import enable_custom_op
    from norm30.add5120 import Post5120

    if not enable_custom_op():
        raise RuntimeError("native vLLM-Ascend add_rms_norm_bias is unavailable")
    native = torch.ops._C_ascend.npu_add_rms_norm_bias
    op = Post5120(mode=2).op
    for n in (513, 5248, 8064):
        yield _case(torch, native, op, n)
