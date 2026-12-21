# SPDX-License-Identifier: Apache-2.0
"""Device pointer tables for disjoint byte ranges, with guards on both sides."""
from common.op_cases import Case, compare, native_module

_CONV, _SSM = 15360, 786432
_GUARD = 0xFF


def _case(kernels, label, sizes, edge=False):
    import torch

    # Compact heterogeneous rows while keeping each start 256-byte aligned.
    offsets, total = [], 0
    for size in sizes:
        offsets.append(total)
        total += ((size + 255) // 256 + 1) * 256
    n = len(sizes)
    gen = torch.Generator(device="cpu").manual_seed(1033 + max(sizes))
    # Reserve one byte value to make any skipped store observable.
    x = torch.randint(0, _GUARD, (total,), dtype=torch.uint8, device="cpu", generator=gen)
    expected = torch.full_like(x, _GUARD)
    start, target = (33, 67) if edge else (64, 64)
    for base, size in zip(offsets, sizes):
        dst, src = base + target, base + start
        expected[dst:dst+size] = x[src:src+size]

    source = x.to("npu")
    counts = torch.tensor(sizes, dtype=torch.int32, device="cpu").to("npu")

    def pointers(buffer, offset):
        base = buffer.data_ptr() + offset
        addresses = [base + pos for pos in offsets]
        return torch.tensor(addresses, dtype=torch.uint64, device="cpu").to("npu")

    reads = pointers(source, start)

    def bind(kernel, dest):
        writes = pointers(dest, target)

        def run():
            kernel[(n,)](reads, writes, counts, BLOCK_SIZE=8192)
            return dest
        # The integer pointer table alone does not retain the allocation.
        run._keepalive = source
        return run

    a, b = torch.full_like(source, _GUARD), torch.full_like(source, _GUARD)
    baseline, candidate = bind(kernels[0], a), bind(kernels[1], b)

    def check():
        a.fill_(_GUARD)
        b.fill_(_GUARD)
        compare(expected, baseline())
        checks = compare(expected, candidate())
        compare(x, source)
        return dict(checks, segments=n, copied_bytes=sum(sizes),
                    guard_bytes=total - sum(sizes), output_guard_errors=0)

    return Case(label, baseline, candidate, check)


def cases():
    from ascend.adapter import Copy

    native = native_module(
        "vllm_ascend.ops.triton.batch_memcpy",
        "c434b023102d1804eec0eb63b6d62b0f9343cb831e6ef82f6151efcdf96c5965",
    )
    kernels = native.batch_memcpy_kernel, Copy("b")
    # bs1 is a single SSM span. bs32 models the measured 384+384 span histogram,
    # with a synthetic interleaved order and disjoint source/destination regions.
    yield _case(kernels, "bs1", [_SSM])
    yield _case(kernels, "bs32", [_CONV, _SSM] * 384)
    yield _case(kernels, "conv32", [_CONV] * 32)
    yield _case(kernels, "ssm32", [_SSM] * 32)
    tails = [0, 1, 31, 32, 33, 1023, 1024, 1025, 4095, 4096,
             8191, 8192, 8193, 16383, 16384, 16385]
    yield _case(kernels, "tail32", tails * 2, edge=True)
