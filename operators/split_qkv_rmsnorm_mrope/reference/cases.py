# SPDX-License-Identifier: Apache-2.0
"""Decode takes positions and a rotary table. Prefill takes pre-gathered cos/sin."""

from pathlib import Path
import os

from common.op_cases import Case, compare, native_module


def _case(torch, adapter, native, n):
    gen = torch.Generator(device="cpu").manual_seed(920000 + n)

    def rand(*shape):
        return torch.randn(*shape, generator=gen, device="cpu")

    packed = rand(n, 3584)
    packed[0] *= 0.0001
    packed[-1, ::17] = -0.0
    angles = rand(8192, 32) * 7
    cache_cpu = torch.cat((angles.cos(), angles.sin()), dim=-1).bfloat16()
    positions_cpu = torch.randint(0, len(cache_cpu), (3, n), generator=gen, device="cpu")
    positions_cpu[:, 0] = torch.tensor([0, len(cache_cpu) - 1, 13], device="cpu")
    originals = (packed.bfloat16(), (1 + 0.18 * rand(256)).bfloat16(),
                 (1 + 0.18 * rand(256)).bfloat16(), cache_cpu, positions_cpu)
    x, wq, wk, cache, positions = (t.npu() for t in originals)

    def reference(pos):
        # The release path gathers cos/sin before invoking Triton. Include
        # this gather because q38_qkv performs the same lookup on device.
        return native(x, wq, wk, cache[pos], 6, 1, 256, 1e-6,
                      [11, 11, 10], True, 64, None, None, True)

    def baseline():
        return reference(positions)

    def candidate():
        return adapter.qkv(x, wq, wk, cache, positions)

    def check():
        expected = baseline()
        actual = candidate()
        widths = (1536, 256, 256, 1536)
        for group in (expected, actual):
            if len(group) != 4 or any(t.shape != (n, w) or t.dtype != torch.bfloat16
                                      for t, w in zip(group, widths)):
                raise ValueError("unexpected decode Q, K, V or gate output")
        result = compare(expected, actual)
        # A separate guarded submission detects out-of-bounds stores even
        # between the four slices of the normal single-allocation adapter.
        slabs = [torch.full((n + 2, width), 15, device=x.device, dtype=x.dtype)
                 for width in widths]
        outputs = tuple(t[1:-1] for t in slabs)
        adapter.submit([x, wq, wk, cache, positions, *outputs],
                       [n, len(cache), positions.stride(0)], 0, 7 if n == 1 else 32)
        compare(expected, outputs)
        for slab in slabs:
            if not (slab[0].cpu().eq(15).all() and slab[-1].cpu().eq(15).all()):
                raise ValueError("QKV output guard overwritten")

        # Decode also supports one position repeated across all rotary axes.
        shared = positions[0:1].expand(3, -1)
        broadcast = compare(reference(shared), adapter.qkv(x, wq, wk, cache, shared))
        for before, after in zip(originals, (x, wq, wk, cache, positions)):
            if not torch.equal(before.contiguous().view(torch.uint8),
                               after.cpu().contiguous().view(torch.uint8)):
                raise ValueError("QKV input mutation")
        return {**result, "broadcast_elements": broadcast["elements"],
                "output_guard_errors": 0, "input_mutations": 0}

    return Case(f"decode_bs{n}", baseline, candidate, check)


def cases():
    import torch
    from ascend import adapter

    # Register the original release op without loading the model.
    native_module(
        "vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope",
        "ba3c7e740c3a2a9c8850733d3be77fefac79bc3ed02a45b4be076b58d6f7632d",
    )
    native = torch.ops.vllm.triton_split_qkv_rmsnorm_mrope
    for tokens in (1, 32):
        yield _case(torch, adapter, native, tokens)

    bridge = Path(os.environ["OP_RUNTIME"]) / "q38fix.so"
    if bridge.is_file():
        torch.ops.load_library(str(bridge))
        for tokens in (3969, 4096, 8064):
            yield _prefill(torch, native, tokens)


def _prefill(torch, native, n):
    gen = torch.Generator(device="cpu").manual_seed(920000 + n)

    def rand(*shape):
        return torch.randn(*shape, generator=gen, device="cpu")

    angles = rand(3, n, 32) * 7
    values = (rand(n, 3584), 1 + .18 * rand(256), 1 + .18 * rand(256),
              torch.cat((angles.cos(), angles.sin()), dim=-1))
    inputs = tuple(t.bfloat16() for t in values)
    args = tuple(t.npu() for t in inputs)

    def baseline():
        return native(*args, 6, 1, 256, 1e-6, [11, 11, 10], True, 64, None, None, True)

    def candidate():
        return torch.ops.q38fix.fused(*args)

    def check():
        stats = compare(baseline(), candidate())
        compare(inputs, args)
        return dict(stats, input_mutations=0)

    return Case(f"prefill_t{n}", baseline, candidate, check)
