# SPDX-License-Identifier: Apache-2.0
"""Shared contract for paired, repeatable NPU calls and untimed correctness checks."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    import torch

    Run = Callable[[], torch.Tensor | tuple[torch.Tensor, ...]]


@dataclass(frozen=True)
class Case:
    """Only baseline and candidate belong in the timed region."""

    name: str
    baseline: Run
    candidate: Run
    check: Callable[[], dict]


def native_module(import_path: str, expected_sha256: str):
    """Reject changed upstream code before constructing the timed reference."""
    module = import_module(import_path)
    digest = sha256(Path(module.__file__).read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"{import_path} SHA-256 {digest}, expected {expected_sha256}")
    return module


def compare(reference, actual) -> dict:
    """Check all output bytes, including the sign of zero and every state guard."""
    import torch

    def tensors(value):
        return value if isinstance(value, (tuple, list)) else (value,)

    expected, observed = tensors(reference), tensors(actual)
    if not expected or len(expected) != len(observed):
        raise ValueError(f"invalid output counts: {len(expected)} and {len(observed)}")
    elements = 0
    for i, (ref, out) in enumerate(zip(expected, observed)):
        if not (isinstance(ref, torch.Tensor) and isinstance(out, torch.Tensor)):
            raise TypeError(f"output {i} must be a tensor on both sides")
        if not ref.numel() or ref.shape != out.shape or ref.dtype != out.dtype:
            raise ValueError(f"invalid output {i}: expected {ref.shape} {ref.dtype}, "
                             f"got {out.shape} {out.dtype}")
        ref, out = (x.detach().cpu().contiguous().view(-1) for x in (ref, out))
        if ref.is_floating_point() and not (ref.isfinite().all() and out.isfinite().all()):
            raise ValueError(f"non-finite value in output {i}")
        a, b = ref.view(torch.uint8), out.view(torch.uint8)
        if not torch.equal(a, b):
            # Bound temporary storage even for multi-hundred-MiB copies.
            bad = sum(int((u != v).sum()) for u, v in zip(a.split(1 << 20), b.split(1 << 20)))
            raise ValueError(f"output {i}: {bad}/{a.numel()} bytes differ ({ref.dtype})")
        elements += ref.numel()
    return {"elements": elements, "bit_mismatches": 0}


def guarded(reference, launch) -> None:
    """Run an untimed submission into aligned, poisoned outputs with two guards."""
    import torch

    refs = reference if isinstance(reference, (list, tuple)) else (reference,)
    guard, poison = 256, -32768
    slabs, outputs = [], []
    for ref in refs:
        # The finite poison lies outside all generated samples and results.
        if (ref.detach().cpu() == poison).any():
            raise ValueError("fixture value collides with output poison")
        slab = torch.full((ref.numel() + 2 * guard,), poison, device=ref.device, dtype=ref.dtype)
        slabs.append(slab)
        outputs.append(slab[guard:-guard].view(ref.shape))
    launch(*outputs)
    compare(refs, outputs)
    for slab in slabs:
        if not (slab[:guard].cpu().eq(poison).all() and slab[-guard:].cpu().eq(poison).all()):
            raise ValueError("output guard overwritten")


def paired(name: str, baseline: Run, candidate: Run, *, inputs, launch) -> Case:
    """Check functional and guarded submissions separately, outside timing."""
    def check():
        before = tuple(x.detach().cpu().clone() for x in inputs)
        expected = baseline()
        compare(before, inputs)
        result = compare(expected, candidate())
        guarded(expected, launch)
        compare(before, inputs)
        return dict(result, output_guard_errors=0, input_mutations=0)

    return Case(name, baseline, candidate, check)


def tiled_norm_launch(x, weight, z, y, rstd):
    """Direct output-buffer form of adapter.norm for the separate guard check."""
    import struct
    from ascend.adapter import submit

    rows = x.numel() // 128
    eps = struct.unpack("<I", struct.pack("<f", 1e-6))[0]
    if weight is None:
        submit([x, x, x, y, x], [rows, 0, eps], 1, min(32, (rows + 7) // 8))
    else:
        submit([x, z, weight, y, rstd], [rows, 1, eps], 1, min(32, (rows + 7) // 8))


def norm_inputs(tokens: int, op: str):
    """Reproduce the original paired FP32/BF16 samples with a local CPU generator."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(327400 + tokens)

    def sample(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.float32, device="cpu")

    def convert(x, dtype=torch.bfloat16, scale=1.0):
        return (x.clamp_(-4.0, 4.0) * scale).to(dtype=dtype, device="npu")

    # Keep draw order identical across independently invoked operators.
    x = sample(1, tokens, 4, 128)
    if op == "l2":
        return (convert(x),)
    decay, a, b, bias = sample(12), sample(tokens, 12), sample(tokens, 12), sample(12)
    if op == "gate":
        return convert(decay, torch.float32, 0.25), convert(a), convert(b), convert(bias, scale=0.25)
    if op == "rms":
        return convert(sample(tokens * 12, 128)), convert(sample(128)), convert(sample(tokens * 12, 128))
    raise ValueError(f"unknown normalization fixture: {op}")


def state_inputs():
    """CPU fixtures shared by gather and scatter, with unique slots and padded rows."""
    import torch
    from math import prod

    f32, bf16 = torch.float32, torch.bfloat16
    ssm = (12, 128, 128)
    for label, batch, shape, cache_dtype, dense_dtype in (
        ("bs1", 1, ssm, f32, bf16),
        ("bs32", 32, ssm, f32, bf16),
        ("bs31", 31, ssm, f32, bf16),
        ("ssm32", 32, ssm, f32, f32),
        ("conv32", 32, (3, 2560), bf16, bf16),
        ("tail32", 32, (8200,), f32, f32),
    ):
        width = prod(shape)
        converted = cache_dtype != dense_dtype
        seed = 74000 + batch if converted else 1032 + width
        gen = torch.Generator(device="cpu").manual_seed(seed)
        raw = torch.randn((batch + 5, width + 128), generator=gen, device="cpu",
                          dtype=f32).to(cache_dtype)
        raw[:, 0], raw[:, 1] = -0.0, 0.0
        raw[:, width:] = -37.5
        if converted:
            # Even/odd BF16 halfway ties of both signs, plus tile boundaries.
            raw[:, 2:6] = torch.tensor([1 + 1/256, 1 + 3/256, -1 - 1/256, -1 - 3/256],
                                       device="cpu", dtype=f32)
            raw[:, 6143:width:6144] = -0.0
        selected = torch.randperm(batch + 5, generator=gen, device="cpu")[:batch]
        yield label, shape, raw, selected, dense_dtype, gen
