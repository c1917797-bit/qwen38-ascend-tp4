# SPDX-License-Identifier: Apache-2.0
"""Optional prefill O-projection scheduling for the pinned cross_tp.py.

Place next to cross_tp.py and use `import cross_tp_fast as cross_tp` at
the normal install site. Keep Q38_TP_IMPL=cross, Q38_TP_CHUNK=2048.

Q38_TP_FAST=off   original cross schedule (default)
Q38_TP_FAST=pack  original collective sizes, one O GEMM after the first
Q38_TP_FAST=skew  same two O GEMMs, earlier first collective for 4K/8K

Q38_TP_FAST=tri   for 6400..8064 rows, use two 2048 edges and a larger middle.
The middle uses the saved communication time for a large dense MLP GEMM.
The smaller final transfer reduces the uncovered communication tail.
No format conversion, weight cache or extra output allocation. Always
run the same mode-4 reference checks before timing mode 3 in each worker.
"""
import importlib.util
import os
from collections import deque
from pathlib import Path


def _tri(rows,limit,ordinary):
    if limit==2688 and 6400 <= rows <= 8064:
        return [slice(0,2048),slice(2048,rows-2048),slice(rows-2048,rows)]
    return ordinary(rows,limit)


def _skew(rows, limit, ordinary):
    if limit == 2048 and rows in (3968, 4096):
        bounds = (0, 1024, rows - 1280, rows)
    elif limit == 2048 and rows in (8064, 8192):
        bounds = (0, 1536, 3584, rows - 2048, rows)
    else:
        return ordinary(rows, limit)
    return [slice(a, b) for a, b in zip(bounds, bounds[1:])]


def _enqueue_out(base, torch, pieces, x, wt, proj, group, work):
    # Start AR_0 as early as possible. While it runs, compute all remaining
    # O rows in one GEMM into the disjoint suffix of the same allocation.
    first = pieces[0]
    work.append(base._reduce(torch, x[first], wt, proj[first], group))
    if len(pieces) == 1:
        return
    tail = slice(first.stop, len(x))
    dst = proj[tail]
    y = torch.mm(x[tail], wt, out=dst)
    base._need(y.data_ptr() == dst.data_ptr() and y.is_contiguous()
               and y.shape == dst.shape and y.dtype == torch.bfloat16,
               "changed packed mm destination")
    for sl in pieces[1:]:
        handle = torch.distributed.all_reduce(
            proj[sl], op=torch.distributed.ReduceOp.SUM, group=group, async_op=True)
        base._need(handle is not None, "missing HCCL work handle")
        work.append(handle)


def _wave(base, torch, layer, project, x, residual, group, limit, verify):
    pieces = base._slices(len(x), limit)
    proj = x.new_empty(residual.shape)
    down = x.new_empty(residual.shape)
    wt = layer.mlp.down_proj.weight.t()
    work = deque()
    residuals, posts = [], []
    alias = True
    try:
        _enqueue_out(base, torch, pieces, x, project.weight.t(), proj, group, work)
        for sl in pieces:
            base._wait(work)
            part = proj[sl]
            r = residual[sl]
            post, updated = layer.post_attention_layernorm(
                base._attn_scale(layer, part.clone() if verify else part), r)
            base._need(updated.shape == r.shape and updated.dtype == r.dtype
                       and updated.device == r.device, "unexpected residual")
            alias = alias and r.data_ptr() == updated.data_ptr() and r.stride() == updated.stride()
            residuals.append(updated)
            if verify:
                posts.append(post.clone())
            gate_up, bias = layer.mlp.gate_up_proj(post)
            base._need(bias is None, "unexpected gate-up bias")
            work.append(base._reduce(torch, layer.mlp.act_fn(gate_up), wt, down[sl], group))
    finally:
        base._join(work)
    return (proj, torch.cat(posts, dim=0) if verify else None,
            residual if alias else torch.cat(residuals, dim=0), down)


def _variant(mode):
    # Use a private copy of the exact sibling release so the original
    # module, other imports, and previously installed workers stay intact.
    path = Path(__file__).with_name("cross_tp.py")
    spec = importlib.util.spec_from_file_location("_q38_cross_schedule", path)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    base._need(mode in ("off", "pack", "skew", "tri"), "unsupported Q38_TP_FAST")
    if mode == "tri":
        ordinary = base._slices
        base._slices = lambda rows, limit: _tri(rows,limit,ordinary)
    if mode == "skew":
        ordinary = base._slices
        base._slices = lambda rows, limit: _skew(rows, limit, ordinary)
    if mode != "off":
        base._wave = lambda *args: _wave(base, *args)
    return base


def install():
    if os.getenv("Q38_TP_IMPL", "off") != "cross":
        return False
    return _variant(os.getenv("Q38_TP_FAST", "off")).install()
