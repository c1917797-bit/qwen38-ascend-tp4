# SPDX-License-Identifier: Apache-2.0
"""TP4 prefill for the pinned 0.30.0 Qwen3.8 dense BF16 decoder.

Install after downstream.install and before GDN replay. Only split the token
axis. Retain the native attention, MLP activation, normalization, TP process
group and reduction type. The attention and its state updates execute once.
"""
import os
import sys
from contextvars import ContextVar
from collections import deque


def _need(condition, reason):
    if not condition:
        raise RuntimeError("TP cross: " + reason)


def _slices(rows, limit):
    parts = (rows + limit - 1) // limit
    step = min(limit, ((rows + 128 * parts - 1) // (128 * parts)) * 128)
    return [slice(i, min(i + step, rows)) for i in range(0, rows, step)]


def _attn_scale(layer, x):
    return x * (layer.attn_layer_scale.to(x.dtype)[0] + 1) if layer.layer_scale else x


def _ffn_scale(layer, x):
    return x * (layer.ffn_layer_scale.to(x.dtype)[0] + 1) if layer.layer_scale else x


def _native_tail(layer, project, x, residual, native):
    # No attention callback and no new cache write. Norms may modify their
    # arguments in-place; the full-size reference gets its own private inputs.
    out, bias = native(project, x)
    _need(bias is None, "unexpected output bias")
    post, res = layer.post_attention_layernorm(_attn_scale(layer, out.clone()), residual.clone())
    return out, post, res, layer.mlp(post.clone())


def _reduce(torch, x, wt, dst, group):
    y = torch.mm(x, wt, out=dst)
    _need(y.data_ptr() == dst.data_ptr() and y.is_contiguous()
          and y.shape == dst.shape and y.dtype == torch.bfloat16, "changed mm destination")
    work = torch.distributed.all_reduce(
        y, op=torch.distributed.ReduceOp.SUM, group=group, async_op=True)
    _need(work is not None, "missing HCCL work handle")
    return work


def _wait(queue):
    work = queue.popleft()
    _need(work.wait() is not False, "HCCL wait failed")


def _join(queue):
    # A failed layer must never leave another work handle or view in use.
    error = None
    while queue:
        try:
            _wait(queue)
        except Exception as exc:
            if error is None:
                error = exc
    if error is not None:
        raise error


def _wave(torch, layer, project, x, residual, group, limit, verify):
    """Enqueue O_i / AR_i first, then overlap AR_(i+1) with post + MLP_i.

    All asynchronous HCCL launches have the same ordering on every rank.
    No Python stream switch or wait on the whole group. The result tensors
    own all reduced rows until every work handle has joined.
    """
    pieces = _slices(len(x), limit)
    proj = x.new_empty(residual.shape)
    down = x.new_empty(residual.shape)
    out_wt = project.weight.t()
    down_wt = layer.mlp.down_proj.weight.t()
    work = deque()
    residuals, posts = [], []
    alias = True
    try:
        for sl in pieces:
            work.append(_reduce(torch, x[sl], out_wt, proj[sl], group))
        for sl in pieces:
            # Only this slice must have completed before its first read.
            _wait(work)
            part = proj[sl]
            r = residual[sl]
            post, updated = layer.post_attention_layernorm(
                _attn_scale(layer, part.clone() if verify else part), r)
            _need(updated.shape == r.shape and updated.dtype == r.dtype
                  and updated.device == r.device, "unexpected residual")
            alias = alias and r.data_ptr() == updated.data_ptr() and r.stride() == updated.stride()
            residuals.append(updated)
            if verify:
                posts.append(post.clone())
            gate_up, bias = layer.mlp.gate_up_proj(post)
            _need(bias is None, "unexpected gate-up bias")
            activated = layer.mlp.act_fn(gate_up)
            work.append(_reduce(torch, activated, down_wt, down[sl], group))
    finally:
        _join(work)
    res = residual if alias else torch.cat(residuals, dim=0)
    return proj, torch.cat(posts, dim=0) if verify else None, res, down


def _check_row(torch, mod, row_cls, x):
    _need(isinstance(mod, row_cls) and mod.input_is_parallel and mod.reduce_results
          and mod.return_bias and mod.bias is None and mod.custom_op is None
          and mod.tp_size == 4 and type(mod.quant_method).__name__ in
          {"AscendUnquantizedLinearMethod", "UnquantizedLinearMethod"},
          "requires dense unquantized TP4 row projection")
    w = mod.weight
    _need(w.ndim == 2 and w.shape[0] == x.shape[1] and w.dtype == torch.bfloat16
          and w.device == x.device, "unsupported row weight")


_handoff = _prior_handoff = None

def _wire(torch, hooks, get_tp_group, decoder, row_cls, limit, minimum, device_type="npu"):
    native_decoder = decoder.forward
    native_row = row_cls.forward
    _need(not getattr(native_decoder, "_q38_cross", False)
          and not getattr(native_row, "_q38_cross", False)
          and not getattr(native_row, "_q38_tp_pipeline", False), "already installed")
    # Exactly one selected terminal projection per layer call. No assignment to
    # a live layer, global tensor cache or replacement of attention.forward.
    active = ContextVar("q38_cross_projection", default=None)
    admitted = set()

    def row(mod, input_, *args, **kwargs):
        context = active.get()
        if context is None or context[0] is not mod:
            return native_row(mod, input_, *args, **kwargs)
        _need(not args and not kwargs, "unexpected output projection signature")
        return context[1](input_), None

    def forward(layer, hidden_states, residual, positions=None, **kw):
        arm = hooks.arm()
        # Observe the actual release decoder order without changing any
        # input, output or forward method of the calibration pass.
        if arm == 1 and _handoff is not None and hidden_states.ndim == 2 and len(hidden_states) >= minimum:
            _handoff.observe(layer, residual is None)
            _prior_handoff.observe(layer, residual is None)
        if (arm not in (3, 4) or hooks.capturing or hidden_states.ndim != 2
                or hidden_states.shape[0] < minimum):
            return native_decoder(layer, hidden_states, residual, positions, **kw)
        n = len(hidden_states)
        _need(active.get() is None and not kw and torch.is_inference_mode_enabled()
              and hidden_states.device.type == device_type and hidden_states.dtype == torch.bfloat16
              and not getattr(layer, "use_attn_reduce_scatter_for_moe", False),
              "unknown decoder layout, nested prefill or sequence parallelism")
        _need(layer.mlp.expert_gate is None, "expert-gated MLP")
        full = layer.layer_type == "full_attention"
        _need(full or layer.layer_type == "linear_attention", "unknown attention type")
        project = layer.self_attn.o_proj if full else layer.linear_attn.out_proj
        down = layer.mlp.down_proj
        _check_row(torch, project, row_cls, hidden_states)
        _check_row(torch, down, row_cls, hidden_states)
        tp = get_tp_group()
        group = tp.device_group
        _need(tp.world_size == 4 and group is not None
              and torch.distributed.get_world_size(group) == 4, "wrong communication group")
        verify = arm == 4
        # A previously successful check cannot qualify different weights,
        # a different TP group or a changed number of tokens.
        key = (id(layer), id(group), n, hidden_states.device, residual is None,
               project.weight.data_ptr(), layer.mlp.gate_up_proj.weight.data_ptr(),
               down.weight.data_ptr())
        if verify:
            admitted.discard(key)
        else:
            _need(key in admitted, "must verify this layer, shape and storage before timing")

        # Identical input layer order to the pinned decoder. The first layer
        # has no prior residual. Forward through the actual attention once.
        pair = None
        if _handoff is not None and hooks.control[hooks.control[0]]==21:
            pair = _prior_handoff.consume(layer, hidden_states, residual, hooks, False)
        elif _handoff is not None and hooks.control[hooks.control[0]] in (3,4):
            pair = _handoff.consume(layer, hidden_states, residual, hooks, verify)
        if pair is not None:
            h, r = pair
        elif residual is None:
            r = hidden_states
            h = layer.input_layernorm(hidden_states)
        else:
            h, r = layer.input_layernorm(hidden_states, residual)
        _need(r.shape == hidden_states.shape and r.device == h.device and r.dtype == torch.bfloat16,
              "invalid residual")
        completed = None
        entered = False

        def finish(x):
            nonlocal completed, entered
            _need(not entered, "projection called twice")
            entered = True
            if _handoff is not None and hooks.control[hooks.control[0]] in (3,4): _handoff.projections.drained()
            _need(x.shape == (n, project.weight.shape[1]) and x.device == h.device
                  and x.dtype == torch.bfloat16 and x.is_contiguous(), "invalid projection input")
            if verify:
                want = _native_tail(layer, project, x, r, native_row)
            actual = _wave(torch, layer, project, x, r, group, limit, verify)
            if verify:
                for tag, got, ref in zip(("tp/cross/out", "cross/post", "cross/residual",
                                          "tp/cross/down"), actual, want):
                    hooks.compare(f"{tag}/{n}", got, ref)
                if hooks.reference:
                    actual = want
            proj, _, updated, y = actual
            completed = (proj, _ffn_scale(layer, y), updated)
            return proj

        token = active.set((project, finish))
        try:
            if full:
                out = layer.self_attn(hidden_states=h, positions=positions)
            else:
                out = layer.linear_attn(hidden_states=h)
        finally:
            active.reset(token)
        # The release returns the exact row output. Reject hidden post-
        # processing; never call attention or write its cache a second time.
        _need(completed is not None and completed[0] is out, "attention changed terminal projection")
        if verify:
            for role in ("out", "down"):
                hooks.counts[f"4/eager/ac/tp_cross_{role}/{n}"] += 1
            hooks.counts[f"4/cross/chunks/{n}"] += len(_slices(n, limit))
            admitted.add(key)
        return completed[1], completed[2]

    row._q38_cross = forward._q38_cross = True
    row_cls.forward = row
    decoder.forward = forward
    return True


def install():
    if os.getenv("Q38_TP_IMPL", "off") != "cross":
        return False
    minimum = int(os.getenv("Q38_TP_MIN", "3968"))
    limit = int(os.getenv("Q38_TP_CHUNK", "2048"))
    _need(minimum > limit >= 128 and limit % 128 == 0
          and frozenset(os.getenv("Q38_TP_PROJ", "out,down").split(",")) == {"out", "down"},
          "expected aligned chunks and both row projections")
    import torch
    import six_hooks as hooks
    from vllm.distributed import get_tp_group
    from vllm_ascend.ops.linear import AscendRowParallelLinear
    module = sys.modules["vllm_ascend.patch.worker.patch_qwen3_5"]
    return _wire(torch, hooks, get_tp_group, module.Qwen3_5DecoderLayer,
                 AscendRowParallelLinear, limit, minimum)
