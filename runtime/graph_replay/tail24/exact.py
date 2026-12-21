# SPDX-License-Identifier: Apache-2.0
"""One post-attention graph per full layer and exact width for narrow TP4 steps.

Install immediately after downstream.install. Every graph uses the actual row count. Attention, KV writes and QKV dispatch always
see exactly the scheduled rows. Mode 4 compares the live input prefix and
both outputs against the original release before a width can run in mode 3.
"""
from inspect import getclosurevars
from types import FunctionType


def _need(cond, reason):
    if not cond:
        raise RuntimeError("small tail: " + reason)


class _View:
    def __init__(self, base, **override):
        self._base = base
        self.__dict__.update(override)

    def __getattr__(self, name):
        return getattr(self._base, name)


def _tail(torch, layer, a, gate, r):
    # No operation here combines rows. TP reduces equal row positions.
    x = a * torch.sigmoid(gate)
    x, bias = layer.self_attn.o_proj(x)
    _need(bias is None, "biased projection")
    if layer.layer_scale:
        x = x * (layer.attn_layer_scale.to(x.dtype)[0] + 1)
    x, r = layer.post_attention_layernorm(x, r)
    y = layer.mlp(x)
    if layer.layer_scale:
        y = y * (layer.ffn_layer_scale.to(y.dtype)[0] + 1)
    return y, r


def _reference(release, attn, checks, layer, hidden, residual, positions,
               h, r, q, k, v, gate, a):
    # Reuse the one live attention result in the release's decoder and
    # attention methods. Private copies protect against in-place epilogues.
    env = dict(attn.__globals__, _q38_op=lambda *args, **kw: (q, k, v, gate.clone()),
               _uses_multimodal_rope=lambda _: True)
    replay = FunctionType(attn.__code__, env, attn.__name__, attn.__defaults__, attn.__closure__)
    replay.__kwdefaults__ = attn.__kwdefaults__
    m = _View(layer.self_attn, attn=lambda *args, **kw: a.clone())
    view = _View(layer, input_layernorm=lambda *args, **kw: (h, r.clone()),
                 self_attn=lambda *args, **kw: replay(m, *args, **kw))
    saved = checks.reference
    try:
        # Bypass Direct.post, including when n < 32 and mode 4 is active.
        checks.reference = True
        return release(view, hidden, residual, positions)
    finally:
        checks.reference = saved


def install(module, dispatch, width, checks, bind, torch):
    if width != 32:
        return False
    cls = module.Qwen3_5DecoderLayer
    previous = cls.forward
    # downstream.install retains the exact release callable as a closure
    # variable, even if its patched class is an alias of the Ascend class.
    release = getclosurevars(previous).nonlocals.get("original")
    _need(callable(release) and not getattr(previous, "_small_tail", False),
          "install once immediately after downstream")
    attn = module.AscendQwen3NextAttention.forward
    _need(module.Qwen3NextAttention.forward is attn, "unexpected attention implementation")
    graphs = {}
    stream = pool = None

    def forward(self, hidden_states, residual, positions=None, **kw):
        nonlocal pool, stream
        n = len(hidden_states)
        slot = checks.control[0]
        # six_hooks.arm() intentionally aliases raw 21 to 3. Never use that
        # alias to route the independent v22 timing control through this hook.
        raw = checks.control[slot] if slot else 0
        if (self.layer_type != "full_attention" or not 1 <= n < width or raw not in (3, 4)
                or checks.reference or checks.capturing):
            return previous(self, hidden_states, residual, positions, **kw)

        verify = raw == 4
        m = self.self_attn
        _need(not kw and residual is not None and torch.is_inference_mode_enabled()
              and not getattr(self, "use_attn_reduce_scatter_for_moe", False)
              and self.mlp.expert_gate is None and m.attn_output_gate
              and module._uses_multimodal_rope(m) and type(m).forward is attn
              and m.num_heads*m.head_dim == 1536, "unsupported decoder")
        _need(hidden_states.shape == residual.shape == (n, 5120)
              and hidden_states.dtype == residual.dtype == torch.bfloat16
              and hidden_states.device == residual.device, "invalid state layout")
        key=(self,n)
        if not verify:
            _need(key in graphs and n in graphs[key][3], "unverified width")
        elif key in graphs:
            graphs[key][3].pop(n, None)

        # Exactly one invocation of the input norm, QKV and live attention.
        h, r = self.input_layernorm(hidden_states, residual)
        q, k, v, gate = dispatch(m, positions, h)
        a = m.attn(q, k, v)
        src = [a, gate, r]
        _need(a.shape == gate.shape == (n, 1536) and r.shape == (n, 5120)
              and all(t.dtype == torch.bfloat16 and t.device == h.device for t in src),
              "unexpected attention output")
        if verify:
            ref = _reference(release, attn, checks, self, hidden_states, residual,
                             positions, h, r, q, k, v, gate, a)

        if key not in graphs:
            layers={layer for layer,_ in graphs}
            _need(verify and len(graphs)<16*31 and (self in layers or len(layers)<16), "unexpected capture")
            if stream is None:
                stream = torch.npu.Stream()
                pool = torch.npu.graph_pool_handle()
            # Independent per-layer inputs, kept alive outside the graph pool.
            # Each captured shape keeps its exact HCCL count and strides.
            dst = [t.new_zeros((n, t.shape[1])) for t in src]
            graph = torch.npu.NPUGraph()
            current = torch.npu.current_stream()
            stream.wait_stream(current)
            saved = checks.capturing
            try:
                checks.capturing = True
                with torch.npu.graph(graph, pool=pool, stream=stream):
                    out = _tail(torch, self, *dst)
            finally:
                checks.capturing = saved
                current.wait_stream(stream)
            _need(len(out) == 2 and all(t.shape == (n, 5120) and
                  t.dtype == torch.bfloat16 and t.device == h.device for t in out),
                  "invalid graph outputs")
            graphs[key] = graph, dst, out, {}
            checks.counts["smalltail/captures"] += 1
        graph, dst, out, validated = graphs[key]
        if verify:
            targets = dst
            result = tuple(out)
        else:
            targets, result = validated[n]
        # The binder has a smaller byte limit on strided source rows.
        # Dense copies are no-ops when the release tensors are contiguous.
        _need(bind([t.contiguous() for t in src], targets), "binding unavailable")
        if verify:
            checks.compare(f"smalltail/inputs/{n}", targets, src)
        graph.replay()
        if verify:
            checks.compare(f"smalltail/outputs/{n}", result, ref)
            checks.counts[f"smalltail/checked/{n}"] += 1
            validated[n] = targets, result
        return result

    forward._small_tail = True
    cls.forward = forward
    return True
