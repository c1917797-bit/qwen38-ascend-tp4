"""Optional downstream graph for the gate, output projection, residual norm and dense MLP.
The original QKV prefix and attention/KV-cache update execute outside this graph.
"""
import torch
from types import FunctionType


class _View:
    def __init__(self, base, **override):
        self._base = base
        self.__dict__.update(override)

    def __getattr__(self, field):
        return getattr(self._base, field)

import six_hooks as checks
from ascend.bind_adapter import bind


def install(module, dispatch, width):
    cls = module.Qwen3_5DecoderLayer
    original = cls.forward
    assert original is module.AscendQwen3_5DecoderLayer.forward
    assert module.Qwen3NextAttention.forward is module.AscendQwen3NextAttention.forward
    graphs = {}
    stream = pool = None

    def tail(layer, x, gate, residual):
        # Same order and dtypes as the pinned release. No persistent state except
        # the in-place residual input, which is an independent per-graph buffer.
        x = x * torch.sigmoid(gate)
        x, _ = layer.self_attn.o_proj(x)
        if layer.layer_scale:
            x = x * (layer.attn_layer_scale.to(x.dtype)[0] + 1)
        x, residual = layer.post_attention_layernorm(x, residual)
        y = layer.mlp(x)
        if layer.layer_scale:
            y = y * (layer.ffn_layer_scale.to(y.dtype)[0] + 1)
        return y, residual

    def forward(self, hidden_states, residual, positions=None, **kw):
        nonlocal pool, stream
        if self.layer_type != "full_attention" or len(hidden_states) != width or not checks.is_candidate():
            return original(self, hidden_states, residual, positions, **kw)
        assert not kw and residual is not None
        assert not getattr(self, "use_attn_reduce_scatter_for_moe", False)
        m = self.self_attn
        assert m.attn_output_gate and module._uses_multimodal_rope(m)
        assert type(m).forward is module.AscendQwen3NextAttention.forward
        assert m.num_heads * m.head_dim == 1536
        assert hidden_states.dtype == residual.dtype == torch.bfloat16
        assert torch.is_inference_mode_enabled()
        h, r = self.input_layernorm(hidden_states, residual)
        q, k, v, gate = dispatch(m, positions, h)
        a = m.attn(q, k, v)
        assert a.shape == gate.shape == (width, 1536)
        src = [a, gate, r]
        verify = checks.arm() == 4
        if verify:
            # Execute the pinned release forward methods on the very same
            # attention result. Avoid a second KV write or a second dispatch.
            fn = module.AscendQwen3NextAttention.forward
            env = dict(fn.__globals__, _q38_op=lambda *_: (q, k, v, gate),
                       _uses_multimodal_rope=lambda _: True)
            forward_ref = FunctionType(fn.__code__, env, fn.__name__, fn.__defaults__, fn.__closure__)
            attn_view = _View(m, attn=lambda *_: a)
            view = _View(self, input_layernorm=lambda *_: (h, r.clone()),
                         self_attn=lambda **kwargs: forward_ref(attn_view, **kwargs))
            ref = original(view, hidden_states, residual, positions)
        if self not in graphs:
            assert verify
            if stream is None:
                stream = torch.npu.Stream()
                pool = torch.npu.graph_pool_handle()
            dst = [t.contiguous().clone() for t in src]
            graph = torch.npu.NPUGraph()
            current = torch.npu.current_stream()
            stream.wait_stream(current)
            with torch.npu.graph(graph, pool=pool, stream=stream):
                out = tail(self, *dst)
            current.wait_stream(stream)
            graphs[self] = graph, dst, out
            checks.counts["tail/captures"] += 1
        graph, dst, out = graphs[self]
        if not bind(src, dst):
            raise RuntimeError("downstream binding unavailable")
        if verify:
            checks.compare("tail/inputs", dst, src)
        graph.replay()
        if verify:
            checks.compare("tail/outputs", out, ref)
            checks.counts["tail/checked"] += 1
        return out

    cls.forward = forward
