"""Worker-local Qwen3.8 TP4 decoder layer replay, non-speculative decode only.

Adapted from model-tuning-lab 68d9211c, projects/gdn-layer-replay-ascend-20261217.
The outer vLLM runner stays eager. Only the linear-attention decoder layers
use a local NPU graph, including their original MLP and TP collectives.
"""
import six_hooks
import copy
import json
import os
from pathlib import Path


_replays = _captures = _checked = 0
_bind_requested = False
_bind_error = None
_bind_launches = _bind_fallbacks = _bind_pairs = _host_pairs = 0
_bind_checked = _bind_bytes = 0


def stats():
    return _replays, _captures, _checked


def bind_stats():
    # Keep stats() at three integers for six_dispatch's fixed shared-memory ABI.
    return dict(requested=_bind_requested, load_error=_bind_error,
                launches=_bind_launches, fallbacks=_bind_fallbacks, pairs=_bind_pairs,
                host_pairs=_host_pairs, checked=_bind_checked, checked_bytes=_bind_bytes)


def _need(condition, reason):
    if not condition:
        raise RuntimeError("Q38 GDN replay: " + reason)


def _objects(meta):
    decode = meta.non_spec_decode_metadata
    return meta, decode, decode.causal_conv1d


_FIELDS = (
    ("non_spec_state_indices_tensor", "non_spec_query_start_loc", "has_initial_state",
     "num_accepted_tokens"),
    ("actual_seq_lengths",),
    ("cache_indices", "query_start_loc", "initial_state_mode", "num_accepted_tokens"),
)


def _bind(meta, torch):
    # Keep the original object's dynamically attached Ascend helper fields.
    original = _objects(meta)
    m, d, c = fixed = tuple(copy.copy(x) for x in original)
    d.causal_conv1d = c
    m.non_spec_decode_metadata = d
    copies = []
    for i, fields in enumerate(_FIELDS):
        for field in fields:
            src = getattr(original[i], field, None)
            if isinstance(src, torch.Tensor):
                dst = src.clone()
                setattr(fixed[i], field, dst)
                copies.append((i, field, dst))
    return m, copies


def _refresh(meta, copies):
    sources = _objects(meta)
    for i, field, dst in copies:
        src = getattr(sources[i], field, None)
        if (src is None or dst.shape != src.shape or dst.dtype != src.dtype
                or dst.device != src.device):
            raise RuntimeError(f"Q38 GDN replay: changed metadata {field}")
        dst.copy_(src)


def _input_plan(copies, x, r):
    # Hold only fixed destinations. Even if two layers see the same tensor
    # object, its contents may change in place between their replays.
    device, host = [], []
    for item in copies:
        (host if item[2].device.type == "cpu" else device).append(item)
    dst = [t for _, _, t in device] + [x]
    names = [f"meta[{i}].{field}" for i, field, _ in device] + ["hidden_states"]
    if r is not None:
        dst.append(r)
        names.append("residual")
    return device, host, dst, names


def _slots(meta, cache, bs):
    # Only called in verification or at capture. Never read a slot on the
    # host during timed replay. Check both consumers before mutating state.
    _, decode, conv = _objects(meta)
    idx = meta.non_spec_state_indices_tensor.reshape(-1)
    ids = idx.tolist()
    _need(len(ids) == bs and len(set(ids)) == bs and min(ids) >= 0
          and max(ids) < min(t.shape[0] for t in cache), "invalid or repeated state slot")
    _need(conv.cache_indices.reshape(-1).tolist() == ids, "Conv and SSM slots differ")
    _need(conv.query_start_loc.reshape(-1).tolist() == list(range(bs + 1)),
          "not a one-token per sequence decode")
    _need(decode.actual_seq_lengths.numel() == bs + 1, "unexpected decode lengths")
    return idx.long()


def _snapshot(cache, slots):
    return tuple(t.index_select(0, slots) for t in cache)


def _restore(cache, slots, saved):
    for t, old in zip(cache, saved):
        t.index_copy_(0, slots, old)


def _bytes(torch, tensor):
    # A one-element column can be contiguous while retaining a non-unit stride.
    flat = tensor.contiguous().reshape(-1)
    if flat.stride(0) != 1:
        flat = flat.clone(memory_format=torch.contiguous_format)
    return flat.view(torch.uint8)


def _same(torch, actual, expected):
    if actual is None or expected is None:
        return actual is expected
    return (actual.dtype == expected.dtype and actual.shape == expected.shape
            and torch.equal(_bytes(torch, actual), _bytes(torch, expected)))


def install(module, mode, bs, folder):
    """Install once per TP worker. mode 3 replays, mode 4 also checks every layer."""
    import torch
    from vllm.forward_context import get_forward_context
    global _bind_requested, _bind_error

    layer_cls = module.Qwen3_5DecoderLayer
    base = layer_cls.forward
    _need(not getattr(base, "_q38_gdn_replay", False), "already installed")
    narrow=(bs==31 and __name__=="q38_gdn31" and os.environ.get("Q38_EXTRA31")=="1"
            and os.environ.get("Q38_BATCH")=="32" and Path(folder).name=="narrow")
    _need((bs in (1, 32) or narrow) and callable(mode), "unexpected replay signature")
    dest = Path(folder)
    _need(dest.is_absolute(), "an absolute statistics directory is required")
    graphs = {}
    pools = {}
    pool = stream = rank = None
    _bind_requested = os.environ.get("Q38_BIND", "1") != "0"
    bind = None
    if _bind_requested:
        try:
            from ascend.bind_adapter import bind
        except (ImportError, OSError) as exc:
            _bind_error = str(exc)

    def report(prefix, mismatch=None):
        # Verification only. The timing harness reads stats() without file I/O.
        dest.mkdir(exist_ok=True, parents=True)
        pid = os.getpid()
        path = dest / f"gdn-rank{rank}-pid{pid}.json"
        data = dict(rank=rank, pid=pid, bs=bs, mode=4, replays=_replays, captures=_captures,
                    checked=_checked, graphs=len(graphs), steps=_checked // 48,
                    last_prefix=prefix, mismatch=mismatch, bind=bind_stats())
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(data, sort_keys=True) + "\n", encoding="utf-8")
        temp.replace(path)

    def apply(self, hidden_states, residual, positions=None, **kw):
        global _replays, _captures, _checked
        global _bind_launches, _bind_fallbacks, _bind_pairs, _host_pairs
        global _bind_checked, _bind_bytes
        nonlocal pool, stream, rank
        if self.layer_type != "linear_attention" or hidden_states.shape[0] != bs:
            return base(self, hidden_states, residual, positions, **kw)
        selected = mode()
        if selected not in (3, 4):
            return base(self, hidden_states, residual, positions, **kw)
        context = get_forward_context()
        table = context.attn_metadata
        if table is None:
            return base(self, hidden_states, residual, positions, **kw)
        prefix = self.linear_attn.prefix
        meta = table[prefix]
        if (meta.num_prefills or meta.num_spec_decodes or meta.spec_sequence_masks is not None
                or meta.num_decodes != bs or meta.num_decode_tokens != bs
                or meta.num_actual_tokens != bs):
            return base(self, hidden_states, residual, positions, **kw)
        _need(not kw and not getattr(self, "use_attn_reduce_scatter_for_moe", False)
              and not getattr(context, "capturing", False)
              and positions is not None and positions.shape[-1] == bs,
              "unexpected parallel layout or nested capture")
        cache = self.linear_attn.kv_cache
        _need(len(cache) == 2 and cache[0].dtype == torch.bfloat16
              and cache[1].dtype == torch.float32 and hidden_states.dtype == torch.bfloat16,
              "expected BF16 activation/Conv and FP32 SSM")
        addresses = (cache[0].data_ptr(), cache[1].data_ptr())
        key = (prefix, six_hooks.graph_bank())
        use_bind = (key[1] == 1) and _bind_requested and six_hooks.arm()!=19
        first = key not in graphs
        verify = selected == 4
        if pool is None:
            _need(torch.distributed.get_world_size() == 4, "TP4 required")
            rank = torch.distributed.get_rank()
            pool = True
            stream = torch.npu.Stream()
        if key[1] not in pools:
            pools[key[1]]=torch.npu.graph_pool_handle()
        pool=pools[key[1]]
        if not first:
            graph, fixed, copies, x, r, result, ptrs, owner, plan = graphs[key]
            _need(owner is self and addresses == ptrs and x.shape == hidden_states.shape
                  and x.device == hidden_states.device and (r is None) == (residual is None)
                  and (r is None or (r.shape == residual.shape and r.dtype == residual.dtype)),
                  "cache or input binding changed")
            if not use_bind:
                _refresh(meta, copies)
        if verify or first:
            slots = _slots(meta, cache, bs)
            before = _snapshot(cache, slots)
        if verify:
            # Native layernorm can modify its residual input in place.
            try:
                six_hooks.reference=True
                ref = base(self, hidden_states.clone(),
                           None if residual is None else residual.clone(), positions)
                after = _snapshot(cache, slots)
            finally:
                six_hooks.reference=False
                _restore(cache, slots, before)
        if first:
            fixed, copies = _bind(meta, torch)
            x = hidden_states.clone()
            r = None if residual is None else residual.clone()
            graph = torch.npu.NPUGraph()
            current = torch.npu.current_stream()
            stream.wait_stream(current)
            table[prefix] = fixed
            try:
                six_hooks.capturing=True
                with torch.npu.graph(graph, pool=pool, stream=stream):
                    result = base(self, x, r, positions)
            finally:
                six_hooks.capturing=False
                table[prefix] = meta
                current.wait_stream(stream)
                # The single replay below is the only persistent update.
                _restore(cache, slots, before)
            plan = _input_plan(copies, x, r) if use_bind else None
            graphs[key] = graph, fixed, copies, x, r, result, addresses, self, plan
            _captures += 1
        if use_bind:
            device, host, targets, labels = plan
            objects = _objects(meta)
            src = [getattr(objects[i], field, None) for i, field, _ in device]
            src.append(hidden_states)
            if r is not None:
                src.append(residual)
            if host:
                _refresh(meta, host)
                _host_pairs += len(host)
            # False means the bridge rejected the layout before submitting any
            # work. Shape changes and execution errors must propagate.
            submitted = bind is not None and bind(src, targets)
            if submitted:
                _bind_launches += 1
                _bind_pairs += len(targets)
            else:
                _bind_fallbacks += 1
                _refresh(meta, device)
                x.copy_(hidden_states)
                if r is not None:
                    r.copy_(residual)
            if verify:
                # Check before replay because layernorm can overwrite residual.
                errors = [name for name, a, b in zip(labels, targets, src)
                          if not _same(torch, a, b)]
                errors.extend(f"meta[{i}].{field}" for i, field, dst in host
                              if not _same(torch, dst, getattr(objects[i], field)))
                if errors:
                    report(prefix, errors)
                    raise RuntimeError(f"Q38 GDN replay: {prefix} input byte mismatch {errors}")
                if submitted:
                    _bind_checked += 1
                    _bind_bytes += sum(t.numel() * t.element_size() for t in targets)
        else:
            x.copy_(hidden_states)
            if r is not None:
                r.copy_(residual)
        graph.replay()
        _replays += 1
        if verify:
            _need(len(result) == len(ref) == 2, "expected hidden and residual")
            observed = (*result, *_snapshot(cache, slots))
            expected = (*ref, *after)
            names = ("hidden", "residual", "conv", "ssm")
            errors = [name for name, a, b in zip(names, observed, expected)
                      if not _same(torch, a, b)]
            if errors:
                report(prefix, errors)
                raise RuntimeError(f"Q38 GDN replay: {prefix} byte mismatch {errors}")
            _checked += 1
            if _checked % 48 == 0:
                report(prefix)
        return result

    apply._q38_gdn_replay = True
    layer_cls.forward = apply
