# SPDX-License-Identifier: Apache-2.0
"""Opt-in BF16 TP4 prefill output/down projection experiments.

Call install() in each worker after six_hooks.install(). Q38_TP_IMPL selects
pipeline (default), mmar, async, asyncout, or off. Q38_TP_MIN defaults to 3968 tokens and
Q38_TP_CHUNK to 2048. Q38_TP_PROJ accepts out,down or either one. Keep the
same configuration across TP ranks. Mode 4 compares every selected layer to
its native forward. Verify these exact settings before measuring mode 3.
The experimental mmar and async paths require prior mode-4 evidence for this
layer, weight buffer and shape within the same worker. Try Q38_TP_CHUNK=3968
for two collectives at each BS32 prefill width. A larger limit than the full
token count gives an in-place, single-collective control for async.
"""
import os


_ROLES = {"o_proj": "out", "out_proj": "out", "down_proj": "down"}


def _chunk_size(tokens, limit):
    """Balance the tail across GEMMs, subject to a 128-row tile and the cap."""
    parts = (tokens + limit - 1) // limit
    mean = (tokens + parts - 1) // parts
    return min(limit, ((mean + 127) // 128) * 128)


def _pipeline(torch, layer, x, comm, all_reduce, limit):
    compute = torch.npu.current_stream(x.device)
    if comm == compute:
        raise RuntimeError("TP projection requires a separate communication stream")
    tokens = x.shape[0]
    stride = _chunk_size(tokens, limit)
    out = None
    keep = []
    try:
        for start in range(0, tokens, stride):
            stop = min(start + stride, tokens)
            partial = layer.quant_method.apply(layer, x[start:stop], bias=None)
            if (partial.ndim != 2 or partial.shape[0] != stop - start or
                    partial.dtype != x.dtype or partial.device != x.device):
                raise RuntimeError("unexpected TP projection output")
            if out is None:
                out = partial.new_empty((tokens, partial.shape[1]))
                out.record_stream(comm)
            partial.record_stream(comm)
            keep.append(partial)
            # This event covers only the GEMM just submitted and its predecessors.
            # The next GEMM can run while this collective and copy are in flight.
            comm.wait_stream(compute)
            with torch.npu.stream(comm):
                reduced = all_reduce(partial)
                keep.append(reduced)
                if (reduced.shape != (stop - start, out.shape[1]) or
                        reduced.dtype != out.dtype or reduced.device != out.device):
                    raise RuntimeError("unexpected all-reduce output")
                out[start:stop].copy_(reduced)
    finally:
        # Retain partials and collective results through the stream hand-off.
        # The allocator can then recycle them in their own stream order.
        if keep:
            compute.wait_stream(comm)
    return out


def _async_projection(torch, layer, x, group, limit, direct):
    """Issue TP SUMs on the process group's own stream and join before use.

    All launches and waits run on the SAME producing stream. Keep tensor views
    and all Work handles alive until the joins. No input activation is reduced
    in place. The direct option writes disjoint rows of a fresh BF16 output.
    """
    tokens = x.shape[0]
    stride = _chunk_size(tokens, limit)
    if (tokens + stride - 1) // stride > 2:
        raise ValueError("async TP accepts at most two chunks per projection")
    width = layer.weight.shape[0]
    out = x.new_empty((tokens, width)) if direct else None
    wt = layer.weight.t() if direct else None
    parts, works = [], []
    try:
        for start in range(0, tokens, stride):
            stop = min(start + stride, tokens)
            xi = x[start:stop]
            if direct:
                dst = out[start:stop]
                y = torch.mm(xi, wt, out=dst)
                if y.data_ptr() != out[start:stop].data_ptr():
                    raise RuntimeError("TP projection replaced the output buffer")
            else:
                y = layer.quant_method.apply(layer, xi, bias=None)
            if (y.shape != (stop-start, width) or y.device != x.device or
                    y.dtype != x.dtype or not y.is_contiguous()):
                raise RuntimeError("unexpected async TP projection output")
            parts.append(y)
            work = torch.distributed.all_reduce(
                y, op=torch.distributed.ReduceOp.SUM, group=group, async_op=True)
            if work is None:
                raise RuntimeError("TP collective did not return a Work handle")
            works.append(work)
    finally:
        # A failed second matmul must still join the first collective. Never
        # switch implementation, replay a failed collective or return partials.
        first_error = None
        for work in works:
            try:
                if work.wait() is False:
                    raise RuntimeError("TP collective wait failed")
            except Exception as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error
    if direct:
        return out
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)


def _mmar_args(torch, tp, layer, x, names):
    # The fused API uses x @ W.T. Quantized or transposed storage must use the
    # release implementation unless its layout and arithmetic are known.
    method = type(layer.quant_method).__name__
    w = layer.weight
    if (method not in {"UnquantizedLinearMethod", "AscendUnquantizedLinearMethod"} or
            w.shape[1] != x.shape[1] or w.shape[0] != getattr(layer, "output_size", None) or
            not w.is_contiguous()):
        return None
    group = getattr(tp, "device_group", None)
    getter = getattr(group, "_get_backend", None)
    if getter is None:
        return None
    key = (id(group), x.device)
    cached = names.get(key)
    if cached is None or cached[0] is not group:
        backend = getter(x.device)
        name = getattr(backend, "get_hccl_comm_name", None)
        if name is None:
            return None
        hcom = name(torch.distributed.get_rank(group))
        if not hcom:
            return None
        cached = names[key] = (group, hcom)
    return x, w.t(), cached[1]


def install():
    """Patch AscendRowParallelLinear.forward once, only on explicit invocation."""
    impl = os.getenv("Q38_TP_IMPL", "pipeline")
    if impl == "off":
        return False
    limit = int(os.getenv("Q38_TP_CHUNK", "2048"))
    minimum = int(os.getenv("Q38_TP_MIN", "3968"))
    roles = frozenset(os.getenv("Q38_TP_PROJ", "out,down").split(","))
    if (impl not in {"pipeline", "mmar", "async", "asyncout"} or min(limit, minimum) <= 0 or
            not roles <= {"out", "down"}):
        raise ValueError("invalid Q38_TP_IMPL, Q38_TP_MIN, Q38_TP_CHUNK or Q38_TP_PROJ")

    import torch
    import six_hooks as hooks
    from vllm.distributed import get_tp_group, tensor_model_parallel_all_reduce
    from vllm_ascend.ops.linear import AscendRowParallelLinear

    mm = None
    if impl == "mmar":
        import torch_npu
        mm = getattr(torch_npu, "npu_mm_all_reduce_base", None)
    native = AscendRowParallelLinear.forward
    if getattr(native, "_q38_tp_pipeline", False):
        raise RuntimeError("TP projection hook already installed")
    streams = {}
    names = {}
    verified = set()

    def forward(layer, input_, *args, **kwargs):
        mode = hooks.arm()
        if (mode not in (3, 4) or args or kwargs or hooks.capturing or
                getattr(input_, "ndim", None) != 2 or input_.shape[0] < minimum):
            return native(layer, input_, *args, **kwargs)
        n = input_.shape[0]
        role = _ROLES.get((getattr(layer, "prefix", None) or "").rsplit(".", 1)[-1])
        if role not in roles:
            return native(layer, input_)

        def fallback(reason):
            if mode == 4:
                hooks.counts[f"4/eager/original/tp_{role}_{reason}/{n}"] += 1
            return native(layer, input_)

        if getattr(layer, "custom_op", True) is not None:
            return fallback("custom")
        if (not layer.input_is_parallel or not layer.reduce_results or layer.bias is not None
                or getattr(layer, "tp_size", 4) != 4 or input_.device.type != "npu"
                or input_.dtype != torch.bfloat16 or not input_.is_contiguous()
                or getattr(layer, "weight", None) is None or layer.weight.ndim != 2
                or layer.weight.dtype != torch.bfloat16 or layer.weight.device != input_.device
                or not callable(getattr(getattr(layer, "quant_method", None), "apply", None))):
            return fallback("layout")
        tp = get_tp_group()
        if tp.world_size != 4:
            return fallback("group")
        if impl == "pipeline":
            if n <= limit:
                return fallback("single_chunk")
            comm = streams.get(input_.device)
            if comm is None:
                comm = streams[input_.device] = torch.npu.Stream(device=input_.device)
        else:
            admission = (id(layer), id(layer.weight), layer.weight.data_ptr(),
                         input_.device, tuple(input_.shape))
            if mode == 3 and admission not in verified:
                if impl == "mmar":
                    return fallback("mmar_unverified")
                raise RuntimeError("async TP requires prior validation for this shape and weight")
            if mode == 4:
                # A failed later validation revokes any previous success.
                verified.discard(admission)
            if impl == "mmar":
                fused = _mmar_args(torch, tp, layer, input_, names) if callable(mm) else None
                if fused is None:
                    return fallback("mmar_unavailable")
            else:
                group = getattr(tp, "device_group", None)
                if group is None or torch.distributed.get_world_size(group) != 4:
                    raise RuntimeError("async TP requires the TP4 device group")
                if (layer.weight.shape != (layer.output_size, input_.shape[1]) or
                        type(layer.quant_method).__name__ not in
                        {"UnquantizedLinearMethod", "AscendUnquantizedLinearMethod"}):
                    raise RuntimeError("async TP requires an unquantized row projection")

        # Enqueue the SAME full-input native collective on every rank first.
        # Never retry another collective after an exception or a byte mismatch.
        want = native(layer, input_) if mode == 4 else None
        if impl == "pipeline":
            y = _pipeline(torch, layer, input_, comm, tensor_model_parallel_all_reduce, limit)
        elif impl in ("async", "asyncout"):
            y = _async_projection(torch, layer, input_, group, limit, impl == "asyncout")
        else:
            y = mm(*fused, reduce_op="sum")
        got = (y, None) if layer.return_bias else y
        if mode == 4:
            hooks.compare(f"tp/{impl}/{role}/{n}", got, want)
            if impl != "pipeline":
                verified.add(admission)
            hooks.counts[f"4/eager/ac/tp_{impl}_{role}/{n}"] += 1
            if hooks.reference:
                return want
        return got

    forward._q38_tp_pipeline = True
    AscendRowParallelLinear.forward = forward
    return True
