"""Specialize the SHA-pinned release in memory. All non-target paths stay native."""
from pathlib import Path
import inspect
import hashlib
import textwrap
import os
import torch

import six_hooks as hooks
from ascend.fused_adapter import fused


def decode_inputs(mixed, alog, a, b, bias):
    from vllm_ascend.ops import gdn
    got = fused(mixed, alog.float(), a, b, bias)
    if hooks.verify():
        q, k, v = gdn._rearrange_decode_qkv(mixed, 512, 1536, 128, 128)
        g, beta = gdn.DeviceOperator.fused_gdn_gating(alog, a, b, bias)
        want = (gdn.l2norm_fwd(q), gdn.l2norm_fwd(k), v, g, beta)
        for key, x, y in zip(("q","k","v","g","beta"), got, want):
            hooks.compare(f"fused/{len(mixed)}/{key}", x, y)
        if hooks.reference:
            return want
    return got


def install():
    from vllm_ascend.ops import gdn
    cls = gdn.AscendGatedDeltaNetAttention
    src = Path(gdn.__file__)
    assert hashlib.sha256(src.read_bytes()).hexdigest() == "5e3b0fb0d9fd71bdcf64fdd5f0e182f12041e291b0122b638613ada2f53224ed"
    code = textwrap.dedent(inspect.getsource(cls._forward_core))
    def edit(key, replacement):
        nonlocal code
        assert code.count(key)==1, key
        code = code.replace(key, replacement)
    key = "    if attn_metadata.num_prefills > 0 and mixed_qkv_non_spec is not None and conv_head_num:"
    edit(key, """    _use18 = (
        spec_sequence_masks is None and attn_metadata.num_prefills == 0
        and mixed_qkv_non_spec is not None and len(mixed_qkv_non_spec) == _bs18
        and _decide18("fused", _bs18)
    )
""" + key)
    key = "    elif attn_metadata.num_prefills == 0 and mixed_qkv_non_spec is not None:"
    edit(key, """    elif _use18:
        query_non_spec, key_non_spec, value_non_spec, g, beta = _fused18(
            mixed_qkv_non_spec, self.A_log, a, b, self.dt_bias)
""" + key)
    key = "    g, beta = DeviceOperator.fused_gdn_gating(self.A_log, a, b, self.dt_bias)"
    edit(key, "    if not _use18:\n    " + key)
    key = "        query_non_spec = l2norm_fwd(query_non_spec)\n        key_non_spec = l2norm_fwd(key_non_spec)"
    edit(key, "        if not _use18:\n" + textwrap.indent(key, "    "))
    ctx = dict(vars(gdn), _decide18=hooks.decide, _fused18=decode_inputs, _bs18=int(os.environ["Q38_BATCH"]))
    exec(compile(code, "<q38-specialized-gdn>", "exec"), ctx)
    # patch_qwen3_5 has already copied the method onto the live implementation.
    # Updating only the Ascend class leaves Qwen decode on the original code.
    import sys
    target = sys.modules["vllm_ascend.patch.worker.patch_qwen3_5"]._GDN_PATCH_TARGET
    assert target._forward_core is cls._forward_core, "unexpected GDN core dispatch"
    target._forward_core = cls._forward_core = ctx["_forward_core"]
