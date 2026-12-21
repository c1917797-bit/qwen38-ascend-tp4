# SPDX-License-Identifier: Apache-2.0
"""Strict Add+RMSNorm prefill candidates. The outer TP hook must verify the
full native projection, post, updated residual and down output in arm 4.
Use a cloned attention projection during arm 4, since v2 can overwrite it.
"""
import math
from pathlib import Path
import torch

WIDTH = 5120
V2_MODES = ("v2:ab","v2:ba","v2:ob","v2:oa","v2:ao","v2:bo")


def need(cond, message):
    if not cond:
        raise RuntimeError("q38_add5120: " + message)


def distinct(x,y):
    # Both tensors must be contiguous.
    a,b=x.data_ptr(),y.data_ptr()
    return a+x.numel()*x.element_size()<=b or b+y.numel()*y.element_size()<=a


def lookup_v2():
    import torch_npu
    return torch.ops.npu.npu_add_rms_norm_v2.default


def lookup_kernel():
    torch.ops.load_library(str(Path(__file__).with_name("q38_add5120.so").resolve()))
    return torch.ops.q38ahead5120.run.default


def v2_outputs(mode, out, a, b):
    choices={"a":a,"b":b,"o":out}
    return tuple(choices[c] for c in mode.split(":")[1])


class Post5120:
    """Set gemma=True for 1+weight, False for plain weight.
    A v2 mode names the two actual post-call buffers, in (post,residual)
    order. The letter o names the returned Tensor, a/b the mutated inputs.
    """
    def __init__(self, mode, gemma=True, *, op=None, device_type="npu"):
        if mode=="v2":
            mode="v2:ab"
        if isinstance(mode,str) and mode in [str(i) for i in range(8)]:
            mode=int(mode)
        self.v2=mode in V2_MODES
        need(self.v2 or (type(mode) is int and 0<=mode<=7),"invalid rounding mode")
        need(type(gemma) is bool, "expected explicit gamma convention")
        self.mode=mode
        self.gemma=gemma
        self.device_type=device_type
        self.op=op if op is not None else (lookup_v2() if self.v2 else lookup_kernel())

    @property
    def reuses_residual(self):
        return self.v2 and self.mode.endswith("b")

    def __call__(self, layer, a, residual, dest=None):
        need(torch.is_inference_mode_enabled(), "inference only")
        need(getattr(layer,"bias",None) is None and not getattr(layer,"bias_loaded",False),
             "bias is unsupported")
        eps=float(layer.variance_epsilon)
        weight=layer.weight
        need(math.isfinite(eps) and 0<eps<1, "invalid epsilon")
        need(a.ndim==2 and 1<=a.shape[0]<=8064 and a.shape[1]==WIDTH, "expected [n,5120]")
        need(residual.shape==a.shape and weight.shape==(WIDTH,), "invalid residual or gamma")
        need(a.device.type==self.device_type and all(
            t.dtype==torch.bfloat16 and t.device==a.device and t.is_contiguous()
            and t.data_ptr()%32==0 for t in (a,residual,weight)), "invalid tensor layout")
        need(distinct(a,residual) and distinct(weight,a) and distinct(weight,residual),
             "input alias")
        gamma=(1.0+weight) if self.gemma else weight
        if self.v2:
            need(dest is None, "v2 writes the input buffers, no out arguments")
            post,updated=v2_outputs(self.mode,self.op(a,residual,gamma,eps),a,residual)
            need(all(v.shape==a.shape and v.device==a.device and v.dtype==a.dtype and v.is_contiguous()
                     for v in (post,updated)) and distinct(post,updated),"invalid v2 output")
            return post,updated
        need(dest is not None and dest.shape==a.shape and dest.device==a.device and
             dest.dtype==a.dtype and dest.is_contiguous() and dest.data_ptr()%32==0,
             "expected contiguous residual destination")
        need(all(distinct(dest,x) for x in (a,residual,weight)),"overlapping destination")
        y=torch.empty_like(a)
        self.op(a,residual,gamma,y,dest,self.mode,eps)
        return y,dest
