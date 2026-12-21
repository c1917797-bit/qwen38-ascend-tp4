# SPDX-License-Identifier: Apache-2.0
"""Single-use next-layer prefill projections. Strict dense TP4 release only."""
import os

def require(test, reason):
    if not test: raise RuntimeError("projection handoff: " + reason)

class Projections:
    def __init__(self, hooks, plan):
        require(plan in ("both","gdn","full","none"), "plan")
        self.hooks,self.plan=hooks,plan
        self.entries={}
        self.pending=None
        self.validated=set()

    def register(self, layer, first):
        if first or layer in self.entries: return
        if layer.layer_type=="linear_attention":
            kind,width,proj="gdn",4096,layer.linear_attn.in_proj_qkvz
        else:
            require(layer.layer_type=="full_attention","layer type")
            kind,width,proj="full",3584,layer.self_attn.qkv_proj
        if self.plan not in (kind,"both"):return
        weight=proj.weight
        require(tuple(weight.shape)==(width,5120),f"{kind} layout {weight.shape}")
        require(proj.bias is None and type(proj.quant_method).__name__ in
                ("AscendUnquantizedLinearMethod","UnquantizedLinearMethod"),"non-dense input projection")
        require(getattr(proj,"tp_size",4)==4 and not getattr(proj,"gather_output",False),"unexpected TP")
        old=proj.forward
        self.entries[layer]=(proj,weight,weight.t(),width)
        def use(input_,*args,**kwargs):
            item=self.pending
            if item is None:return old(input_,*args,**kwargs)
            target,h,out,key=item
            require(layer is target and h is input_ and not args and not kwargs, "wrong forward or stale input")
            self.pending=None
            mode=self.hooks.control[self.hooks.control[0]]
            require(mode in (3,4) and not self.hooks.capturing and not self.hooks.reference,"invalid consumer mode")
            if mode==4:
                ref,bias=old(input_)
                require(bias is None,"bias")
                self.hooks.compare(f"ahead/{kind}/{len(h)}",out,ref)
                self.hooks.counts[f"4/cross/ahead/{kind}/{len(h)}"]+=1
                self.validated.add(key)
            return out,None
        proj.forward=use

    def begin(self, torch, nxt, h, split):
        require(self.pending is None,"unconsumed projection")
        if nxt not in self.entries:return
        proj,weight,wt,width=self.entries[nxt]
        require(proj.weight is weight and weight.device==h.device and h.dtype==weight.dtype==torch.bfloat16
                and h.ndim==2 and h.shape[1]==5120 and h.is_contiguous()
                and 0<split<len(h) and torch.is_inference_mode_enabled(), "unsupported projection input")
        key=(nxt,weight.data_ptr(),len(h),split)
        mode=self.hooks.control[self.hooks.control[0]]
        require(mode in (3,4),"invalid producer mode")
        if mode==4:self.validated.discard(key)
        else:require(key in self.validated,"unverified tensor layout")
        out=h.new_empty((len(h),width))
        target=out[:split]
        actual=torch.mm(h[:split],wt,out=target)
        require(actual.data_ptr()==target.data_ptr() and actual.shape==target.shape,"prefix destination changed")
        self.pending=(nxt,h,out,key)

    def end(self,torch,nxt,h,split):
        if self.pending is None:return
        layer,src,out,key=self.pending
        require(layer is nxt and h is src and key[-1]==split,"changed tail")
        target=out[split:]
        actual=torch.mm(h[split:],self.entries[nxt][2],out=target)
        require(actual.data_ptr()==target.data_ptr() and actual.shape==target.shape,"suffix destination changed")

    def drained(self):
        require(self.pending is None,"original attention did not consume the projected tensor")
