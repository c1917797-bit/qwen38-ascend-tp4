"""Replay the pure QKV prefix only, never attention, KV writes or GDN."""
import torch
from ascend.adapter import qkv as fused

def lookup(m,pos,x):
    if pos.ndim == 1:
        pos=pos.unsqueeze(0).expand(3,-1)
    cs=m.rotary_emb.cos_sin_cache[pos]
    if cs.device != x.device:
        cs=cs.to(x.device)
    if cs.dtype != x.dtype:
        cs=cs.to(x.dtype)
    return cs

def prepare(m,pos,h):
    qkv,_=m.qkv_proj(h)
    cs=lookup(m,pos,qkv)
    return dict(qkv=qkv,q_weight=1.0+m.q_norm.weight,k_weight=1.0+m.k_norm.weight,
                cos_sin=cs,num_q_heads=m.num_heads,num_kv_heads=m.num_kv_heads,
                head_size=m.head_dim,eps=m.config.rms_norm_eps,
                mrope_section=m.rotary_emb.mrope_section,
                is_interleaved=m.rotary_emb.mrope_interleaved,
                rope_dim=m.rotary_emb.rotary_dim,has_gate=m.attn_output_gate)

def bits(a,b):
    if a.shape!=b.shape or a.dtype!=b.dtype:
        return False
    return torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))

class Prefix:
    """One graph per full-attention layer, static inference parameters only."""
    def __init__(self,m,pos,h,stream,pool):
        assert torch.is_inference_mode_enabled()
        assert h.ndim==2 and h.shape[1]==5120 and h.shape[0] in (1,32)
        assert h.dtype==torch.bfloat16 and pos.device==h.device
        assert pos.ndim in (1,2) and pos.shape[-1]==len(h)
        self.m=m
        self.bindings=self.pointers()
        self.x=h.clone()
        if pos.ndim==1:pos=pos.unsqueeze(0).expand(3,-1)
        self.pos=pos.to(torch.int64).contiguous().clone()
        self.cache=m.rotary_emb.cos_sin_cache.to(torch.bfloat16).contiguous()
        self.wq=(1.0+m.q_norm.weight).contiguous()
        self.wk=(1.0+m.k_norm.weight).contiguous()
        def execute():
            qkv,_=m.qkv_proj(self.x)
            return qkv,fused(qkv,self.wq,self.wk,self.cache,self.pos)
        # Resolve the shared library, launch function and GEMM before capture.
        execute()
        self.graph=torch.npu.NPUGraph()
        cur=torch.npu.current_stream()
        stream.wait_stream(cur)
        with torch.npu.graph(self.graph,pool=pool,stream=stream):
            self.qkv,self.out=execute()
        cur.wait_stream(stream)

    def pointers(self):
        m=self.m
        return (m.qkv_proj.weight.data_ptr(),m.q_norm.weight.data_ptr(),
                m.k_norm.weight.data_ptr(),m.rotary_emb.cos_sin_cache.data_ptr())

    def replay(self,pos,h):
        if pos.ndim==1:pos=pos.unsqueeze(0).expand(3,-1)
        if (self.x.shape!=h.shape or self.pos.shape!=pos.shape or self.x.dtype!=h.dtype or
            pos.dtype not in (torch.int64,torch.int32) or self.x.device!=h.device or pos.device!=h.device or
            self.pointers()!=self.bindings):
            raise RuntimeError("QKV graph bindings changed")
        self.x.copy_(h)
        self.pos.copy_(pos)
        self.graph.replay()
        return self.out

    def validate_inputs(self,kw):
        for name,value in (("qkv",self.qkv),("cos_sin",self.cache[self.pos]),("q_weight",self.wq),("k_weight",self.wk)):
            if not bits(value,kw[name]):
                raise RuntimeError("QKV replay intermediate discrepancy "+name)
