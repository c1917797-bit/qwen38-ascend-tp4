# SPDX-License-Identifier: Apache-2.0
"""Single-use BS1 decode graph, from AddRMSNorm to QKV and rotary encoding.

The release full-attention path passes the normalization outputs directly to
dispatch. Replay completes both before attention or the post block can read
them. No attention, KV writes or SSM state are captured here.
"""
class Decode:
    def __init__(self, base, hooks, torch, old, op, scale, eps, stream, pool):
        from ascend.bind_adapter import bind
        from ascend.adapter import qkv
        self.bind=bind
        self.old=old
        self.op=op
        self.check=base._need
        self.hooks=hooks
        self.torch=torch
        self.weight=old.m.qkv_proj.weight
        self.addr=old.bindings
        self.check(old.pointers()==self.addr and self.weight.shape==(3584,5120)
                   and old.x.shape==(1,5120) and old.x.dtype==torch.bfloat16
                   and old.m.qkv_proj.bias is None, "invalid prefix bindings")
        self.sources=None
        self.ready=False
        self.dest=[torch.empty_like(old.x),torch.empty_like(old.x)]
        self.pos=torch.empty_like(old.pos)
        self.h=torch.empty_like(old.x)
        self.res=torch.empty_like(old.x)
        self.outputs=(self.h,self.res)
        self.graph=torch.npu.NPUGraph()
        self.scale=scale
        self.stream=stream
        self.pool=pool
        def body():
            op(*self.dest,scale,self.h,self.res,3,eps)
            self.proj,_=old.m.qkv_proj(self.h)
            return qkv(self.proj,old.wq,old.wk,old.cache,self.pos)
        for t in self.dest:t.zero_()
        self.pos.zero_()
        body()
        current=torch.npu.current_stream()
        stream.wait_stream(current)
        try:
            with torch.npu.graph(self.graph,pool=pool,stream=stream):
                self.out=body()
        finally:
            current.wait_stream(stream)
        hooks.counts["4/decode25/captures"]+=1

    def stage(self,x,r,mode,original):
        old=self.old
        self.check(self.sources is None and "replay" not in vars(old)
                   and (mode==4 or (mode==3 and self.ready)), "invalid decode staging")
        reference=None
        if mode==4:
            self.ready=False
            reference=original(x.clone(),r.clone())
        self.sources=([x,r],reference,mode)
        old.replay=self.replay
        return self.outputs

    def replay(self,pos,h):
        old=self.old
        self.check(h is self.h and self.sources is not None, "unexpected decode consumer")
        src,ref,arm=self.sources
        self.sources=None
        del old.replay
        hooks=self.hooks
        torch=self.torch
        self.check(hooks.control[hooks.control[0]]==arm and not hooks.reference
                   and not hooks.capturing and old.pointers()==self.addr and
                   self.weight is old.m.qkv_proj.weight, "changed decode bindings")
        if pos.ndim==1:pos=pos.unsqueeze(0).expand(3,-1)
        self.check(pos.shape==self.pos.shape and pos.dtype in (torch.int32,torch.int64)
                   and pos.device==h.device,"decode position layout")
        if arm==4:
            # The old graph independently computes projection and QKV from
            # the native residual norm, never from this graph's outputs.
            expected=old.replay(pos,ref[0])
        self.check(self.bind(src,self.dest),"cannot bind normalization inputs")
        self.pos.copy_(pos)
        self.graph.replay()
        if arm==4:
            hooks.compare("decode25/inputs",self.dest,src)
            hooks.compare("decode25/pos",self.pos,old.pos)
            hooks.compare("direct/bind/1",self.outputs,ref)
            hooks.compare("decode25/proj",self.proj,old.qkv)
            hooks.compare("decode25/qkvg",self.out,expected)
            hooks.counts["4/cross/round/3/1"]+=1
            hooks.counts["4/cross/direct/bind/1"]+=1
            hooks.counts["4/decode25/checked"]+=1
            self.ready=True
        return self.out
