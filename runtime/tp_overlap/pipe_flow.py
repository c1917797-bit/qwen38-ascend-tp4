# SPDX-License-Identifier: Apache-2.0
"""Exact-width tails on BS1 and BS32 with strict per-layer admission. No graph covers attention or cache updates."""
from contextvars import ContextVar

def install(module,base,torch,hooks,postop,batch):
    from vllm_ascend.ops.linear import AscendRowParallelLinear as Row
    cls=module.Qwen3_5DecoderLayer
    previous=cls.forward
    row=Row.forward
    active=ContextVar("edge30",default=None)
    graphs={}
    shared={}
    stream=pool=None
    need=base._need

    def terminal(self,x,*args,**kw):
        item=active.get()
        if item is None or item[0] is not self:
            return row(self,x,*args,**kw)
        need(not args and not kw,"edge projection signature")
        return item[1](x),None

    def split_short(layer,proj,down,fixed,skip,gamma,eps,rounding):
        # Exact two-piece graph. O0 overlaps O1 GEMM, O1 overlaps post-norm 0.
        # Retain all work handles until their dependent streams have joined.
        from vllm.distributed import get_tp_group
        from collections import deque
        group=get_tp_group().device_group
        need(torch.distributed.get_world_size(group)==4 and fixed.shape[0]==512 and rounding==3,"short TP4")
        o,normalized,updated=[torch.empty_like(skip) for _ in range(3)]
        out=deque()
        parts=[slice(0,256),slice(256,512)]
        try:
            for a in parts:
                out.append(base._reduce(torch,fixed[a],proj.weight.t(),o[a],group))
            for a in parts:
                base._wait(out)
                postop.op(o[a],skip[a],gamma,normalized[a],updated[a],rounding,eps)
        finally:
            base._join(out)
        # Keep the native 512-row GEMMs and final SUM. 256-row Down mismatched.
        y=layer.mlp(normalized)
        return o,normalized,updated,y

    def eligible(layer,n):
        if batch==1:return n in (128,512)
        # tail24 already owns the full attention tail for n<32.
        return False
    def step(layer,hidden_states,residual,positions=None,**kw):
        nonlocal stream,pool
        ctrl=hooks.control
        mode=ctrl[ctrl[0]]
        if (mode not in (3,4) or hooks.reference or hooks.capturing or
            hidden_states.ndim!=2 or not eligible(layer,len(hidden_states))):
            return previous(layer,hidden_states,residual,positions,**kw)
        n=len(hidden_states)
        verify=mode==4
        rounding=3 if n<=512 else 2
        need(not kw and not layer.layer_scale and layer.mlp.expert_gate is None and
             not getattr(layer,"use_attn_reduce_scatter_for_moe",False) and
             hidden_states.shape==(n,5120) and hidden_states.dtype==torch.bfloat16 and
             torch.is_inference_mode_enabled() and active.get() is None,"edge decoder layout")
        full=layer.layer_type=="full_attention"
        need(full or layer.layer_type=="linear_attention","edge layer type")
        proj=layer.self_attn.o_proj if full else layer.linear_attn.out_proj
        down=layer.mlp.down_proj
        if residual is None:
            r=hidden_states
            h=layer.input_layernorm(hidden_states)
        else:
            h,r=layer.input_layernorm(hidden_states,residual)
        key=(layer,n)
        result=None
        def finish(x):
            nonlocal stream,pool,result
            need(result is None and x.is_contiguous() and x.dtype==torch.bfloat16 and
                 x.shape==(n,proj.weight.shape[1]) and x.shape[1]==1536,"edge input")
            if verify:
                base._check_row(torch,proj,Row,hidden_states)
                base._check_row(torch,down,Row,hidden_states)
                saved=hooks.reference
                try:
                    hooks.reference=True
                    ref=base._native_tail(layer,proj,x,r,row)
                finally:hooks.reference=saved
            if key not in graphs:
                need(verify and len(graphs)<(64 if batch==1 else 64+15*48),"unexpected edge capture")
                if stream is None:
                    stream=torch.npu.Stream()
                    pool=torch.npu.graph_pool_handle()
                # Bound buffers are reused in stream order, before another
                # layer can execute its own replay. All graph outputs are held.
                if x.shape not in shared:
                    shared[x.shape]=(x.clone(),r.clone())
                fixed,skip=shared[x.shape]
                gamma,eps=base._handoff.direct.scale(layer.post_attention_layernorm)
                graph=torch.npu.NPUGraph()
                current=torch.npu.current_stream()
                stream.wait_stream(current)
                saved=hooks.capturing
                try:
                    hooks.capturing=True
                    with torch.npu.graph(graph,pool=pool,stream=stream):
                        if n==512:
                            o,normalized,updated,y=split_short(layer,proj,down,fixed,skip,gamma,eps,rounding)
                        else:
                            o,bias=row(proj,fixed)
                            need(bias is None,"edge bias")
                            normalized=torch.empty_like(skip)
                            updated=torch.empty_like(skip)
                            postop.op(o,skip,gamma,normalized,updated,rounding,eps)
                            y=layer.mlp(normalized)
                finally:
                    hooks.capturing=saved
                    current.wait_stream(stream)
                graphs[key]=(graph,fixed,skip,(o,normalized,updated,y),proj,down,False)
                if n==512:hooks.counts["4/pipe30/captures"]+=1
                hooks.counts[f"4/edge30/captured/{n}"]+=1
            g,fixed,skip,out,op,dp,ready=graphs[key]
            need((verify or ready) and op is proj and dp is down and
                 x.shape==fixed.shape and r.shape==skip.shape,"unverified edge")
            fixed.copy_(x)
            skip.copy_(r)
            if verify:hooks.compare(f"edge30/input/{n}",(fixed,skip),(x,r))
            g.replay()
            if verify:
                hooks.compare(f"edge30/out/{n}",out[0],ref[0])
                hooks.compare(f"direct/post/{n}",out[1:3],ref[1:3])
                hooks.compare(f"edge30/down/{n}",out[3],ref[3])
                hooks.counts[f"4/cross/direct/post/{n}"]+=1
                hooks.counts[f"4/cross/round/{rounding}/{n}"]+=1
                hooks.counts[f"4/edge30/checked/{n}"]+=1
                graphs[key]=(g,fixed,skip,out,op,dp,True)
            result=out
            return out[0]

        scope=active.set((proj,finish))
        try:
            if full:observed=layer.self_attn(hidden_states=h,positions=positions)
            else:observed=layer.linear_attn(hidden_states=h)
        finally:active.reset(scope)
        need(result is not None and observed is result[0],"edge projection bypass")
        return result[3],result[2]
    cls.forward=step
    Row.forward=terminal
