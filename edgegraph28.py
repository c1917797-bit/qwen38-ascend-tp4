# SPDX-License-Identifier: Apache-2.0
"""Exact-width BS1 last prefill block. No graph covers attention or cache updates."""
from contextvars import ContextVar

def install(module,base,torch,hooks,postop):
    from vllm_ascend.ops.linear import AscendRowParallelLinear as Row
    cls=module.Qwen3_5DecoderLayer
    previous=cls.forward
    row=Row.forward
    active=ContextVar("short28",default=None)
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

    def step(layer,hidden_states,residual,positions=None,**kw):
        nonlocal stream,pool
        ctrl=hooks.control
        mode=ctrl[ctrl[0]]
        if (mode not in (3,4) or hooks.reference or hooks.capturing or
            hidden_states.ndim!=2 or len(hidden_states) not in (128,512)):
            return previous(layer,hidden_states,residual,positions,**kw)
        n=len(hidden_states)
        verify=mode==4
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
                need(verify and len(graphs)<64,"unexpected edge capture")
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
                        o,bias=row(proj,fixed)
                        need(bias is None,"edge bias")
                        normalized=torch.empty_like(skip)
                        updated=torch.empty_like(skip)
                        postop.op(o,skip,gamma,normalized,updated,3,eps)
                        y=layer.mlp(normalized)
                finally:
                    hooks.capturing=saved
                    current.wait_stream(stream)
                graphs[key]=(graph,fixed,skip,(o,normalized,updated,y),proj,down,False)
                hooks.counts[f"4/short28/captured/{n}"]+=1
            g,fixed,skip,out,op,dp,ready=graphs[key]
            need((verify or ready) and op is proj and dp is down and
                 x.shape==fixed.shape and r.shape==skip.shape,"unverified edge")
            fixed.copy_(x)
            skip.copy_(r)
            if verify:hooks.compare(f"short28/input/{n}",(fixed,skip),(x,r))
            g.replay()
            if verify:
                hooks.compare(f"short28/out/{n}",out[0],ref[0])
                hooks.compare(f"direct/post/{n}",out[1:3],ref[1:3])
                hooks.compare(f"short28/down/{n}",out[3],ref[3])
                hooks.counts[f"4/cross/direct/post/{n}"]+=1
                hooks.counts[f"4/cross/round/3/{n}"]+=1
                hooks.counts[f"4/short28/checked/{n}"]+=1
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
