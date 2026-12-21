# SPDX-License-Identifier: Apache-2.0
"""Exact-width GDN decode replay after a BS32 prefill. Never pad state indices."""
def install(module,base,torch,hooks):
    import six_gdn as g
    from vllm.forward_context import get_forward_context
    from ascend.bind_adapter import bind
    from vllm_ascend.device import device_op
    cls=module.Qwen3_5DecoderLayer
    previous=cls.forward
    graphs={}
    ready=set()
    pool=stream=None
    need=base._need

    def replay(layer,hidden_states,residual,positions=None,**kw):
        nonlocal stream,pool
        ctrl=hooks.control
        mode=ctrl[ctrl[0]]
        n=len(hidden_states)
        if (mode not in (3,4) or hooks.reference or hooks.capturing or
            layer.layer_type!="linear_attention" or not 1<=n<32):
            return previous(layer,hidden_states,residual,positions,**kw)
        prefix=layer.linear_attn.prefix
        context=get_forward_context()
        table=context.attn_metadata
        meta=table[prefix]
        need(not meta.num_prefills and not meta.num_spec_decodes and meta.spec_sequence_masks is None
             and meta.num_decodes==meta.num_decode_tokens==meta.num_actual_tokens==n and not kw
             and not getattr(context,"capturing",False) and positions.shape[-1]==n
             and not getattr(layer,"use_attn_reduce_scatter_for_moe",False)
             and hidden_states.shape==(n,5120) and hidden_states.dtype==torch.bfloat16
             and torch.is_inference_mode_enabled(), "narrow GDN decode layout")
        cache=layer.linear_attn.kv_cache
        need(len(cache)==2 and cache[0].dtype==torch.bfloat16 and cache[1].dtype==torch.float32,
             "narrow state layout")
        addresses=tuple(t.data_ptr() for t in cache)
        key=(layer,n)
        verify=mode==4
        if verify:
            ready.discard(key)
            slots=g._slots(meta,cache,n)
            saved=g._snapshot(cache,slots)
            try:
                # The eager comparison also performs the per-operator native byte gates.
                ref=previous(layer,hidden_states.clone(),None if residual is None else residual.clone(),positions)
                after=g._snapshot(cache,slots)
            finally:g._restore(cache,slots,saved)
        if key not in graphs:
            need(verify and len(graphs)<48*15,"new narrow shape after verification")
            if stream is None:
                stream=torch.npu.Stream()
                pool=torch.npu.graph_pool_handle()
            fixed,copies=g._bind(meta,torch)
            x=hidden_states.clone()
            r=None if residual is None else residual.clone()
            graph=torch.npu.NPUGraph()
            current=torch.npu.current_stream()
            stream.wait_stream(current)
            oldgate=device_op.fused_gdn_gating_patch
            calls=0
            def gating(*args,**kwargs):
                nonlocal calls
                calls+=1
                return hooks.ac.fused_gdn_gating_patch(*args,**kwargs)
            try:
                table[prefix]=fixed
                hooks.capturing=True
                device_op.fused_gdn_gating_patch=gating
                with torch.npu.graph(graph,pool=pool,stream=stream):
                    out=previous(layer,x,r,positions)
            finally:
                device_op.fused_gdn_gating_patch=oldgate
                hooks.capturing=False
                table[prefix]=meta
                current.wait_stream(stream)
                g._restore(cache,slots,saved)
            need(calls==1,"missing Ascend C gating")
            graphs[key]=(graph,fixed,x,r,out,addresses,g._input_plan(copies,x,r))
            hooks.counts[f"4/gdn30/captures/{n}"]+=1
        graph,fixed,x,r,out,ptrs,plan=graphs[key]
        need((verify or key in ready) and ptrs==addresses and x.device==hidden_states.device
             and (r is None)==(residual is None)
             and (r is None or r.shape==residual.shape and r.dtype==residual.dtype),
             "narrow layout changed")
        device,host,targets,labels=plan
        objects=g._objects(meta)
        src=[getattr(objects[i],field,None) for i,field,_ in device]+[hidden_states]
        if r is not None:src.append(residual)
        if host:g._refresh(meta,host)
        if not bind(src,targets):
            g._refresh(meta,device)
            x.copy_(hidden_states)
            if r is not None:r.copy_(residual)
        if verify:
            need(all(g._same(torch,t,s) for t,s in zip(targets,src)) and
                 all(g._same(torch,t,getattr(objects[i],field)) for i,field,t in host),
                 "narrow graph inputs")
            hooks.counts[f"4/gdn30/inputs/{n}"]+=1
        graph.replay()
        if verify:
            need(len(ref)==len(out)==2,"narrow layer outputs")
            hooks.compare(f"gdn30/result/{n}",out,ref)
            observed=g._snapshot(cache,slots)
            hooks.compare(f"gdn30/conv/{n}",observed[0],after[0])
            hooks.compare(f"gdn30/ssm/{n}",observed[1],after[1])
            hooks.counts[f"4/gdn30/checked/{n}"]+=1
            ready.add(key)
        return out
    cls.forward=replay
