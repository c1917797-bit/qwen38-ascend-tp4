"""Lightweight host-only timestamps. No stream synchronization in unprofiled runs."""
from pathlib import Path
import os,struct,mmap,time,resource
Layout=struct.Struct("<6I"+"Q"*14)
LIMIT=32768
def extend(hooks):
    import six_dispatch, torch
    if os.getenv("Q38_PROFILE_STEP")=="1":
        import profile_step
        base=profile_step.describe
        def describe(layer,width):
            from vllm.forward_context import get_forward_context
            assert layer.layer_type=="linear_attention"
            m=get_forward_context().attn_metadata[layer.linear_attn.prefix]
            if int(m.num_prefills):return base(layer,width)
            assert int(m.num_decodes)==int(m.num_decode_tokens)==int(m.num_actual_tokens)==width
            assert not m.num_spec_decodes
            return dict(tokens=width,actual_tokens=width,prefill_tokens=0,
                        num_prefills=0,num_decodes=width,phase="decode")
        profile_step.describe=describe
    mod=six_dispatch.gdn_replay
    install=mod.install
    def add(module,mode,bs,folder):
        status=install(module,mode,bs,folder)
        cls=module.Qwen3_5DecoderLayer
        prev=cls.forward
        buf=None
        slot=calls=index=0
        order=[]
        ctrl=hooks.control
        readfd=None
        rank=None
        start=None
        def sample():
            u=resource.getrusage(resource.RUSAGE_THREAD)
            a,b,c=map(int,os.pread(readfd,128,0).split())
            return (time.perf_counter_ns(),time.thread_time_ns(),a,b,c,u.ru_nvcsw,u.ru_nivcsw)
        def run(layer,hidden_states,residual,positions=None,**kw):
            nonlocal start,slot,calls,buf,readfd,rank,index
            live=ctrl[0]
            if not live:
                return prev(layer,hidden_states,residual,positions,**kw)
            if slot!=live:
                assert calls%64==0
                calls=0
                slot=live
            depth=calls%64
            if len(order)<=depth:order.append(layer)
            assert order[depth] is layer
            if buf is None:
                rank=torch.distributed.get_rank()
                p=Path(folder)/f"host{rank}.dat"
                with p.open("xb+") as f:
                    f.truncate(Layout.size*LIMIT)
                    buf=mmap.mmap(f.fileno(),0)
                readfd=os.open("/proc/thread-self/schedstat",os.O_RDONLY)
            if depth%8==0:start=sample()
            y=prev(layer,hidden_states,residual,positions,**kw)
            if depth%8==7:
                end=sample()
                assert index<LIMIT
                Layout.pack_into(buf,Layout.size*index,rank,slot,ctrl[slot],calls//64+1,depth//8,len(hidden_states),*start,*end)
                index+=1
            calls+=1
            return y
        cls.forward=run
        return status
    mod.install=add
