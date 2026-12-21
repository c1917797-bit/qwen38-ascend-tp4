"""Mode changes only between completed generations. Counts stay in shared memory."""
from pathlib import Path
import os, mmap, struct
import torch
import q38fastdispatch as improved
import six_hooks
import six_gdn as gdn_replay

directory=Path(os.environ["Q38_CROSS"])
with (directory/"mode").open("rb") as f:
    control=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
banks=None
COUNTERS=struct.Struct("<8Q")

# Both timed arms share QKV graphs, with separate GDN graph banks. Both validation arms
# execute and compare their GDN replay against the original layer.
GDN_MODE=(0,0,0)+tuple(3 if i%2 else 4 for i in range(3,22))

def mode():
    slot=control[0]
    return GDN_MODE[control[slot]] if slot else 0

from prefix_ac import Prefix,prepare
from collections import Counter
import json
BS=int(os.environ["Q38_BATCH"])
graphs={}
pool=stream=None
counts=[0,0,0]
seen=Counter()
observing=False
_started=False
_receipt_written=False

def install(module):
    global observing
    six_hooks.install(control,directory)
    if os.getenv("Q38_HEADNORM")=="1":
        import head_hook
        head_hook.install()
    if os.getenv("Q38_TAIL")=="1":
        import downstream
        downstream.install(module,dispatch,BS)
    impl=os.getenv("Q38_TP_IMPL","off")
    if impl=="cross":
        if os.getenv("Q38_TP_FAST","off")!="off":
            import cross_tp_fast as cross_tp
        else:
            import cross_tp
        cross_tp.install()
    elif impl!="off":
        import tp_pipeline
        tp_pipeline.install()
    gdn_replay.install(module,mode,BS,str(directory))
    if os.getenv("Q38_PROFILE_STEP")=="1":
        import profile_step
        profile_step.install(module,control,directory)
    # Count actual Triton calls for two eager verification generations only.
    from triton.runtime.jit import JITFunction
    original=JITFunction.run
    wanted={"l2norm_fwd_kernel2","fused_gdn_gating_kernel","_gather_ssm_states_kernel",
            "_layer_norm_fwd_1pass_kernel_npu","_scatter_ssm_states_kernel","batch_memcpy_kernel"}
    def tracked(self,*args,**kwargs):
        slot=control[0]
        if slot and control[slot]==1:
            name=getattr(getattr(self,"fn",None),"__name__","")
            if name in wanted:
                shapes=[tuple(t.shape) for t in args if isinstance(t,torch.Tensor)]
                seen[name+" "+str(shapes[:4])]+=1
        return original(self,*args,**kwargs)
    JITFunction.run=tracked
    observing=(JITFunction,original)

def dispatch(m,pos,h):
    global banks,stream,pool,observing
    slot=control[0]
    if not slot:
        return torch.ops.vllm.triton_split_qkv_rmsnorm_mrope(**prepare(m,pos,h))
    if banks is None:
        with (directory/f"rank{h.device.index}").open("r+b") as f:
            banks=mmap.mmap(f.fileno(),0)
    global _started,_receipt_written
    arm=control[slot]
    if arm==4 and not _started:
        improved._count=0
        improved._seen.clear()
        _started=True
    if arm==5 and not _receipt_written:
        six_hooks.receipt(h.device.index)
        _receipt_written=True
    if observing and arm!=1:
        observing[0].run=observing[1]
        (directory/f"hits{h.device.index}.json").write_text(json.dumps(dict(seen),sort_keys=True))
        observing=False
    n=h.shape[0]
    if arm==1:
        out=torch.ops.vllm.triton_split_qkv_rmsnorm_mrope(**prepare(m,pos,h))
    elif 3 <= arm <= 19 or arm==21:
        result=None
        if n==BS:
            if m not in graphs:
                if pool is None:
                    pool=torch.npu.graph_pool_handle()
                    stream=torch.npu.Stream()
                graphs[m]=Prefix(m,pos,h,stream,pool)
                counts[1]+=1
            g=graphs[m]
            result=g.replay(pos,h)
            counts[0]+=1
        if arm==4:
            kw=prepare(m,pos,h)
            oldmode,folder=improved._MODE,os.environ["Q38_AUDIT"]
            try:
                improved._MODE="validate"
                os.environ["Q38_AUDIT"]=str(directory/"verify.audit")
                if result is not None:
                    g.validate_inputs(kw)
                    counts[2]+=1
                out=improved.dispatch(_replayed=result,**kw)
            finally:
                improved._MODE=oldmode
                os.environ["Q38_AUDIT"]=folder
        else:
            out=result if result is not None else improved.dispatch(**prepare(m,pos,h))
    else:
        raise RuntimeError("unrecognized mode")
    offset=slot*COUNTERS.size
    last,calls,*_=COUNTERS.unpack_from(banks,offset)
    assert not last or last==arm
    assert calls<4096
    struct.pack_into("<H",banks,COUNTERS.size*256+slot*8192+calls*2,n)
    COUNTERS.pack_into(banks,offset,arm,calls+1,*gdn_replay.stats(),*counts)
    return out
