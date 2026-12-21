"""Opt-in 0.30 TP4 benchmarks. Only enable exact, profiled paths."""
import json, os, sys, importlib
from collections import Counter
from pathlib import Path
import torch
from ascend import adapter as ac, state_adapter as st

control = directory = None
capturing = reference = False
bf = torch.bfloat16
fp = torch.float32
counts = Counter()
checked = Counter()
by_arm = Counter()
copy_meta = []
allowed = frozenset()
installed = False

def arm():
    s=control[0]
    return (3 if control[s]==21 else control[s]) if s else 0

def is_candidate():
    return arm() in (3,4)

SOLO={7:"memcpy",9:"l2",11:"gate",13:"rms",15:"gather",17:"scatter"}
VALIDATE={4,6,8,10,12,14,16,18}
def kernel_arm():
    return arm() in (3,4,19)

def graph_bank():
    mode=arm()
    if mode==19:return 1
    return (mode-1)//2 if mode in (3,4,9,10,11,12,13,14) else 0

def receipt(rank):
    assert checked, "no live Ascend C validation"
    (directory/f"six{rank}.json").write_text(json.dumps(
        dict(counts=counts,checked_bytes=checked,checked_per_arm=by_arm,allowed=sorted(allowed), variants={k:os.environ[k] for k in ('Q38_L2_1','Q38_L2_32','Q38_COPY_SMALL','Q38_COPY_LARGE')}, copy_meta=copy_meta),sort_keys=True))

def compare(name,got,want):
    if isinstance(want,(tuple,list)):
        assert len(want)==len(got)
        for t,u in zip(got,want): compare(name,t,u)
    elif want is None:
        assert got is None
    else:
        assert want.dtype==got.dtype and want.shape==got.shape, name
        a,b=[t.contiguous().view(torch.uint8) for t in (got,want)]
        if not torch.equal(a,b):
            raise RuntimeError(f"Ascend C byte mismatch {name} {want.dtype} {want.shape}")
        checked[name]+=a.numel()
        by_arm[f'{arm()}/{name}']+=a.numel()

def decide(name,n,eligible=True):
    mode=arm()
    ac_on=eligible and ((mode in (3,4,19) and name in allowed) or SOLO.get(mode-(mode%2==0))==name)
    if mode in VALIDATE or mode==1:
        label="ac" if ac_on else "original"
        source="capture" if capturing else ("validate" if reference else "eager")
        counts[f"{mode}/{source}/{label}/{name}/{n}"]+=1
    return ac_on

def verify():
    return arm() in VALIDATE and not capturing

def run(name,old,new,args,kw):
    if not verify():
        return new(*args,**kw)
    want=old(*args,**kw)
    actual=new(*args,**kw)
    compare(name,actual,want)
    return want if reference else actual

def replace(module,attr,wrap):
    target=importlib.import_module(module)
    original=getattr(target,attr)
    setattr(target,attr,wrap(original))

def l2(old):
    def call(x,eps=1e-6,output_dtype=None):
        n=x.numel()//512
        if not decide("l2",n,x.shape[-1]==128 and x.dtype==bf and output_dtype in (None,bf)
                      and eps==1.e-6 and tuple(x.shape) in ((1,1,4,128),(1,32,4,128))):
            return old(x,eps,output_dtype)
        return run(f"l2/{n}",old,ac.l2norm_fwd,(x,eps,output_dtype),{})
    return call

def gating(old):
    extended=os.getenv("Q38_LONG_GATE")=="1"
    batch=int(os.environ["Q38_BATCH"])
    def call(A_log,a,b,dt_bias,beta=1.,threshold=20.):
        n=len(a)
        args=A_log,a,b,dt_bias,beta,threshold
        # Never replace the reference inside the decode fusion comparison.
        # Full-width pure decode uses the already validated fused path.
        if extended and kernel_arm() and not reference and not capturing and n != batch:
            if not (1 <= n <= 8064 and a.shape==b.shape==(n,12)
                    and A_log.numel()==dt_bias.numel()==12 and a.dtype==b.dtype==bf
                    and dt_bias.dtype in (bf,fp) and A_log.dtype in (bf,fp)
                    and beta==1 and threshold==20):
                raise ValueError(f"unverified long GDN input at {n}")
            if verify():
                counts[f"4/eager/ac/longgate/{n}"]+=1
            return run(f"longgate/{n}",old,ac.fused_gdn_gating_patch,args,{})
        if not decide("gate",n,n in (1,32) and a.shape==b.shape==(n,12)
                      and A_log.numel()==dt_bias.numel()==12 and a.dtype==b.dtype==bf
                      and a.is_contiguous() and b.is_contiguous() and beta==1 and threshold==20
                      and dt_bias.dtype in (bf,fp) and A_log.dtype in (bf,fp)):
            return old(*args)
        return run(f"gate/{n}",old,ac.fused_gdn_gating_patch,args,{})
    return call

def rms(old):
    def call(x,weight,bias,eps,z=None,out=None,group_size=None,norm_before_gate=True,is_rms_norm=False):
        args=x,weight,bias,eps,z,out,group_size,norm_before_gate,is_rms_norm
        n=len(x)//12
        if not decide("rms",n,0<n<=8064 and x.shape==(n*12,128) and z is not None
                      and z.shape==x.shape and x.dtype==weight.dtype==z.dtype==bf and bias is None
                      and is_rms_norm and norm_before_gate and group_size in (None,128)
                      and out is None and eps==1.e-6):
            return old(*args)
        return run(f"rms/{n}",old,ac.layer_norm_fwd_npu,args,{})
    return call

def state_ok(state,indices):
    return (1<=indices.numel()<=32 and state.dtype==fp and state[0].numel()==196608
            and state[0].is_contiguous() and not state.data_ptr()%32 and not state.stride(0)%8)

def gather(old):
    def call(state,indices,has_initial_state,*,output_dtype=None):
        n=indices.numel()
        args=state,indices,has_initial_state
        kw=dict(output_dtype=output_dtype)
        if not decide("gather",n,state_ok(state,indices) and output_dtype in (None,bf,fp)):
            return old(*args,**kw)
        return run(f"gather/{n}",old,st.gather_ssm_states,args,kw)
    return call

def scatter(old):
    def call(state,indices,source):
        n=indices.numel()
        args=state,indices,source
        if not decide("scatter",n,state_ok(state,indices) and source.dtype in (bf,fp)
                      and source[0].is_contiguous() and not source.data_ptr()%32
                      and not source.stride(0)*source.element_size()%32):
            return old(*args)
        if not verify():
            return st.scatter_ssm_states_(*args)
        ids=indices.to(torch.long)
        values=ids.tolist()
        assert len(set(values))==len(values) and 0<=min(values) and max(values)<len(state)
        before=state.index_select(0,ids)
        old(*args)
        want=state.index_select(0,ids)
        state.index_copy_(0,ids,before)
        st.scatter_ssm_states_(*args)
        compare(f"scatter/{n}",state.index_select(0,ids),want)
    return call

class Memcpy:
    """Compare native gathers of the real source and updated destinations.
    Never read the pointer values back to the host. Sizes are read only in validation.
    """
    def __init__(self,old):
        self.old=old
        self.slots=None

    def __getitem__(self,grid):
        def copy(src,dst,sizes,BLOCK_SIZE=8192):
            import mmap,struct
            n=int(grid[0])
            use=decide("memcpy",n,n>0 and sizes.dtype==torch.int32 and
                       src.dtype==dst.dtype and src.dtype in (torch.int64,torch.uint64)
                       and all(t.is_contiguous() and t.numel()>=n for t in (src,dst,sizes)))
            slot=control[0]
            if slot:
                if self.slots is None:
                    path=directory/f"copy-rank{src.device.index}.bin"
                    if not path.exists():
                        with path.open('xb') as f:f.write(bytes(256*32))
                    with path.open('r+b') as f:self.slots=mmap.mmap(f.fileno(),0)
                offset=slot*32+int(use)*16
                nc,nr=struct.unpack_from("<QQ",self.slots,offset)
                struct.pack_into("<QQ",self.slots,offset,nc+1,nr+n)
            if not use:
                return self.old[grid](src,dst,sizes,BLOCK_SIZE=BLOCK_SIZE)
            fn=ac.batch_memcpy_kernel[grid]
            if not verify():
                return fn(src,dst,sizes,BLOCK_SIZE=BLOCK_SIZE)
            lengths=sizes[:n].tolist()
            assert 0<sum(lengths)<=4096*1024**2 and min(lengths)>=0 and max(lengths)<=16*1024**2
            def snapshot(ptrs):
                chunks=[]
                first=0
                while first<n:
                    offsets=[0]
                    j=first
                    while j<n and offsets[-1]<32*1024**2:
                        offsets.append(offsets[-1]+((lengths[j]+31)//32)*32)
                        j+=1
                    storage=torch.full((offsets[-1]+32,),0xa7,dtype=torch.uint8,device=src.device)
                    targets=torch.tensor([storage.data_ptr()+k for k in offsets[:-1]],
                                         dtype=src.dtype,device='cpu').to(src.device)
                    self.old[(j-first,)](ptrs[first:j],targets,sizes[first:j],BLOCK_SIZE=BLOCK_SIZE)
                    chunks.append(storage.cpu())
                    first=j
                return chunks
            before=snapshot(src)
            fn(src,dst,sizes,BLOCK_SIZE=BLOCK_SIZE)
            after=snapshot(dst)
            assert len(before)==len(after) and all(torch.equal(x,y) for x,y in zip(before,after)), "copy mismatch"
            key=f"memcpy/{n}"
            checked[key]+=sum(lengths)
            by_arm[f"{arm()}/{key}"]+=sum(lengths)
            copy_meta.append(dict(slot=slot,mode=arm(),segments=n,bytes=sum(lengths),
                                  sizes=dict(Counter(lengths)),block=BLOCK_SIZE))
        return copy

def install(ctrl,folder):
    global control,directory,allowed,installed
    assert not installed
    control,directory=ctrl,folder
    allowed=frozenset(os.environ["Q38_SIX"].split(","))
    assert allowed and allowed<={"fused","rms","gather","scatter","memcpy"}
    for m,f,fn in [
        ("vllm_ascend.ops.gdn","l2norm_fwd",l2),
        ("vllm_ascend.device.device_op","fused_gdn_gating_patch",gating),
        ("vllm_ascend.patch.worker.patch_mamba_utils","batch_memcpy_kernel",Memcpy),
        ("vllm.v1.worker.mamba_utils","batch_memcpy_kernel",Memcpy),
        ("vllm_ascend.ops.gdn","gather_ssm_states",gather),
        ("vllm_ascend.ops.gdn","scatter_ssm_states_",scatter),
        ("vllm_ascend.ops.layernorm","layer_norm_fwd_npu",rms),
    ]:
        replace(m,f,fn)
    import fused_hook
    fused_hook.install()
    installed=True
