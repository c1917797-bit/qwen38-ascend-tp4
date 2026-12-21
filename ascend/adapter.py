"""Narrow, inference-only adapters for q38v17 direct Ascend C kernels."""
import os,importlib,math,struct,sys,torch
from pathlib import Path
from types import SimpleNamespace
from functools import lru_cache

W=Path(__file__).resolve().parents[1]
torch.ops.load_library(str(W/"q38v17.so"))
submit=torch.ops.q38v17.submit.default
BF=torch.bfloat16
F=torch.float32

def qkv(p,wq,wk,cache,pos):
    n=len(p)
    assert n in (1,32) and p.shape==(n,3584) and cache.ndim==2 and cache.shape[1]==64
    assert pos.dtype==torch.int64 and pos.shape==(3,n) and pos.stride(1)==1 and pos.stride(0) in (0,n)
    assert wq.numel()==wk.numel()==256
    assert all(v.dtype==BF and v.is_contiguous() for v in (p,wq,wk,cache))
    out=torch.empty_like(p).view(-1)
    q,k,v,g=[t.view(n,-1) for t in out.split((1536*n,256*n,256*n,1536*n))]
    submit([p,wq,wk,cache,pos,q,k,v,g],[n,len(cache),pos.stride(0)],0,7 if n==1 else 32)
    return q,k,v,g

def norm(x,w,z,eps):
    assert x.dtype==BF and x.shape[-1]==128 and x.is_contiguous()
    n=x.numel()//128
    y=torch.empty_like(x)
    gated=w is not None
    if gated:
        assert w.shape==(128,) and z.shape==x.shape and w.dtype==z.dtype==BF
        z=z.contiguous()
        w=w.contiguous()
        r=torch.empty(n,device=x.device,dtype=F)
    else:
        z=w=r=x
    word=struct.unpack("<I",struct.pack("<f",eps))[0]
    submit([x,z,w,y,r],[n,int(gated),word],1,min(32,(n+7)//8))
    return y,None,r

def l2_special(x,variant):
    assert x.dtype==BF and x.ndim==4 and x.shape[0]==1 and x.shape[2:]==(4,128)
    n=x.shape[1]
    assert n in (1,32) and variant in ("a","b")
    x=x.contiguous()
    y=torch.empty_like(x)
    submit([x,y],[n],5 if variant=="a" else 6,(1 if n==1 else 8) if variant=="a" else (4 if n==1 else 16))
    return y

def l2norm_fwd(x,eps=1e-6,output_dtype=None):
    assert output_dtype in (None,BF)
    if eps==1.e-6 and x.shape in ((1,1,4,128),(1,32,4,128)):
        key="Q38_L2_"+str(x.shape[1])
        variant=os.getenv(key,"tiled")
        if variant!="tiled":
            return l2_special(x,variant)
    return norm(x.contiguous(),None,None,eps)[0]

def layer_norm_fwd_npu(x,weight,bias,eps,z=None,out=None,group_size=None,norm_before_gate=True,is_rms_norm=False):
    assert is_rms_norm and norm_before_gate and group_size in (None,128) and bias is None and out is None and z is not None
    return norm(x.contiguous(),weight,z,eps)

def fused_gdn_gating_patch(A_log,a,b,dt_bias,beta=1.0,threshold=20.0):
    assert beta==1 and threshold==20 and len(a)>0
    n=len(a)
    assert a.dtype==b.dtype==BF and a.shape==b.shape==(n,12)
    assert A_log.numel()==dt_bias.numel()==12 and dt_bias.dtype in (BF,F)
    g=torch.empty((1,n,12),device=a.device,dtype=F)
    be=torch.empty((1,n,12),device=a.device,dtype=BF)
    submit([A_log.float().contiguous(),a.contiguous(),b.contiguous(),dt_bias.contiguous(),g,be],
           [n,int(dt_bias.dtype==F)],3,min(32,(n+3)//4))
    return g,be

def copy_state(src,dst,indices,flags,kind):
    size=src.element_size()
    width=src[0].numel()*size
    n=indices.numel()
    assert n>0 and width>0 and not width%32 and dst[0].numel()*size==width
    assert src[0].is_contiguous() and dst[0].is_contiguous() and src.dtype==dst.dtype
    assert all(t.stride(0)*size>=width and not (t.stride(0)*size)%32 and t.data_ptr()%32==0 for t in (src,dst))
    assert indices.dtype in (torch.int32,torch.int64)
    idx=indices.int().contiguous()
    if not kind:
        assert flags.dtype==torch.bool and flags.numel()==n and len(dst)==n
        f=flags.contiguous()
    else:
        assert len(src)==n
        f=idx
    submit([src,dst,idx,f],[width,n,src.stride(0)*size,dst.stride(0)*size,kind],2,min(n,32))

def gather_ssm_states(state,indices,has_initial_state,*,output_dtype=None):
    assert output_dtype in (None,state.dtype)
    y=torch.empty((indices.numel(),*state.shape[1:]),dtype=state.dtype,device=state.device)
    copy_state(state,y,indices,has_initial_state,0)
    return y

def scatter_ssm_states_(state,indices,source):
    copy_state(source,state,indices,None,1)

class Copy:
    def __init__(self, variant=None):
        self.variant=variant
    def __getitem__(self,grid):
        def invoke(src,dst,sizes,BLOCK_SIZE=8192):
            n=int(grid[0])
            assert n>0 and src.dtype==dst.dtype and src.dtype in (torch.uint64,torch.int64)
            assert all(t.is_contiguous() and t.numel()>=n for t in (src,dst,sizes))
            assert sizes.dtype==torch.int32
            variant=self.variant or os.getenv("Q38_COPY_LARGE" if n>32 else "Q38_COPY_SMALL","v17")
            if variant=="v17":
                submit([src,dst,sizes,sizes],[0,n,0,0,2],2,min(32,n))
            else:
                assert variant in ("a","b")
                submit([src,dst,sizes],[n],7 if variant=="a" else 8,min(32,n) if variant=="a" else 32)
        return invoke
batch_memcpy_kernel=Copy()

@lru_cache(None)
def pair(name):
    return importlib.import_module(name),sys.modules[__name__]
