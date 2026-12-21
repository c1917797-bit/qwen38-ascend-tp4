"""Private v0.30.0 Qwen3.8 27B TP4 dispatch. No implicit fallbacks."""
import json, os, hashlib
from pathlib import Path
import torch

W=Path(__file__).resolve().parent
_loaded=None
_MODE=os.environ.get('Q38_MODE')
_seen=set()
_count=0

def fused(qkv,q_weight,k_weight,cos_sin):
    global _loaded
    if _loaded is None:
        torch.ops.load_library(str(W/"q38fix.so"))
        _loaded=torch.ops.q38fix.fused.default
    return _loaded(qkv.contiguous(),q_weight.contiguous(),k_weight.contiguous(),cos_sin.contiguous())

def reference(p,wq,wk,cs):
    t=len(p)
    p,wq,wk,cs=[v.detach().cpu().float() for v in (p,wq,wk,cs)]
    q,g=p[:,:3072].reshape(t,6,2,256).unbind(2)
    k=p[:,3072:3328].reshape(t,1,256)
    v=p[:,3328:]
    j=torch.arange(32,device="cpu")
    co=cs[j%3,:,j].T.unsqueeze(1)
    si=cs[j%3,:,32+j].T.unsqueeze(1)
    def norm(a,w):
        x=a*(1/torch.sqrt(torch.mean(a.square(),-1,keepdim=True)+1e-6))*w
        u,v=x[...,:32],x[...,32:64]
        return torch.cat((u*co-v*si,v*co+u*si,x[...,64:]),-1).flatten(1)
    return norm(q,wq),norm(k,wk),v,g.flatten(1)

def compare(candidate,native,ref=None):
    if len(candidate)!=4 or len(native)!=4: raise ValueError("output count")
    result={}
    for i,name in enumerate(("Q","K","V","Gate")):
        # Compare *every* output byte on device. Retain the independent
        # CPU FP32 reference on the first observation of each shape.
        if ref is None:
            x,y=candidate[i].detach().contiguous(),native[i].detach().contiguous()
            assert x.shape==y.shape and x.dtype==y.dtype==torch.bfloat16
            assert torch.equal(x.view(torch.uint8),y.view(torch.uint8)),name
            assert torch.isfinite(x).all().item(),name
            result[name]=dict(elements=x.numel(),bit_mismatches=0)
            continue
        x,y=candidate[i].detach().cpu().contiguous(),native[i].detach().cpu().contiguous()
        if x.shape!=y.shape or x.dtype!=torch.bfloat16 or y.dtype!=x.dtype:
            raise ValueError(f"{name} metadata {x.shape} {y.shape} {x.dtype} {y.dtype}")
        if not (x.isfinite().all() and y.isfinite().all()): raise ValueError("nonfinite "+name)
        xb,yb=x.view(torch.int16),y.view(torch.int16)
        mask=xb!=yb
        record=dict(elements=x.numel(),bit_mismatches=int(mask.sum()))
        if record["bit_mismatches"]:
            index=tuple(int(j) for j in torch.nonzero(mask)[0])
            record.update(first=list(index),candidate_bits=int(xb[index])&65535,native_bits=int(yb[index])&65535,
                          abs_diff=float((x.float()-y.float()).abs().max()))
        if ref is not None:
            if i>=2 and not torch.equal(xb,ref[i].bfloat16().contiguous().view(torch.int16)):
                raise RuntimeError(name+" changed from input")
            record.update(nearest_bf16_error=float((ref[i].bfloat16().float()-ref[i]).abs().max()),
                          candidate_fp32_error=float((x.float()-ref[i]).abs().max()),
                          native_fp32_error=float((y.float()-ref[i]).abs().max()))
        result[name]=record
    return result

def dispatch(_replayed=None,**kw):
    global _count
    x=kw["qkv"]
    if (kw["num_q_heads"],kw["num_kv_heads"],kw["head_size"],kw["rope_dim"],
        tuple(kw["mrope_section"]),kw["is_interleaved"],kw["has_gate"])!=(6,1,256,64,(11,11,10),True,True) or abs(kw["eps"]-1e-6)>1e-12 or any(kw.get(k) is not None for k in ("q_bias","k_bias")):
        raise RuntimeError("unsupported Q38 geometry")
    inputs=(x,kw["q_weight"],kw["k_weight"],kw["cos_sin"])
    out=fused(*inputs) if _replayed is None else _replayed
    _count+=1
    m=_MODE
    t=x.shape[0]
    new=t not in _seen
    if m=="validate" or new:
        record=dict(device=x.device.index,pid=os.getpid(),mode=m,tokens=t,call=_count)
        failed=False
        if m=="validate":
            native=torch.ops.vllm.triton_split_qkv_rmsnorm_mrope(**kw)
            d=compare(out,native,reference(*inputs) if new else None)
            failed=any(r["bit_mismatches"] for r in d.values())
            record["outputs"]=d
            if new and not failed and os.getenv("Q38_REPLAY")=="1":
                from instrument.live import record_live
                record_live(kw,inputs,fused,compare,W)
        if m=="validate" or new or failed or _count%128==0:
            with open(Path(os.environ["Q38_AUDIT"])/f"{os.getpid()}.jsonl","a") as f:
                print(json.dumps(record,allow_nan=False),file=f)
        _seen.add(t)
        if failed: raise RuntimeError("Q38 BF16 comparison failed "+str(record))
    return out

