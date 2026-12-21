"""Fuse Q/K row L2 normalization in the native 910B4 FLA BNSD input layout."""
from pathlib import Path
import hashlib, inspect, textwrap
import torch
import six_hooks as checks
from ascend.adapter import norm

def pack(q,k,v,l2):
    n=q.size(1)
    def reference():
        return tuple(x.transpose(1,2).contiguous() for x in
                     (l2(q.contiguous()).contiguous(),l2(k.contiguous()).contiguous(),v.contiguous()))
    if not checks.kernel_arm() or not 1 <= n <= 8064:
        return reference()
    # FLA 0.30 expects dense BNSD. Skip both format conversions on a
    # contiguous convolution result. Mixed batches can have a padded stride.
    for value,heads in ((q,4),(k,4),(v,12)):
        if value.dtype!=torch.bfloat16 or value.shape!=(1,n,heads,128) or value.device!=q.device:
            raise RuntimeError(f"unverified convolution layout {tuple(value.shape)} {value.stride()}")
    qh,kh,vh=(x.transpose(1,2) for x in (q,k,v))
    shared=(qh.is_contiguous() and kh.is_contiguous() and
            q.untyped_storage().data_ptr()==k.untyped_storage().data_ptr() and
            k.data_ptr()==q.data_ptr()+q.numel()*2)
    if shared:
        src=q.as_strided((1,8,n,128),(8*n*128,n*128,128,1),q.storage_offset())
    else:
        src=torch.cat((qh,kh),dim=1).contiguous()
    qx,kx=norm(src,None,None,1e-6)[0].split(4,dim=1)
    vx=vh.contiguous()
    got=qx,kx,vx
    if checks.arm()==4:
        want=reference()
        checks.compare(f"headnorm/{n}",got,want)
        checks.counts[f"4/eager/ac/headnorm/{n}"]+=1
        checks.counts[f"4/layout/bnsd/{n}/{int(shared)}/{int(vx.data_ptr()==v.data_ptr())}"]+=1
        if checks.reference: return want
    return got

def install():
    from vllm_ascend.ops.gdn import DeviceOperator as cls
    native=cls.fla_gdn_prefill
    path=Path(inspect.getsourcefile(native))
    assert hashlib.sha256(path.read_bytes()).hexdigest()=="f4392f346816c85f138d7e033a924c6b628ae684cd4fcd7a6d8818518351b5c9"
    code=textwrap.dedent(inspect.getsource(native))
    assert code.startswith("@staticmethod") and "A2/A3 Phase6" in code
    code=code[code.index("def fla_gdn_prefill("):]
    first=code.index("    q = l2norm_fwd(")
    end=code.index("    cu_seqlens = ",first)
    assert code[first:end].count(".transpose(1, 2).contiguous()")==3
    ctx=dict(native.__globals__,_pack20=pack)
    code=code[:first]+"""    q,k,v=_pack20(q,k,v,l2norm_fwd)
    g = g.to(torch.float32).contiguous()
    beta = beta.to(v.dtype).contiguous()
    initial_state = initial_state.contiguous()

"""+code[end:]
    exec(compile("from __future__ import annotations\n"+code,"<q38-fla20>","exec"),ctx)
    specialized=ctx["fla_gdn_prefill"]
    def apply(*args,**kwargs):
        return (specialized if checks.kernel_arm() else native)(*args,**kwargs)
    cls.fla_gdn_prefill=staticmethod(apply)
