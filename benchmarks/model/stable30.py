"""Validate stable30 rank counters on a fresh run or a pinned offline archive."""
from pathlib import Path
import sys,json,hashlib
from collections import Counter
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(p, *, artifact_root=None):
    if not __debug__:raise RuntimeError("Require enabled assertions")
    w=Path(artifact_root) if artifact_root is not None else Path(__file__).resolve().parents[1]
    a=read(p/"audit21.json")
    f=a["prototype"]["files"]
    e=a["prototype"]["configuration"]
    for key in ['gdn30.py', 'pipe_flow.py', 'bench/stable30.py', 'bench/receipt_stable30.py', 'stable30.sh', 'norm30/add5120.py', 'norm30/q38_pair30.cpp', 'norm30/q38_pair30.o', 'norm30/q38_pair30.so', 'norm30/add5120_bridge.cpp']:
        if artifact_root is not None and key.endswith((".o",".so")) and not (w/key).exists():continue
        assert f[key]==sha(w/key)
    mode=e["Q38_DETAIL"]
    assert mode in ("cache","decode","direct")
    assert f["cross_tp_fast.py"]==sha(w/("stable30/cross_tp_fast.py" if artifact_root is not None else "cross_tp_fast.py"))
    assert e["Q38_PARTS"] == "aligned"
    assert e["Q38_LOOKAHEAD"]=="both"
    assert e["Q38_SMALLTAIL"] in ("0","1") and e["Q38_WIDE"]=="1"
    assert f["tail24/exact.py"]==sha(w/"tail24/exact.py")
    if artifact_root is not None:
        assert f["bench/short28.py"]==sha(w/"bench/short28.py")
        assert f["bench/receipt_short28.py"]==sha(w/"bench/receipt_short28.py")
    assert f["n40/q38_add5120.o"]==f["norm23/q38_add5120.o"]
    assert f["n40/q38_add5120.so"]!=f["norm23/q38_add5120.so"]
    assert f["decode25.py"]==sha(w/"decode25.py")
    assert f["edgegraph28.py"]==sha(w/"edgegraph28.py")
    ec,eb={},{}
    for n,k in Counter(a["layout"]["steps"]).items():
        if a["batch"]==1:
            if n not in (128,512):continue
            layers=64
        elif n in (142,539):continue
        elif 1<=n<32:continue
        else:continue
        ec[f"4/edge30/captured/{n}"]=layers
        ec[f"4/edge30/checked/{n}"]=layers*k
        for role,width in [("input",6656),("out",5120),("down",5120)]:
            eb[f"edge30/{role}/{n}"]=layers*k*n*width*2
    dc,db={},{}
    if a["batch"]==1:
        k=a["layout"]["steps"].count(1)*16
        assert k==240
        dc={"4/decode25/captures":16,"4/decode25/checked":k}
        db={"decode25/inputs":k*20480,"decode25/pos":k*24,
            "decode25/proj":k*7168,"decode25/qkvg":k*7168}
    wide=Counter()
    pipeline=Counter()
    for n in a["layout"]["steps"]:
        if n<3072:
            assert n not in (1280,2560)
            continue
        if n==3584:parts=(1152,1280,1152)
        elif n>=6400:
            left,cap=(1408, 2816) if n>=7680 else (1280, 2560)
            size=(n-cap+127)//128*128
            parts=(left,size-left,n-size)
        else:
            assert n==4635
            parts=(2432,2203)
        for width,calls in [(i,64) for i in parts]+[(n-parts[-1],63),(parts[-1],63)]:
            if width in (5248,):pipeline[f"4/pair30/{width}"]+=calls
            elif width in (1280,2560):wide[f"4/cross/aiv40/{width}"]+=calls
    enabled=e["Q38_SMALLTAIL"]=="1" and a["batch"]==32
    tc,tb={},{}
    if enabled:
        tc["smalltail/captures"]=16*len({n for n in a["layout"]["steps"] if 1<=n<32})
        for n,k in Counter(a["layout"]["steps"]).items():
            if 1<=n<32:
                tc[f"smalltail/checked/{n}"]=16*k
                tb[f"smalltail/inputs/{n}"]=16*k*n*16384
                tb[f"smalltail/outputs/{n}"]=16*k*n*20480
    expected={}
    if mode!="cache":
        for n,k in Counter(a["layout"]["steps"]).items():
            if n==a["batch"]:expected[f"bind/{n}"]=16*k
            elif n<3072 and mode=="direct":
                expected[f"in/{n}"]=63*k
                expected[f"post/{n}"]=(48 if enabled and n<32 else 64)*k
    nc,nb={},{}
    if a["batch"]==32:
        for n,k in Counter(a["layout"]["steps"]).items():
            if 1<=n<32:
                nc[f"4/gdn30/captures/{n}"]=48
                nc[f"4/gdn30/checked/{n}"]=nc[f"4/gdn30/inputs/{n}"]=48*k
                nb[f"gdn30/result/{n}"]=48*k*n*5120*4
                nb[f"gdn30/ssm/{n}"]=48*k*n*196608*4
    for i,rank in enumerate(a["ranks"]):
        q=p/f"six{i}.json"
        assert sha(q)==rank["hook"]
        h=read(q)
        assert {k:v for k,v in h["counts"].items() if k.startswith("4/gdn30/")}==nc
        narrow_bytes={k:v for k,v in h["checked_bytes"].items() if k.startswith("gdn30/")}
        conv=set()
        for key in nb:
            if key.startswith("gdn30/result/"):
                token=int(key.split("/")[-1])
                nbytes=narrow_bytes.pop(f"gdn30/conv/{token}")
                units,rem=divmod(nbytes,48*a["layout"]["steps"].count(token)*token*2)
                assert units>0 and not rem
                conv.add(units)
        assert len(conv)==int(bool(nc)) and narrow_bytes==nb
        assert {k:v for k,v in h["counts"].items() if k.startswith("4/pair30/")}==dict(pipeline)
        assert h["counts"].get("4/pipe30/captures",0)==(64 if 512 in a["layout"]["steps"] else 0)
        assert {k:v for k,v in h["counts"].items() if k.startswith("4/edge30/")}==ec
        assert {k:v for k,v in h["checked_bytes"].items() if k.startswith("edge30/")}==eb
        assert {k:v for k,v in h["counts"].items() if k.startswith("4/decode25/")}==dc
        assert {k:v for k,v in h["checked_bytes"].items() if k.startswith("decode25/")}==db
        assert {k:v for k,v in h["counts"].items() if k.startswith("4/cross/aiv40/")}==dict(wide)
        assert {k:v for k,v in h["counts"].items() if k.startswith("smalltail/")}==tc
        assert {k:v for k,v in h["checked_bytes"].items() if k.startswith("smalltail/")}==tb
        ct={k[len("4/cross/direct/"):]:v for k,v in h["counts"].items() if k.startswith("4/cross/direct/")}
        assert ct==expected,(ct,expected)
        rounds=Counter()
        for name,calls in expected.items():
            n=int(name.split("/")[-1])
            rounds[f"4/cross/round/{3 if n<=512 else 2}/{n}"]+=calls
        assert {k:v for k,v in h["counts"].items() if k.startswith("4/cross/round/")}==dict(rounds)
        bt={k[len("direct/"):]:v for k,v in h["checked_bytes"].items() if k.startswith("direct/")}
        assert bt=={k:count*int(k.split("/")[-1])*5120*4 for k,count in expected.items()}
    print("verified direct",p.name,mode,sum(expected.values()))
if __name__=="__main__":
    for p in sys.argv[1:]:verify(Path(p))
