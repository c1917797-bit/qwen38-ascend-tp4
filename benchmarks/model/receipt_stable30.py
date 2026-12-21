"""Seal a fresh build and compare it with the original benchmark contract."""
import os,sys,json,hashlib,struct
from collections import Counter
from pathlib import Path
w=Path(__file__).resolve().parents[1]
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def get(f):return json.loads(f.read_bytes())
def ident():
    files=["six_dispatch.py","six_gdn.py","six_hooks.py","downstream.py","head_hook.py","tp_pipeline.py",
           "prefix_ac.py","fused_hook.py","q38fastdispatch.py","env_six/sitecustomize.py",
           "q38bind.so","q38v17.so","q38fix.so","execute-fast.py","bench/qwen38_strict.py",
           "bench/four22.py","profile_step.py","run_six.sh"]
    if os.getenv("Q38_TP_IMPL")=="cross":files.append("cross_tp.py")
    if os.getenv("Q38_TP_FAST","off")!="off":files.append("cross_tp_fast.py")
    files+=["v21tri.py","stage_norm/add5120.py","bench/quadreceipt22.py","bench/check22.py"]
    if os.getenv("Q38_POST","off").isdigit():
        files+=["stage_norm/"+s for s in ("q38_add5120.cpp","q38_add5120.o","q38_add5120.so","add5120_bridge.cpp")]
    files+=sorted(str(p.relative_to(w)) for pat in ("obj/*.o","ascend/*adapter.py") for p in w.glob(pat))
    files+=["bench/check23.py","bench/receipt23.py","ahead23.py","history/cross_tp_fast.py","history/cross_tp.py"]
    if os.environ["Q38_NORM23"]=="two":
        files+=["norm23/"+p for p in ["add5120.py","q38_add5120.cpp","q38_add5120.o","q38_add5120.so","add5120_bridge.cpp"]]
    files+=["tail24/exact.py","bench/gated.py","bench/verify13.py","bench/parity.py","edgegraph28.py","decode25.py"]
    files+=["n40/"+p for p in ["add5120.py","q38_add5120.cpp","q38_add5120.o","q38_add5120.so","add5120_bridge.cpp"]]
    files+=['gdn30.py', 'pipe_flow.py', 'bench/stable30.py', 'bench/receipt_stable30.py', 'stable30.sh', 'norm30/add5120.py', 'norm30/q38_pair30.cpp', 'norm30/q38_pair30.o', 'norm30/q38_pair30.so', 'norm30/add5120_bridge.cpp']
    # Whitelist the benchmark switches. Never serialize host paths or secrets.
    fields = ("BATCH BIND COPY_LARGE COPY_SMALL DETAIL EDGES HEADNORM L2_1 L2_32 "
              "LONG_GATE LONG_OUTPUT LONG_PROMPT LONG_REPEATS LOOKAHEAD NORM23 PARTS "
              "POST PRIOR PROFILE_STEP SIX SMALLTAIL TAIL TP_CHUNK TP_FAST TP_IMPL "
              "TP_MIN TP_PROJ WIDE").split()
    env={"Q38_"+k:os.environ["Q38_"+k] for k in fields}
    return dict(files={f:sha(w/f) for f in files},configuration=env)
def audit(tag):
    assert __debug__
    d=w/"results"/tag
    seal=w/'logs'/(tag+".identity")
    cfg=get(seal);assert cfg==ident()
    e=cfg['configuration']
    profile=e['Q38_PROFILE_STEP']=='1'
    doc=get(d/('capture.json' if profile else "completed.json"))
    bs=doc['batch']; prompt=doc['prompt_tokens']
    assert doc['workers']==4 and doc['input_equal'] and doc['output_equal'] and doc['token_mismatches']==0
    from check23 import verify
    prior=Path(os.environ["Q38_REFERENCE_ROOT"])/"results"/("b"+str(prompt//1024)+("s" if bs==1 else "b"))
    original=verify(prior)
    assert original["policy_sha256"]=="7bc5ce5c820bbf19225cf6910a7d3e9cd7cbdf418506c60900e57319c980afb3"
    assert original["reference"]==get(d/"reference_hashes.json")
    # A new bridge requires its own paired verification. A fresh pair has
    # a new guard even when the generation and scheduler are identical.
    from gated import verified
    assert doc["guard"]==verified()["verification_sha256"]
    previous=get(prior/"audit21.json")
    assert doc["layout"]==previous["layout"]
    assert e==previous["prototype"]["configuration"]
    # Rebuilt bridge paths and host wrappers differ. Freeze the actual
    # inference sources independently of those new binary signatures.
    for k,h in previous["prototype"]["files"].items():
        if k.endswith((".cpp",".py")) and not k.startswith("bench/") and k!="execute-fast.py":
            if k=="q38fastdispatch.py":
                # Git copy drops exactly one terminal empty line. Record the
                # actual checked-out hash above, check original bytes separately.
                assert sha(prior.parents[1]/k)==h,k
                assert (w/k).read_bytes()+b"\n"==(prior.parents[1]/k).read_bytes(),k
            else:
                assert cfg["files"][k]==h,k
    assert bs==int(e["Q38_BATCH"]) and prompt==int(e['Q38_LONG_PROMPT']) and doc['output_tokens']==16
    assert sha(d/'timing.jsonl')==doc['timing_sha256'] and not (d/'rejected.json').exists()
    rows=doc["rows"];assert rows==[json.loads(a) for a in (d/"timing.jsonl").read_bytes().splitlines()]
    steps=doc["layout"]["steps"]
    assert sum(steps)==bs*(prompt+15) and doc['qkv_verify_bf16_elements']==4*sum(steps)*16*3584
    assert [r["arm"] for r in rows[:5]]==[1,6,4,5,3]
    assert all(r["steps"]==steps and r['matched_ranks']==4 and not r['token_mismatches'] for r in rows)
    checks=[]
    active=doc["layout"]["full_gdn_steps"]
    for rank in range(4):
        h=get(d/f"six{rank}.json")
        c=h["counts"]; b=h['checked_bytes']
        assert all(type(v)==int and v>0 for v in b.values())
        from check23 import verify_projection
        verify_projection(c,b,steps,e["Q38_LOOKAHEAD"])
        heads={int(k.split('/')[-1]):v for k,v in c.items() if k.startswith("4/eager/ac/headnorm/")}
        assert sum(t*n for t,n in heads.items())==bs*prompt*48,("prefill coverage",rank,heads,bs*prompt*48)
        assert all(b["headnorm/"+str(t)]==n*t*5120 for t,n in heads.items())
        if e.get("Q38_LONG_GATE")=="1":
            want=Counter(steps)
            want[bs]-=active
            longcalls={int(k.split('/')[-1]):v for k,v in c.items() if k.startswith("4/eager/ac/longgate/")}
            assert longcalls=={n:q*48 for n,q in want.items() if q>0},(longcalls,want)
            assert all(b[f"longgate/{t}"]==n*t*72 for t,n in longcalls.items())
        impl=e["Q38_TP_IMPL"]
        if impl!="off":
            for t,n in Counter(steps).items():
                if t<int(e['Q38_TP_MIN']):continue
                for role in e['Q38_TP_PROJ'].split(','):
                    ck=f"4/eager/ac/tp_{impl}_{role}/{t}"
                    assert c.get(ck,0)==64*n,(ck,c.get(ck),64*n)
                    assert b[f"tp/{impl}/{role}/{t}"]==64*n*t*5120*2
                if impl=='cross':
                    assert c[f"4/cross/checkprior/{t}"]==64*n
                    for k in ("out","post","residual","down"):assert b[f"v21/{k}/{t}"]==64*n*t*5120*2
                    mode=e.get("Q38_POST","off")
                    if mode!="off":
                        assert c[f"4/cross/post5120_rows/{mode}/{t}"]==64*n*t
                        assert c[f"4/cross/post5120/{mode}/{t}"]==c[f"4/cross/chunks/{t}"]
                    for name in ('post','residual'):assert b[f"cross/{name}/{t}"]==64*n*t*5120*2
        if active:
            g=get(next(d.glob(f'gdn-rank{rank}-pid*.json')))
            assert g["checked"]==active*96 and g["mismatch"] is None and g["captures"]==96
            assert g['bind']['checked']==active*48 and not g['bind']['fallbacks']
            assert c[f"4/validate/ac/fused/{bs}"]==48*active
        tail=steps.count(bs)*16
        if e['Q38_TAIL']=="1" and tail:
            assert c['tail/checked']==tail and c['tail/captures']==16
            assert b['tail/inputs']==tail*bs*8192*2 and b['tail/outputs']==tail*bs*10240*2
        copy=d/f'copy-rank{rank}.bin'
        if copy.exists():
            slots=[]
            raw=copy.read_bytes()
            for row in rows:
                a,n,z,m=struct.unpack_from("<4Q",raw,row["slot"]*32)
                assert (a+n==0 if row['arm'] in (3,4,21,19) else z+m==0)
                slots.append(n+m)
            assert len(set(slots))==1 and sum(x['segments'] for x in h['copy_meta'])==slots[0]
            assert sum(x['bytes'] for x in h['copy_meta'])==sum(v for k,v in b.items() if k.startswith('memcpy/'))
        else:slots=[0]
        audit,=[f for f in (d/"verify.audit").glob("*.jsonl") if sha(f)==doc["qkv_audit_sha256"][str(rank)]]
        assert (d/"paired.env"/audit.stem).read_text()=="strict"
        checks.append(dict(rank=rank,worker=int(audit.stem),heads=heads,head_bytes=sum(t*n*5120 for t,n in heads.items()),
                         checked=sum(b.values()),copy_segments=slots[0],hook=sha(d/f'six{rank}.json')))
    assert len({r['worker'] for r in checks})==4
    assert len({r['checked'] for r in checks})==1
    result=dict(tag=tag,identity=sha(seal),prototype=cfg,reference=get(d/"reference_hashes.json"),ranks=checks,**doc)
    del result['rows']
    with (d/'audit21.json').open("x") as f:json.dump(result,f,allow_nan=False)
    print("GATE23",tag,bs,prompt,doc["compared_token_count"],active,checks[0]["heads"],{k:round(x["gain_pct"],5) for k,x in doc['arms'].items()},flush=True)
if __name__=="__main__":
    if not __debug__:raise SystemExit("Require enabled assertions")
    cmd,tag=sys.argv[1:]
    if tag not in ("b4s","b4b","b8s","b8b"):raise SystemExit("Unknown workload")
    if cmd=="seal":
        with (w/"logs"/(tag+".identity")).open("x") as f:json.dump(ident(),f,sort_keys=True)
    else:
        assert cmd=="audit"
        audit(tag)
