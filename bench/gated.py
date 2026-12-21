"""Validate strict A/B verification receipts and retain independent A/A failures."""
from pathlib import Path
import contextlib,io,json
from verify13 import probe_summary,workers,activation,config_summary
import qwen38_strict as ab
W=Path(__file__).resolve().parents[1]
def verified():
    assert __debug__
    with contextlib.redirect_stdout(io.StringIO()):
        probe=probe_summary(W/"results/probe14.json")
        ext=ab.load(W/"results/fixprof/summary.json")
        assert ext["fix_sha256"]==probe["bridge_sha256"] and ext["fix_mismatches"]==0 and ext["parity_elements"]==66497536
        d=W/"results/r14"
        a,b,x=[ab.load(d/(n+".json")) for n in ("verifyA","verifyB","perfA")]
        guard=ab.gate(a,b)
        assert len(workers(d,"verifyA"))==4
        audit=activation(d,"verify",workers(d,"verifyB"))
        assert len(workers(d,"perfA"))==4
        ab.validate(x,"A","perf")
        assert ab.identity(x)==ab.identity(a) and guard==x["verification_sha256"]
        refs={(r["batch"],r["iteration"]<0):r for r in a["samples"]}
        aa=[]
        for r in x["samples"]:
            y=refs[r["batch"],r["iteration"]<0]
            assert y["prompt_token_ids"]==r["prompt_token_ids"]
            counts=[sum(a!=b for a,b in zip(u,v)) for u,v in zip(y["output_token_ids"],r["output_token_ids"])]
            aa.append(dict(batch=r["batch"],iteration=r["iteration"],requests=sum(i>0 for i in counts),mismatches=sum(counts)))
        return dict(probe=probe,configuration=config_summary(a),verification_sha256=guard,activation=audit,
                    verify_output_ids_per_arm=sum(len(t) for r in a["samples"] for t in r["output_token_ids"]),
                    verify_equal=True,independent_native_repeat=aa)
if __name__=="__main__":print(json.dumps(verified(),allow_nan=False))
