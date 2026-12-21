"""Private campaign checks outside the benchmark hot path."""
from pathlib import Path
import json,sys,hashlib
W=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check_probe(name):
    data=json.loads(Path(name).read_text())
    assert data["passed"] and data["bit_mismatches"]==0
    assert data["bridge_sha256"]==sha(W/"q38fix.so")
    assert [r["tokens"] for r in data["rows"]]==[1,2,7,31,32,63,64,65,128,512,4096,8064]
    for r in data["rows"]:
        assert set(r["outputs"])=={"Q","K","V","Gate"}
        for k,o in r["outputs"].items():
            assert o["bit_mismatches"]==0
            assert o["elements"]==r["tokens"]*(1536 if k in ("Q","Gate") else 256)
            if k in ("V","Gate"):
                assert o["native_fp32_error"]==o["candidate_fp32_error"]==0
    print("operator bitwise parity",sha(name))
def audit(folder):
    folder=Path(folder)
    verify=folder.name=="verify.audit"
    files=list(folder.glob("*.jsonl"))
    assert len(files)==4,files
    seen={}
    for path in files:
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        dev=rows[0]["device"]
        assert dev not in seen
        seen[dev]=sorted({r["tokens"] for r in rows})
        assert any(t<=64 for t in seen[dev]) and any(t>=128 for t in seen[dev]),seen
        for r in rows:
            assert r["device"]==dev and str(r["pid"])==path.stem
            assert r["mode"]==("validate" if verify else "candidate")
            if verify:
                assert set(r["outputs"])=={"Q","K","V","Gate"}
                assert all(x["bit_mismatches"]==0 for x in r["outputs"].values())
    assert set(seen)=={0,1,2,3},seen
    print("activation",seen)
if __name__=="__main__":
    if not __debug__: raise RuntimeError("evidence checks require assertions")
    check_probe(sys.argv[1])
    for folder in sys.argv[2:]:audit(folder)
