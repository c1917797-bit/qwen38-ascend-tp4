"""Reproduce the original and extended QKV precision probes on a fresh bridge."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bench"), str(ROOT)]
import verify13

CASES = (1, 2, 7, 31, 32, 63, 64, 65, 128, 512, 4096, 8064)
EXTENDED = CASES[:-2] + (3969,) + CASES[-2:]
TOTALS = {"probe14": 46_824_960, "fixprof": 66_497_536}
NATIVE = "ba3c7e740c3a2a9c8850733d3be77fefac79bc3ed02a45b4be076b58d6f7632d"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def destination(mode):
    return ROOT / "results" / {"probe14": "probe14.json", "fixprof": "fixprof/summary.json"}[mode]


def cases(mode):
    for n in CASES if mode == "probe14" else EXTENDED:
        count = 1 if mode == "probe14" else (65 if n == 1 else 10 if n in (32, 128) else 1)
        for i in range(count):
            yield n, i, "random" if i else "base"
    if mode == "fixprof":
        for i in range(16):
            yield 1, i, "signed_zero"


def verify(mode):
    path = destination(mode)
    if mode == "probe14":
        verify13.probe_summary(path)
    doc = json.loads(path.read_bytes())
    require(doc["mode"] == mode and doc["passed"] is True and doc["bit_mismatches"] == 0, "probe failed")
    require(doc["bridge_sha256"] == sha(ROOT / "q38fix.so") and doc["native_sha256"] == NATIVE,
            "bridge or reference drift")
    require(doc["driver_sha256"] == sha(Path(__file__)) and doc["dispatch_sha256"] == sha(ROOT / "q38fastdispatch.py")
            and doc["artifacts_sha256"] == sha(ROOT.parent / "artifacts.sha256"), "probe identity")
    rows = doc["rows"]
    require([(r["tokens"], r["iteration"], r["kind"]) for r in rows] == list(cases(mode)), "probe coverage")
    total = sum(verify13.checked_outputs(row) for row in rows)
    require(total == doc["parity_elements"] == TOTALS[mode], "probe size")
    if mode == "fixprof":
        require(doc["fix_mismatches"] == 0 and doc["fix_sha256"] == doc["bridge_sha256"], "extended probe")
    for row in rows:
        for name, result in row["outputs"].items():
            native = result["native_fp32_error"]
            require(math.isfinite(native) and native == result["candidate_fp32_error"]
                    and 0 <= result["nearest_bf16_error"] <= native, "FP32 reference")
            if name in ("V", "Gate"):
                require(native == 0, "passthrough mismatch")
    return {"mode": mode, "cases": len(rows), "elements": total, "bit_mismatches": 0,
            "bridge_sha256": doc["bridge_sha256"], "sha256": sha(path)}


def inputs(torch, n, i, kind):
    if kind == "signed_zero":
        a, b, c, s = [-1.0 if i & (1 << k) else 1.0 for k in range(4)]
        q = torch.zeros((1, 3584))
        q.view(-1, 256)[:, :32] = a*0.0
        q.view(-1, 256)[:, 32:64] = b*0.0
        f = torch.ones((3, 1, 64))
        f[:, :, :32] *= c
        f[:, :, 32:] *= s
        values = (q, torch.ones(256), torch.ones(256), f)
    elif kind == "random":
        q, w, k, c = (torch.randn(shape, device="cpu") for shape in ((n, 3584), (256,), (256,), (3, n, 64)))
        q *= (1e-4, .25, 1.0, 12.0)[i % 4]
        if i % 7 == 0:
            q[:, ::2], q[:, 1::2] = -0.0, 0.0
        if i % 14 == 0:
            c[:, :, ::2] = -0.0
        values = (q, w, k, c)
    else:
        gen = torch.Generator().manual_seed(920000+n)
        def rand(*shape):
            return torch.randn(*shape, generator=gen)
        p = rand(n, 3584)
        p[:min(n, 6)] *= torch.tensor([1, .0001, .1, 2, 4, .5])[:n, None]
        wq, wk = 1+rand(256)*.18, 1+rand(256)*.18
        angles = rand(3, n, 32)*7
        angles[1:, ::2] = angles[0:1, ::2].clone()
        values = (p, wq, wk, torch.cat([angles.cos(), angles.sin()], -1))
    return tuple(t.bfloat16() for t in values)


def run(mode):
    require(os.environ.get("Q38_ENABLE") == "1" and os.environ.get("Q38_MODE") == "probe", "use probes.sh")
    path = destination(mode)
    require(not path.exists(), "fresh probe required")
    import torch
    import torch_npu
    from q38fastdispatch import W, compare, fused, reference
    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
    from vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope import triton_split_qkv_rmsnorm_mrope
    native_module = sys.modules["vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope"]
    require(sha(Path(native_module.__file__)) == NATIVE and W == ROOT, "unexpected native or dispatch source")
    torch.npu.set_device(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    init_device_properties_triton()
    torch.set_num_threads(3)
    torch.manual_seed(138)
    device = torch.npu.get_device_name(0)
    print("QKV precision", mode, device, flush=True)
    bridge = ROOT / "q38fix.so"
    bridge_sha = sha(bridge)
    rows = []
    with torch.inference_mode():
        for n, i, kind in cases(mode):
            cpu = inputs(torch, n, i, kind)
            x = tuple(t.npu() for t in cpu)
            native = torch.ops.vllm.triton_split_qkv_rmsnorm_mrope(*x, 6, 1, 256, 1e-6,
                                                                 [11, 11, 10], True, 64, None, None, True)
            torch.npu.synchronize()
            candidate = fused(*x)
            torch.npu.synchronize()
            outputs = compare(candidate, native, reference(*cpu))
            row = dict(tokens=n, iteration=i, kind=kind, outputs=outputs)
            print(json.dumps(row, allow_nan=False), flush=True)
            verify13.checked_outputs(row)
            rows.append(row)
    total = sum(verify13.checked_outputs(r) for r in rows)
    require(total == TOTALS[mode], "unexpected case total")
    mapped = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()}
    require(str(bridge) in mapped and sha(bridge) == bridge_sha, "bridge mapping changed")
    diff = sum(v["bit_mismatches"] for row in rows for v in row["outputs"].values())
    result = dict(mode=mode, device=device, rows=rows, passed=diff == 0, parity_elements=total,
                  bit_mismatches=diff, bridge_sha256=bridge_sha, native_sha256=NATIVE,
                  artifacts_sha256=sha(ROOT.parent / "artifacts.sha256"),
                  driver_sha256=sha(Path(__file__)), dispatch_sha256=sha(ROOT / "q38fastdispatch.py"))
    if mode == "fixprof":
        result.update(fix_sha256=bridge_sha, fix_mismatches=diff)
    path.parent.mkdir(exist_ok=True)
    with path.open("x", encoding="utf-8") as out:
        json.dump(result, out, allow_nan=False)


if __name__ == "__main__":
    require(__debug__, "run without -O")
    selected, = sys.argv[1:]
    if selected.startswith("check-"):
        print(json.dumps(verify(selected[6:]), allow_nan=False))
    else:
        run(selected)
