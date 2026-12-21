"""Re-check private precision receipts and separately qualify the fresh TP4 matrix."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import probe31
from probe31 import ROOT, require, sha
import gated
import qwen38_strict as ab
import verify13

RESULTS = ROOT / "results"
RUN = RESULTS / "r14"
STAGES = ("verifyA", "verifyB", "perfA")
CASES = {"b4s": (4096, 1, 6), "b4b": (4096, 32, 4), "b8s": (8192, 1, 6), "b8b": (8192, 32, 4)}
OLD_POLICY = "7bc5ce5c820bbf19225cf6910a7d3e9cd7cbdf418506c60900e57319c980afb3"


def identity():
    require(os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0", "in-process scheduler required")
    cfg = ab.config(SimpleNamespace(batches=[1, 32], prompt_tokens=128, output_tokens=32,
                                    gpu_memory_utilization=0.90))
    require(cfg["HCCL_DETERMINISTIC"] == "strict" and cfg["LCCL_DETERMINISTIC"] == "1", "determinism")
    files = ("execute-fast.py", "q38fastdispatch.py", "q38fix.so", "bench/qwen38_strict.py",
             "bench/gated.py", "bench/verify13.py", "bench/parity.py", "rebuild31-preflight/probes.sh",
             "rebuild31-preflight/probe31.py", "rebuild31-preflight/fastenv/sitecustomize.py",
             "rebuild31-preflight/preflight.sh", "rebuild31-preflight/verify31.py")
    probes = {}
    for mode in probe31.TOTALS:
        folder = RESULTS / (mode + ".probe31")
        require((folder / "passed").is_file(), f"missing successful {mode}")
        with contextlib.redirect_stdout(io.StringIO()):
            probes[mode] = probe31.verify(mode)
        probes[mode]["log"] = sha(folder / "run.log")
    return dict(configuration=cfg, scheduler="0", files={k: sha(ROOT / k) for k in files}, probes=probes,
                artifacts=sha(ROOT.parent / "artifacts.sha256"),
                wrapper=sha(Path(os.environ["Q38_RUNTIME"]) / "exact-image-python"))


def stage_files(stage):
    files = [RUN / f"{stage}.json", RUN / f"{stage}.log"]
    files.extend((RUN / (stage+".env")).iterdir())
    if stage == "verifyB":
        files.extend((RUN / "verify.audit").iterdir())
    return {f.relative_to(RUN).as_posix(): sha(f) for f in files}


def attention_coverage(rows):
    """Audit every layer, keeping engine startup separate from the four requests."""
    require([r["call"] for r in rows] == list(range(1, len(rows)+1)), "missing validation call")
    require(len(rows) % 16 == 0, "partial attention pass")
    widths = []
    for pos in range(0, len(rows), 16):
        n = rows[pos]["tokens"]
        require(type(n) is int and 0 < n <= 8064 and all(r["tokens"] == n for r in rows[pos:pos+16]),
                "inconsistent attention layer widths")
        widths.append(n)
    # Each BS1/BS32 generation consumes 128 prompt + 31 decode tokens per
    # sequence, once for warmup and once for verification. A scheduler may
    # split a batch into several forwards. Do not count the 8064-row engine
    # memory probe as a generation or discard its per-call bitwise results.
    cursor = len(widths)
    requests = []
    for bs in (32, 32, 1, 1):
        end, left = cursor, bs*(128+32-1)
        while cursor and left > 0:
            cursor -= 1
            left -= widths[cursor]
        require(left == 0 and end-cursor >= 32, "incomplete generation coverage")
        requests.append(widths[cursor:end])
    startup = widths[:cursor]
    require(all(n == 8064 for n in startup), "unexpected engine startup shape")
    return dict(startup=startup, generations=requests[::-1])


def validate(stage, session):
    ids = verify13.workers(RUN, stage)
    doc = ab.load(RUN / (stage+".json"))
    require(doc["configuration"] == session["configuration"], "configuration drift")
    require(doc["runtime"] == {"vllm": "0.30.0", "vllm_ascend": "0.30.0"}, "runtime drift")
    ab.validate(doc, stage[-1], stage[:-1])
    verify13.config_summary(doc)
    attention = None
    if stage == "verifyB":
        ab.gate(ab.load(RUN / "verifyA.json"), doc)
        with contextlib.redirect_stdout(io.StringIO()):
            verify13.activation(RUN, "verify", ids)
        for pid in ids:
            require((RUN / "verifyB.env" / ("bridge-"+pid)).read_text() == session["files"]["q38fix.so"],
                    "worker bridge identity")
            rows = [json.loads(line) for line in (RUN / "verify.audit" / (pid+".jsonl")).read_bytes().splitlines()]
            coverage = attention_coverage(rows)
            require(attention is None or attention == coverage, "TP4 attention coverage differs")
            attention = coverage
    if stage == "perfA":
        a = ab.load(RUN / "verifyA.json")
        guard = ab.gate(a, ab.load(RUN / "verifyB.json"))
        require(doc["repeats"] == 3 and doc["verification_sha256"] == guard, "independent native receipt")
        ab.match(a, doc)
    return dict(session=sha(RUN / "session31.json"), stage=stage, files=stage_files(stage), attention=attention)


def verify_stages(count, session):
    require(ab.load(RUN / "session31.json") == session, "preflight identity changed")
    for stage in STAGES[:count]:
        marker = RUN / (stage + ".passed.json")
        require(ab.load(marker) == validate(stage, session), f"{stage} receipt changed")


def verify_fresh():
    verify_stages(3, identity())
    verified = gated.verified()
    require(verified["verify_equal"] and all(r["mismatches"] == 0 for r in verified["independent_native_repeat"]),
            "independent native repeat mismatch")
    return verified


def matrix(guard):
    import check23
    import stable30
    baseline = Path(os.environ["Q38_REFERENCE_ROOT"]).resolve(strict=True)
    report = check23.evaluate([RESULTS / tag for tag in CASES])
    require(report["verified"] and report["common_guard"] and report["common_policy"] and report["complete_matrix"],
            "incomplete or inconsistent TP4 matrix")
    gains, tokens = [], 0
    for run in report["runs"]:
        tag = run["run"]
        prompt, bs, repeat = CASES[tag]
        path = RESULTS / tag
        doc = ab.load(path / "audit21.json")
        require((run["prompt_tokens"], run["batch"], doc["repeats"]) == (prompt, bs, repeat), "workload")
        require(run["guard"] == guard and not run["token_mismatches"], "wrong preflight or token mismatch")
        previous = check23.verify(baseline / "results" / tag)
        require(previous["policy_sha256"] == OLD_POLICY and previous["reference"] == run["reference"],
                f"{tag} historical native reference")
        old = ab.load(baseline / "results" / tag / "audit21.json")
        require(doc["layout"] == old["layout"] and doc["runtime"] == old["runtime"]
                and doc["prototype"]["configuration"] == old["prototype"]["configuration"], "contract drift")
        for name, digest in doc["prototype"]["files"].items():
            source = (ROOT / name).resolve(strict=True)
            require(ROOT in source.parents and sha(source) == digest, f"source or object drift {name}")
        with contextlib.redirect_stdout(io.StringIO()):
            stable30.verify(path)
        pairs = run["comparisons"]["combined"]["pair_rows"]
        require([p["iteration"] for p in pairs] == list(range(repeat)), f"{tag} missing pair")
        for pair in pairs:
            a, b = pair["baseline_ns"], pair["trial_ns"]
            require(10*a >= 13*b, f"{tag} iteration {pair['iteration']} below 30 percent")
            gains.append(100*(a-b)/b)
        tokens += run["compared_tokens"]
    require(report["all_workloads_at_target"] and len(gains) == 20 and tokens == 23488, "matrix qualification")
    return dict(policy_sha256=report["runs"][0]["policy_sha256"], guard=guard, pairs=len(gains),
                pooled_gain_pct=report["pooled_gain_pct"], floor_pct=min(gains), compared_tokens=tokens,
                token_mismatches=0, verified=True)


def main(args):
    require(__debug__, "run without -O")
    if args in (["check"], ["matrix"]):
        proof = verify_fresh()
        if args == ["matrix"]:
            proof = matrix(proof["verification_sha256"])
        print(json.dumps(proof, allow_nan=False))
        return
    action, stage = args
    index = STAGES.index(stage)
    session = identity()
    if action == "before" and stage == "verifyA":
        RUN.mkdir()
        ab.save(RUN / "session31.json", session)
    verify_stages(index, session)
    if action == "before":
        require(not any(RUN.glob(stage + ".*")), "stage already started, preserve failed attempts")
    else:
        require(action == "after", "unknown action")
        result = validate(stage, session)
        if stage == "perfA":
            gated.verified()
        ab.save(RUN / (stage+".passed.json"), result)
    print(action, stage, "checks passed")


if __name__ == "__main__":
    main(sys.argv[1:])
