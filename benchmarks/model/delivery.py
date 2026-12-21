#!/usr/bin/env python3
"""Publish paired times only, or recheck their arithmetic without model access."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/model"))
import check23

CASES = {"b4s": (4096, 1, 6), "b4b": (4096, 32, 4), "b8s": (8192, 1, 6), "b8b": (8192, 32, 4)}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(runtime):
    # Re-run the private verifier before projecting onto public fields.
    env = dict(os.environ, Q38_BUILD_ROOT=str(runtime.parent),
               Q38_REFERENCE_ROOT=str(ROOT / "evidence/reference"))
    proof = json.loads(subprocess.check_output(
        ["bash", "rebuild31-preflight/preflight.sh", "matrix"], cwd=runtime, env=env))
    require(proof["verified"] is True, "private verification failed")
    runs = {}
    for tag in CASES:
        path = runtime / "results" / tag
        run = check23.verify(path)
        doc = check23.decode((path / "audit21.json").read_bytes())
        pairs = run["comparisons"]["combined"]["pair_rows"]
        require(run["policy_sha256"] == proof["policy_sha256"] and run["guard"] == proof["guard"],
                "mixed build or preflight receipts")
        runs[tag] = dict(prompt=run["prompt_tokens"], batch=run["batch"], output=run["output_tokens"],
                         compared_tokens=run["compared_tokens"], token_mismatches=run["token_mismatches"],
                         qkv_bf16_elements=doc["qkv_verify_bf16_elements"],
                         audit_sha256=digest(path / "audit21.json"), timing_sha256=run["timing_sha256"],
                         pairs=[{k: row[k] for k in ("iteration", "baseline_ns", "trial_ns")} for row in pairs])
    return dict(schema="q38.tp4.pairs.v1", sources_sha256=digest(ROOT / "common/model.sha256"),
                guard=proof["guard"], policy_sha256=proof["policy_sha256"], runs=runs)


def audit(doc):
    require(doc["schema"] == "q38.tp4.pairs.v1" and set(doc["runs"]) == set(CASES), "incomplete matrix")
    require(doc["sources_sha256"] == digest(ROOT / "common/model.sha256"), "source list changed")
    hashes = [doc["guard"], doc["policy_sha256"]]
    all_pairs = []
    tokens = elements = 0
    for tag, (prompt, batch, count) in CASES.items():
        run = doc["runs"][tag]
        hashes.extend([run["audit_sha256"], run["timing_sha256"]])
        require((run["prompt"], run["batch"], run["output"]) == (prompt, batch, 16), tag + " shape")
        require(run["token_mismatches"] == 0 and run["compared_tokens"] == batch * 16 * (6 + count*4),
                tag + " token checks")
        require([p["iteration"] for p in run["pairs"]] == list(range(count)), tag + " rounds")
        pairs = [(p["baseline_ns"], p["trial_ns"]) for p in run["pairs"]]
        for a, b in pairs:
            require(type(a) is int and type(b) is int and min(a, b) > 0 and 10*a >= 13*b, tag + " pair")
        all_pairs += pairs
        tokens += run["compared_tokens"]
        elements += run["qkv_bf16_elements"]
        print(f"{prompt} BS{batch:<2}  {count} pairs  {stats(pairs)}")
    require(all(re.fullmatch("[0-9a-f]{64}", s) for s in hashes) and len(set(hashes)) == len(hashes),
            "invalid or repeated measurement identifiers")
    require(tokens == 23488 and elements == 93239967744, "incomplete numerical coverage")
    print(f"PASS  {len(all_pairs)} pairs  {stats(all_pairs)}  0/{tokens} token differences")


def stats(pairs):
    gain = sum(a for a, b in pairs)/sum(b for a, b in pairs) - 1
    floor = min(a/b - 1 for a, b in pairs)
    return f"pooled {gain:.3%}  min {floor:.3%}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-runtime", type=Path, help="fully verified private build runtime")
    parser.add_argument("--file", type=Path, default=ROOT / "evidence/delivery.json")
    args = parser.parse_args()
    if args.export_runtime:
        doc = export(args.export_runtime.resolve(strict=True))
        audit(doc)
        with args.file.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(doc, allow_nan=False, indent=2) + "\n")
    else:
        audit(check23.decode(args.file.read_bytes()))
