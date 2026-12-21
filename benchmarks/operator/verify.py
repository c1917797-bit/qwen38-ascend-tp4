#!/usr/bin/env python3
"""Replay the eight standalone reports without importing torch or accessing a device."""
import argparse
import json
from math import prod
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common.report import collect, prof, require
from common.runner import _digest


def audit(base):
    results = collect([base])["operators"]
    require(set(results) == set(prof.KERNELS), "expected eight complete operator reports")
    total = windows = 0
    for name, result in results.items():
        folder = ROOT / "operators" / name
        tests = [*folder.glob("reference/*.py"), ROOT / "common/op_cases.py"]
        require(_digest(ROOT, tests) == result["tests_sha256"], f"{name}: test inputs changed")
        cases = result["cases"]
        if name == "split_qkv_rmsnorm_mrope":
            require(set(prof.PREFILL) <= cases.keys(), "missing long QKV cases")
        count = sum("msprof" in row for row in cases.values())
        print(f"{name:<28} {len(cases)} cases, {count} msprof comparisons")
        total += len(cases)
        windows += count
    print(f"PASS  {len(results)} operators, {total} cases, 0 bit mismatches, {windows} msprof comparisons")


def verify_examples():
    examples = json.loads((ROOT / "evidence/examples.json").read_bytes())
    require(set(examples) == set(prof.KERNELS), "incomplete example run")
    for op, data in examples.items():
        outputs = data["outputs"]
        require(type(data["bit_mismatches"]) is int and data["bit_mismatches"] == 0,
                f"{op}: example mismatch")
        require(outputs and all(row["dtype"] in ("torch.bfloat16", "torch.float32", "torch.uint8")
                                and row["shape"] and all(type(n) is int and n > 0 for n in row["shape"])
                                for row in outputs), f"{op}: invalid example metadata")
        require(sum(prod(row["shape"]) for row in outputs) == data["elements"], f"{op}: wrong size")
    print(f"PASS  {len(examples)} example receipts, 0 bit mismatches")


def verify_files(base):
    index = (base / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    files = {f"{op}/{mode}.json" for op in prof.KERNELS for mode in ("accuracy", "benchmark", "profile")}
    for line in index:
        digest, key = line.split("  ", 1)
        require(key in files, f"unexpected or duplicate report {key}")
        files.remove(key)
        path = base / key
        require(path.resolve(strict=True) == path and sha256(path.read_bytes()).hexdigest() == digest,
                f"{key}: report changed")
    require(not files, f"missing report hashes {sorted(files)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, help="check a fresh full run instead of the shipped files")
    args = parser.parse_args()
    base = args.results or ROOT / "evidence/operators"
    if not args.results:
        verify_files(base)
        verify_examples()
    audit(base)
