#!/usr/bin/env python3
"""Verify the shipped TP4 receipts using only the Python standard library."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("tp4_check", ROOT / "benchmarks/model/check23.py")
check = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check)
CASES = {"b4s": (4096, 1, 6), "b4b": (4096, 32, 4), "b8s": (8192, 1, 6), "b8b": (8192, 32, 4)}
INDEX = {
    "reference": "25fe013f6eeb8a3c2eb756765b230760c67b066b5c2d5886cc59dc682d428358",
    "rebuild": "e6f063880468e244ec4b70e9ee50bf4341a04434923a4e4b311af3a4675c8afb",
}
ORIGINAL = "7bc5ce5c820bbf19225cf6910a7d3e9cd7cbdf418506c60900e57319c980afb3"
REBUILT = "2bfe13ce1a88d4f40fa39bed67bde91aa55bcdbfa4fc467ecff368982e105fc8"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_index(name):
    folder = ROOT / "evidence" / name
    listing = folder / "SHA256SUMS"
    require(sha(listing) == INDEX[name], f"unexpected {name} index")
    for line in listing.read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        path = folder / relative
        require(path.resolve(strict=True) == path and folder in path.parents, relative)
        require(sha(path) == digest, f"changed {name}/{relative}")
    return folder


def audit():
    layout = json.loads((ROOT / 'common/layout.json').read_bytes())
    reference = validate_index("reference")
    current = validate_index("rebuild")
    summary = check.decode((current / "verification.json").read_bytes())
    report = check.evaluate([current / "results" / tag for tag in CASES])
    require(report["verified"] and report["common_guard"] and report["common_policy"]
            and report["complete_matrix"] and report["all_workloads_at_target"], "incomplete or failed matrix")
    total = tokens = elements = 0
    floors = []
    output = []
    for run in report["runs"]:
        tag = run["run"]
        prompt, bs, repeats = CASES[tag]
        old = check.verify(reference / "results" / tag)
        raw = current / "results" / tag / "audit21.json"
        doc = check.decode(raw.read_bytes())
        prior = check.decode((reference / "results" / tag / "audit21.json").read_bytes())
        require(old["policy_sha256"] == ORIGINAL and old["reference"] == run["reference"], tag+" native reference")
        require(run["policy_sha256"] == REBUILT and run["guard"] == summary["guard"], tag+" build")
        require(doc["layout"] == prior["layout"] and doc["runtime"] == prior["runtime"]
                and doc["prototype"]["configuration"] == prior["prototype"]["configuration"], tag+" contract")
        require((run["prompt_tokens"], run["batch"], run["output_tokens"]) == (prompt, bs, 16), tag+" inputs")
        require(len(set(run["ranks"]["workers"])) == 4 and run["token_mismatches"] == 0
                and run["compared_tokens"] == (6 + 4*repeats)*bs*16, tag+" numerical coverage")
        for key, digest in doc["prototype"]["files"].items():
            if key.endswith((".o", ".so")):
                continue
            path = ROOT / layout[key]
            require(path.resolve(strict=True) == path and ROOT in path.parents and sha(path) == digest,
                    f"source differs from the measured build: {key}")
        measured = run["comparisons"]["combined"]
        pairs = measured["pair_rows"]
        require([p["iteration"] for p in pairs] == list(range(repeats)), tag+" repetitions")
        for pair in pairs:
            require(10*pair["baseline_ns"] >= 13*pair["trial_ns"], tag+" throughput")
        ratios = [100*(p["baseline_ns"]-p["trial_ns"])/p["trial_ns"] for p in pairs]
        floor = min(ratios)
        expected = summary["workloads"][tag]
        require(expected["timing_sha256"] == run["timing_sha256"] and expected["audit_sha256"] == sha(raw)
                and expected["floor_pct"] == round(floor, 6)
                and expected["gain_pct"] == round(measured["gain_pct"], 6), tag+" summary")
        output.append(dict(tag=tag, prompt=prompt, batch=bs, pairs=repeats, gain_pct=measured["gain_pct"],
                           floor_pct=floor, each_pct=ratios, compared_tokens=run["compared_tokens"]))
        floors.append(floor)
        tokens += run["compared_tokens"]
        elements += doc["qkv_verify_bf16_elements"]
        total += len(pairs)
    require(total == 20 and tokens == 23488 and elements == 93239967744, "incomplete comparison")
    require(summary["floor_pct"] == round(min(floors), 6)
            and summary["pooled_gain_pct"] == round(report["pooled_gain_pct"], 6), "pooled summary")
    return dict(mode="offline-receipts", passed=True, pairs=total, compared_tokens=tokens,
                token_mismatches=0, qkv_bf16_elements=elements, floor_pct=min(floors),
                pooled_gain_pct=report["pooled_gain_pct"], workloads=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="include every paired gain")
    args = parser.parse_args()
    try:
        require(__debug__, "run without -O")
        result = audit()
    except (ValueError, KeyError, TypeError, OSError, AssertionError) as error:
        print(json.dumps({"passed": False, "error": str(error)}), file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, allow_nan=False, indent=2))
    else:
        print("Offline audit of published 910B4 receipts. No NPU run.")
        for row in result["workloads"]:
            print("{prompt:4d}  BS{batch:<2}  {pairs} pairs   pooled {gain_pct:6.2f}%   min {floor_pct:6.2f}%".format(**row))
        print("PASS  {pairs}/20 pairs   pooled {pooled_gain_pct:.2f}%   min {floor_pct:.2f}%".format(**result))
        print("Recorded token mismatches: 0 / {compared_tokens:,}".format(**result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
