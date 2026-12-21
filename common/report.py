# SPDX-License-Identifier: Apache-2.0
"""Build a public summary from private OP_RESULTS directories, using the stdlib."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.runner import REPEATS, ROUNDS, SAMPLES, SCHEMA, WARMUP, prof

EXTRA_CASES = {
    "fused_gdn_gating": {"t31", "t128", "t3969"},
    "layer_norm_fwd": {"t31", "t128", "t3969"},
    "l2norm_fwd": {"edge1", "edge32", "t31", "t128", "t3969"},
    "gather_ssm_states": {"bs31", "conv32", "ssm32", "tail32"},
    "scatter_ssm_states": {"bs31", "conv32", "ssm32", "tail32"},
    "batch_memcpy": {"conv32", "ssm32", "tail32"},
}


def require(test, reason):
    if not test:
        raise ValueError(reason)


def _time(value):
    require(type(value) in (float, int) and math.isfinite(value) and value > 0, "invalid time")
    return value


def _sha(value):
    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "invalid SHA-256")
    return value


def _summary(samples):
    result = {}
    for arm in prof.ARMS:
        data = samples[arm]
        require(len(data) == ROUNDS, "incomplete rounds")
        total = [_time(r["sync_us"]) for r in data]
        submit = [_time(r["submit_us"]) for r in data]
        require(all(a >= b for a, b in zip(total, submit)), "submission exceeds synchronized time")
        result[arm] = dict(sync_us=total, sync_p50_us=median(total), submit_p50_us=median(submit))
    a, b = [result[arm] for arm in prof.ARMS]
    result["latency_reduction_pct"] = 100 * (1 - b["sync_p50_us"] / a["sync_p50_us"])
    result["faster_rounds"] = sum(y < x for x, y in zip(a["sync_us"], b["sync_us"]))
    return result


def _profile(ops, operator):
    native, trial = prof.KERNELS[operator]
    result = {}
    for arm, labels in zip(prof.ARMS, [(native,), trial]):
        d = ops[arm]
        names = d["kernels"]
        require(d["samples"] == SAMPLES and names and set(names) <= set(labels),
                f"{operator}: wrong kernel or sample count")
        total, main = _time(d["device_sum_p50_us"]), _time(d["kernel_sum_p50_us"])
        counts = d["tasks_per_call"]
        require(main <= total and counts and all(type(n) is int and n > 0 for n in counts),
                "invalid msprof durations or task counts")
        ratios = {}
        for key in ("vec_ratio", "mte2_ratio", "mte3_ratio"):
            if key in d["pipe_p50"]:
                v = d["pipe_p50"][key]
                require(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1, "invalid ratio")
                ratios[key] = v
        result[arm] = dict(kernels=names, tasks_per_call=counts, pipe_p50=ratios,
                           device_sum_p50_us=total, kernel_sum_p50_us=main)
    a, b = [result[arm]["device_sum_p50_us"] for arm in prof.ARMS]
    result["device_sum_reduction_pct"] = 100 * (1 - b / a)
    return result


def summarize(operator, accuracy, benchmark, profile):
    for mode, data in zip(("accuracy", "benchmark", "profile"), (accuracy, benchmark, profile)):
        require((data["schema"], data["operator"], data["mode"]) == (SCHEMA, operator, mode),
                "schema, operator or mode mismatch")
        for key in ("runtime_sha256", "tests_sha256"):
            require(_sha(data[key]) == accuracy[key], f"{operator}: mixed {key}")
    require((benchmark["rounds"], benchmark["warmup"], benchmark["repeats"],
             profile["samples"], profile["warmup"]) == (ROUNDS, WARMUP, REPEATS, SAMPLES, WARMUP),
            "measurement protocol changed")
    shapes = set(prof.profile_cases(operator, bool(set(accuracy['cases']) & set(prof.PREFILL))))
    checks = accuracy["cases"]
    require(set(checks) == set(benchmark["cases"]) == shapes | EXTRA_CASES.get(operator, set())
            and set(profile["cases"]) == shapes, f"{operator}: incomplete case coverage")
    require(benchmark["checks"] == checks and profile["checks"] == {s: checks[s] for s in shapes},
            f"{operator}: inconsistent accuracy results")
    require(profile["source"] in ("op_summary", "task_time"), "unknown msprof format")
    cases = {}
    for name, stats in checks.items():
        elements, bad = stats["elements"], stats["bit_mismatches"]
        require(type(elements) is int and elements > 0 and type(bad) is int and bad == 0,
                f"{operator}/{name}: bit gate failed")
        require(all(type(v) is int and v == 0 for k, v in stats.items()
                    if k.endswith(("_errors", "_mismatches", "_mutations"))),
                f"{operator}/{name}: guard or mutation check failed")
        result = dict(elements=elements, bit_mismatches=bad,
                      benchmark=_summary(benchmark["cases"][name]))
        if name in shapes:
            result["msprof"] = _profile(profile["cases"][name], operator)
            if operator == "split_qkv_rmsnorm_mrope":
                expected = prof.KERNELS[operator][1][int(name in prof.PREFILL)]
                require(result["msprof"]["candidate"]["kernels"] == [expected],
                        f"{name}: wrong QKV path")
        cases[name] = result
    return dict(runtime_sha256=accuracy["runtime_sha256"], tests_sha256=accuracy["tests_sha256"],
                csv_sha256=_sha(profile["csv_sha256"]), source=profile["source"], cases=cases)


def collect(roots, operator=None):
    results = {}
    for name in [operator] if operator else sorted(prof.KERNELS):
        docs = []
        for mode in ("accuracy", "benchmark", "profile"):
            files = [root / name / (mode + ".json") for root in roots]
            found = [p for p in files if p.is_file()]
            require(len(found) <= 1, f"{name}: ambiguous {mode} results")
            if found:
                docs.append(json.loads(found[0].read_bytes()))
        if docs:
            require(len(docs) == 3, f"{name}: need accuracy, benchmark and profile")
            results[name] = summarize(name, *docs)
    require(results, "no complete operator results")
    return dict(schema="q38.operator.summary.v1", rounds=ROUNDS, repeats=REPEATS,
                warmup=WARMUP, samples=SAMPLES, operators=results)


def markdown(doc):
    lines = ["# Standalone Ascend C results", "",
             f"Each arm uses {WARMUP} warmups and {REPEATS} calls per round. "
             f"The first arm alternates over {ROUNDS} paired rounds. Times are median "
             "microseconds per eager call including the amortized end synchronization. "
             "Positive reductions mean lower latency. Output comparisons are bitwise.", "",
             f"Separate msprof windows contain {SAMPLES} calls per arm and shape. "
             "Device sums include auxiliary tasks such as rotary gathers and exclude markers. "
             "They can include overlapping work. A dash indicates a case outside the profiling set. "
             "These standalone reductions do not measure vLLM throughput.", ""]
    for name, data in doc["operators"].items():
        lines.extend([f"## {name}", "",
                      "| Case | Elements | Bit mismatches | Native µs | Ascend C µs | Reduction "
                      "| Faster rounds | Native device µs | Ascend C device µs | Device reduction |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for case, d in data["cases"].items():
            b = d["benchmark"]
            row = (f"| {case} | {d['elements']} | {d['bit_mismatches']} | "
                   f"{b['baseline']['sync_p50_us']:.3f} | {b['candidate']['sync_p50_us']:.3f} | "
                   f"{b['latency_reduction_pct']:+.2f}% | {b['faster_rounds']}/{ROUNDS} |")
            if "msprof" in d:
                p = d["msprof"]
                row += (f" {p['baseline']['device_sum_p50_us']:.3f} | "
                        f"{p['candidate']['device_sum_p50_us']:.3f} | "
                        f"{p['device_sum_reduction_pct']:+.2f}% |")
            else:
                row += " — | — | — |"
            lines.append(row)
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path, help="one or more OP_RESULTS directories")
    parser.add_argument("--operator", choices=sorted(prof.KERNELS))
    parser.add_argument("--out", type=Path, required=True, help="new summary JSON file")
    parser.add_argument("--markdown", type=Path, help="optional new Markdown file")
    args = parser.parse_args()
    doc = collect(args.roots, args.operator)
    with args.out.open("x", encoding="utf-8") as fp:
        fp.write(json.dumps(doc, allow_nan=False, indent=2) + "\n")
    if args.markdown:
        with args.markdown.open("x", encoding="utf-8") as fp:
            fp.write(markdown(doc))
