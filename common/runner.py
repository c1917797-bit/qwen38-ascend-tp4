# SPDX-License-Identifier: Apache-2.0
"""Run the standalone reference and Ascend C pair in the release image."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from common import device_profile as prof

SCHEMA = "q38.operator.v1"
ROUNDS, REPEATS, WARMUP, SAMPLES = 8, 32, 4, 12


def check(case):
    stats = case.check()
    if (type(stats.get("elements")) is not int or stats["elements"] <= 0
            or type(stats.get("bit_mismatches")) is not int or stats["bit_mismatches"] != 0):
        raise ValueError(f"{case.name}: failed exact output gate")
    return stats


def benchmark(case, sync, *, rounds=ROUNDS, repeats=REPEATS, warmup=WARMUP):
    """Measure paired eager calls. One synchronization amortized across a batch."""
    result = {arm: [] for arm in prof.ARMS}
    for r in range(rounds):
        for arm in (prof.ARMS if r % 2 == 0 else prof.ARMS[::-1]):
            fn = getattr(case, arm)
            for _ in range(warmup):
                fn()
            sync()
            start = time.perf_counter_ns()
            for _ in range(repeats):
                fn()
            submitted = time.perf_counter_ns()
            sync()
            end = time.perf_counter_ns()
            result[arm].append({
                "submit_us": (submitted - start) / (1000 * repeats),
                "sync_us": (end - start) / (1000 * repeats),
            })
    return result


def _digest(base, paths):
    h = hashlib.sha256()
    for path in sorted(paths):
        h.update(path.relative_to(base).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def identity(runtime, folder):
    so = list(runtime.glob("*.so")) + list(runtime.glob("norm30/*.so"))
    objects = list(runtime.glob("obj/*.o")) + list(runtime.glob("norm30/**/*.o"))
    if not so or not objects:
        raise FileNotFoundError("OP_RUNTIME requires the independently built .so and .o files")
    adapters = [*runtime.glob("ascend/*.py"), *runtime.glob("norm30/*.py")]
    tests = [*folder.glob("reference/*.py"), ROOT / "common/op_cases.py"]
    return dict(runtime_sha256=_digest(runtime, so + objects + adapters),
                tests_sha256=_digest(ROOT, tests))


def checked_cases(folder):
    spec = importlib.util.spec_from_file_location("operator_cases", folder / "reference/cases.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    seen = set()
    for case in mod.cases():
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.,=-]{0,119}", case.name) or case.name in seen:
            raise ValueError(f"unsafe or duplicate case name {case.name!r}")
        seen.add(case.name)
        yield case
    if not seen:
        raise ValueError("empty operator test suite")


def _directory(var):
    path = Path(os.environ[var])
    if not path.is_absolute():
        raise ValueError(f"{var} must be absolute")
    return path.resolve()


def _write(dst, header, mode, **fields):
    with (dst / f"{mode}.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(header, mode=mode, **fields), stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"{header['operator']}: {mode} completed", flush=True)


def _export(dst, operator):
    capture = json.loads((dst / "capture.json").read_bytes())
    if (capture["schema"], capture["mode"], capture["operator"]) != (SCHEMA, "capture", operator):
        raise ValueError("capture metadata mismatch")
    cases = list(capture.pop("cases"))
    if cases != list(prof.profile_cases(operator, bool(set(cases) & set(prof.PREFILL)))) or capture["samples"] != SAMPLES:
        raise ValueError("invalid capture windows")
    del capture["mode"]
    data = prof.export(dst / "msprof", operator, cases, capture["samples"])
    _write(dst, capture, "profile", **data)


def run(operator, mode):
    os.umask(0o077)
    dst = _directory("OP_RESULTS") / operator
    dst.mkdir(mode=0o700, parents=True, exist_ok=True)
    do_bench = mode in ("benchmark", "all", "measure")
    do_acc = mode in ("accuracy", "all", "measure")
    do_capture = mode in ("capture", "profile", "all", "measure")
    do_export = mode in ("profile", "export", "all")
    for enabled, item in [(do_bench, "benchmark.json"), (do_acc, "accuracy.json"),
                          (do_capture, "msprof"), (do_capture, "capture.json"),
                          (do_export, "profile.json")]:
        if enabled and (dst / item).exists():
            raise FileExistsError(f"refusing to overwrite {dst / item}")
    if mode == "export":
        _export(dst, operator)
        return

    runtime = _directory("OP_RUNTIME")
    folder = ROOT / "operators" / operator
    header = dict(schema=SCHEMA, operator=operator, **identity(runtime, folder))
    sys.path[:0] = [str(runtime), str(ROOT)]
    import torch
    import torch_npu  # noqa: F401
    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

    torch.npu.set_device(0)
    torch.manual_seed(124)
    torch.use_deterministic_algorithms(True, warn_only=True)
    init_device_properties_triton()
    sync = torch.npu.synchronize
    checks, timings, selected = {}, {}, {}
    shapes = prof.profile_cases(operator, (runtime / 'q38fix.so').is_file())
    with torch.inference_mode():
        for case in checked_cases(folder):
            if not (do_acc or do_bench) and case.name not in shapes:
                continue
            print(f"{operator}: checking {case.name}", flush=True)
            checks[case.name] = check(case)
            if do_bench:
                timings[case.name] = benchmark(case, sync)
                if check(case) != checks[case.name]:
                    raise ValueError(f"{case.name}: post-benchmark checks changed")
            if do_capture and case.name in shapes:
                selected[case.name] = case
        sync()
        if do_acc:
            _write(dst, header, "accuracy", cases=checks)
        if do_bench:
            _write(dst, header, "benchmark", cases=timings, checks=checks,
                   warmup=WARMUP, repeats=REPEATS, rounds=ROUNDS)
        if do_capture:
            cases = [selected[name] for name in shapes]
            prof.capture(dst / "msprof", cases, torch, SAMPLES, WARMUP)
            for case in cases:
                if check(case) != checks[case.name]:
                    raise ValueError(f"{case.name}: post-capture checks changed")
            sync()
            _write(dst, header, "capture", cases=list(shapes), samples=SAMPLES,
                   warmup=WARMUP, checks={name: checks[name] for name in shapes})
    if do_export:
        _export(dst, operator)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operator", choices=sorted(prof.KERNELS))
    parser.add_argument("mode", choices=("accuracy", "benchmark", "profile", "all",
                                        "capture", "measure", "export"),
                        help="measure collects accuracy, benchmark and capture. "
                             "export finishes analysis off-device. all performs both.")
    args = parser.parse_args()
    run(args.operator, args.mode)
