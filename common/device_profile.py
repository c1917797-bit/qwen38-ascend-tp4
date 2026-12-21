# SPDX-License-Identifier: Apache-2.0
"""Bounded CANN captures. No torch import is needed for offline export or parsing."""
from __future__ import annotations

import csv
import ctypes as c
import hashlib
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

# Only these known op identifiers can appear in the shareable summary.
KERNELS = {
    "split_qkv_rmsnorm_mrope": ("split_qkv_rmsnorm_mrope_kernel", ("q38_qkv", "SplitQkvRmsnormMrope_564701d84b8b3c8e7ef0f63c6111b9ab")),
    "add_rms_norm": ("AddRmsNorm", ("q38_pair30",)),
    "l2norm_fwd": ("l2norm_fwd_kernel2", ("q38_l2b", "q38_l2", "q38_norm")),
    "fused_gdn_gating": ("fused_gdn_gating_kernel", ("q38_gating",)),
    "layer_norm_fwd": ("_layer_norm_fwd_1pass_kernel_npu", ("q38_norm",)),
    "gather_ssm_states": ("_gather_ssm_states_kernel", ("q38_state",)),
    "scatter_ssm_states": ("_scatter_ssm_states_kernel", ("q38_state",)),
    "batch_memcpy": ("batch_memcpy_kernel", ("q38_memcpyb",)),
}
ARMS = ("baseline", "candidate")


PREFILL = ('prefill_t3969', 'prefill_t4096', 'prefill_t8064')


def profile_cases(operator, prefill=False):
    if operator == "split_qkv_rmsnorm_mrope":
        return ("decode_bs1", "decode_bs32") + (PREFILL if prefill else ())
    if operator == "add_rms_norm":
        return ("rows513", "rows5248", "rows8064")
    return ("bs1", "bs32")


@contextmanager
def _session(path):
    """One logical NPU. Request task timing and the PipeUtilization counter group."""
    path.mkdir()
    lib = c.CDLL("libmsprofiler.so")
    for suffix, types in {
        "Init": [c.c_char_p, c.c_size_t],
        "CreateConfig": [c.POINTER(c.c_uint32), c.c_uint32, c.c_int, c.c_void_p, c.c_uint64],
        "Start": [c.c_void_p], "Stop": [c.c_void_p], "DestroyConfig": [c.c_void_p],
        "Finalize": [],
    }.items():
        f = getattr(lib, "aclprof" + suffix)
        f.argtypes = types
        f.restype = c.c_void_p if suffix == "CreateConfig" else c.c_int

    def call(op, *args):
        rc = getattr(lib, "aclprof" + op)(*args)
        if rc:
            raise RuntimeError(f"aclprof{op} returned {rc}")

    name = os.fsencode(path)
    call("Init", name, len(name))
    try:
        # CANN 9.2.1 acl_prof.h: ACL API, task time, AI Core metrics, runtime API.
        flags = 0x01 | 0x02 | 0x04 | 0x20
        metric = 1  # ACL_AICORE_PIPE_UTILIZATION
        device = c.c_uint32(0)
        cfg = lib.aclprofCreateConfig(c.byref(device), 1, metric, None, flags)
        if not cfg:
            raise RuntimeError("null CANN profiler config")
        try:
            call("Start", cfg)
            try:
                yield
            finally:
                call("Stop", cfg)
        finally:
            call("DestroyConfig", cfg)
    finally:
        call("Finalize")


def capture(path, cases, torch, samples, warmup):
    """One marker per boundary. No accuracy, JIT or wall-clock samples in this interval."""
    x = torch.full((256,), 1.5, dtype=torch.float32, device="npu:0")
    out = torch.empty_like(x)

    def mark():
        torch.ceil(x, out=out)

    calls = [getattr(case, arm) for case in cases for arm in ARMS]
    mark()
    for fn in calls:
        for _ in range(warmup):
            fn()
    torch.npu.synchronize()
    with _session(path):
        mark()
        for fn in calls:
            for _ in range(samples):
                fn()
                mark()
        torch.npu.synchronize()


def _key(value):
    return re.sub("[^a-z0-9]", "", value.lower())


def _tasks(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        for record in csv.DictReader(fp):
            row = {_key(k): v.strip() for k, v in record.items() if k and v}
            name = row.get("opname") or row.get("kernelname")
            duration = row.get("taskdurationus") or row.get("tasktimeus")
            start = row.get("taskstarttimeus") or row.get("taskstartus")
            if not name or not duration or not start:
                raise ValueError(f"{path.name}: incomplete msprof row")
            us, timestamp = float(duration), float(start)
            if not (math.isfinite(us) and us >= 0 and math.isfinite(timestamp)):
                raise ValueError("invalid msprof task time")
            yield timestamp, name, us, row


def _arm_stats(blocks, labels):
    totals, primary, matches = [], [], set()
    ratios = {"vec_ratio": [], "mte2_ratio": [], "mte3_ratio": []}
    for block in blocks:
        durations = []
        for _, name, us, row in block:
            label = next((s for s in sorted(labels, key=len, reverse=True) if _key(s) in _key(name)), None)
            if label is None:
                continue
            matches.add(label)
            durations.append(us)
            for key, values in ratios.items():
                # Prefer the 910's AI Vector counter. Older exports omit the
                # prefix. Both formats can contain fractions or explicit %.
                for column in ("aiv" + _key(key), _key(key)):
                    raw = row.get(column, "")
                    try:
                        value = float(raw[:-1]) / 100 if raw.endswith("%") else float(raw)
                    except ValueError:
                        continue
                    if math.isfinite(value) and 0 <= value <= 1:
                        values.append(value)
                        break
        if sum(durations) <= 0:
            names = [name for _, name, _, _ in block]
            raise ValueError(f"expected {labels} in sample, got {names}")
        primary.append(sum(durations))
        totals.append(sum(t[2] for t in block))

    return {
        "kernels": sorted(matches),
        "samples": len(blocks),
        "tasks_per_call": sorted({len(b) for b in blocks}),
        "device_sum_p50_us": statistics.median(totals),
        "kernel_sum_p50_us": statistics.median(primary),
        "pipe_p50": {k: statistics.median(v) for k, v in ratios.items() if v},
    }


def parse_csv(path, operator, cases, samples):
    """Validate marker count and the expected device kernel inside every call."""
    tasks = sorted(_tasks(path), key=lambda t: t[0])
    markers = [i for i, t in enumerate(tasks) if "ceil" in t[1].lower()]
    expected = len(cases) * len(ARMS) * samples + 1
    if len(markers) != expected:
        raise ValueError(f"expected {expected} Ceil markers, got {len(markers)}")
    blocks = [tasks[a+1:b] for a, b in zip(markers, markers[1:])]
    native, trial = KERNELS[operator]
    result = {}
    for case in cases:
        result[case] = {}
        selected = trial
        if operator == "split_qkv_rmsnorm_mrope":
            selected = (trial[int(case in PREFILL)],)
        for arm, labels in zip(ARMS, [(native,), selected]):
            result[case][arm] = _arm_stats(blocks[:samples], labels)
            del blocks[:samples]
    return result


def export(path, operator, cases, samples):
    """Use only the image's msprof. Keep all raw CSV and command output local."""
    (prof,) = [p for p in path.glob("PROF_*") if p.is_dir()]
    tool = Path(os.environ["ASCEND_HOME_PATH"]) / "tools/profiler/bin/msprof"
    env = dict(os.environ, PATH=str(tool.parent) + os.pathsep + os.environ["PATH"])
    log = path / "export.log"
    # The unpacked image may have absolute python3 symlinks into the container.
    # msprof forks python3 by name. Keep the executable and PYTHONHOME paired.
    with tempfile.TemporaryDirectory(prefix="python-", dir=path) as tmp, log.open("ab") as fp:
        for name in ("python", "python3"):
            (Path(tmp) / name).symlink_to(sys.executable)
        env["PATH"] = tmp + os.pathsep + env["PATH"]
        cmd = [str(tool), "--export=on", "--output=" + str(prof)]
        if subprocess.run(cmd, env=env, stdout=fp, stderr=subprocess.STDOUT).returncode:
            raise RuntimeError(f"msprof export failed, see {log}")
    failures = []
    # Prefer the file containing hardware counters, never add two exports together.
    for pattern in ("op_summary*.csv", "task_time*.csv"):
        for csv_file in sorted(prof.rglob(pattern), reverse=True):
            try:
                result = parse_csv(csv_file, operator, cases, samples)
            except ValueError as exc:
                failures.append(f"{csv_file.name}: {exc}")
                continue
            return dict(cases=result, source=pattern.split("*")[0],
                        csv_sha256=hashlib.sha256(csv_file.read_bytes()).hexdigest())
    raise RuntimeError(f"No complete profile, see {log}. {failures}")
