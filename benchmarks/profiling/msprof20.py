# SPDX-License-Identifier: Apache-2.0
"""Summarize a single msprof TP run without exporting raw traces.

python -B bench/msprof20.py PROFILE_DIR [--steps steps.csv] --out summary.json

The v20 capture layout automatically pairs each msprof-rankN/windows.json
with that rank's exported tasks. A supplied CSV overrides automatic windows.
steps.csv has step,start_us,end_us and optional device_id,phase,tokens.
Times must be in the task export's clock domain. A device-free row applies
to every rank. Step IDs are numeric. Without supplied or exported iteration
boundaries, only the complete observed task span of each rank is reported.

All time statistics are in microseconds on ONE rank. Task totals include
concurrency. Unions merge streams. comm_no_compute_us excludes concurrent
AI Core/Vector computation, but is not a critical-path cost. Gaps mean no
exported device task covered the interval, not necessarily hardware idle.
No rank times are summed or reported as model wall time.
"""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from decimal import Decimal, InvalidOperation
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import sys


UNITS = {"ns": 1, "us": 1000, "ms": 1000000, "s": 1000000000}
FAMILIES = ("task_time", "kernel_details", "op_summary")
MISSING = {"", "-", "--", "n/a", "na", "none", "null"}
COMPUTE = {"aic", "aiv", "aicore", "aivectorcore", "aivcore", "aivector",
           "aivonly", "aicube", "mixaic", "mixaiv", "mixvectorcore", "mix"}
COLLECTIVES = ("allreduce", "reducescatter", "allgather", "alltoall", "broadcast",
               "alltoallv", "scatter", "gather", "reduce", "send", "receive", "recv")
KNOWN = ("splitqkvrmsnormmrope", "l2normfwdkernel2", "fusedgdngatingkernel",
         "gatherssmstateskernel", "scatterssmstateskernel", "layernormfwd1passkernelnpu",
         "batchmemcpykernel", "fusedinferattentionscore", "flashattentionscore",
         "increflashattention", "promptflashattention", "pagedattention", "causalconv1d",
         "gateddeltarule", "groupedmatmul", "batchmatmul", "matmul", "gemm",
         "addrmsnorm", "rmsnorm", "layernorm", "rotarymul", "swiglu", "softmax",
         "inplacecopy", "memcpy", "gather", "scatter", "addexample")


def key(text):
    return re.sub("[^a-z0-9]", "", text.casefold().replace("μ", "u"))


def field(headers, *names, required=False):
    for name in names:
        if name in headers:
            return headers[name]
    if required:
        raise ValueError(f"missing column {names[0]}")


def time_field(headers, *names, required=False):
    for name in names:
        wanted = [(headers[name + unit], scale) for unit, scale in UNITS.items()
                  if name + unit in headers]
        if len(wanted) > 1:
            raise ValueError("ambiguous time units")
        if wanted:
            return wanted[0]
    if required:
        raise ValueError(f"missing time with unit for {names[0]}")


def ns(row, column):
    index, scale = column
    value = Decimal(row[index].strip()) * scale
    if not value.is_finite() or value < 0:
        raise ValueError("invalid time")
    return int(value.to_integral_value())


def integer(value):
    if not re.fullmatch(r"[0-9]+", value.strip()):
        raise ValueError("missing or nonnumeric device, step or token count")
    return int(value)


def headers(reader):
    row = next(reader, None)
    if not row:
        raise ValueError("empty CSV")
    return {key(name): i for i, name in enumerate(row)}


@lru_cache(maxsize=16384)
def classify(name, kind, op):
    """Only explicit collective or HCCL/HCOM task evidence is communication."""
    t, k, o = key(kind), key(name), key(op)
    if t in {"runtime", "host", "api", "hcclapi", "ascendcl", "steptrace", "marker"}:
        return "skip", ""
    # A fused compute+collective cannot be decomposed from its total duration.
    if any(v in k + o for v in ("matmulallreduce", "allgathermatmul", "matmulreducescatter",
                                "allreducermsnorm", "allreduceaddrmsnorm")):
        return "mixed", "fused_collective"
    explicit = any(v.startswith(("hccl", "hcom")) for v in (k, t, o))
    for collective in COLLECTIVES:
        if (explicit and collective in k + t + o) or (
                collective in COLLECTIVES[:6] and collective in (k, o, t)):
            return "comm", collective
    if explicit:
        return "comm", "hccl_other"
    if t.removeprefix("kernel") in COMPUTE:
        family = "compute"
    elif t.startswith(("memcpy", "sdma", "dma", "memset")):
        family = "dma"
    else:
        family = "other"
    # Output public operator families or opaque labels. No graph paths, host,
    # PID, task IDs, device IDs, addresses, model identifiers or timestamps.
    match = re.match(r"q38_(memcpyb?|l2b?|bind|fused|state|norm|qkv|gating)(?:_|$)",
                     name.strip().casefold())
    if match:
        return family, "q38_" + match.group(1)
    label = next((token for token in KNOWN if token in k or token in o), None)
    if not label:
        label = "op_" + hashlib.sha256((kind + "|" + name + "|" + op).encode()).hexdigest()[:10]
    return family, label


def read_tasks(paths):
    timelines = defaultdict(list)
    ignored = Counter()
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle, strict=True)
            h = headers(reader)
            device = field(h, "deviceid", "device", "rankid", "rank", required=True)
            kind = field(h, "kerneltype", "tasktype", "type", required=True)
            name = field(h, "kernelname", "opname", "taskname", "name", required=True)
            op = field(h, "optype")
            start = time_field(h, "taskstart", "taskstarttime", "starttime", "start", required=True)
            duration = time_field(h, "tasktime", "taskduration", "duration")
            stop = time_field(h, "taskstop", "taskendtime", "endtime", "end")
            if not (duration or stop):
                raise ValueError("missing device task duration or stop with units")
            seen = set()
            for row in reader:
                if not row:
                    continue
                dev = integer(row[device])
                if dev not in seen:
                    if dev in timelines:
                        raise ValueError("duplicate device timeline across exports, isolate one capture")
                    seen.add(dev)
                family, label = classify(row[name], row[kind], row[op] if op is not None else "")
                if family == "skip":
                    ignored["non_device"] += 1
                    continue
                if row[start[0]].strip().lower() in MISSING:
                    ignored["untimed"] += 1
                    continue
                a = ns(row, start)
                if duration and row[duration[0]].strip().lower() not in MISSING:
                    b = a + ns(row, duration)
                elif stop and row[stop[0]].strip().lower() not in MISSING:
                    b = ns(row, stop)
                else:
                    ignored["untimed"] += 1
                    continue
                if b < a:
                    raise ValueError("negative task interval")
                if b == a:
                    ignored["zero_duration"] += 1
                    continue
                timelines[dev].append((a, b, family, label))
    if not timelines:
        raise ValueError("no timed device tasks")
    for events in timelines.values():
        events.sort()
    return timelines, dict(ignored)


def check_order(result):
    for steps in result.values():
        last_end = -1
        for a, b, _, _ in sorted(steps.values()):
            if a < last_end:
                raise ValueError("overlapping step windows")
            last_end = b


def windows(paths, devices):
    result = defaultdict(dict)
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle, strict=True)
            h = headers(reader)
            device = field(h, "deviceid", "device", "rankid", "rank")
            idx = field(h, "step", "stepid", "iterationid", "iteration", required=True)
            phase = field(h, "phase")
            tokens = field(h, "tokens")
            start = time_field(h, "start", "starttime", "iterationstart", "iterationstarttime",
                               "stepstart", "stepstarttime", required=True)
            end = time_field(h, "end", "endtime", "iterationend", "iterationendtime",
                             "stepend", "stependtime")
            length = time_field(h, "iterationtime", "duration", "steptime")
            if not (end or length):
                raise ValueError("missing step end or duration with units")
            for row in reader:
                if not row:
                    continue
                step = integer(row[idx])
                a = ns(row, start)
                b = ns(row, end) if end else a + ns(row, length)
                if a >= b:
                    raise ValueError("nonpositive step")
                tag = row[phase].strip().lower() if phase is not None else None
                if tag not in {"decode", "prefill", "mixed", "tail", "warmup", "boundary", "verify"}:
                    tag = None
                count = integer(row[tokens]) if tokens is not None and row[tokens].strip() else None
                selected = devices if device is None else [integer(row[device])]
                for dev in selected:
                    if dev not in devices or step in result[dev]:
                        raise ValueError("unknown step device or duplicate step")
                    result[dev][step] = a, b, tag, count
    check_order(result)
    if paths and not result:
        raise ValueError("no step rows")
    return result


def ranked_capture(selected, warnings):
    """Associate per-worker exports using the directory, even with remapped device IDs."""
    roots = defaultdict(list)
    for path in selected:
        parent = next((p for p in path.parents if re.fullmatch(r"msprof-rank[0-9]+", p.name)), None)
        roots[parent].append(path)
    if None in roots:
        if len(roots) != 1:
            raise ValueError("mixed ranked and unranked exports")
        return None
    timelines, ignored, bounds = {}, Counter(), {}
    for root, files in roots.items():
        rank = int(root.name.removeprefix("msprof-rank"))
        local, counts = read_tasks(files)
        if len(local) != 1 or rank in timelines:
            raise ValueError("expected one device timeline per rank")
        device, timelines[rank] = next(iter(local.items()))
        ignored.update(counts)
        path = root / "windows.json"
        if not path.is_file():
            continue
        data = json.loads(path.read_bytes())
        if not isinstance(data, list) or not data:
            raise ValueError("missing rank windows")
        bounds[rank] = {}
        for row in data:
            fields = ("rank", "device", "step", "start_ns", "end_ns", "tokens")
            if not isinstance(row, dict) or any(type(row.get(k)) is not int or row[k] < 0 for k in fields):
                raise ValueError("malformed rank window")
            if (row["rank"] != rank or row["step"] in bounds[rank] or
                    row["end_ns"] <= row["start_ns"] or row["tokens"] == 0):
                raise ValueError("inconsistent rank window")
            if row["device"] != device and "export_device_remapped" not in warnings:
                warnings.append("export_device_remapped")
            bounds[rank][row["step"]] = (row["start_ns"], row["end_ns"], None, row["tokens"])
    check_order(bounds)
    return timelines, dict(ignored), bounds


def us(n):
    return n / 1000 if n is not None else None


class Bucket:
    """Linear union sweep over start-sorted, half-open task intervals."""

    def __init__(self, lo, hi):
        self.lo, self.hi = lo, hi
        self.ends = {}
        self.busy = Counter()
        self.counts = Counter()
        self.sums = Counter()
        self.names = Counter()
        self.calls = Counter()
        self.largest_gap = 0
        self.gaps = 0

    def add(self, a, b, family, name):
        a, b = max(a, self.lo), min(b, self.hi)
        if a >= b:
            return
        self.counts[family] += 1
        self.sums[family] += b - a
        if family in {"compute", "mixed", "dma", "comm"}:
            self.names[family, name] += b - a
            self.calls[family, name] += 1
        gap = a - self.ends.get("all", self.lo)
        if gap > 0:
            self.gaps += 1
            self.largest_gap = max(self.largest_gap, gap)
        groups = ("all", family, "either") if family in {"compute", "comm"} else ("all", family)
        for group in groups:
            prev = self.ends.get(group, self.lo)
            if b > prev:
                self.busy[group] += b - max(a, prev)
                self.ends[group] = b

    def report(self, observed, top):
        if not self.counts:
            return None
        comm = self.busy["comm"] if "comm" in observed else None
        comp = self.busy["compute"] if "compute" in observed else None
        overlap = comm + comp - self.busy["either"] if None not in (comm, comp) else None
        trailing = self.hi - self.ends["all"]
        span = self.hi - self.lo
        data = dict(span_us=us(span), tasks=sum(self.counts.values()),
                    comm_tasks=self.counts["comm"] if comm is not None else None,
                    comm_task_us=us(self.sums["comm"]) if comm is not None else None,
                    compute_tasks=self.counts["compute"] if comp is not None else None,
                    compute_task_us=us(self.sums["compute"]) if comp is not None else None,
                    comm_union_us=us(comm), compute_union_us=us(comp),
                    comm_overlap_compute_us=us(overlap),
                    comm_no_compute_us=us(comm - overlap) if overlap is not None else None,
                    mixed_union_us=us(self.busy["mixed"]), other_union_us=us(self.busy["other"]),
                    dma_union_us=us(self.busy["dma"]), all_union_us=us(self.busy["all"]),
                    gap_us=us(span - self.busy["all"]), gaps=self.gaps + int(trailing > 0),
                    max_gap_us=us(max(trailing, self.largest_gap)))
        if top:
            data["top"] = [[family, name, self.calls[family, name], us(total)]
                           for (family, name), total in self.names.most_common(top)]
        return data


def one_rank(events, steps, top):
    ordered = sorted((a, b, step) for step, (a, b, _, _) in steps.items())
    ends = [b for _, b, _ in ordered]
    buckets = {step: Bucket(a, b) for a, b, step in ordered}
    overall = Bucket(events[0][0], max(e[1] for e in events))
    for a, b, family, name in events:
        overall.add(a, b, family, name)
        i = bisect_right(ends, a)
        while i < len(ordered) and ordered[i][0] < b:
            buckets[ordered[i][2]].add(a, b, family, name)
            i += 1
    seen = set(overall.counts)
    summary = overall.report(seen, top)
    summary["task_counts"] = dict(overall.counts)
    summary["communication"] = {name: [overall.calls[family, name], us(total)]
                                for (family, name), total in overall.names.items() if family == "comm"}
    return summary, {step: group.report(seen, min(3, top)) for step, group in buckets.items()}


def summarize(root, steps=None, top=10, source="auto", expected=4):
    root = Path(root)
    if top < 0 or expected < 1:
        raise ValueError("invalid top or expected rank count")
    files = [root] if root.is_file() else sorted(root.rglob("*.csv"))
    for family in FAMILIES if source == "auto" else (source,):
        selected = [p for p in files if p.name.lower().startswith(family)]
        if selected:
            break
    if not selected:
        raise ValueError("no supported device task CSV")
    warnings = []
    ranked = ranked_capture(selected, warnings) if not steps else None
    if ranked:
        timelines, ignored, boundaries = ranked
        origin = "rank_windows" if boundaries else None
    else:
        timelines, ignored = read_tasks(selected)
    devices = sorted(timelines)
    if len(devices) != expected:
        warnings.append("rank_count_mismatch")
    if ignored.get("untimed"):
        warnings.append("incomplete_task_timing")
    if steps:
        boundaries = windows([Path(steps)], devices)
        origin = "supplied"
    elif not ranked:
        traces = [p for p in files if p.name.lower().startswith("step_trace")]
        try:
            boundaries = windows(traces, devices)
        except (ValueError, InvalidOperation, IndexError):
            warnings.append("unusable_exported_steps")
            boundaries = {}
        origin = "step_trace" if boundaries else None
    if not origin:
        warnings.append("no_step_boundaries")
    ranks, per_rank = [], []
    for device in devices:
        summary, by_step = one_rank(timelines[device], boundaries.get(device, {}), top)
        ranks.append(summary)
        per_rank.append(by_step)
    if any(rank["comm_tasks"] is None for rank in ranks):
        warnings.append("missing_explicit_communication_tasks")
    if any(rank["compute_union_us"] is None for rank in ranks):
        warnings.append("missing_compute_tasks")
    reports = []
    for step in sorted({i for by_step in per_rank for i in by_step}):
        tags = {d[step][2:] for d in boundaries.values() if step in d}
        if len(tags) != 1:
            raise ValueError("step labels disagree across ranks")
        tag, count = tags.pop()
        values = [d.get(step) for d in per_rank]
        if any(v is None for v in values) and "missing_rank_step" not in warnings:
            warnings.append("missing_rank_step")
        reports.append(dict(step=step, phase=tag, tokens=count, ranks=values))
    return dict(schema=1, source=family, step_source=origin, observed_ranks=len(ranks),
                expected_ranks=expected, warnings=warnings, ignored=ignored,
                top_columns=["family", "label", "tasks", "task_sum_us"], ranks=ranks, steps=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--steps", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--source", choices=("auto", *FAMILIES), default="auto")
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--expected-ranks", type=int, default=4)
    args = parser.parse_args()
    try:
        report = summarize(args.profile, args.steps, args.top, args.source, args.expected_ranks)
        text = json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n"
        if args.out:
            args.out.write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
    except (ValueError, ArithmeticError, IndexError, csv.Error, OSError) as exc:
        parser.exit(2, f"msprof analysis failed: {exc}\n")


if __name__ == "__main__":
    main()
