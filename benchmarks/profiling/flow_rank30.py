# SPDX-License-Identifier: Apache-2.0
"""Reconcile per-rank TP4 AllReduce tails for prefill, mixed or decode windows.

Run offline after overlap30.py RESULTS --arms 3 (writes overlap21.json):
    python3 -B bench/rank30.py RESULTS

The profiler provides no bound on cross-device timestamp errors. All timing
differences are taken on one rank first, before comparing ranks. No clock is
aligned by assuming synchronous completion of a collective.
"""
import argparse
import json
from math import ceil, sqrt
from pathlib import Path
from statistics import mean

import layer22
import overlap30 as ov
from overlap30 import need, read, sha


def spread(values):
    return max(values) - min(values)


def stats(values):
    """Nearest-rank quantiles of integer ns, reported in us."""
    data = sorted(values)
    return {key: data[ceil(q * len(data)) - 1] / 1000
            for key, q in (("p50", .50), ("p95", .95), ("p99", .99), ("max", 1))}


def coverage(events, bounds):
    """Partition a merged half-open interval union at consecutive bounds."""
    spans = layer22.merge(events)
    i = 0
    result = []
    for left, right in zip(bounds, bounds[1:]):
        value = 0
        while i < len(spans) and spans[i][0] < right:
            a, b = spans[i]
            value += max(0, min(b, right) - max(a, left))
            if b > right:
                break
            i += 1
        result.append(value)
    return result


def partition(spans, w, order, expected):
    lo, hi = w["start_ns"], w["end_ns"]
    need(type(lo) is int and type(hi) is int and 0 <= lo < hi, "invalid clock bounds")
    tasks = [s for s in spans if s[0] < hi and lo < s[1]]
    need(all(s[2] in ("comm", "compute", "dma") for s in tasks), "inseparable task")
    ar = [s for s in tasks if s[2] == "comm"]
    need(len(ar) == layer22.NL * len(order) == expected["comm_tasks"], "AllReduce count")
    need(all(lo <= a < b <= hi and ov.key(name) == "hcomallreduce" for a, b, _, name in ar)
         and all(x[1] <= y[0] for x, y in zip(ar, ar[1:])), "expected serial whole AllReduces")
    bounds = [lo] + [t for a, b, *_ in ar for t in (a, b)] + [hi]
    comp = coverage([s for s in tasks if s[2] == "compute"], bounds)
    busy = coverage([s for s in tasks if s[2] != "comm"], bounds)
    rows = []
    for i, (a, b, *_) in enumerate(ar):
        j = i * 2
        pre = a - bounds[j]
        rows.append(dict(start_offset=a-lo, end_offset=b-lo, duration=b-a,
                         uncovered=b-a-comp[j+1], pre=pre, pre_compute=comp[j],
                         pre_dma_only=busy[j]-comp[j], pre_gap=pre-busy[j],
                         cycle=b-bounds[j]))
    # Even bins contain all time outside AllReduce, including window margins.
    totals = dict(span_us=hi-lo, compute_union_us=sum(comp), comm_union_us=sum(r["duration"] for r in rows),
                  comm_overlap_compute_us=sum(comp[1::2]), comm_no_compute_us=sum(r["uncovered"] for r in rows),
                  gap_us=sum(r["pre_gap"] for r in rows) + hi - bounds[-2] - busy[-1])
    for name, value in totals.items():
        need(value / 1000 == expected[name], "interval reconciliation " + name)
    return rows


def clock(windows):
    # time.time_ns() brackets are host observations. Even overlapping brackets
    # and identical time units cannot certify clock calibration between NPUs.
    common = min(w["end_ns"] for w in windows) - max(w["start_ns"] for w in windows)
    return dict(nominal_host_windows_overlap=common > 0, absolute_comparison=False,
                reason="No independent cross-device offset and drift bounds in profile_step exports",
                origin="each rank's own window start")


def within_call_correlation(calls):
    """Pool deviations from the four-rank mean of each matched call."""
    xx = yy = xy = 0
    for call in calls:
        x, y = call["pre"], call["duration"]
        for a, b in zip(x, y):
            dx, dy = 4*a - sum(x), 4*b - sum(y)
            xx += dx*dx
            yy += dy*dy
            xy += dx*dy
    return round(xy / sqrt(xx*yy), 6) if xx and yy else None


def summarize(windows, order, ranks, steps):
    calls = [{k: [r[k] for r in group] for k in group[0]} for group in zip(*ranks)]
    # Skip the initial margin when comparing adjacent collectives.
    interior = calls[1:]
    fields = ("span_us", "compute_union_us", "comm_union_us", "comm_overlap_compute_us",
              "comm_no_compute_us", "dma_union_us", "gap_us")
    totals = [{k: s[k] for k in fields} for s in steps]
    out = {k: windows[0][k] for k in ov.LABELS}
    out.update(order=order, calls_per_rank=len(calls), clock=clock(windows), rank_us=totals,
               rank_spread_us={k: round(spread([s[k] for s in totals]), 3) for k in fields},
               call_spread_us={k: stats(spread(c[k]) for c in calls)
                               for k in ("start_offset", "end_offset", "duration", "uncovered")},
               interior_spread_us={k: stats(spread(c[k]) for c in interior)
                                   for k in ("pre", "pre_compute", "pre_dma_only", "pre_gap", "cycle")},
               pre_duration_within_call_r=within_call_correlation(interior),
               cycle_spread_smaller_than_pre=sum(spread(c["cycle"]) < spread(c["pre"]) for c in interior),
               interior_calls=len(interior), roles={})
    for offset, role in enumerate(order):
        subset = calls[offset::len(order)]
        label = role + str(order[:offset].count(role))
        out["roles"][label] = dict(
            duration_spread_us=stats(spread(c["duration"]) for c in subset),
            min_rank_duration_us=stats(min(c["duration"]) for c in subset),
            max_rank_duration_us=stats(max(c["duration"]) for c in subset),
            uncovered_sum_by_rank_us=[sum(c["uncovered"][r] for c in subset)/1000 for r in range(4)])

    def top(metric, first=0):
        idx = sorted(range(first, len(calls)), key=lambda i: metric(calls[i]), reverse=True)
        records = []
        for i in idx[:3]:
            layer, off = divmod(i, len(order))
            role = order[off] + str(order[:off].count(order[off]))
            records.append(dict(index=i, layer=layer, role=role,
                                rank_us={k: [v/1000 for v in values] for k, values in calls[i].items()}))
        return records
    out["largest_duration_spread"] = top(lambda c: spread(c["duration"]))
    out["largest_shared_duration_floor"] = top(lambda c: min(c["duration"]))
    out["largest_pre_gap_spread"] = top(lambda c: spread(c["pre_gap"]), first=1)
    return out


def analyze(root, arm=3):
    cap = ov.validate(root)
    old = read(root / "overlap21.json")
    audit = read(root / "audit21.json")
    need(all(audit[k] == cap[k] for k in cap if k != "rows"), "capture receipt")
    need(old["schema"] == 1 and old["capture_sha"] == sha(root / "capture.json")
         and old["timing_sha"] == cap["timing_sha256"] and old["token_mismatches"] == 0
         and old["compared_tokens"] == cap["visible_tokens"] and old["batch"] == cap["batch"]
         and old["prompt_tokens"] == cap["prompt_tokens"], "overlap receipt")
    need(arm in (3, 5) and str(arm) in old["arms"], "missing requested arm")
    prev = old["arms"][str(arm)]
    need(len(audit["ranks"]) == len(old["sources"]) == len(prev["ranks"]) == 4, "expected TP4")
    cfg = audit["prototype"]["configuration"]
    slot = {3: "5:3", 5: "4:5"}[arm]
    need(cfg["Q38_PROFILE_STEP"] == "1" and slot in cfg.get("Q38_PROFILE_MAP", "4:5,5:3").split(","),
         "profile slot")
    records, signature, receipts = [], None, []
    for rank, ref in enumerate(prev["ranks"]):
        hook = root / f"six{rank}.json"
        worker = audit["ranks"][rank]
        need(worker["rank"] == rank and worker["hook"] == sha(hook), "worker receipt")
        counts = read(hook)["counts"]
        win, digest = ov.windows(root, cap, arm, rank)
        need(ref["rank"] == rank and digest == ref["windows_sha"] and len(win) == len(ref["steps"]),
             "window receipt")
        need(win[0]["step"] == int(cfg.get("Q38_PROFILE_START", 1))
             and len(win) == int(cfg.get("Q38_PROFILE_WINDOWS", 1 if cap["batch"] == 1 else 2)),
             "window range")
        sources = [ov.intervals(p) for p in ov.profiles(root, rank)]
        need([s[2] for s in sources] == old["sources"][rank], "export digest changed")
        receipts.append(dict(rank=rank, windows_sha=digest, hook_sha=worker["hook"],
                             exports=[{k: s[2][k] for k in ("task_sha", "trace_sha", "comm_sha")}
                                      for s in sources]))
        local = []
        for w, expected in zip(win, ref["steps"]):
            matches = [(i, ov.aggregate(spans, check, w)) for i, (spans, check, _) in enumerate(sources)]
            (idx, whole), = [m for m in matches if m[1]]
            need(dict(whole, source=idx) == expected, "window totals changed")
            n = w["tokens"]
            order = "OD"
            if n==512 and arm==3 and counts.get("4/pipe30/captures"):
                need(counts["4/pipe30/captures"]==64,"incomplete split tail")
                order = "OOD"
            # Narrow decode windows have one O and one down per layer. The
            # chunk counters apply only to split prefill/mixed projections.
            if w["phase"] != "decode" and arm == 3 and n >= int(cfg["Q38_TP_MIN"]):
                order = layer22.schedule(cfg, counts, cap["layout"]["steps"], n)["order"]
            local.append((w, order, partition(sources[idx][0], w, order, whole), whole))
        sig = [(tuple(w[k] for k in ov.LABELS), order) for w, order, _, _ in local]
        need(signature is None or sig == signature, "TP layout differs across ranks")
        signature = sig
        need({k: sum(x[3][k] for x in local) for k in ov.FIELDS} == ref["sum_us"], "rank totals changed")
        records.append(local)
    need({k: mean(r["sum_us"][k] for r in prev["ranks"]) for k in ov.FIELDS} == prev["mean_sum_us"],
         "TP4 totals changed")
    result = []
    for group in zip(*records):
        windows, orders, ranks, steps = zip(*group)
        result.append(summarize(windows, orders[0], ranks, steps))
    return dict(schema=1, arm=arm, batch=cap["batch"], prompt_tokens=cap["prompt_tokens"],
                workers=4, compared_tokens=cap["visible_tokens"], token_mismatches=0,
                timing_sha=old["timing_sha"], capture_sha=old["capture_sha"],
                overlap_sha=sha(root / "overlap21.json"), audit_sha=sha(root / "audit21.json"),
                receipts=receipts, steps=result, notes=[
                    "Vectors follow ranks 0..3. Layer and call indices are zero-based. O/D inferred by launch order.",
                    "Spread is max minus min across ranks per ordinal. Offset spread includes window origin differences.",
                    "Communication start is a trace observation, not input readiness. Cross-rank wait is unmeasured.",
                    "Pre spans previous local end to current start, cycle to current end. Call 0 starts at the window.",
                    "A negative pre-duration correlation or contracting spread suggests compensation, not its cause.",
                    "Uncovered excludes compute overlap. Gap excludes compute, DMA and HCCL. Neither measures CPU wait.",
                    "These are profiled windows only. Do not infer end-to-end throughput or numerical parity from them."])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--arm", type=int, choices=(3, 5), default=3)
    args = cli.parse_args()
    report = analyze(args.folder, args.arm)
    dest = args.folder / ("rank30.json" if args.arm == 3 else "rank30-arm5.json")
    dest.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    for s in report["steps"]:
        print("step", s["step"], s["phase"], "tokens", s["tokens"], "calls", s["calls_per_rank"],
              "duration spread us", s["call_spread_us"]["duration"], "r", s["pre_duration_within_call_r"])
