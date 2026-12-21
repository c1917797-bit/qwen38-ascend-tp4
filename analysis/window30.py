# SPDX-License-Identifier: Apache-2.0
"""Verify downloaded TP4 receipts and emit one CSV row per measured window.

python -B bench/window30.py results/ms4s results/sw4s -o evidence/windows30.csv

The export and window hashes are compared across receipts. The raw traces
remain on the profiling host. Per-call quantiles and correlations come from
rank30.json and cannot be re-derived from the downloaded aggregate files.
Times are diagnostic. Device timestamps are never compared across ranks.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean
import sys

import layer22
import overlap30 as ov
from overlap30 import need, read, sha


FIELDS = ("span_us", "compute_union_us", "comm_union_us", "comm_overlap_compute_us",
          "comm_no_compute_us", "dma_union_us", "gap_us")


def digest(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value)


def check_window(w, cap, index):
    n = w["tokens"]
    need(1 <= index <= len(cap["layout"]["steps"]) and w["step"] == index
         and cap["layout"]["steps"][index-1] == n, "scheduler step")
    p, d, a = w["num_prefills"], w["num_decodes"], w["actual_tokens"]
    need(0 <= d and 0 <= p and 0 < d+p <= cap["batch"] and 0 < a <= n
         and w["prefill_tokens"] == a-d, "token counts")
    if w["phase"] == "decode":
        need(p == 0 and d == n == a, "decode window")
    else:
        need(p > 0 and a > d and w["phase"] == ("mixed" if d else "prefill"), "prefill window")
    need(w["clock"]["absolute_comparison"] is False, "absolute clock claim")
    need(len(w["rank_us"]) == 4 and w["interior_calls"] == w["calls_per_rank"]-1
         and 0 <= w["cycle_spread_smaller_than_pre"] <= w["interior_calls"], "rank count")
    corr = w["pre_duration_within_call_r"]
    need(corr is None or -1 <= corr <= 1, "invalid correlation")
    for group in ("call_spread_us", "interior_spread_us"):
        for stats in w[group].values():
            need(0 <= stats["p50"] <= stats["p95"] <= stats["p99"] <= stats["max"] < math.inf,
                 "invalid spread quantiles")


def check_rank(w, s, rank, counts, cfg, steps, files):
    need(all(s[k] == w[k] for k in ov.LABELS), "rank window metadata")
    n = w["tokens"]
    order = "OD"
    if w["phase"] != "decode" and n >= int(cfg["Q38_TP_MIN"]):
        order = layer22.schedule(cfg, counts, steps, n)["order"]
    elif n == 512 and counts.get("4/pipe30/captures"):
        need(counts["4/pipe30/captures"] == 64, "split tail coverage")
        order = "OOD" if "pipe_flow.py" in files else "OODD"
    need(w["order"] == order and w["calls_per_rank"] == 64*len(order) == s["comm_tasks"]
         and sum(v for k, v in s["comm_calls"].items() if ov.key(k) == "hcomallreduce") == s["comm_tasks"]
         and s["comm_task_us"] == s["comm_union_us"] and not s["mixed_union_us"], "AllReduce schedule")
    vals = w["rank_us"][rank]
    need(vals == {k: s[k] for k in FIELDS} and all(0 <= v <= s["span_us"] < math.inf for v in vals.values()),
         "rank totals")
    need(abs(s["comm_overlap_compute_us"] + s["comm_no_compute_us"] - s["comm_union_us"]) < 1e-6
         and abs(s["gap_us"] + s["all_union_us"] - s["span_us"]) < 1e-6, "interval accounting")
    roles = {role + str(order[:j].count(role)) for j, role in enumerate(order)}
    need(set(w["roles"]) == roles, "projection roles")
    vectors = [r["uncovered_sum_by_rank_us"] for r in w["roles"].values()]
    need(all(len(v) == 4 and v[rank] >= 0 for v in vectors)
         and abs(sum(v[rank] for v in vectors) - s["comm_no_compute_us"]) < 1e-6, "role totals")


def summarize(tag, cap, w):
    totals = w["rank_us"]
    spreads = {k: round(max(v[k] for v in totals) - min(v[k] for v in totals), 3) for k in FIELDS}
    need(spreads == w["rank_spread_us"], "TP4 spread")
    return dict(tag=tag, batch=cap["batch"], prompt=cap["prompt_tokens"], step=w["step"], phase=w["phase"],
                tokens=w["tokens"], decodes=w["num_decodes"], order=w["order"], ar_per_rank=w["calls_per_rank"],
                **{"mean_"+k: round(mean(v[k] for v in totals), 3) for k in FIELDS},
                **{"spread_"+k: spreads[k] for k in ("span_us", "compute_union_us", "comm_no_compute_us", "gap_us")},
                p95_ar_spread_us=w["call_spread_us"]["duration"]["p95"],
                p95_pre_gap_spread_us=w["interior_spread_us"]["pre_gap"]["p95"],
                pre_duration_r=w["pre_duration_within_call_r"])


def analyze(root):
    cap = ov.validate(root)
    audit = read(root / "audit21.json")
    ref = read(root / "reference_hashes.json")
    old = read(root / "overlap21.json")
    data = read(root / "rank30.json")
    bs, prompt, steps = cap["batch"], cap["prompt_tokens"], cap["layout"]["steps"]
    need(audit["tag"] == root.name and all(audit[k] == cap[k] for k in cap if k != "rows"), "audit receipt")
    need(ref == audit["reference"] and ref["batch"] == bs and ref["samples"] == bs*16
         and ref["source"] == "native_eager" and all(digest(ref[k]) for k in ("prompt_digest", "output_digest")),
         "native reference")
    need(digest(cap["guard"]) and cap["qkv_checked"] == cap["qkv_verify_bf16_elements"] == 4*sum(steps)*16*3584
         and all(digest(cap["qkv_audit_sha256"][str(i)]) for i in range(4)), "BF16 coverage")
    need(data["audit_sha"] == sha(root / "audit21.json") and data["overlap_sha"] == sha(root / "overlap21.json")
         and data["workers"] == 4 and data["arm"] == 3, "rank30 provenance")
    capture_sha = sha(root / "capture.json")
    for doc in (old, data):
        need(doc["schema"] == 1 and doc["batch"] == bs and doc["prompt_tokens"] == prompt
             and doc["capture_sha"] == capture_sha and doc["timing_sha"] == cap["timing_sha256"]
             and doc["token_mismatches"] == 0 and doc["compared_tokens"] == cap["visible_tokens"], "capture hash")
    prototype = json.dumps(audit["prototype"], sort_keys=True).encode()
    need(hashlib.sha256(prototype).hexdigest() == audit["identity"], "audit identity")
    cfg = audit["prototype"]["configuration"]
    need(cfg["Q38_PROFILE_STEP"] == "1" and "5:3" in cfg["Q38_PROFILE_MAP"].split(",")
         and int(cfg["Q38_BATCH"]) == bs and int(cfg["Q38_LONG_PROMPT"]) == prompt, "profile configuration")
    first = int(cfg.get("Q38_PROFILE_START", 1))
    count = int(cfg.get("Q38_PROFILE_WINDOWS", 1 if bs == 1 else 2))
    windows = data["steps"]
    need(len(windows) == count and count in (1, 2), "window count")
    for i, w in enumerate(windows, first):
        check_window(w, cap, i)
    arm = old["arms"]["3"]
    need(len(audit["ranks"]) == len(old["sources"]) == len(arm["ranks"]) == len(data["receipts"]) == 4,
         "TP4 receipts")
    for i, worker in enumerate(audit["ranks"]):
        r, receipt, src = arm["ranks"][i], data["receipts"][i], old["sources"][i]
        hook = root / f"six{i}.json"
        need(i == worker["rank"] == receipt["rank"] == r["rank"]
             and sha(hook) == worker["hook"] == receipt["hook_sha"], "worker hash")
        six = read(hook)
        need(worker["checked"] == sum(six["checked_bytes"].values()) > 0, "checked bytes")
        need(len(r["steps"]) == count and digest(r["windows_sha"]) and receipt["windows_sha"] == r["windows_sha"],
             "window hashes")
        exports = [{k: s[k] for k in ("task_sha", "trace_sha", "comm_sha")} for s in src]
        need(1 <= len(src) <= 2 and exports == receipt["exports"]
             and all(digest(h) for export in exports for h in export.values()), "export hashes")
        for w, s in zip(windows, r["steps"]):
            need(0 <= s["source"] < len(src), "export index")
            check_rank(w, s, i, six["counts"], cfg, steps, audit["prototype"].get("files",{}))
        need(r["sum_us"] == {k: sum(s[k] for s in r["steps"]) for k in ov.FIELDS}, "window totals")
    need(arm["mean_sum_us"] == {k: mean(r["sum_us"][k] for r in arm["ranks"]) for k in ov.FIELDS}, "TP4 mean")
    return cap, ref, [summarize(root.name, cap, w) for w in windows]


def report(folders):
    need(folders and len({f.name for f in folders}) == len(folders), "empty or duplicate tags")
    references, rows = {}, []
    for root in folders:
        cap, ref, group = analyze(root)
        workload = (cap["batch"], cap["prompt_tokens"])
        baseline = (ref, cap["guard"], cap["runtime"], cap["layout"])
        need(references.setdefault(workload, baseline) == baseline, "different reference or layout for same workload")
        rows.extend(group)
    return rows


def emit(rows, stream):
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folders", type=Path, nargs="+")
    cli.add_argument("-o", "--output", type=Path)
    args = cli.parse_args()
    rows = report(args.folders)
    if args.output:
        need(args.output.suffix.lower() == ".csv", "expected CSV destination")
        with args.output.open("w", newline="", encoding="utf-8") as handle:
            emit(rows, handle)
    else:
        emit(rows, sys.stdout)
