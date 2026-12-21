"""Export and audit the v21 TP4 prefill, mixed and narrow decode msprof windows.

Under the pinned release image, after returning TP4 to the scheduler:
    python -B analysis/overlap30.py results/<tag> --export
Repeat offline (with exports present) without --export. Each measurement
is the sum of the captured windows within one rank, then averaged over four
ranks. These durations are diagnostics, never end-to-end benchmark timings.
"""
import argparse
import collections
import concurrent.futures
import csv
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
from msprof20 import Bucket, key, read_tasks


W = Path(__file__).resolve().parents[1]
FIELDS = ("span_us", "compute_union_us", "comm_union_us", "comm_overlap_compute_us",
          "comm_no_compute_us", "matmul_union_us", "comm_overlap_matmul_us",
          "mixed_union_us", "dma_union_us", "gap_us")
LABELS = ("step", "tokens", "actual_tokens", "prefill_tokens", "num_prefills", "num_decodes", "phase")


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ns(x):
    return int((Decimal(str(x)) * 1000).to_integral_value())


def read(path):
    return json.loads(path.read_bytes())


def profiles(root, rank):
    paths = sorted((root / f"msprof-rank{rank}").glob("PROF_*"))
    need(1 <= len(paths) <= 2 and all(p.is_dir() for p in paths),
         f"rank {rank}: expected one or two raw capture directories")
    return paths


def export(root):
    tool = Path(os.environ["ASCEND_HOME_PATH"]) / "tools/profiler/bin/msprof"
    need(tool.is_file() and "cann-9.2.1" in str(tool), "expected release CANN 9.2.1 msprof")
    env = dict(os.environ)
    env["PATH"] = f"{W}/build-support/bin:{tool.parent}:" + env["PATH"]

    def one(rank):
        for i, folder in enumerate(profiles(root, rank)):
            with (root / f"export-rank{rank}-{i}.log").open("wb") as out:
                subprocess.run([str(tool), "--export=on", "--output=" + str(folder)],
                               env=env, stdout=out, stderr=subprocess.STDOUT, check=True)

    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        list(pool.map(one, range(4)))


def validate(root):
    cap = read(root / "capture.json")
    raw = root / "timing.jsonl"
    trials = [json.loads(row) for row in raw.read_bytes().splitlines()]
    bs, prompt = cap["batch"], cap["prompt_tokens"]
    steps = cap["layout"]["steps"]
    need(bs in (1, 32) and prompt in (4096, 8192) and cap["output_tokens"] == 16,
         "unexpected workload")
    need(cap["workers"] == 4 and cap["repeats"] == 0 and not (root/"rejected.json").exists(),
         "dedicated TP4 profiling generation required")
    need(cap["timing_sha256"] == sha(raw) and trials == cap["rows"], "timing receipt")
    need(cap["input_equal"] and cap["output_equal"] and cap["token_mismatches"] == cap["mismatches"] == 0
         and cap["visible_tokens"] == cap["compared_token_count"] == (len(trials)-1)*bs*16
         and cap["qkv_checked"] > 0, "missing parity evidence")
    need(sum(steps) == bs*(prompt+15) and all(t > 0 for t in steps), "scheduler coverage")
    need([r["arm"] for r in trials] == [1, 6, 4, 5, 3], "unexpected profile schedule")
    for slot, r in enumerate(trials, 1):
        need(r["slot"] == slot and r["phase"] == ("verify" if slot < 4 else "warmup")
             and r["steps"] == steps and r["matched_ranks"] == 4 and r["token_mismatches"] == 0
             and r["output_ids"] == bs*16 and r["batch"] == bs, "unsafe profile trial")
    return cap


def windows(root, cap, arm, rank):
    path = root / f"arm{arm}" / f"msprof-rank{rank}" / "windows.json"
    rows = read(path)
    need(isinstance(rows, list) and len(rows) in (1, 2), "window count")
    for i, w in enumerate(rows):
        need(w["slot"] == {5: 4, 3: 5}[arm] and w["arm"] == arm and w["rank"] == rank
             and w["windows"] == len(rows), "window identity")
        need(w["start_ns"] < w["end_ns"] and (not i or rows[i-1]["end_ns"] <= w["start_ns"]),
             "invalid or overlapping windows")
        t = w["step"]
        need(t == rows[0]["step"]+i and 1 <= t <= len(cap["layout"]["steps"])
             and w["tokens"] == cap["layout"]["steps"][t-1], "measured token width mismatch")
        if w["phase"]=="decode":
            need(w["num_decodes"]==w["tokens"]==w["actual_tokens"] and
                 0<w["num_decodes"]<=cap["batch"] and w["num_prefills"]==w["prefill_tokens"]==0,"decode window")
        else:
            need(0 < w["prefill_tokens"] and w["prefill_tokens"]+w["num_decodes"] == w["actual_tokens"]
                 and w["actual_tokens"] <= w["tokens"] and w["num_prefills"] > 0
                 and w["num_decodes"] >= 0 and w["num_decodes"]+w["num_prefills"] <= cap["batch"]
                 and w["phase"] == ("mixed" if w["num_decodes"] else "prefill"), "GDN metadata")
    return rows, sha(path)


def intervals(folder):
    tasks, = folder.rglob("task_time*.csv")
    trace, = folder.rglob("msprof*.json")
    stats, = folder.rglob("communication_statistic*.csv")
    by_device, ignored = read_tasks([tasks])
    (device, ordered), = by_device.items()
    # Ignore task_time's HCCL proxies; use Communication on the profiler clock.
    spans = [s for s in ordered if s[2] in ("compute", "mixed", "dma")]
    events = read(trace)
    pids = {v["args"]["name"]: v["pid"] for v in events if v["name"] == "process_name"}
    comm = pids["Communication"]
    overlap = pids["Overlap Analysis"]
    counts, totals, check = collections.Counter(), collections.Counter(), []
    for v in events:
        if v["ph"] != "X" or v["pid"] not in (comm, overlap):
            continue
        name = v["name"]
        start, length = ns(v["ts"]), ns(v["dur"])
        if v["pid"] == overlap:
            check.append((start, start+length, name))
        elif name.lower().startswith("hcom_"):
            name = name.split("__")[0].rstrip("_")
            counts[key(name)] += 1
            totals[key(name)] += length
            spans.append((start, start+length, "comm", name))
    with stats.open(encoding="utf-8-sig", newline="") as stream:
        entries = list(csv.DictReader(stream))
    expected, duration = collections.Counter(), collections.Counter()
    for row in entries:
        name = key(row["OP Type"])
        expected[name] += int(row["Count"])
        duration[name] += ns(row["Total Time(us)"])
    need(counts and counts == expected, f"HCCL call counts {counts} vs {expected}")
    need(all(abs(totals[k]-duration[k]) < 50000 for k in counts), "communication_statistic time")
    need(check, "missing CANN Overlap Analysis")
    return sorted(spans), check, dict(task_sha=sha(tasks), trace_sha=sha(trace), comm_sha=sha(stats),
                                      counts=dict(counts), ignored=ignored, export_device=device)


def aggregate(spans, check, w):
    start, end = w["start_ns"], w["end_ns"]
    all_tasks = Bucket(start, end)
    matrix = Bucket(start, end)
    for a, b, family, name in spans:
        if a >= end:
            break
        if b <= start:
            continue
        all_tasks.add(a, b, family, name)
        if family == "comm" or (family == "compute" and ("matmul" in name or "gemm" in name)):
            matrix.add(a, b, family, name)
    if not all_tasks.counts["comm"]:
        return None
    info = all_tasks.report({"compute", "comm"}, 18)
    expected = collections.Counter()
    for a, b, name in check:
        expected[name] += max(0, min(b, end)-max(a, start))
    for k, label in (("comm_union_us", "Communication"), ("comm_no_compute_us", "Communication(Not Overlapped)")):
        need(abs(info[k] - expected[label]/1000) <= 10,
             f"window {w['step']} {label}: {info[k]} vs {expected[label]/1000} us")
    mat = matrix.report({"compute", "comm"}, 0)
    calls = {name: n for (family, name), n in all_tasks.calls.items() if family == "comm"}
    need(info["compute_tasks"] >= 500 and info["comm_tasks"] >= 128, "incomplete TP4 layer window")
    if w["arm"] == 5:
        need(sum(n for name, n in calls.items() if key(name) == "hcomallreduce") == 128,
             "expected 128 native AllReduce calls")
    info.update({k:w[k] for k in LABELS})
    info.update(comm_calls=calls, matmul_union_us=mat["compute_union_us"],
                comm_overlap_matmul_us=mat["comm_overlap_compute_us"],
                cann_us={k: v/1000 for k, v in expected.items() if v})
    return info


def report(root, arms=(5, 3)):
    cap = validate(root)
    need(len(arms) == len(set(arms)) and set(arms) <= {3, 5} and arms, "invalid arm selection")
    reference = None
    meta, ranks = [], {arm: [] for arm in arms}
    for rank in range(4):
        sources = [intervals(p) for p in profiles(root, rank)]
        meta.append([s[2] for s in sources])
        used = set()
        for arm in arms:
            rows, receipt = windows(root, cap, arm, rank)
            shape = [[w[k] for k in LABELS] for w in rows]
            reference = reference or shape
            need(reference == shape, "sampled steps differ across arms or ranks")
            steps = []
            for w in rows:
                choices = [(idx, aggregate(spans, check, w))
                           for idx, (spans, check, _) in enumerate(sources)]
                (idx, step), = [s for s in choices if s[1] is not None]
                step["source"] = idx
                used.add(idx)
                steps.append(step)
            summary = {k:sum(s[k] for s in steps) for k in FIELDS}
            ranks[arm].append(dict(rank=rank, windows_sha=receipt, steps=steps, sum_us=summary))
            print("rank", rank, "arm", arm, "widths", [s["tokens"] for s in steps],
                  "collectives", [s["comm_tasks"] for s in steps],
                  "sum_ms", [round(summary[k]/1000, 3) for k in FIELDS[:5]])
        if len(arms) == 2:
            need(len(used) == len(sources), "unmatched exported profile")
    result = dict(schema=1, batch=cap["batch"], prompt_tokens=cap["prompt_tokens"],
                  capture_sha=sha(root/"capture.json"), timing_sha=cap["timing_sha256"],
                  token_mismatches=0, compared_tokens=cap["visible_tokens"], sources=meta, arms={})
    for arm, records in ranks.items():
        by_rank = {k:mean(r["sum_us"][k] for r in records) for k in FIELDS}
        result["arms"][str(arm)] = dict(mean_sum_us=by_rank, ranks=records)
        print("arm", arm, "first step rank 0", records[0]["steps"][0]["top"][:9])
    if len(arms) == 2:
        ref, test = [result["arms"][str(n)]["mean_sum_us"] for n in (5, 3)]
        result["sampled_window_reduction_pct"] = 100*(1-test["span_us"]/ref["span_us"])
        result["uncovered_comm_saved_us"] = ref["comm_no_compute_us"]-test["comm_no_compute_us"]
        print("sampled window reduction (%)", round(result["sampled_window_reduction_pct"], 3))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--export", action="store_true", help="run CANN msprof export before analysis")
    parser.add_argument("--arms", type=int, nargs="+", default=[5, 3])
    args = parser.parse_args()
    validate(args.folder)
    if args.export:
        export(args.folder)
    data = report(args.folder, args.arms)
    with (args.folder / "overlap21.json").open("w", encoding="utf-8") as f:
        json.dump(data, f, allow_nan=False)
