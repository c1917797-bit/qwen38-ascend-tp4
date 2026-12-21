# SPDX-License-Identifier: Apache-2.0
"""Layer attribution for the pinned 64-layer Qwen TP4 arm-3 prefill capture.

Copy beside overlap21.py and msprof20.py. Run after the single-arm export:
    python -B bench/overlap21.py results/TAG --export --arms 3
    python -B bench/layer22.py results/TAG

The role of each AllReduce is inferred from the checked dispatch order.
The exported event names alone do not identify O and down. An input
AddRMSNorm begins each layer after the first. The first and last layer
include their window's leading and trailing margins. A pre-norm gap means
the interval between the previous device compute and that norm's start.
Concurrent communication in this gap is an observation, not a measured
CPU wait, a causal attribution, or a guaranteed speedup.
"""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import overlap30 as ov
from overlap30 import need, read, sha


NL = 64
ATTN = {"gateddeltarule": "gdn", "fusedinferattentionscore": "full"}
CORE = {"matmul", "gemm"}
META = {"rank", "step", "tokens", "layer", "attention", "chunks", "order"}


def merge(events):
    out = []
    for a, b, *_ in sorted(events):
        if a >= b:
            continue
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def width(events):
    return sum(b-a for a, b in merge(events))


def shared(x, y):
    return width(x) + width(y) - width(x+y)


def schedule(cfg, counts, steps, n):
    """AllReduce launch order and projection counts from the verified worker."""
    impl, fast = cfg["Q38_TP_IMPL"], cfg.get("Q38_TP_FAST", "off")
    need(n >= int(cfg["Q38_TP_MIN"]) and cfg["Q38_TP_PROJ"] == "out,down",
         f"no joint projection coverage at {n} rows")
    calls = NL * steps.count(n)
    for role in ("out", "down"):
        need(counts.get(f"4/eager/ac/tp_{impl}_{role}/{n}") == calls, "TP projection counts")
    cross = impl == "cross"
    if cross:
        need(fast in ("off", "pack", "tri", "wave", "skew"), "unsupported cross order")
        k, rem = divmod(counts[f"4/cross/chunks/{n}"], calls)
        need(not rem and k > 0, "invalid cross chunk count")
    else:
        need(impl == "asyncout" and fast == "off", "unsupported TP order")
        limit = int(cfg["Q38_TP_CHUNK"])
        k = (n+limit-1)//limit
        need(1 <= k <= 2, "asyncout chunk count")
    order = "O"*k+"D"*k
    if fast == "wave":
        need(k in (2, 3), "unrecognized wave")
        if k == 3:
            order = "OODODD"
    return dict(order=order, post=k if cross else 1, out_mm=min(2, k) if fast != "off" else k)


def gaps_before(compute, norms):
    gaps = []
    for a, *_ in norms:
        last = max(b for x, b, *_ in compute if x < a)
        if last < a:
            gaps.append((last, a))
    return gaps


def layer(tasks, lo, hi, plan, index):
    """Return one layer in integer nanoseconds. Require the exact decoder topology."""
    order, p, k = plan["order"], plan["post"], plan["order"].count("O")
    comp = [s for s in tasks if s[2] == "compute"]
    comm = [s for s in tasks if s[2] == "comm"]
    norms = [s for s in comp if s[3] == "addrmsnorm"]
    posts = norms[int(index > 0):]
    acts = [s for s in comp if s[3] == "swiglu"]
    anchors = [s for s in comp if s[3] in ATTN]
    mm = [s for s in comp if "matmul" in s[3] or "gemm" in s[3]]
    dense = [s for s in mm if s[3] in CORE]
    tag = f"layer {index} ({len(comm)} AR, {len(posts)} post, {len(acts)} SwiGLU, {len(anchors)} attn)"
    need(len(anchors) == 1 and len(comm) == 2*k and len(posts) == len(acts) == p, tag)
    need(all(ov.key(s[3]) == "hcomallreduce" for s in comm) and
         width(comm) == sum(b-a for a, b, *_ in comm), tag+" non-serial HCCL")
    need(all(lo <= a < b <= hi for a, b, *_ in comp+comm), tag+" straddling task")
    attn = anchors[0]
    output = [s for s in dense if attn[1] <= s[0] < posts[0][0]]
    need(len(output) == plan["out_mm"], tag+f" O GEMMs {len(output)}")
    gates, downs = [], []
    for j, (norm, act) in enumerate(zip(posts, acts)):
        stop = posts[j+1][0] if j+1 < p else hi
        gate = [s for s in dense if norm[1] <= s[0] < act[0]]
        down = [s for s in dense if act[1] <= s[0] < stop]
        need(len(gate) == 1 and len(down) == k//p, tag+f" FFN {j}: {len(gate)}/{len(down)}")
        gates.extend(gate)
        downs.extend(down)
    o = [s for s, role in zip(comm, order) if role == "O"]
    d = [s for s, role in zip(comm, order) if role == "D"]
    for j in range(k):
        need(output[min(j, len(output)-1)][1] <= o[j][0] and o[j][1] <= posts[min(j, p-1)][0],
             tag+f" O{j} violates producer/consumer order")
        need(downs[j][1] <= d[j][0], tag+f" Down{j} precedes producer")
    post_gaps = gaps_before(comp, posts)
    next_gap = gaps_before(comp, [(hi,)]) if index < NL-1 else []
    result = dict(span=hi-lo, compute_union=width(comp), comm_union=width(comm),
                  comm_overlap_compute=shared(comm, comp), comm_no_compute=width(comm)-shared(comm, comp),
                  matmul_union=width(mm), comm_overlap_matmul=shared(comm, mm),
                  o_mm=width(output), gate_mm=width(gates), down_mm=width(downs),
                  post_norm=width(posts), input_norm=width(norms[:int(index > 0)]),
                  post_gap=width(post_gaps), post_gap_o=shared(post_gaps, o),
                  post_gap_down=shared(post_gaps, d), next_input_gap=width(next_gap),
                  next_input_gap_down=shared(next_gap, d))
    for name, calls in (("o", o), ("down", d)):
        result[name+"_comm"] = width(calls)
        result[name+"_uncovered"] = width(calls)-shared(calls, comp)
        result[name+"_with_mm"] = shared(calls, mm)
        result[name+"_with_post"] = shared(calls, posts)
        result[name+"_with_gate_mm"] = shared(calls, gates)
        result[name+"_with_down_mm"] = shared(calls, downs)
    result["first_o_uncovered"] = width(o[:1])-shared(o[:1], comp)
    result["last_down_uncovered"] = width(d[-1:])-shared(d[-1:], comp)
    need(result["o_uncovered"]+result["down_uncovered"] == result["comm_no_compute"],
         tag+" AR partition")
    return ATTN[attn[3]], result


def segment(spans, w, plan, whole):
    lo, hi = w["start_ns"], w["end_ns"]
    events = [s for s in spans if s[0] < hi and lo < s[1] and s[2] != "dma"]
    need(not any(s[2] == "mixed" for s in events), "fused collective cannot be decomposed")
    norms = [s[0] for s in events if s[2:] == ("compute", "addrmsnorm")]
    p = plan["post"]
    need(len(norms) == NL*(p+1)-1, f"AddRMSNorm count {len(norms)}, expected {NL*(p+1)-1}")
    bounds = [lo] + norms[p::p+1] + [hi]
    rows = []
    cursor = 0
    for index, (start, end) in enumerate(zip(bounds, bounds[1:])):
        first = cursor
        while cursor < len(events) and events[cursor][0] < end:
            cursor += 1
        kind, data = layer(events[first:cursor], start, end, plan, index)
        rows.append(dict(rank=w["rank"], step=w["step"], tokens=w["tokens"], layer=index,
                         attention=kind, chunks=plan["order"].count("O"), order=plan["order"],
                         **{name+"_us": t/1000 for name, t in data.items()}))
    need(len(rows) == NL and sum(r["attention"] == "full" for r in rows) == 16,
         "expected 48 GDN and 16 full-attention layers")
    for k in ov.FIELDS[:7]:
        need(abs(sum(r[k] for r in rows)-whole[k]) < 0.001, "window reconciliation "+k)
    return rows


def analyze(root):
    cap = ov.validate(root)
    path = root/"overlap21.json"
    old = read(path)
    need(old["capture_sha"] == sha(root/"capture.json") and old["timing_sha"] == cap["timing_sha256"]
         and list(old["arms"]) == ["3"], "expected the same single-arm export")
    audit_path = root/"audit22.json" if (root/"audit22.json").exists() else root/"audit21.json"
    audit = read(audit_path)
    need(all(audit[key] == cap[key] for key in cap if key != "rows"), "capture receipt")
    cfg = audit["prototype"]["configuration"]
    need(cfg["Q38_PROFILE_STEP"] == "1" and cfg["Q38_PROFILE_MAP"] == "5:3", "profile slot")
    rows, signature = [], None
    for rank in range(4):
        hooks = root/f"six{rank}.json"
        r = audit["ranks"][rank]
        need(r["rank"] == rank and r["hook"] == sha(hooks), "worker receipt")
        counts = read(hooks)["counts"]
        win, digest = ov.windows(root, cap, 3, rank)
        prev = old["arms"]["3"]["ranks"][rank]
        need(prev["rank"] == rank and digest == prev["windows_sha"] and
             len(prev["steps"]) == len(win), "rank windows")
        folder, = ov.profiles(root, rank)
        spans, check, source = ov.intervals(folder)
        need([source] == old["sources"][rank], "export digest changed")
        records = []
        for w, expected in zip(win, prev["steps"]):
            whole = ov.aggregate(spans, check, w)
            need(whole and dict(whole, source=0) == expected, "window totals changed")
            plan = schedule(cfg, counts, cap["layout"]["steps"], w["tokens"])
            records.extend(segment(spans, w, plan, whole))
        sig = [(r["step"], r["tokens"], r["attention"], r["order"]) for r in records]
        need(signature is None or sig == signature, "TP layout differs")
        signature = sig
        rows.extend(records)
    cols = list(rows[0])
    def totals(group):
        return {key: round(sum(r[key] for r in group)/4, 6) for key in cols if key not in META}
    sums = totals(rows)
    for key in ov.FIELDS[:7]:
        need(abs(sums[key]-old["arms"]["3"]["mean_sum_us"][key]) < 0.001, "aggregate "+key)
    out = root/"layer22.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)
    steps = []
    for step in sorted({r["step"] for r in rows}):
        group = [r for r in rows if r["step"] == step]
        steps.append(dict(step=step, tokens=group[0]["tokens"], order=group[0]["order"],
                          mean_sum_us=totals(group)))
    return dict(schema=1, arm=3, tp=cfg["Q38_TP_IMPL"], fast=cfg.get("Q38_TP_FAST", "off"),
                workers=4, rows=len(rows), layers_per_window=NL, compared_tokens=cap["visible_tokens"],
                timing_sha=cap["timing_sha256"], overlap_sha=sha(path), audit_sha=sha(audit_path),
                csv_sha=sha(out), mean_sum_us=sums, steps=steps,
                notes=["Serial AllReduce roles inferred from the verified launch schedule and task ordering.",
                       "Each total sums windows and layers within rank, then averages four ranks.",
                       "Exposed communication and pre-norm gaps do not establish causal waiting."])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    report = analyze(args.folder)
    (args.folder/"layer22.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
    print("TP4 layer rows", report["rows"], "rank-average sums (ms)")
    for step in report["steps"]:
        print(step["step"], step["tokens"], step["order"],
              {k:round(v/1000, 3) for k,v in step["mean_sum_us"].items()
               if k in ("o_uncovered_us", "down_uncovered_us", "post_gap_o_us", "next_input_gap_down_us",
                        "last_down_uncovered_us", "matmul_union_us", "post_norm_us")})
