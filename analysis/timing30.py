"""Offline TP4 hosttap30 analysis. Run with results/h4s results/h4b --summary."""
import argparse
import hashlib
import json
import struct
from pathlib import Path
from statistics import median

REC = struct.Struct("<6I14Q")
NAMES = ("host", "thread_cpu", "runnable", "residual")
COLS = [*NAMES, *("spread_" + k for k in NAMES)]


def need(condition, message):
    if not condition:
        raise ValueError(message)


def read_run(folder):
    raw = (folder / "timing.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    sha = {"timing.jsonl": hashlib.sha256(raw).hexdigest()}
    if (folder / "completed.json").exists():
        doc = json.loads((folder / "completed.json").read_bytes())
        need(sha["timing.jsonl"] == doc["timing_sha256"] and rows == doc["rows"], "changed timing")
    need(rows and not (folder / "rejected.json").exists(), "no accepted run")
    widths = rows[0]["steps"]
    bs = rows[0]["batch"]
    need(bs in (1, 32) and sum(widths) in [bs*(n+15) for n in (4096, 8192)], "workload")
    need(all(r["slot"] == i and r["batch"] == bs and r["output_ids"] == 16*bs
             and r["steps"] == widths and r["matched_ranks"] == 4 and not r["token_mismatches"]
             for i, r in enumerate(rows, 1)), "inconsistent timing rows")
    taps = []
    for rank in range(4):
        name = f"host{rank}.dat"
        data = (folder / name).read_bytes()
        sha[name] = hashlib.sha256(data).hexdigest()
        n = len(rows)*len(widths)*8
        need(len(data) % REC.size == 0 and len(data) >= n*REC.size and
             not any(memoryview(data)[n*REC.size:]), f"{name} truncated or extra data")
        records = []
        last = 0
        for j, v in enumerate(REC.iter_unpack(data[:n*REC.size])):
            slot, step = divmod(j//8, len(widths))
            key = (rank, slot+1, rows[slot]["arm"], step+1, j % 8, widths[step])
            need(v[:6] == key, f"{name} record {j} got {v[:6]}, expected {key}")
            need(last <= v[6] < v[13] and v[7] <= v[14], f"{name} time order {j}")
            last = v[13]
            records.append((v[6:13], v[13:]))
        taps.append(records)
    return rows, widths, sha, list(zip(*taps))


def interval(start, end):
    host, cpu, run = [end[i] - start[i] for i in (0, 1, 3)]
    return host, cpu, run, host - cpu - run


def span(a, b):
    return [interval(x, y) for x, y in zip(a, b)]


def total(items):
    return [tuple(map(sum, zip(*rank))) for rank in zip(*items)]


def compact(vec):
    cols = list(zip(*vec))
    return [round(sum(v)/4000) for v in cols] + [round((max(v)-min(v))/1000) for v in cols]


def analyze_row(row, blocks):
    per_group = [[] for _ in range(8)]
    steps, between, spans, peaks = [], [], [], {}
    first = previous = None

    def peak(key, value, rank, step, group=None):
        if key not in peaks or value > peaks[key]["ns"]:
            peaks[key] = dict(ns=value, rank=rank, step=step, group=group)

    for i, width in enumerate(row["steps"], 1):
        part = blocks[(i-1)*8:i*8]
        start = [p[0] for p in part[0]]
        end = [p[1] for p in part[-1]]
        if first is None:
            first = previous = start
        between.append(span(previous, start))
        spans.append(span(start, end))
        previous = end
        groups = []
        for j, block in enumerate(part):
            vec = [interval(a, b) for a, b in block]
            per_group[j].append(vec)
            saved = compact(vec)
            for k, name in enumerate(NAMES):
                values = [v[k] for v in vec]
                peak(name, max(values), values.index(max(values)), i, j)
                peak("spread_"+name, max(values)-min(values), values.index(max(values)), i, j)
            for side, label in enumerate(("start", "end")):
                times = [r[side][0] for r in block]
                skew = max(times)-min(times)
                peak(label+"_skew", skew, times.index(max(times)), i, j)
                saved.append(round(skew/1000))
            groups.append(saved)
        for rank, v in enumerate(between[-1]):
            peak("between", v[0], rank, i)
        steps.append(dict(span=compact(spans[-1]), before=compact(between[-1]), groups=groups))
    entire = span(first, previous)
    groups = [total(g) for g in per_group]
    within = total(spans)
    outside = [row["wall_ns"] - v[0] for v in entire]
    need(total([within, total(between)]) == entire and min(outside) >= 0, "host span reconciliation")
    return dict(slot=row["slot"], arm=row["arm"], round=row["iteration"]+1,
                wall_us=round(row["wall_ns"]/1000), ttft_us=round(row["ttft_ms"]*1000),
                tpot_us=round(row["tpot_ms"]*1000), outside_us=round(sum(outside)/4000),
                span=compact(entire), steps_sum=compact(within), between=compact(total(between)),
                layers_sum=compact(total(groups)), layer_groups=[compact(g) for g in groups],
                rank_span=[[round(t/1000) for t in v] for v in entire], steps=steps, peaks=peaks)


def analyze(folder):
    rows, widths, hashes, blocks = read_run(folder)
    timed = []
    n = len(widths)*8
    for i, row in enumerate(rows):
        if row["phase"] == "timed":
            timed.append(analyze_row(row, blocks[i*n:(i+1)*n]))
    need(timed, "no timed slots")
    for r in timed:
        same = [s for s in timed if s["arm"] == r["arm"]]
        deltas = []
        for i, step in enumerate(r["steps"]):
            for part in ("span", "before"):
                delta = [step[part][j]-median(s["steps"][i][part][j] for s in same) for j in range(4)]
                deltas.append(dict(step=i+1, width=widths[i], part=part, delta=delta))
        r["largest_host_increase"] = max(deltas, key=lambda x:x["delta"][0])
        r["delta_wall_us"] = r["wall_us"]-median(s["wall_us"] for s in same)
    pairs = []
    for i in sorted({r["round"] for r in timed}):
        trials = [r for r in timed if r["round"] == i]
        by_arm = {r["arm"]: r["slot"] for r in trials}
        need(len(by_arm) == len(trials) and {3,5} <= by_arm.keys(), "unpaired round")
        a, b = [rows[by_arm[k]-1]["wall_ns"] for k in (5, 3)]
        pairs.append(dict(round=i, gain_pct=round(100*(a/b-1), 4), passed=10*a >= 13*b,
                          deficit_us=round((13*b-10*a)/13000)))
    return dict(run=folder.name, batch=rows[0]["batch"], widths=widths, sha256=hashes,
                columns_us=COLS, group_columns_us=COLS+["start_skew","end_skew"],
                notes=["Vector entries are four-rank means then max-minus-min, in rounded us.",
                       "rank_span and delta use the first four fields. Delta vs same-arm step medians.",
                       "Group g covers zero-based layers 8g through 8g+7. Step IDs are one-based.",
                       "Span includes all eight groups and gaps within a step. Before excludes prior step.",
                       "wall = outside + steps_sum.host + between.host, within rounding.",
                       "Runnable is schedstat run_delay. Residual = host - thread_cpu - runnable.",
                       "Signed residuals include sampling noise. Host times do not identify device stalls.",
                       "Skew compares same-host monotonic samples. Peaks are single maxima in ns."],
                pairs=pairs, timed=timed)


def summary(doc):
    print(doc["run"], "BS", doc["batch"], "ms, rank means, peak/skew are maxima")
    print("Round gains", " ".join(f"{r['round']}={r['gain_pct']:.2f}%" for r in doc["pairs"]))
    print("rnd arm    wall  dWall   steps       cpu   ready    resid  between outside"
          " maxGap maxSkew  biggest step delta (step/width/part, host cpu ready resid)")
    for r in doc["timed"]:
        d = r["largest_host_increase"]
        times = [r["wall_us"], r["delta_wall_us"], *r["steps_sum"][:4], r["between"][0], r["outside_us"]]
        p = r["peaks"]
        print(f"{r['round']:3} {r['arm']:3}", *(f"{v/1000:7.2f}" for v in times),
              f"{p['between']['ns']/1e6:6.2f}",
              f"{max(p[k]['ns'] for k in ('start_skew','end_skew'))/1e6:7.2f}",
              f"{d['step']}/{d['width']}/{d['part']}", *(f"{v/1000:+.2f}" for v in d["delta"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    for folder in args.folders:
        doc = analyze(folder)
        out = folder / "timing30.json"
        out.write_text(json.dumps(doc, separators=(",", ":"), allow_nan=False)+"\n", encoding="utf-8")
        if args.summary:
            summary(doc)
        else:
            print(out)
