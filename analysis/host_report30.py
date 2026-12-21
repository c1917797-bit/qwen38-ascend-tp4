"""Export TP4 host timing CSV from one or more result directories.

Run python -B bench/host_report30.py results/h4s results/h4b
Add --distribution for one row per run and arm. All times are milliseconds.

The span runs from the first layer sample to the last. Steps include gaps
between layer groups. Between measures gaps from step end to next step start.
Residual = host - thread CPU - runnable, including sampling error. Slow rank
means longest measured host span, which need not be the last rank to finish.
Ties count for each tied rank. Step indices start at 1 and layers at 0.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from statistics import median

FIELDS = ("host", "thread_cpu", "runnable", "residual")


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def load(folder):
    raw = (folder / "timing.jsonl").read_bytes()
    path = folder / "hostsummary30.json"
    full = folder / "timing30.json"
    doc = json.loads((path if path.exists() else full).read_bytes())
    need(doc["sha256"]["timing.jsonl"] == digest(raw), "timing.jsonl hash")
    rows = list(map(json.loads, raw.splitlines()))
    need(doc["columns_us"][:4] == list(FIELDS), "timing schema")
    if path.exists() and full.exists():
        data = full.read_bytes()
        need(digest(data) == doc["source_digest"], "timing30.json hash")
        original = json.loads(data)
        for r in original["timed"]:
            r.pop("steps", None)
        need(original["timed"] == doc["timed"], "host summary mismatch")
    for rank in range(4):
        source = folder / f"host{rank}.dat"
        if source.exists():
            need(digest(source.read_bytes()) == doc["sha256"][source.name], source.name+" hash")
    audit = folder / "audit21.json"
    if audit.exists():
        a = json.loads(audit.read_bytes())
        need(a["timing_sha256"] == digest(raw) and a["layout"]["steps"] == doc["widths"]
             and a["batch"] == doc["batch"] and a["tag"] == doc["run"], "audit identity")
        need(a["input_equal"] and a["output_equal"] and not a["token_mismatches"], "parity")
    timed = [r for r in rows if r["phase"] == "timed"]
    need(len(timed) == len(doc["timed"]) > 0, "missing slots")
    refs = {r["iteration"]: r["wall_ns"] for r in timed if r["arm"] == 5}
    need(len({(r["iteration"], r["arm"]) for r in timed}) == len(timed), "duplicate trial")
    for r, h in zip(timed, doc["timed"]):
        need((r["slot"], r["iteration"]+1, r["arm"], r["batch"], r["steps"]) ==
             (h["slot"], h["round"], h["arm"], doc["batch"], doc["widths"]), "slot mismatch")
        need(not r["token_mismatches"] and r["matched_ranks"] == 4, "rank or token mismatch")
        need(h["wall_us"] == round(r["wall_ns"]/1000) and
             all(h[k+"_us"] == round(r[k+"_ms"]*1000) for k in ("ttft", "tpot")), "timing mismatch")
        need(len(h["rank_span"]) == 4 and all(len(v) == 4 for v in h["rank_span"]), "rank count")
        for k, col in enumerate(zip(*h["rank_span"])):
            need(abs(sum(col)/4-h["span"][k]) <= 1 and abs(max(col)-min(col)-h["span"][k+4]) <= 1,
                 "rank mean or spread")
            need(abs(h["span"][k]-h["steps_sum"][k]-h["between"][k]) <= 1, "step reconciliation")
        need(abs(h["wall_us"]-h["outside_us"]-h["span"][0]) <= 1, "wall reconciliation")
        yield flatten(doc, h, r, refs[r["iteration"]])


def put_times(out, prefix, values):
    for k, v in zip(FIELDS, values):
        out[f"{prefix}_{k}_ms"] = v/1000


def flatten(doc, h, r, ref_ns):
    widths = doc["widths"]
    out = dict(run=doc["run"], batch=doc["batch"], prompt=sum(widths)//doc["batch"]-15,
               arm=h["arm"], mode=r["mode"], round=h["round"], slot=h["slot"],
               wall_ms=r["wall_ns"]/1e6, gain_vs_5_pct=round(100*(ref_ns/r["wall_ns"]-1), 4),
               delta_wall_ms=h["delta_wall_us"]/1000, ttft_ms=h["ttft_us"]/1000,
               tpot_ms=h["tpot_us"]/1000, outside_ms=h["outside_us"]/1000)
    for name in ("span", "steps_sum", "between"):
        put_times(out, name, h[name])
    put_times(out, "spread", h["span"][4:])
    duration = max(v[0] for v in h["rank_span"])
    for rank, vec in enumerate(h["rank_span"]):
        put_times(out, f"r{rank}", vec)
        out[f"r{rank}_slowest"] = int(vec[0] == duration)
    d = h["largest_host_increase"]
    need(1 <= d["step"] <= len(widths) and d["width"] == widths[d["step"]-1], "step locator")
    out.update(delta_step=d["step"], delta_width=d["width"], delta_part=d["part"])
    put_times(out, "delta_step", d["delta"])
    peaks = h["peaks"]
    skew = max(("start_skew", "end_skew"), key=lambda k: peaks[k]["ns"])
    out["skew_boundary"] = skew
    for name, key in (("skew", skew), ("gap", "between"), ("spread", "spread_host")):
        p = peaks[key]
        need(p["rank"] in range(4) and 1 <= p["step"] <= len(widths), "peak locator")
        out["peak_"+name+"_ms"] = p["ns"]/1e6
        out["peak_"+name+"_rank"] = p["rank"]
        out["peak_"+name+"_step"] = p["step"]
        out["peak_"+name+"_width"] = widths[p["step"]-1]
        if p["group"] is not None:
            out["peak_"+name+"_first_layer"] = 8*p["group"]
    return out


def distribution(rows):
    for arm in sorted({r["arm"] for r in rows}):
        group = [r for r in rows if r["arm"] == arm]
        out = {k: group[0][k] for k in ("run", "batch", "prompt", "arm", "mode")}
        out["rounds"] = len(group)
        for k in ("wall_ms", "gain_vs_5_pct", "span_thread_cpu_ms", "span_runnable_ms",
                  "span_residual_ms", "steps_sum_host_ms", "between_host_ms", "between_thread_cpu_ms",
                  "between_runnable_ms", "between_residual_ms", "outside_ms", "spread_host_ms"):
            out["median_"+k] = round(median(r[k] for r in group), 6)
        for rank in range(4):
            out[f"r{rank}_slowest_count"] = sum(r[f"r{rank}_slowest"] for r in group)
            for key in ("gap", "skew", "spread"):
                out[f"r{rank}_peak_{key}_count"] = sum(r[f"peak_{key}_rank"] == rank for r in group)
        slow = max(group, key=lambda r:r["wall_ms"])
        for k in ("round", "wall_ms", "delta_step", "delta_width", "delta_part", "delta_step_host_ms"):
            out["slowest_"+k] = slow[k]
        yield out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--distribution", action="store_true", help="aggregate by run and arm")
    args = parser.parse_args()
    results = []
    for folder in args.folders:
        try:
            rows = list(load(folder))
            results.extend(distribution(rows) if args.distribution else rows)
        except (ValueError, KeyError, OSError, IndexError) as exc:
            parser.error(f"{folder} {exc}")
    writer = csv.DictWriter(sys.stdout, fieldnames=list(results[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    main()
