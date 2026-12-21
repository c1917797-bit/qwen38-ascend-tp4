"""Independently verify redacted v23 TP4 timings and recalculate every pair.

Usage: python -B bench/check23.py [--json] [--csv FILE] results/<tag> ...
The unchanged four-arm collector writes "v21_graph" for arm 21, which
runs v22 D. The independent layer comparison still checks the original
v21 tensors under v21/* as well as native tensors. The target uses arm 3
versus arm 5. Incremental gains use arm 3 versus same-iteration arm 21.

No NPU, PyTorch, live worker logs or raw tokens required. Supply each measured
run separately. Profiles and incomplete runs are rejected. Unsuccessful
performance trials are retained. The evidence supports only receipt checks,
not replay of live tensor comparisons or authentication of the source.
"""
import argparse
from collections import Counter
import csv
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys


NAMES = {1: "native_eager", 6: "check_native", 4: "check_combined", 5: "native_graph",
         3: "combined_graph", 21: "v21_graph", 19: "operators_graph"}
LABELS = {3: "combined", 21: "v22", 19: "operators"}
REQUIRED = set("""six_dispatch.py six_gdn.py six_hooks.py downstream.py head_hook.py
tp_pipeline.py prefix_ac.py fused_hook.py q38fastdispatch.py env_six/sitecustomize.py
q38bind.so q38v17.so q38fix.so execute-fast.py bench/qwen38_strict.py bench/four22.py
bench/quadreceipt22.py bench/check22.py bench/receipt23.py bench/check23.py
profile_step.py run_six.sh ascend/adapter.py obj/norm.o obj/fused.o obj/bind.o""".split())
WORKLOADS = {(n, b) for n in (4096, 8192) for b in (1, 32)}
TARGET = 30
# One of the 48 GDN layers is the initial layer and has no predecessor.
AHEAD = {"full": (16, 3584), "gdn": (47, 4096)}
WORKLOAD_FIELDS = {"Q38_BATCH", "Q38_LONG_PROMPT", "Q38_LONG_REPEATS"}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def same(value, expected, field):
    need(type(value) is type(expected) and value == expected, f"inconsistent {field}")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(text):
    need(type(text) is str and re.fullmatch(r"[a-f0-9]{64}", text), "invalid SHA-256")


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def decode(raw):
    def unique(items):
        data = dict(items)
        need(len(items) == len(data), "duplicate JSON key")
        return data
    data = json.loads(raw, object_pairs_hook=unique)
    json.dumps(data, allow_nan=False)
    return data


@lru_cache(maxsize=4)
def prompt_digest(bs, length):
    """Match the deterministic public stimulus without loading a model or saving IDs."""
    requests = []
    for i in range(bs):
        state = 1 + i + 64*bs
        row = []
        for _ in range(length):
            state = (1664525*state + 1013904223) % 2**32
            row.append(1000 + state % 8192)
        requests.append(row)
    return sha(json.dumps(requests).encode())


def manifest(folder, doc):
    same(doc["tag"], folder.name, "tag")
    raw = (folder.parent.parent/"logs"/(folder.name+".identity")).read_bytes()
    same(doc["identity"], sha(raw), "external seal digest")
    manifest = decode(raw)
    same(doc["prototype"], manifest, "candidate manifest")
    files, env = manifest["files"], manifest["configuration"]
    need(isinstance(files, dict) and REQUIRED <= files.keys(), "incomplete manifest")
    for value in files.values():
        digest(value)
    need(all(k.startswith("Q38_") and type(v) is str for k, v in env.items()), "bad configuration")
    if env["Q38_TP_IMPL"] == "cross":
        need("cross_tp.py" in files, "missing cross-TP source")
    need(env["Q38_PRIOR"]=="1" and env["Q38_TP_IMPL"]=="cross" and env["Q38_TP_FAST"] in ("wave","tri"),"wrong test route")
    need("v21tri.py" in files, "no v21 layer reference")
    need(env["Q38_LOOKAHEAD"] in ("both", "gdn", "full", "none"), "lookahead switch")
    same(env["Q38_TP_MIN"], "3072", "TP threshold")
    same(env["Q38_TP_CHUNK"], "2688", "TP block")
    same(env["Q38_TP_PROJ"], "out,down", "projection roles")
    same(env["Q38_PROFILE_STEP"], "0", "profiling must be disabled")
    same(env["Q38_BATCH"], str(doc["batch"]), "batch seal")
    same(env["Q38_LONG_PROMPT"], str(doc["prompt_tokens"]), "length seal")
    same(env["Q38_LONG_REPEATS"], str(doc["repeats"]), "repeat seal")
    same(env.get("Q38_LONG_OUTPUT", "16"), "16", "output seal")
    need(doc.get("operator_arm") is True,"missing operator-only arm")
    need(type(doc["prior_arm"]) is bool, "previous full arm flag")
    same(env.get("Q38_PRIOR", "0"), str(int(doc["prior_arm"])), "previous full arm seal")
    need(env["Q38_TAIL"] in ("0", "1") and env["Q38_HEADNORM"] == "1", "unexpected switches")
    return env


def policy_digest(doc, env):
    # A seal covers one workload. The policy must match across workloads,
    # including code, binaries, runtime build, and all dispatch switches.
    identity = dict(files=doc["prototype"]["files"], runtime=doc["runtime"],
                    configuration={k: v for k, v in env.items() if k not in WORKLOAD_FIELDS})
    return sha(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode())


def reference(doc):
    bs, prompt = doc["batch"], doc["prompt_tokens"]
    need(type(bs) is int and type(prompt) is int and (prompt, bs) in WORKLOADS, "unsupported workload")
    same(doc["output_tokens"], 16, "output length")
    same(doc["workers"], 4, "TP workers")
    same(doc["token_mismatches"], 0, "tokens")
    need(doc["input_equal"] is True and doc["output_equal"] is True, "precision failed")
    digest(doc["guard"])
    runtime = doc["runtime"]
    need(set(runtime) == {"vllm", "vllm_ascend"} and
         all(v.split("+")[0] == "0.30.0" for v in runtime.values()), "unverified runtime")
    ref = doc["reference"]
    same(ref["batch"], bs, "reference batch")
    same(ref["samples"], bs*16, "reference samples")
    same(ref["source"], "native_eager", "reference mode")
    same(ref["prompt_digest"], prompt_digest(bs, prompt), "deterministic prompt digest")
    digest(ref["output_digest"])
    qkv = doc["qkv_audit_sha256"]
    need(set(qkv) == {"0", "1", "2", "3"} and len(set(qkv.values())) == 4, "QKV worker digests")
    for value in qkv.values():
        digest(value)
    return bs, prompt


def geometry(doc, bs, prompt):
    layout = doc["layout"]
    steps = layout["steps"]
    same(layout["submission"], "single_generate", "submission policy")
    same(layout["span_bytes"], 8192, "rank buffer size")
    same(layout["max_num_batched_tokens"], 8064, "engine token budget")
    need(type(steps) is list and 0 < len(steps) <= 256 and
         all(type(x) is int and 0 < x <= 8064 for x in steps), "invalid step sequence")
    total = bs*(prompt+15)
    same(sum(steps), total, "scheduler token count")
    same(layout["scheduled_tokens"], total, "stored token count")
    same(doc["qkv_verify_bf16_elements"], total*4*16*3584, "QKV elements")
    same(layout["full_qkv_steps"], steps.count(bs), "full QKV steps")
    active = layout["full_gdn_steps"]
    need(type(active) is int and 0 <= active <= steps.count(bs), "full GDN steps")
    return steps, active


def schedule(repeats, triple):
    need(type(repeats) is int and 0 < repeats <= 124 and repeats % 2 == 0, "invalid repeat count")
    plan = [("verify", 0, 1), ("verify", 1, 6), ("verify", 2, 4)]
    plan.extend(("warmup", -1, a) for a in ((5, 3, 21, 19) if triple else (5, 3)))
    # Each forward order is immediately paired with its reverse.
    orders = [(5, 19, 21, 3), (21, 5, 3, 19)] if triple else [(5, 3), (3, 5)]
    for i in range(repeats):
        order = orders[(i//2) % len(orders)]
        plan.extend(("timed", i, a) for a in (order[::-1] if i % 2 else order))
    need(len(plan) < 256, "slot budget")
    return plan


def timing(doc, rows, steps, active, bs):
    plan = schedule(doc["repeats"], doc["prior_arm"])
    same(len(rows), len(plan), "number of trials")
    same(doc["compared_token_count"], (len(rows)-1)*bs*16, "comparison count")
    q = 16*steps.count(bs)
    g = 48*active
    timed = []
    for slot, (row, (phase, iteration, arm)) in enumerate(zip(rows, plan), 1):
        for key, value in dict(slot=slot, phase=phase, iteration=iteration, arm=arm, batch=bs,
                               mode=NAMES[arm], output_ids=bs*16, matched_ranks=4,
                               token_mismatches=0, qkv_calls_per_rank=16*len(steps)).items():
            same(row[key], value, f"slot {slot} {key}")
        same(row["steps"], steps, f"slot {slot} scheduler")
        need(all(type(n) is int for n in row["steps"]), "non-integral scheduler width")
        # Slot 1 is eager. Slots 2 and 3 capture reference and combined banks,
        # respectively. Neither warmup nor timing may create a new graph.
        for key, expected in (
            ("qgraph_cumulative_per_rank", [q*(slot-1), 16*int(q > 0 and slot > 1), q*int(slot > 2)]),
            ("gdn_cumulative_per_rank", [g*(slot-1), 48*min(2, slot-1)*int(g > 0), g*min(2, slot-1)])):
            need(all(type(n) is int for n in row[key]), "non-integral graph count")
            same(row[key], expected, f"slot {slot} {key}")
        ns = row["wall_ns"]
        need(type(ns) is int and ns > 0 and number(row["wall_ms"]) and row["wall_ms"] == ns/1e6,
             "invalid wall time")
        for key in ("ttft_ms", "tpot_ms"):
            value = row[key]
            need(value is None or (number(value) and value > 0), f"invalid {key}")
        cache = row["cache_metrics_present"]
        need(type(cache) is int and 0 <= cache <= bs, "cache metric coverage")
        if phase == "timed":
            timed.append(row)
    return timed


def check_copies(hook, rank):
    meta = hook["copy_meta"]
    totals = Counter()
    for item in meta:
        same(item["mode"], 4, "copy verification mode")
        same(item["slot"], 3, "copy verification slot")
        sizes = item["sizes"]
        need(all(0 <= int(k) <= 16*1024**2 and type(n) is int and n > 0
                 for k, n in sizes.items()), "copy sizes")
        same(item["segments"], sum(sizes.values()), "copy segment count")
        same(item["bytes"], sum(int(k)*n for k, n in sizes.items()), "copy byte count")
        totals[f"memcpy/{item['segments']}"] += item["bytes"]
    same(rank["copy_segments"], sum(x["segments"] for x in meta), "copy coverage")
    actual = {k: v for k, v in hook["checked_bytes"].items() if k.startswith("memcpy/")}
    same(actual, dict(totals), "checked copy bytes")


def check_state_and_norm(hook):
    """Cross-check only live validation calls. Captures add no compared bytes."""
    calls = Counter()
    captured = set()
    for key, n in hook["counts"].items():
        match = re.fullmatch(r"4/(capture|eager|validate)/ac/((?:rms|gather|scatter|memcpy)/[1-9]\d*)", key)
        if match:
            source, shape = match.groups()
            if source == "capture":
                captured.add(shape)
            else:
                calls[shape] += n
    sizes = {k: v for k, v in hook["checked_bytes"].items()
             if k.startswith(("rms/", "gather/", "scatter/", "memcpy/"))}
    need(captured <= calls.keys() and set(calls) == set(sizes), "state and norm coverage")
    copies = Counter(i["segments"] for i in hook["copy_meta"])
    for shape, count in calls.items():
        name, width = shape.split("/")
        width = int(width)
        if name == "memcpy":
            same(count, copies[width], "copy calls")
        elif name == "rms":
            # BF16 output and FP32 reciprocal standard deviation per head.
            same(sizes[shape], count*width*12*(128*2+4), "RMS byte count")
        elif name == "scatter":
            same(sizes[shape], count*width*196608*4, "scatter byte count")
        else:
            # Gather can return a BF16 or FP32 copy of the state.
            units, rest = divmod(sizes[shape], width*196608*2)
            need(not rest and count <= units <= 2*count, "gather byte count")


def verify_projection(c, b, steps, lookahead):
    """Match the exact set of verified shapes, layers and BF16 elements."""
    counts, sizes = {}, {}
    for t, n in Counter(steps).items():
        if t < 3072:
            continue
        chunks = 3 if t == 3584 or t >= 6400 else 2
        counts[f"4/cross/chunks/{t}"] = chunks*64*n
        counts[f"4/cross/input5120/{t}"] = 63*n
        for field in ("h", "r"):
            sizes[f"input5120/{field}/{t}"] = 63*n*t*5120*2
        for kind, (layers, width) in AHEAD.items():
            if lookahead in ("both", kind):
                counts[f"4/cross/ahead/{kind}/{t}"] = layers*n
                sizes[f"ahead/{kind}/{t}"] = layers*n*t*width*2
    # Counter objects sometimes store explicit zeroes for a disabled path.
    actual = {k: v for k, v in c.items() if v and k.startswith(
              ("4/cross/input5120/", "4/cross/chunks/", "4/cross/ahead/"))}
    same(actual, counts, "input5120, TP chunks or lookahead count")
    actual_sizes = {k: v for k, v in b.items() if k.startswith(("input5120/", "ahead/"))}
    same(actual_sizes, sizes, "input5120 or lookahead bytes")


def coverage(folder, doc, env, bs, prompt, steps, active):
    ranks = doc["ranks"]
    need(type(ranks) is list and len(ranks) == 4, "missing rank")
    workers = set()
    common = None
    for i, rank in enumerate(ranks):
        raw = (folder/f"six{i}.json").read_bytes()
        same(rank["hook"], sha(raw), f"rank {i} hook SHA")
        same(rank["rank"], i, "rank ordering")
        worker = rank["worker"]
        need(type(worker) is int and worker > 0 and worker not in workers, "worker identity")
        workers.add(worker)
        hook = decode(raw)
        same(hook["allowed"], sorted(env["Q38_SIX"].split(",")), "operator list")
        variants = ("Q38_L2_1", "Q38_L2_32", "Q38_COPY_SMALL", "Q38_COPY_LARGE")
        same(hook["variants"], {k: env[k] for k in variants}, "operator variants")
        c, b = hook["counts"], hook["checked_bytes"]
        need(b and all(type(v) is int and v > 0 for v in b.values()), "byte receipt")
        need(c and all(type(v) is int and v >= 0 for v in c.values()), "call receipt")
        verify_projection(c, b, steps, env["Q38_LOOKAHEAD"])
        same(hook["checked_per_arm"], {"4/"+k: n for k, n in b.items()}, "per-arm bytes")
        same(rank["checked"], sum(b.values()), "checked byte sum")
        heads = {k.split("/")[-1]: n for k, n in c.items() if k.startswith("4/eager/ac/headnorm/")}
        same(rank["heads"], heads, "head counts")
        need(heads and all(0 < int(t) <= 8064 and n > 0 for t, n in heads.items()), "head shape")
        same(sum(int(t)*n for t, n in heads.items()), bs*prompt*48, "headnorm prompt coverage")
        same(rank["head_bytes"], 5120*bs*prompt*48, "headnorm byte sum")
        expected = {"headnorm/"+t: n*int(t)*5120 for t, n in heads.items()}
        if env.get("Q38_TP_FAST","off") != "off":
            need("cross_tp_fast.py" in doc["prototype"]["files"], "packed TP source")
        longcalls = {int(k.split('/')[-1]): v for k,v in c.items() if k.startswith("4/eager/ac/longgate/")}
        if env.get("Q38_LONG_GATE") == "1":
            want = Counter(steps)
            want[bs] -= active
            same(longcalls, {t: q*48 for t, q in want.items() if q>0}, "long Gating counts")
        else:
            same(longcalls, {}, "unexpected long Gating")
        same({k:v for k,v in b.items() if k.startswith("longgate/")},
             {f"longgate/{t}": n*t*72 for t,n in longcalls.items()}, "long Gating bytes")
        impl = env["Q38_TP_IMPL"]
        if impl != "off":
            minimum = int(env["Q38_TP_MIN"])
            roles = env["Q38_TP_PROJ"].split(",")
            need(minimum > 0 and set(roles) <= {"out", "down"} and len(set(roles)) == len(roles),
                 "invalid TP roles")
            for t, n in Counter(steps).items():
                if t < minimum:
                    continue
                for role in roles:
                    same(c[f"4/eager/ac/tp_{impl}_{role}/{t}"], 64*n, "TP projection count")
                    expected[f"tp/{impl}/{role}/{t}"] = 64*n*t*5120*2
                if impl == "cross":
                    same(c[f"4/cross/checkprior/{t}"],64*n,"v21 dispatch")
                    for k in ("out","post","residual","down"):
                        expected[f"v21/{k}/{t}"]=64*n*t*5120*2
                    mode=env.get("Q38_POST","off")
                    if mode!="off":
                        same(c[f"4/cross/post5120_rows/{mode}/{t}"],64*n*t,"RMSNorm rows")
                        same(c[f"4/cross/post5120/{mode}/{t}"],c[f"4/cross/chunks/{t}"],"RMSNorm chunks")
                    for field in ("post", "residual"):
                        expected[f"cross/{field}/{t}"] = 64*n*t*5120*2
        if active:
            same(c[f"4/validate/ac/fused/{bs}"], active*48, "fused decode checks")
            for field, size in (("q", 1024), ("k", 1024), ("v", 3072), ("beta", 24), ("g", 48)):
                expected[f"fused/{bs}/{field}"] = active*48*bs*size
        tail = 16*steps.count(bs)
        if env["Q38_TAIL"] == "1" and tail:
            same(c["tail/checked"], tail, "tail checks")
            same(c["tail/captures"], 16, "tail captures")
            expected.update({"tail/inputs": tail*bs*8192*2, "tail/outputs": tail*bs*10240*2})
        for key, n in expected.items():
            same(b[key], n, f"rank {i} {key}")
        check_copies(hook, rank)
        check_state_and_norm(hook)
        summary = (rank["heads"], rank["copy_segments"], rank["checked"])
        need(common is None or summary == common, "four-rank coverage disagreement")
        common = summary
    return dict(workers=sorted(workers), head_calls_per_rank=common[0], copy_segments_per_rank=common[1],
                checked_bytes_per_rank=common[2], qkv_elements=doc["qkv_verify_bf16_elements"])


def close(x, y, field):
    if y is None:
        same(x, y, field)
    else:
        need(number(x) and math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-10),
             f"inconsistent {field}")


def gain(x, y):
    return 100*(x-y)/y


def meets(x, y):
    return 100*x >= (100+TARGET)*y


def comparisons(doc, timed):
    by_arm = {arm: [r for r in timed if r["arm"] == arm] for arm in (5, 3, 21, 19)}
    by_arm = {arm: rows for arm, rows in by_arm.items() if rows}
    same(set(doc["arms"]), {NAMES[a] for a in by_arm}, "timed arms")
    reference = by_arm[5]
    prior = by_arm[21]
    prior_total = sum(r["wall_ns"] for r in prior)
    x = sum(r["wall_ns"] for r in reference)
    tokens = doc["batch"] * 16 * len(reference)
    results = {}
    for arm, rows in by_arm.items():
        stored = doc["arms"][NAMES[arm]]
        y = sum(r["wall_ns"] for r in rows)
        pairs = []
        same(len(rows), len(prior), "same-iteration v22 coverage")
        same(len(rows), len(reference), "same-iteration reference coverage")
        for a, b, p in zip(reference, rows, prior):
            same(b["iteration"], a["iteration"], "reference pairing")
            same(p["iteration"], a["iteration"], "v22 pairing")
            ax, by, px = a["wall_ns"], b["wall_ns"], p["wall_ns"]
            pairs.append(dict(iteration=a["iteration"], native_slot=a["slot"], trial_slot=b["slot"],
                              baseline_ns=ax, trial_ns=by, gain_pct=gain(ax, by),
                              at_least_30pct=meets(ax, by),
                              v22_slot=p["slot"], v22_ns=px,
                              gain_over_v22_pct=gain(px, by), saving_over_v22_ms=(px-by)/1e6))
        wins = sum(r["baseline_ns"] > r["trial_ns"] for r in pairs)
        means = {}
        for key in ("wall_ms", "ttft_ms", "tpot_ms"):
            values = [r[key] for r in rows]
            means[key] = statistics.mean(values) if None not in values else None
        stats = dict(output_tok_s=tokens*1e9/y, gain_pct=gain(x, y),
                     mean_batch_saving_ms=(x-y)/(len(rows)*1e6), **means)
        for key, value in stats.items():
            close(stored[key], value, f"{NAMES[arm]} {key}")
        same(stored["wins"], wins, "win count")
        same(len(stored["paired_pct"]), len(pairs), "gain count")
        for pct, pair in zip(stored["paired_pct"], pairs):
            close(pct, pair["gain_pct"], "pair gain")
        if arm != 5:
            results[LABELS[arm]] = dict(
                arm=arm, pairs=len(pairs), pair_rows=pairs, wins=wins, gain_pct=stats["gain_pct"],
                baseline_tok_s=tokens*1e9/x, trial_tok_s=tokens*1e9/y,
                mean_batch_saving_ms=stats["mean_batch_saving_ms"], at_least_30pct=meets(x, y),
                pairs_at_least_30pct=sum(p["at_least_30pct"] for p in pairs),
                all_pairs_at_least_30pct=all(p["at_least_30pct"] for p in pairs),
                gain_over_v22_pct=gain(prior_total, y),
                saving_over_v22_ms=(prior_total-y)/(len(rows)*1e6),
                wins_over_v22=sum(p["v22_ns"] > p["trial_ns"] for p in pairs),
                baseline_metrics=baseline_metrics, trial_metrics=means)
        else:
            baseline_metrics = means
    return results


def verify(path):
    folder = Path(path)
    if folder.name == "audit21.json":
        folder = folder.parent
    need(not (folder/"rejected.json").exists(), "rejected run")
    need(not (folder/"capture.json").exists(), "profiling cannot count as a timing run")
    doc = decode((folder/"audit21.json").read_bytes())
    raw = (folder/"timing.jsonl").read_bytes()
    same(doc["timing_sha256"], sha(raw), "timing SHA")
    rows = [decode(line) for line in raw.splitlines()]
    env = manifest(folder, doc)
    bs, prompt = reference(doc)
    same(decode((folder/"reference_hashes.json").read_bytes()),
         doc["reference"], "retained reference digests")
    steps, active = geometry(doc, bs, prompt)
    timed = timing(doc, rows, steps, active, bs)
    ranks = coverage(folder, doc, env, bs, prompt, steps, active)
    result = comparisons(doc, timed)
    m = result["combined"]
    incremental = dict(pct=m["gain_over_v22_pct"], wins=m["wins_over_v22"],
                       paired_pct=[p["gain_over_v22_pct"] for p in m["pair_rows"]],
                       gain_ms=m["saving_over_v22_ms"])
    return dict(run=folder.name, batch=bs, prompt_tokens=prompt, output_tokens=16, guard=doc["guard"],
                identity=doc["identity"], timing_sha256=doc["timing_sha256"], tp=env["Q38_TP_IMPL"],
                policy_sha256=policy_digest(doc, env), over_v22=incremental,
                verified=True, reference=doc["reference"], ranks=ranks, steps=len(steps),
                full_gdn_steps=active, full_qkv_steps=steps.count(bs), token_mismatches=0,
                compared_tokens=doc["compared_token_count"], comparisons=result)


def evaluate(paths):
    """Report each measurement separately, without mixing candidate identities."""
    runs = []
    used = set()
    for path in paths:
        try:
            run = verify(path)
            need(run["timing_sha256"] not in used, "duplicate timing data")
        except (ValueError, KeyError, TypeError, AttributeError, IndexError, OSError, ArithmeticError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        used.add(run["timing_sha256"])
        runs.append(run)
    need(runs, "no runs")
    groups = []
    for length, bs in sorted(WORKLOADS):
        group = [r for r in runs if (r["prompt_tokens"], r["batch"]) == (length, bs)]
        candidates = [dict(run=r["run"], arm=m["arm"], gain_pct=m["gain_pct"])
                      for r in group for m in r["comparisons"].values() if m["arm"] == 3 and
                      m["at_least_30pct"] and m["all_pairs_at_least_30pct"]]
        groups.append(dict(prompt_tokens=length, batch=bs, runs=len(group), qualifying=candidates,
                           same_reference=len({r["reference"]["output_digest"] for r in group}) <= 1))
    common_guard = len({r["guard"] for r in runs}) == 1
    common_policy = len({r["policy_sha256"] for r in runs}) == 1
    complete = all(g["runs"] == 1 for g in groups)
    pairs = [p for r in runs for p in r["comparisons"]["combined"]["pair_rows"]]
    x = sum(p["baseline_ns"] for p in pairs)
    y = sum(p["trial_ns"] for p in pairs)
    # Use integer ns for target decisions. Printed percentages are rounded.
    passed = (complete and common_guard and common_policy and meets(x, y)
              and all(g["qualifying"] and g["same_reference"] for g in groups))
    return dict(verified=True, threshold_pct=TARGET, common_guard=common_guard,
                common_policy=common_policy, complete_matrix=complete, groups=groups,
                pooled_gain_pct=gain(x, y), pooled_at_least_30pct=meets(x, y),
                mean_workload_gain_pct=statistics.mean(r["comparisons"]["combined"]["gain_pct"]
                                                       for r in runs),
                all_workloads_at_target=passed, runs=runs)


def export_csv(report, path):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = None
        for run in report["runs"]:
            for name, result in run["comparisons"].items():
                for pair in result["pair_rows"]:
                    row = dict(run=run["run"], prompt_tokens=run["prompt_tokens"], batch=run["batch"],
                               mode=name, arm=result["arm"], **pair)
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)


def display(report):
    for run in report["runs"]:
        print(f"{run['run']}  {run['prompt_tokens']}+16 BS{run['batch']}  TP {run['tp']}  "
              f"0/{run['compared_tokens']} token differences")
        for label, m in run["comparisons"].items():
            print(f"  {label}  {m['baseline_tok_s']:.3f} -> {m['trial_tok_s']:.3f} tok/s  "
                  f"{m['gain_pct']:+.3f}%  at least 30% in {m['pairs_at_least_30pct']}/{m['pairs']} pairs")
            print("  pairs", " ".join(f"{p['gain_pct']:+.3f}%" for p in m["pair_rows"]))
        incr = run["over_v22"]
        print(f"  combined vs v22 D {incr['pct']:+.3f}%  {incr['wins']}/{len(incr['paired_pct'])} wins")
    if not report["complete_matrix"]:
        print("Incomplete or repeated workload set. Qualification needs one run per workload.")
    if not report["common_policy"]:
        print("WARNING: candidate files, configurations or runtimes differ")
    if not report["common_guard"]:
        print("WARNING: different baseline guards")
    for g in report["groups"]:
        if not g["same_reference"]:
            print("WARNING: different eager output digests", g["prompt_tokens"], g["batch"])
    if report["common_guard"] and report["common_policy"] and report["complete_matrix"]:
        print(f"Pooled throughput gain {report['pooled_gain_pct']:+.3f}%")
    print("All four workloads pass the paired 30% target:", report["all_workloads_at_target"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--csv", type=Path, help="write each pair to a new file")
    parser.add_argument("--require-30", action="store_true",
                        help="require exactly four workloads, one policy and guard, and at least "
                             "30%% gain for every combined pair, each workload and the pooled result")
    args = parser.parse_args(argv)
    try:
        report = evaluate(args.paths)
        if args.csv:
            export_csv(report, args.csv)
    except (ValueError, OSError) as exc:
        print(json.dumps(dict(verified=False, error=str(exc))) if args.json else "REJECTED: "+str(exc))
        return 2
    if args.json:
        print(json.dumps(report, allow_nan=False, separators=(",", ":")))
    else:
        display(report)
    return int(args.require_30 and not report["all_workloads_at_target"])


if __name__ == "__main__":
    sys.exit(main())
