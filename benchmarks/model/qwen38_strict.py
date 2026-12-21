#!/usr/bin/env python3
"""Offline Qwen3.8-27B A/B. The caller selects the dispatch environment per arm."""

import argparse
import copy
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import statistics
import time


SCHEMA = "qwen38-offline-ab-v1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, ensure_ascii=False)


def save(path, data):
    payload = dump(data) + "\n"
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as f:
            f.write(payload)
    else:
        print(payload, end="")


def load(path):
    return json.loads(path.read_bytes())


def positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def prompts(bs, count, warm=False):
    """Public deterministic IDs. Distinct first tokens per request and warmup."""
    rows = []
    for row in range(bs):
        state = 1 + row + 64 * bs + (8192 if warm else 0)
        ids = []
        for _ in range(count):
            state = (1664525 * state + 1013904223) % 2**32
            ids.append(1000 + state % 8192)
        if warm:
            ids[0] += 8192
        rows.append(ids)
    return rows


def config(args):
    model = Path(os.environ["MODEL"]).resolve(strict=True)
    return {
        "batches": args.batches, "prompt_tokens": args.prompt_tokens,
        "output_tokens": args.output_tokens,
        "model_config_sha256": sha((model / "config.json").read_bytes()),
        "weight_index_sha256": sha((model / "model.safetensors.index.json").read_bytes()),
        "driver_sha256": sha(Path(__file__).read_bytes()),
        "HCCL_DETERMINISTIC":os.environ["HCCL_DETERMINISTIC"],
        "LCCL_DETERMINISTIC":os.environ["LCCL_DETERMINISTIC"],
        "engine": dict(
            model=str(model), dtype="bfloat16", tensor_parallel_size=4, seed=0,
            max_model_len=33280, max_num_batched_tokens=8064, max_num_seqs=32,
            gpu_memory_utilization=args.gpu_memory_utilization,
            enforce_eager=True, async_scheduling=False, enable_chunked_prefill=True,
            enable_prefix_caching=True, mamba_cache_mode="align",
            mamba_ssm_cache_dtype="float32", kv_cache_dtype="auto",
            language_model_only=True, additional_config={"enable_cpu_binding": False},
            speculative_config=None,
            generation_config="vllm", disable_log_stats=False,
        ),
        "sampling": dict(
            temperature=0.0, top_p=1.0, seed=0, ignore_eos=True, detokenize=False,
            min_tokens=args.output_tokens, max_tokens=args.output_tokens, n=1,
        ),
    }


def request_metrics(output, count):
    # vLLM 0.30 RequestStateStats uses a monotonic clock for first/last_token_ts.
    # arrival_time uses a different time base. Do not mix the two.
    stats = getattr(output, "metrics", None)
    first = getattr(stats, "first_token_ts", None)
    last = getattr(stats, "last_token_ts", None)
    ttft = getattr(stats, "first_token_latency", None)
    return {
        "ttft_ms": ttft * 1000 if positive(ttft) else None,
        "tpot_ms": ((last - first) * 1000 / (count - 1)
                    if positive(first) and positive(last) and last > first else None),
        "cached_tokens": getattr(output, "num_cached_tokens", None),
    }


def generate(llm, sampler, cfg, bs, iteration):
    ids = prompts(bs, cfg["prompt_tokens"], warm=iteration < 0)
    inputs = [dict(prompt_token_ids=list(row),
                   cache_salt=f"qwen38-{bs}-{iteration}-{i}") for i, row in enumerate(ids)]
    start = time.perf_counter_ns()
    outputs = llm.generate(inputs, sampling_params=sampler, use_tqdm=False)
    elapsed = time.perf_counter_ns() - start
    require(len(outputs) == bs, f"BS{bs} request count")
    tokens, metrics = [], []
    for i, result in enumerate(outputs):
        require(result.finished and len(result.outputs) == 1, f"BS{bs} incomplete request {i}")
        require(list(result.prompt_token_ids) == ids[i], f"BS{bs} reordered prompt {i}")
        sequence = result.outputs[0]
        require(sequence.finish_reason == "length", f"BS{bs} request {i} stopped early")
        tokens.append(list(sequence.token_ids))
        metrics.append(request_metrics(result, cfg["output_tokens"]))
    return dict(batch=bs, iteration=iteration, wall_ns=elapsed,
                prompt_token_ids=ids, output_token_ids=tokens, metrics=metrics)


def validate(doc, arm, phase):
    require((doc["schema"], doc["arm"], doc["phase"]) == (SCHEMA, arm, phase),
            f"wrong receipt for {arm} {phase}")
    cfg, reps = doc["configuration"], doc["repeats"]
    require(type(reps) is int and reps >= 1 and (phase == "perf" or reps == 1),
            "invalid repeat count")
    require(cfg["batches"] and len(set(cfg["batches"])) == len(cfg["batches"])
            and all(bs in (1, 32) for bs in cfg["batches"]), "invalid batch sizes")
    require(0 < cfg["prompt_tokens"] and cfg["output_tokens"] >= 2, "invalid lengths")
    expected = [(bs, i) for bs in cfg["batches"] for i in range(-1, reps)]
    require(len(doc["samples"]) == len(expected), "missing batch")
    for row, (bs, i) in zip(doc["samples"], expected):
        require((row["batch"], row["iteration"]) == (bs, i), "unexpected batch order")
        require(positive(row["wall_ns"]), "invalid elapsed time")
        require(row["prompt_token_ids"] == prompts(bs, cfg["prompt_tokens"], i < 0),
                "input token mismatch")
        require(len(row["output_token_ids"]) == len(row["metrics"]) == bs, "wrong batch width")
        for seq, metrics in zip(row["output_token_ids"], row["metrics"]):
            require(len(seq) == cfg["output_tokens"] and
                    all(type(t) is int and t >= 0 for t in seq), "invalid output IDs")
            require(metrics["cached_tokens"] in (0, None), "unexpected prefix cache reuse")
            for key in ("ttft_ms", "tpot_ms"):
                require(metrics[key] is None or positive(metrics[key]), f"invalid {key}")


def identity(doc):
    return doc["configuration"], doc["runtime"]


def match(reference, other):
    require(identity(reference) == identity(other), "A/B runtime or configuration differs")
    expected = {(r["batch"], r["iteration"] < 0): r for r in reference["samples"]}
    for row in other["samples"]:
        old = expected[row["batch"], row["iteration"] < 0]
        for i, (a, b) in enumerate(zip(old["output_token_ids"], row["output_token_ids"])):
            if a != b:
                token = next(j for j, (x, y) in enumerate(zip(a, b)) if x != y)
                raise ValueError(f"output mismatch in {other['arm']} {other['phase']} "
                                 f"BS{row['batch']} round {row['iteration']} request {i} "
                                 f"token {token} (zero based): {a[token]} vs {b[token]}")


def gate(a, b):
    validate(a, "A", "verify")
    validate(b, "B", "verify")
    match(a, b)
    return sha(dump([a, b]).encode())


def check_worker_settings(engine):
    # No RPC or executable serialization. Match the startup receipts of TP
    # workers to PIDs emitted by the engine's own worker log prefixes.
    import re
    audit=Path(os.environ["Q38_WORKER_ENV"])
    for attempt in range(10):
        log=audit.with_suffix(".log").read_text(errors="replace")
        pairs=set(re.findall(r"Worker_TP([0-3]) pid=([0-9]+)",log))
        if {int(p[0]) for p in pairs}==set(range(4)):break
        time.sleep(0.25)
    require(len(pairs)==4 and len({p[1] for p in pairs})==4, "missing TP worker PID receipts")
    for _,pid in pairs:
        require((audit/pid).read_text()=="strict","HCCL worker setting not confirmed")
    print("verified HCCL_DETERMINISTIC on all 4 workers",flush=True)


def run(args):
    require(not args.out.exists(), "use a new receipt path")
    require(args.output_tokens >= 2 and args.prompt_tokens >= 1 and
            args.prompt_tokens + args.output_tokens <= 33280, "invalid token counts")
    require(len(set(args.batches)) == len(args.batches), "duplicate batch")
    require(0 < args.gpu_memory_utilization < 1 and args.repeats > 0, "invalid limits")
    reference, fingerprint = None, None
    if args.phase == "perf":
        require(args.verify_a and args.verify_b, "perf requires both verification receipts")
        reference = load(args.verify_a)
        fingerprint = gate(reference, load(args.verify_b))
    cfg = config(args)
    if reference:
        require(reference["configuration"] == cfg, "settings differ from verification")

    # Keep imports here so summary and self-test need only Python's standard library.
    import vllm
    from vllm import LLM, SamplingParams

    runtime = {"vllm": vllm.__version__,
               "vllm_ascend": importlib.metadata.version("vllm-ascend")}
    require(all(v.split("+", 1)[0] == "0.30.0" for v in runtime.values()),
            f"expected vLLM and Ascend 0.30.0, got {runtime}")
    if reference:
        require(reference["runtime"] == runtime, "runtime differs from verification")
    llm = LLM(**copy.deepcopy(cfg["engine"]))
    current = llm.llm_engine.vllm_config
    require(current.parallel_config.tensor_parallel_size == 4 and
            current.speculative_config is None,
            "expected TP4 with speculative decoding disabled")
    check_worker_settings(llm)
    sampler = SamplingParams(**cfg["sampling"])
    reps = args.repeats if args.phase == "perf" else 1
    doc = dict(schema=SCHEMA, arm=args.arm, phase=args.phase, configuration=cfg,
               runtime=runtime, repeats=reps, verification_sha256=fingerprint, samples=[])
    for bs in cfg["batches"]:
        for i in range(-1, reps):
            print(f"arm={args.arm} phase={args.phase} batch={bs} iteration={i}", flush=True)
            doc["samples"].append(generate(llm, sampler, cfg, bs, i))
    check_worker_settings(llm)
    validate(doc, args.arm, args.phase)
    save(args.out, doc)
    if reference:
        match(reference, doc)


def batch_metrics(doc, bs):
    rows = [r for r in doc["samples"] if r["iteration"] >= 0 and r["batch"] == bs]
    wall_s = [r["wall_ns"] / 1e9 for r in rows]
    metrics = dict(
        median_batch_wall_ms=1000 * statistics.median(wall_s),
        output_tok_s=bs * doc["configuration"]["output_tokens"] * len(rows) / sum(wall_s),
    )
    for name in ("ttft_ms", "tpot_ms"):
        vals = [m[name] for r in rows for m in r["metrics"]]
        metrics["mean_" + name] = statistics.mean(vals) if all(vals) else None
    return metrics


def summarize(a, b, pairs):
    check = gate(a, b)
    cfg = a["configuration"]
    result = dict(verification_sha256=check, all_ids_equal=True, batches=cfg["batches"],
                  prompt_tokens=cfg["prompt_tokens"], output_tokens=cfg["output_tokens"],
                  verify_requests_per_arm_including_warmup=2 * sum(cfg["batches"]),
                  note="Activation evidence is external. Offline metrics include no HTTP transport.")
    if not pairs:
        return result
    # No performance comparisons until every measured sequence also matches verification.
    for left, right in pairs:
        for arm, doc in (("A", left), ("B", right)):
            validate(doc, arm, "perf")
            require(doc["verification_sha256"] == check, "wrong verification receipts")
            match(a, doc)
        require(left["repeats"] == right["repeats"], "unmatched repeats")
    result["performance"] = {}
    for bs in cfg["batches"]:
        comparisons = []
        for left, right in pairs:
            x, y = batch_metrics(left, bs), batch_metrics(right, bs)
            diff = {k: (100 * (y[k] / x[k] - 1) if x[k] and y[k] else None) for k in x}
            comparisons.append(dict(A=x, B=y, change_pct_B_vs_A=diff))
        medians = {}
        for k in comparisons[0]["A"]:
            values = [p["change_pct_B_vs_A"][k] for p in comparisons]
            medians[k] = statistics.median(values) if None not in values else None
        result["performance"][str(bs)] = dict(pairs=comparisons, median_paired_change_pct=medians)
    return result


def self_test():
    cfg = dict(batches=[1, 32], prompt_tokens=5, output_tokens=3)
    def fake(arm, phase, guard=None):
        samples = []
        for bs in cfg["batches"]:
            for i in range(-1, 1):
                samples.append(dict(batch=bs, iteration=i, wall_ns=10**10 if i < 0 else
                                    (10**9 if arm == "A" else 8 * 10**8),
                                    prompt_token_ids=prompts(bs, 5, i < 0),
                                    output_token_ids=[[x, 7, 9] for x in range(bs)],
                                    metrics=[dict(ttft_ms=10, tpot_ms=20, cached_tokens=0)
                                             for _ in range(bs)]))
        return dict(schema=SCHEMA, phase=phase, arm=arm, repeats=1, configuration=cfg,
                    runtime={}, verification_sha256=guard, samples=samples)
    a, b = fake("A", "verify"), fake("B", "verify")
    check = gate(a, b)
    left, right = fake("A", "perf", check), fake("B", "perf", check)
    result = summarize(a, b, [(left, right)])
    require("performance" not in summarize(a, b, []), "verify published timing")
    diff = result["performance"]["32"]["median_paired_change_pct"]
    require(abs(diff["output_tok_s"] - 25) < 1e-8, "throughput math")
    require(abs(diff["median_batch_wall_ms"] + 20) < 1e-8, "latency math")
    for stage in ("verify", "warmup", "perf", "cache", "fingerprint", "missing"):
        bb, rr = copy.deepcopy(b), copy.deepcopy(right)
        if stage == "verify":
            bb["samples"][-1]["output_token_ids"][-1][-1] += 1
        if stage == "warmup":
            bb["samples"][0]["output_token_ids"][0][0] += 1
        if stage == "perf":
            rr["samples"][1]["output_token_ids"][0][1] += 1
        if stage == "cache":
            rr["samples"][0]["metrics"][0]["cached_tokens"] = 1
        if stage == "fingerprint":
            rr["verification_sha256"] = "invalid"
        if stage == "missing":
            rr["samples"].pop()
        try:
            summarize(a, bb, [(left, rr)])
        except ValueError:
            continue
        raise RuntimeError(f"failed to reject {stage}")
    print("PASS CPU-only synthetic summary, throughput, latency and six rejection checks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    bench = subs.add_parser("run")
    bench.add_argument("--arm", choices=("A", "B"), required=True)
    bench.add_argument("--phase", choices=("verify", "perf"), required=True)
    bench.add_argument("--batches", nargs="+", type=int, choices=(1, 32), default=[1, 32])
    bench.add_argument("--prompt-tokens", type=int, default=128)
    bench.add_argument("--output-tokens", type=int, default=32)
    bench.add_argument("--repeats", type=int, default=3, help="timed batches per size for perf")
    bench.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    summary = subs.add_parser("summary")
    for which in ("a", "b"):
        summary.add_argument("--perf-" + which, type=Path, action="append", default=[])
    for sub in (bench, summary):
        sub.add_argument("--verify-a", type=Path, required=sub is summary)
        sub.add_argument("--verify-b", type=Path, required=sub is summary)
        sub.add_argument("--out", type=Path, required=sub is bench)
    subs.add_parser("self-test")
    args = parser.parse_args()
    if args.action == "run":
        run(args)
    elif args.action == "summary":
        require(len(args.perf_a) == len(args.perf_b), "unpaired performance receipts")
        paths = [p.resolve() for p in args.perf_a + args.perf_b]
        require(len(set(paths)) == len(paths), "repeated performance receipt")
        pairs = [(load(a), load(b)) for a, b in zip(args.perf_a, args.perf_b)]
        save(args.out, summarize(load(args.verify_a), load(args.verify_b), pairs))
    else:
        self_test()


if __name__ == "__main__":
    main()
