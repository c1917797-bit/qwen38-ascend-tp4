"""Qwen3.8 27B BF16 TP4, one simultaneous batch of 4K or 8K requests.

All issued sequences have the specified input length. vLLM may split prefill
across steps. The first eager pass determines the actual scheduler widths.
No generated token IDs or prompt IDs are saved.
"""
import copy
import importlib.metadata
import json
import mmap
import os
from pathlib import Path
import statistics
import struct
from types import SimpleNamespace

import qwen38_strict as ab


ROOT = Path(__file__).resolve().parents[1]
SLOTS, SPAN = 256, 8192
COUNT = struct.Struct("<8Q")
VERIFY = (1, 6, 4)
NAMES = {1: "native_eager", 6: "check_native", 4: "check_combined",
         5: "native_graph", 3: "combined_graph", 21: "v21_graph", 19: "operators_graph"}
ORDERS = ((5, 3), (3, 5), (3, 5), (5, 3))
FOUR = ((5, 19, 21, 3), (3, 21, 19, 5), (21, 5, 3, 19), (19, 3, 5, 21))


def schedule(repeats, include_prior, profile):
    ab.require((profile and repeats == 0) or
               (not profile and repeats > 0 and repeats % 2 == 0),
               "use zero pairs only for profiling, even positive pairs for timing")
    warmup = (5, 3, 21, 19) if include_prior and not profile else (5, 3)
    orders = FOUR if len(warmup) == 4 else ORDERS
    ab.require(len(VERIFY) + len(warmup)*(1+repeats) < SLOTS, "mode slot budget")
    plan = [("verify", i, arm) for i, arm in enumerate(VERIFY)]
    plan.extend(("warmup", -1, arm) for arm in warmup)
    plan.extend(("timed", i, arm) for i in range(repeats) for arm in orders[i % len(orders)])
    return plan


def controls(folder):
    for rank in range(4):
        with (folder/f"rank{rank}").open("xb") as f:
            f.truncate(SLOTS*(COUNT.size+SPAN))
    with (folder/"mode").open("x+b") as f:
        f.truncate(SLOTS)
        return mmap.mmap(f.fileno(), 0)


def rank_stats(folder, slot, arm, limit):
    common = None
    for rank in range(4):
        path = folder/f"rank{rank}"
        ab.require(path.stat().st_size == SLOTS*(COUNT.size+SPAN), "rank buffer size")
        with path.open("rb") as f:
            f.seek(slot*COUNT.size)
            info = COUNT.unpack(f.read(COUNT.size))
            code, calls = info[:2]
            ab.require(code == arm and 0 < calls <= SPAN//2 and calls % 16 == 0,
                       f"QKV count at slot {slot} rank {rank}: {code}, {calls}")
            f.seek(COUNT.size*SLOTS + slot*SPAN)
            shapes = struct.unpack(f"<{calls}H", f.read(calls*2))
        ab.require(all(0 < n <= limit for n in shapes), "invalid QKV width")
        steps = list(shapes[::16])
        ab.require(tuple(n for n in steps for _ in range(16)) == shapes, "QKV layer widths")
        record = (steps, list(info[2:5]), list(info[5:8]))
        ab.require(common is None or common == record, "TP rank disagreement")
        common = record
    return common


class Graphs:
    """Check the observed graph increments against each arm independently.

    A QKV prefix is eligible at full width. GDN requires pure decode metadata
    as well. A batch that never reaches a pure BS32 decode has no BS32 GDN
    replay. The reference graph pass determines that subset of the QKV steps.
    """
    def __init__(self, bs, prompt, output, limit):
        self.bs = bs
        self.limit = limit
        self.tokens = bs*(prompt+output-1)
        self.steps = None
        self.qkv = [0, 0, 0]
        self.gdn = [0, 0, 0]
        self.full_qkv = self.full_gdn = None
        self.banks = set()

    def check(self, folder, slot, arm):
        steps, gdn, qkv = rank_stats(folder, slot, arm, self.limit)
        if self.steps is None:
            ab.require((slot, arm) == (1, 1), "missing initial eager reference")
            ab.require(sum(steps) == self.tokens, f"scheduled {sum(steps)} expected {self.tokens}")
            self.steps = steps
            self.full_qkv = steps.count(self.bs)
            print("length21 steps", self.bs, steps, flush=True)
        ab.require(steps == self.steps, f"slot {slot} changed scheduler widths {steps}")
        replay = arm != 1
        if arm == 6:
            ab.require(self.full_gdn is None and gdn[0] % 48 == 0, "partial GDN layer group")
            self.full_gdn = gdn[0]//48
            ab.require(0 <= self.full_gdn <= self.full_qkv, "GDN replay exceeds full widths")
        if replay:
            ab.require(self.full_gdn is not None, "missing reference replay")
            # Arm 21 reuses candidate decode and the v21 prefill schedule.
            # It cannot create a third graph bank.
            self.banks.add(arm in (3, 4, 21, 19))
            self.qkv[0] += 16*self.full_qkv
            self.qkv[1] = 16*int(self.full_qkv > 0)
            self.gdn[0] += 48*self.full_gdn
            self.gdn[1] = 48*len(self.banks)*int(self.full_gdn > 0)
            if arm in (4, 6):
                self.gdn[2] += 48*self.full_gdn
            if arm == 4:
                self.qkv[2] += 16*self.full_qkv
        ab.require(gdn == self.gdn and qkv == self.qkv,
                   f"slot {slot} graph counters {gdn} {qkv} expected {self.gdn} {self.qkv}")
        return dict(steps=steps, qkv_calls_per_rank=16*len(steps),
                    gdn_cumulative_per_rank=gdn, qgraph_cumulative_per_rank=qkv)

    def layout(self):
        return dict(steps=self.steps, full_qkv_steps=self.full_qkv, full_gdn_steps=self.full_gdn,
                    scheduled_tokens=self.tokens, max_num_batched_tokens=self.limit,
                    submission="single_generate", span_bytes=SPAN)


def check_parity(folder, steps):
    from parity import audit
    target = folder/"verify.audit"
    audit(target)
    trace = [s for s in steps for _ in range(16)]
    digests = {}
    for path in sorted(target.glob("*.jsonl")):
        data = path.read_bytes()
        rows = [json.loads(line) for line in data.splitlines()]
        ab.require([r["tokens"] for r in rows] == trace, "QKV validation coverage")
        ab.require([r["call"] for r in rows] == list(range(1, len(trace)+1)), "QKV sequence")
        for r in rows:
            for key, width in (("Q", 1536), ("K", 256), ("V", 256), ("Gate", 1536)):
                item = r["outputs"][key]
                ab.require(item["elements"] == r["tokens"]*width and item["bit_mismatches"] == 0,
                           "QKV parity or width")
        digests[rows[0]["device"]] = ab.sha(data)
    ab.require(set(digests) == {0, 1, 2, 3}, "QKV rank receipts")
    return 4*sum(trace)*3584, digests


def summarize(rows, bs, output, repeats, include_prior):
    ab.require([(r["phase"], r["iteration"], r["arm"]) for r in rows] ==
               schedule(repeats, include_prior, False), "timing order")
    timed = [r for r in rows if r["phase"] == "timed"]
    ref = [r["wall_ns"] for r in timed if r["arm"] == 5]
    result = {}
    for arm in ((5, 3, 21, 19) if include_prior else (5, 3)):
        samples = [r for r in timed if r["arm"] == arm]
        ab.require([r["iteration"] for r in samples] == list(range(repeats)), "trial order")
        walls = [r["wall_ns"] for r in samples]
        stats = dict(output_tok_s=bs*output*repeats*1e9/sum(walls),
                     gain_pct=100*(sum(ref)-sum(walls))/sum(walls),
                     mean_batch_saving_ms=(sum(ref)-sum(walls))/(1e6*repeats),
                     wins=sum(a > b for a, b in zip(ref, walls)),
                     paired_pct=[100*(a-b)/b for a, b in zip(ref, walls)])
        for key in ("wall_ms", "ttft_ms", "tpot_ms"):
            vals = [r[key] for r in samples]
            stats[key] = statistics.mean(vals) if None not in vals else None
        result[NAMES[arm]] = stats
    return result


def main():
    ab.require(__debug__, "run without -O")
    folder = Path(os.environ["Q38_CROSS"])
    bs = int(os.environ["Q38_BATCH"])
    prompt = int(os.environ["Q38_LONG_PROMPT"])
    output = int(os.getenv("Q38_LONG_OUTPUT", "16"))
    profile = os.getenv("Q38_PROFILE_STEP") == "1"
    repeats = int(os.getenv("Q38_LONG_REPEATS", "0" if profile else "2"))
    include_prior = os.getenv("Q38_PRIOR") == "1" and not profile
    plan = schedule(repeats, include_prior, profile)
    ab.require(bs in (1, 32) and prompt in (4096, 8192) and output == 16, "unsupported workload")
    ab.require(folder.is_absolute() and not (folder/"timing.jsonl").exists(), "fresh absolute directory required")
    ab.require(os.getenv("Q38_MODE") == "candidate" and os.getenv("VLLM_BATCH_INVARIANT", "0") != "1",
               "unexpected dispatch settings")
    if bs == 32:
        ab.require(os.getenv("VLLM_ENABLE_V1_MULTIPROCESSING") == "0", "in-process BS32 scheduler required")
    from gated import verified
    guard = verified()["verification_sha256"]
    base = ab.load(ROOT/"results/r14/verifyA.json")
    cfg = ab.config(SimpleNamespace(batches=[1, 32], prompt_tokens=128, output_tokens=32,
                                    gpu_memory_utilization=0.90))
    ab.require(base["configuration"] == cfg, "v20 engine mismatch")
    cfg.update(prompt_tokens=prompt, output_tokens=output)
    cfg["sampling"].update(min_tokens=output, max_tokens=output)
    limit = cfg["engine"]["max_num_batched_tokens"]
    ab.require(cfg["engine"]["enable_chunked_prefill"] and cfg["engine"]["max_model_len"] >= prompt+output,
               "incompatible context length or chunking")
    ids = ab.prompts(bs, prompt)
    prior = next(r for r in base["samples"] if r["batch"] == bs and r["iteration"] == 0)
    ab.require([r[:128] for r in ids] == prior["prompt_token_ids"], "prompt prefix mismatch")
    ab.require(len({r[0] for r in ids}) == bs, "request prefix collision")
    graphs = Graphs(bs, prompt, output, limit)
    ctrl = controls(folder)
    import vllm
    runtime = dict(vllm=vllm.__version__, vllm_ascend=importlib.metadata.version("vllm-ascend"))
    ab.require(runtime == base["runtime"] and all(v.split("+")[0] == "0.30.0" for v in runtime.values()),
               "runtime mismatch")
    llm = vllm.LLM(**copy.deepcopy(cfg["engine"]))
    sampler = vllm.SamplingParams(**cfg["sampling"])
    current = llm.llm_engine.vllm_config
    ab.require(current.parallel_config.tensor_parallel_size == 4 and current.speculative_config is None,
               "expected TP4, no speculative decoding")
    cache = current.cache_config
    ab.require(cache.enable_prefix_caching and cache.mamba_cache_mode == "align", "Mamba align required")
    ab.check_worker_settings(llm)
    rows = []
    reference = None
    elements = digests = None
    print("length21 begin", bs, prompt, output, repeats, "arms", [a for _, _, a in plan], flush=True)

    for slot, (phase, iteration, arm) in enumerate(plan, 1):
        print("long trial", bs, slot, phase, NAMES[arm], flush=True)
        ctrl[slot] = arm
        ctrl[0] = slot
        try:
            # One LLM.generate with all bs prompts at once. A positive slot
            # preserves the token IDs and changes the cache salt for every pass.
            row = ab.generate(llm, sampler, cfg, bs, slot)
        finally:
            ctrl[0] = 0
        ab.require(row["prompt_token_ids"] == ids, "input changed")
        tokens = row["output_token_ids"]
        metrics = row["metrics"]
        ab.require(len(tokens) == len(metrics) == bs and all(len(t) == output for t in tokens), "output shape")
        ab.require(all(type(v) is int and v >= 0 for t in tokens for v in t), "invalid output IDs")
        ab.require(all(m["cached_tokens"] in (0, None) for m in metrics), "prefix cache reuse")
        counters = graphs.check(folder, slot, arm)
        if reference is None:
            reference = copy.deepcopy(tokens)
            ab.save(folder/"reference_hashes.json", dict(
                prompt_digest=ab.sha(ab.dump(ids).encode()),
                output_digest=ab.sha(ab.dump(reference).encode()),
                batch=bs, samples=bs*output, source="native_eager"))
        errors = [(i, j) for i in range(bs) for j in range(output) if tokens[i][j] != reference[i][j]]
        if errors:
            ab.save(folder/"rejected.json", dict(slot=slot, arm=arm, batch=bs, phase=phase,
                    mismatches=len(errors), first_request=errors[0][0], first_position=errors[0][1]))
            raise ValueError("token identity failed")
        rec = dict(slot=slot, iteration=iteration, phase=phase, mode=NAMES[arm], arm=arm, batch=bs,
                   output_ids=bs*output, token_mismatches=0, matched_ranks=4,
                   wall_ms=row["wall_ns"]/1e6, wall_ns=row["wall_ns"],
                   cache_metrics_present=sum(m["cached_tokens"] is not None for m in metrics), **counters)
        ab.require(type(rec["wall_ns"]) is int and rec["wall_ns"] > 0, "wall time")
        for key in ("ttft_ms", "tpot_ms"):
            vals = [m[key] for m in metrics]
            rec[key] = statistics.mean(vals) if all(ab.positive(v) for v in vals) else None
        rows.append(rec)
        with (folder/"timing.jsonl").open("a") as f:
            print(ab.dump(rec), file=f)
        print("long done", slot, round(rec["wall_ms"], 3), flush=True)
        if arm == 4:
            elements, digests = check_parity(folder, graphs.steps)
            print("long verified", bs, elements, flush=True)

    ab.check_worker_settings(llm)
    ab.require(ctrl[:] == bytes([0]+[a for _, _, a in plan]).ljust(SLOTS, b"\x00"), "mode receipt")
    ctrl.close()
    ab.require(elements and digests, "missing QKV parity")
    ab.require(len(rows) == len(plan) and all(r["token_mismatches"] == 0 for r in rows),
               "incomplete trial sequence")
    arms = {} if profile else summarize(rows, bs, output, repeats, include_prior)
    result = dict(batch=bs, workers=4, repeats=repeats, guard=guard, runtime=runtime,
                  prompt_tokens=prompt, output_tokens=output, layout=graphs.layout(),
                  qkv_verify_bf16_elements=elements, qkv_audit_sha256=digests,
                  input_equal=True, output_equal=True, operator_arm=include_prior, prior_arm=include_prior,
                  compared_token_count=(len(rows)-1)*bs*output, token_mismatches=0,
                  timing_sha256=ab.sha((folder/"timing.jsonl").read_bytes()), rows=rows, arms=arms)
    if profile:
        result.update(mismatches=0, visible_tokens=result["compared_token_count"], qkv_checked=elements)
        ab.save(folder/"capture.json", result)
        print("PROFILE21 CAPTURE OK", flush=True)
    else:
        ab.save(folder/"completed.json", result)
        print("LONG PASS", bs, len(rows), ab.dump(arms), flush=True)


if __name__ == "__main__":
    main()
