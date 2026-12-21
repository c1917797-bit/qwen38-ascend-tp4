"""Verify the strict TP4 campaign locally and export a redacted report.

python3 -B bench/verify13.py results/probe13.json results/r13
"""

import argparse
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import re
import sys

import parity
import qwen38_strict as ab


WIDTHS = {"Q": 1536, "K": 256, "V": 256, "Gate": 1536}
HCCL = "verified HCCL_DETERMINISTIC on all 4 workers"


def require(ok):
    if not ok:
        raise ValueError("evidence mismatch")


def checked_outputs(row):
    """Count only BF16 elements for which an explicit comparison was logged."""
    outputs = row["outputs"]
    require(set(outputs) == set(WIDTHS))
    require(type(row["tokens"]) is int and row["tokens"] > 0)
    for name, width in WIDTHS.items():
        o = outputs[name]
        require(type(o["bit_mismatches"]) is int and o["bit_mismatches"] == 0)
        require(type(o["elements"]) is int and o["elements"] == row["tokens"] * width)
    return sum(o["elements"] for o in outputs.values())


def probe_summary(path):
    # parity binds the selected bridge to the digest captured during the probe.
    parity.check_probe(path)
    p = ab.load(path)
    rows = p["rows"]
    require(p["passed"] is True)
    require(re.fullmatch(r"[a-f0-9]{64}", p["bridge_sha256"]))
    total = sum(checked_outputs(row) for row in rows)
    max_error = {k: 0.0 for k in WIDTHS}
    nearest = max_error.copy()
    for row in rows:
        for name, o in row["outputs"].items():
            native, candidate, rounded = (o[k] for k in (
                "native_fp32_error", "candidate_fp32_error", "nearest_bf16_error"))
            require(all(type(v) in (float, int) and math.isfinite(v) and v >= 0
                        for v in (native, candidate, rounded)))
            require(native == candidate and rounded <= native)
            if name in ("V", "Gate"):
                require(candidate == 0)
            max_error[name] = max(max_error[name], candidate)
            nearest[name] = max(nearest[name], rounded)
    return dict(cases=[r["tokens"] for r in rows], bridge_sha256=p["bridge_sha256"],
                bf16_elements=total, bit_mismatches=0,
                native_and_candidate_max_abs_vs_fp32=max_error,
                nearest_bf16_max_abs_vs_fp32=nearest)


def workers(folder, stage):
    log = (folder / (stage + ".log")).read_text(encoding="utf-8", errors="replace")
    require(log.count(HCCL) == 2)
    pairs = set(re.findall(r"Worker_TP(\d+) pid=(\d+)", log))
    ids = {p for _, p in pairs}
    require(len(pairs) == len(ids) == 4 and {r for r, _ in pairs} == set("0123"))
    marked = set(re.findall(r"Q38 deterministic worker (\d+) True\b", log))
    require(ids <= marked and not re.search(r"Q38 deterministic worker \d+ False\b", log))
    for worker in ids:
        require((folder / (stage + ".env") / worker).read_text() == "strict")
    if stage.endswith("A"):
        require("Q38 patch applied" not in log)
    return ids


def activation(folder, phase, ids):
    directory = folder / (phase + ".audit")
    parity.audit(directory)
    files = list(directory.glob("*.jsonl"))
    require({p.stem for p in files} == ids)
    counts = []
    sizes = set()
    total = 0
    for path in files:
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        counts.append(len(rows))
        sizes.update(row["tokens"] for row in rows)
        if phase == "verify":
            total += sum(checked_outputs(row) for row in rows)
    result = dict(workers=len(files), logged_rows=sum(counts), logged_token_counts=sorted(sizes))
    if phase == "verify":
        result.update(logged_bf16_elements=total, bit_mismatches=0)
    return result


def config_summary(doc):
    cfg, runtime = doc["configuration"], doc["runtime"]
    engine, sampling = cfg["engine"], cfg["sampling"]
    require(cfg["driver_sha256"] == ab.sha(Path(ab.__file__).read_bytes()))
    require(all(re.fullmatch(r"[a-f0-9]{64}", cfg[k])
                for k in ("model_config_sha256", "weight_index_sha256")))
    require(cfg["HCCL_DETERMINISTIC"] == "strict" and cfg["LCCL_DETERMINISTIC"] == "1")
    require(cfg["batches"] == [1, 32] and cfg["prompt_tokens"] == 128 and cfg["output_tokens"] == 32)
    require(engine["tensor_parallel_size"] == 4 and engine["dtype"] == "bfloat16")
    require(engine["enforce_eager"] is True and engine["async_scheduling"] is False
            and engine["speculative_config"] is None and engine["language_model_only"] is True)
    require(engine["seed"] == sampling["seed"] == 0 and sampling["temperature"] == 0
            and sampling["ignore_eos"] is True and sampling["n"] == 1
            and sampling["min_tokens"] == sampling["max_tokens"] == cfg["output_tokens"])
    require(0 < engine["gpu_memory_utilization"] < 1)
    for key in ("vllm", "vllm_ascend"):
        require(runtime[key].split("+", 1)[0] == "0.30.0")
    return dict(vllm="0.30.0", vllm_ascend="0.30.0", tp=4, dtype="bfloat16", eager=True,
                async_scheduling=False, mtp=False, seed=0, greedy=True,
                gpu_memory_utilization=engine["gpu_memory_utilization"],
                batches=cfg["batches"], prompt_tokens=128, output_tokens=32,
                HCCL_DETERMINISTIC="strict", LCCL_DETERMINISTIC="1", torch_warn_only=True,
                driver_sha256=cfg["driver_sha256"],
                model_config_sha256=cfg["model_config_sha256"], weight_index_sha256=cfg["weight_index_sha256"])


def performance(folder, docs):
    a, b, x, y = (docs[k] for k in ("verifyA", "verifyB", "perfA", "perfB"))
    require(a["repeats"] == b["repeats"] == 1)
    require(x["repeats"] == y["repeats"] == 3)
    # The strict driver checks all prompts, all output IDs including warmups,
    # configuration/runtime identity, cache status and both receipt bindings.
    summary = ab.summarize(a, b, [(x, y)])
    require(summary == ab.load(folder / "summary.json"))
    counts = {doc["phase"]: sum(len(seq) for row in doc["samples"]
                               for seq in row["output_token_ids"]) for doc in (a, x)}
    by_batch = {}
    for bs, entry in summary["performance"].items():
        pair = entry["pairs"][0]
        for doc in (x, y):
            pair[doc["arm"]]["wall_ms"] = [
                row["wall_ns"] / 1e6 for row in doc["samples"]
                if row["batch"] == int(bs) and row["iteration"] >= 0
            ]
        by_batch[bs] = pair
    return dict(all_ids_equal=True, verification_sha256=summary["verification_sha256"],
                output_ids_per_arm_including_warmup=counts, repeats=x["repeats"],
                warmup_per_batch=1, performance=by_batch)


def verify(probe, folder):
    if not __debug__:
        raise SystemExit("use regular Python without -O")
    # Upstream assertions and mismatch messages can contain identifiers or
    # individual tokens. Only a fixed stage label may leave this process.
    stage = "probe"
    try:
        with redirect_stdout(io.StringIO()):
            result = {"probe": probe_summary(probe)}
            docs, activations = {}, {}
            for phase in ("verify", "perf"):
                for arm in ("A", "B"):
                    name = phase + arm
                    stage = name + " determinism"
                    ids = workers(folder, name)
                    docs[name] = ab.load(folder / (name + ".json"))
                    if arm == "B":
                        stage = phase + " activation"
                        activations[phase] = activation(folder, phase, ids)
            result["activation"] = activations
            result["strict_workers_per_stage"] = {name: 4 for name in docs}
            stage = "configuration"
            result["configuration"] = config_summary(docs["verifyA"])
            stage = "token parity and summary"
            result.update(performance(folder, docs))
            stage = "report"
            raw = json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":"))
            output = folder / "verified.json"
            if output.exists():
                require(ab.load(output) == result)
            else:
                with output.open("x", encoding="utf-8") as file:
                    file.write(raw + "\n")
    except Exception:
        raise SystemExit("verification failed at " + stage) from None
    print(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("probe", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    verify(args.probe, args.folder)
