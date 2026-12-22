#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check historical measurements with the standard library, independently of release tests."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OPS = ROOT / "operators"
SIX = {
    "l2norm_fwd": ("l2", 28),
    "fused_gdn_gating": ("gate", 20),
    "gather_ssm_states": ("gather", 24),
    "layer_norm_fwd": ("rms", 20),
    "scatter_ssm_states": ("scatter", 24),
    "batch_memcpy": ("memcpy", 40),
}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def equal(x, y, label):
    require(math.isclose(float(x), float(y), abs_tol=1e-7), label)


def load(path):
    return json.loads(path.read_bytes())


def rows(path):
    return list(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))


def files():
    pdfs = set()
    for line in (HERE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, key = line.split("  ", 1)
        p = ROOT / key
        require(p.resolve(strict=True) == p and ROOT in p.parents, key)
        require(hashlib.sha256(p.read_bytes()).hexdigest() == digest, key)
        if p.suffix == ".pdf":
            require(p.read_bytes().startswith(b"%PDF-"), key)
            pdfs.add(p)
    expected = {OPS / name / "reports/optimization.pdf" for name in SIX}
    expected.add(OPS / "split_qkv_rmsnorm_mrope/reports/optimization.pdf")
    require(pdfs == expected, "QKV reference and all six target reports")


def check_six(name, variant, count):
    base = OPS / name / "reports"
    previous = load(base / "v17.json")
    for step in ("first", "tiled"):
        for key, case in previous.get(step, {}).get("cases", {}).items():
            require(case["checked_bytes"] > 0 and case["unequal_bytes"] == 0, key)
    expected_failed = {"l2": 5, "rms": 1}.get(variant, 0)
    failed = previous["rejected_checks"]
    require(len(failed) == expected_failed and all(t["unequal_bytes"] > 0 for t in failed.values()),
            name + " rejected checks")
    windows = load(base / "v19-msprof.json")
    measured = rows(base / "v19.csv")
    require(len(measured) == count, name)
    seen = set()
    for r in measured:
        key = (r["run"], r["case"])
        require(key not in seen and int(r["checked_bytes"]) > 0 and int(r["unequal_bytes"]) == 0, key)
        seen.add(key)
        for arm in ("native", "trial"):
            samples = windows[key[0]]["cases"][key[1]][arm]["samples_us"]
            require(len(samples) == 24 and all(math.isfinite(x) and x > 0 for x in samples), key)
            for label, func in (("min", min), ("p50", median), ("max", max)):
                equal(func(samples), r[f"{arm}_{label}_us"], key)
        equal(100 * (1 - float(r["trial_p50_us"]) / float(r["native_p50_us"])), r["reduction_pct"], key)
    require(seen == {(s, k) for s, w in windows.items() for k in w["cases"]}, name + " windows")
    pairs = rows(base / "v19-integration.csv")
    runs = {"boundary1", "boundary32", "crossR1", "crossR32"} if variant == "memcpy" else {"solo1", "solo32"}
    require({x["run"] for x in pairs} == runs and len(pairs) == len(runs), name + " integration")
    for row in pairs:
        key = row["run"]
        n, prompt, output = (6, 890, 16) if variant == "memcpy" else (4, 128, 32)
        shape = tuple(int(row[x]) for x in ("batch", "input_length", "output_length"))
        require(shape == (32 if key.endswith("32") else 1, prompt, output), key)
        require(row["variant"] == variant and int(row["token_mismatches_in_run"]) == 0, key)
        a, b = [list(map(float, row[col].split())) for col in ("ref_wall_ms", "trial_wall_ms")]
        require(len(a) == len(b) == int(row["pairs"]) == n and min(a+b) > 0, key)
        equal((sum(a) / sum(b) - 1) * 100, row["gain_pct"], key)
        require(sum(x > y for x, y in zip(a, b)) == int(row["wins"]), key)
        for arm, times in (("reference", a), ("trial", b)):
            equal(1000 * n * int(row["batch"]) * int(row["output_length"]) / sum(times),
                  row[arm + "_tok_s"], key)
    print(f"{name}: {count} comparisons, {sum(int(x['pairs']) for x in pairs)} model pairs")
    return sum(int(x["checked_bytes"]) for x in measured)


def check_add():
    base = OPS / "add_rms_norm/reports"
    old = load(base / "v22.json")["records"]
    require(len(old) == 10 and all(r["errors"]["2"] == [0, 0] for r in old), "v22 mode 2")
    short = load(base / "v23.json")["short_probe"]
    require(all(r["selected_mismatches"] == 0 for r in short), "v23 mode selection")
    require(any(r["rows"] == 512 and r["mode2_mismatches"] > 0 for r in short), "v23 failure")
    raw = load(base / "v30-pairs.json")
    table = rows(base / "v30.csv")
    require(len(table) == len({x["rows"] for x in table}) == 17 and len(raw) == 68, "v30 sizes")
    for row in table:
        n = int(row["rows"])
        group = [r for r in raw if r["rows"] == n]
        require(sorted(r["rank"] for r in group) == list(range(4)), n)
        gains = []
        for r in group:
            require(len(r["errors"]) == 4 and all(err == [0]*6 for err in r["errors"].values()), n)
            rank = r["rank"]
            for arm in ("old", "new"):
                samples = r["us"][arm]
                require(len(samples) == 6 and min(samples) > 0, n)
                equal(median(samples), row[f"r{rank}_{arm}_us"], n)
            gain = 100 * (median(r["us"]["old"]) / median(r["us"]["new"]) - 1)
            equal(gain, row[f"r{rank}_gain_pct"], n)
            gains.append(gain)
        equal(median(gains), row["median_rank_gain_pct"], n)
        require(sum(g > 0 for g in gains) == int(row["rank_wins"]), n)
    require([x["rows"] for x in table if x["rank_wins"] == "4"] == ["5248"], "v30 dispatch")


def check_qkv():
    base = OPS / "split_qkv_rmsnorm_mrope/reports"
    original = load(base / "v10.json")
    scores = [original[k]["score"] for k in sorted(original)]
    equal(min(scores[2:]) - max(scores[:2]), -1.2956437200744375, "double-buffer confirmation")
    early = load(base / "v11.json")
    require(len(early["oracle"]) == 7 and all(r["strict_fp32"] == 0 for r in early["oracle"]),
            "strict FP32 failure must remain visible")
    require(not early["target_achieved"] and early["official_score"] < early["target_score"], "v11 score")
    qkv = load(base / "v12-v17.json")
    require(qkv["v12"]["rejected"]["different_BF16_elements"] == 2, "v12 rejected")
    require(qkv["v12"]["correctness"]["bit_mismatches"] == qkv["v13"]["fix_mismatches"]
            == qkv["v17"]["mismatches"] == 0, "QKV parity")


    records = rows(base / "v17-model.csv")
    require(len(records) == 2 and {r["batch"] for r in records} == {"1", "32"}, "QKV batches")
    for row in records:
        batch = row["batch"]
        require((row["prompt_tokens"], row["output_tokens"]) == ("128", "32"), batch)
        require(int(row["bit_mismatches"]) == int(row["token_mismatches"]) == 0, batch)
        a, b = [list(map(float, row[x + "_wall_ms"].split())) for x in ("baseline", "trial")]
        require(len(a) == len(b) == 12 and all(x > y > 0 for x, y in zip(a, b)), batch)
        require(int(row["wins"]) == 12, batch)
        ref = qkv["v17"]["model"][batch]
        gains = [100 * (x / y - 1) for x, y in zip(a, b)]
        for actual, expected in zip([min(gains), max(gains)], ref["pair_range_pct"]):
            equal(actual, expected, batch)
        equal(100 * (sum(a) / sum(b) - 1), row["gain_pct"], batch)
        equal(row["gain_pct"], ref["gain_pct"], batch)
        for key, times in (("baseline", a), ("trial", b)):
            equal(1000 * len(times) * int(batch) * 32 / sum(times), row[key + "_tok_s"], batch)
    require(sum(int(r["bf16_elements"]) for r in records) == 2407071744, "QKV BF16")
    require(sum(int(r["total_tokens"]) for r in records) == 33792, "QKV tokens")


def check_long():
    layout = rows(HERE / "v30-layout.csv")
    table = rows(HERE / "v30-model.csv")
    require(len(layout) == 4 and len(table) == 40, "historical TP4")
    require({x["run"] for x in layout} == {"b4s", "b4b", "b8s", "b8b"}, "v30 workloads")
    for workload in layout:
        key = workload["run"]
        batch, rounds, steps = (1, 6, 15) if key.endswith("s") else (32, 4, 0)
        expected = (1024 * int(key[1]), batch, 16, rounds, steps, steps, 0)
        fields = ("prompt_tokens", "batch", "output_tokens", "repeats", "full_qkv_steps",
                  "full_gdn_steps", "token_mismatches")
        require(tuple(int(workload[k]) for k in fields) == expected, key)
        results = {}
        for mode, arm in (("operators", "19"), ("combined", "3")):
            group = [r for r in table if r["run"] == key and r["mode"] == mode]
            require(sorted(int(r["iteration"]) for r in group) == list(range(rounds)), key)
            for r in group:
                require(r["arm"] == arm and int(r["batch"]) == batch
                        and r["prompt_tokens"] == workload["prompt_tokens"], key)
                require(min(int(r["baseline_ns"]), int(r["trial_ns"])) > 0, key)
                equal(100 * (int(r["baseline_ns"]) / int(r["trial_ns"]) - 1), r["gain_pct"], key)
            results[mode] = {r["iteration"]: (r["native_slot"], r["baseline_ns"]) for r in group}
            gain = 100 * (sum(int(r["baseline_ns"]) for r in group)
                          / sum(int(r["trial_ns"]) for r in group) - 1)
            floor = min(float(r["gain_pct"]) for r in group)
            print(f"{key} {mode}: pooled {gain:+.2f}%  minimum {floor:+.2f}%")
        require(results["operators"] == results["combined"], key + " shared control")


def main():
    files()
    check_qkv()
    total = sum(check_six(name, *spec) for name, spec in SIX.items())
    require(total == 3767437920, "v19 coverage")
    check_add()
    for name in ("v18-fusion", "v20-fusion"):
        require(all(n > 0 and not bad for n, bad in load(HERE / (name + ".json"))["checks"].values()), name)
    check_long()
    print("PASS  QKV reference, six targets, 156 v19 comparisons, 7488 msprof windows, 64 model pairs")


if __name__ == "__main__":
    main()
