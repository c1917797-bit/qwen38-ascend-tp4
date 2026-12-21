# SPDX-License-Identifier: Apache-2.0
"""Verify four paired norm30/probe30.py reports and export one CSV row per shape.

Examples from the campaign root
  python -B bench/micro_eval30.py results/probe30
  python -B bench/micro_eval30.py results/screen --rows 539 1280 2560 --pairs 6 --repeats 32 --csv results/screen.csv

The old arm uses norm23 or n40. The new arm uses norm30. Both must have passed
first and last BF16 and guard checks against the native reference. Each rank's
gain is 100 * (median(old_us) / median(new_us) - 1). The summary takes medians
across four ranks separately for old, new and gain. Ties count as zero wins.
These are cached-gamma dispatch measurements, including host and device time.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median


ARMS = ("old", "new")
ERROR_KEYS = {f"{arm}/{stage}" for arm in ARMS for stage in ("first", "last")}
ERROR_FIELDS = ("post", "residual", "guards", "input_a", "input_b", "gamma")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique_keys(items):
    obj = {}
    for key, value in items:
        require(key not in obj, f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def labels(obj, keys, name):
    require(isinstance(obj, dict) and set(obj) == set(keys),
            f"{name} must have exactly {sorted(keys)}")


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def verify_record(rec, rank, pairs):
    labels(rec, ("rows", "blocks", "us", "errors", "order", "median_us", "gain_pct"),
           "paired record")
    n = rec["rows"]
    require(type(n) is int and 513 <= n <= 8064, "rows outside 513..8064")
    blocks = 40 if n in (1280, 2560) else 32
    require(type(rec["blocks"]) is int and rec["blocks"] == blocks,
            f"rows={n} expected {blocks} blocks")
    labels(rec["errors"], ERROR_KEYS, f"rows={n} errors")
    for key, counts in rec["errors"].items():
        require(isinstance(counts, list) and len(counts) == len(ERROR_FIELDS),
                f"rows={n} {key} expected six error counts")
        for field, count in zip(ERROR_FIELDS, counts):
            require(type(count) is int and count == 0,
                    f"rows={n} {key} {field} error count {count!r}")
    orders = rec["order"]
    require(isinstance(orders, list) and len(orders) == pairs,
            f"rows={n} expected {pairs} orders")
    for i, order in enumerate(orders):
        expected = ["new", "old"] if (i + rank + n) % 2 else ["old", "new"]
        require(order == expected, f"rows={n} pair={i} expected order {expected}")
    for name in ("us", "median_us"):
        labels(rec[name], ARMS, f"rows={n} {name}")
    values = {}
    for arm in ARMS:
        samples = rec["us"][arm]
        require(isinstance(samples, list) and len(samples) == pairs and
                all(finite(v) and v > 0 for v in samples),
                f"rows={n} {arm} expected {pairs} finite positive times")
        value = median(samples)
        reported = rec["median_us"][arm]
        require(finite(reported) and value == reported,
                f"rows={n} {arm} median mismatch, recalculated {value}")
        values[arm + "_us"] = value
    gain = 100 * (values["old_us"] / values["new_us"] - 1)
    require(finite(rec["gain_pct"]) and gain == rec["gain_pct"],
            f"rows={n} gain mismatch, recalculated {gain}")
    values["gain_pct"] = gain
    return n, values


def read_rank(path, rank):
    try:
        doc = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
        labels(doc, ("rank", "pairs", "repeats", "records"), "rank report")
        require(type(doc["rank"]) is int and doc["rank"] == rank,
                f"expected rank {rank}")
        for key in ("pairs", "repeats"):
            require(type(doc[key]) is int and doc[key] > 0, f"invalid {key}")
        require(isinstance(doc["records"], list) and doc["records"], "empty records")
        records = {}
        for rec in doc["records"]:
            n, values = verify_record(rec, rank, doc["pairs"])
            require(n not in records, f"duplicate rows={n}")
            records[n] = values
        return (doc["pairs"], doc["repeats"], list(records)), records
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{path} {exc}") from exc


def summarize(root, rows=None, pairs=None, repeats=None):
    ranks = []
    for rank in range(4):
        path = root / f"{rank}.json"
        actual, records = read_rank(path, rank)
        if rank == 0:
            expected = actual
            for name, requested, measured in zip(("pairs", "repeats", "rows"),
                                                  (pairs, repeats, rows), actual):
                require(requested is None or requested == measured,
                        f"{path} expected {name}={requested}, got {measured}")
        require(actual == expected, f"{path} pairs, repeats or shape order differ from rank 0")
        ranks.append(records)
    pairs, repeats, shapes = expected
    summary = []
    for n in shapes:
        samples = [data[n] for data in ranks]
        line = {"rows": n, "width": 5120, "blocks": 40 if n in (1280, 2560) else 32,
                "pairs": pairs, "repeats": repeats,
                "rank_wins": sum(v["new_us"] < v["old_us"] for v in samples)}
        for field in ("old_us", "new_us", "gain_pct"):
            line["median_rank_" + field] = median(v[field] for v in samples)
        for rank, sample in enumerate(samples):
            line.update({f"r{rank}_{key}": val for key, val in sample.items()})
        summary.append(line)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("results/probe30"),
                        help="paired 0.json through 3.json (default results/probe30)")
    parser.add_argument("--csv", type=Path, help="new file (default DIRECTORY/micro_eval30.csv)")
    parser.add_argument("--rows", nargs="+", type=int, help="require these shapes in this exact order")
    parser.add_argument("--pairs", type=int, help="require this many alternating pairs per rank")
    parser.add_argument("--repeats", type=int, help="require this many dispatches per timed burst")
    args = parser.parse_args()
    target = args.csv or args.directory / "micro_eval30.csv"
    try:
        lines = summarize(args.directory, args.rows, args.pairs, args.repeats)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(lines[0]))
            writer.writeheader()
            writer.writerows(lines)
    except (OSError, ValueError, OverflowError) as error:
        parser.error(str(error))
    print("Four-rank medians, cached-gamma dispatch")
    print(" rows    old_us    new_us   gain_pct   rank_wins")
    for row in lines:
        print(f"{row['rows']:5d} {row['median_rank_old_us']:9.3f} "
              f"{row['median_rank_new_us']:9.3f} {row['median_rank_gain_pct']:+10.3f} "
              f"{row['rank_wins']:7d}/4")
    print(f"CSV {target}")


if __name__ == "__main__":
    main()
