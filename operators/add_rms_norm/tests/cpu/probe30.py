# SPDX-License-Identifier: Apache-2.0
"""NPU bit gate and paired cached-gamma dispatch measurements, per rank."""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from norm30.add5120 import Post5120 as New


DEFAULT_ROWS = [513, 539, 1152, 1280, 1408, 2434, 2560, 2816, 3456,
                3584, 3840, 4096, 4736, 4864, 5248, 6001, 8064]


def different(a, b):
    if a.shape != b.shape or a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        raise RuntimeError("expected equal shapes and two BF16 tensors")
    return int(torch.count_nonzero(a.cpu().view(torch.int16) != b.cpu().view(torch.int16)))


def measure(fn, repeats):
    torch.npu.synchronize()
    start = time.perf_counter_ns()
    for _ in range(repeats):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter_ns() - start) / (1000.0 * repeats)


@torch.inference_mode()
def trial(n, args, candidate, controls):
    generator = torch.Generator().manual_seed(args.rank * 12579 + 100*n + 19)
    def rnd(*shape):
        return torch.randn(*shape, generator=generator).bfloat16()

    cpu_a, cpu_b = rnd(n, 5120), rnd(n, 5120)
    cpu_b[0] = -cpu_a[0]
    cpu_b[1].mul_(64)
    cpu_b[-1].mul_(1 / 256)
    a, b = cpu_a.to("npu"), cpu_b.to("npu")
    gamma = 1.0 + rnd(5120).to("npu")
    cpu_g = gamma.cpu()
    ref_y, _, ref_r = torch.ops._C_ascend.npu_add_rms_norm_bias(
        a.clone(), b.clone(), gamma.clone(), None, 1e-6)
    ref_y, ref_r = ref_y.cpu(), ref_r.cpu()

    ops = {}
    if controls:
        ops["old"] = controls[int(n in (1280, 2560))]
    ops["new"] = candidate
    buffers = {key: torch.full((2, n+2, 5120), 15, dtype=a.dtype, device=a.device)
               for key in ops}
    def bind(op, buf):
        y, r = buf[0, 1:-1], buf[1, 1:-1]
        def launch():
            op(a, b, gamma, y, r, 2, 1e-6)
        return launch

    calls = {key: bind(op, buffers[key]) for key, op in ops.items()}
    record = {"rows": n, "blocks": 40 if n in (1280, 2560) else 32,
              "errors": {}, "us": {key: [] for key in ops}, "order": []}

    def verify(key, stage):
        buf = buffers[key].cpu()
        errors = [different(buf[0, 1:-1], ref_y), different(buf[1, 1:-1], ref_r),
                  int((buf[:, (0, n+1)] != 15).sum()),
                  different(a, cpu_a), different(b, cpu_b), different(gamma, cpu_g)]
        record["errors"][key + "/" + stage] = errors
        if any(errors):
            raise RuntimeError(f"rows={n} {key} {stage} bit/guard mismatch {errors}")

    for key, fn in calls.items():
        fn()
        verify(key, "first")
        for _ in range(5):
            fn()
    for i in range(args.pairs):
        order = list(calls)
        if (i + args.rank + n) % 2:
            order.reverse()
        record["order"].append(order)
        for key in order:
            record["us"][key].append(measure(calls[key], args.repeats))
    for key in calls:
        verify(key, "last")
    record["median_us"] = {key: statistics.median(v) for key, v in record["us"].items()}
    if controls:
        record["gain_pct"] = 100 * (record["median_us"]["old"] /
                                    record["median_us"]["new"] - 1)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rank", type=int)
    parser.add_argument("--rows", nargs="+", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=32)
    parser.add_argument("--output-dir", type=Path, default=Path("results/probe30"))
    parser.add_argument("--native-only", action="store_true",
                        help="skip norm23 and n40 libraries, still verify new vs native")
    args = parser.parse_args()
    if args.pairs < 1 or args.repeats < 1 or not all(513 <= n <= 8064 for n in args.rows):
        parser.error("expected positive iteration counts and rows in 513..8064")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = args.output_dir / f"{args.rank}.json"
    if report.exists():
        parser.error(f"choose a new output directory to keep {report}")
    import torch_npu
    import vllm_ascend.vllm_ascend_C
    from vllm_ascend.utils import enable_custom_op
    if not enable_custom_op():
        raise RuntimeError("release native operators unavailable")
    torch.npu.set_device(args.rank)
    controls = None
    if not args.native_only:
        from norm23.add5120 import Post5120 as Two
        from n40.add5120 import Post5120 as Wide
        controls = (Two(2).op, Wide(2).op)
    candidate = New(2).op
    records = []
    for n in args.rows:
        rec = trial(n, args, candidate, controls)
        records.append(rec)
        print(json.dumps(rec, allow_nan=False), flush=True)
    with report.open("x", encoding="utf-8") as f:
        json.dump({"rank": args.rank, "pairs": args.pairs, "repeats": args.repeats,
                   "records": records}, f, allow_nan=False)


if __name__ == "__main__":
    main()
