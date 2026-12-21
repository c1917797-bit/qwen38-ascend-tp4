# SPDX-License-Identifier: Apache-2.0
"""Portable test doubles for the standalone runner, msprof reader and publisher."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import device_profile as prof, report, runner


class RunnerTest(unittest.TestCase):
    def test_interleaving_and_synchronization(self):
        calls = []
        case = SimpleNamespace(baseline=lambda: calls.append("A"), candidate=lambda: calls.append("B"))
        with patch.object(runner.time, "perf_counter_ns", side_effect=[0, 1000, 4000] * 4):
            times = runner.benchmark(case, lambda: calls.append("|"), rounds=2, repeats=2, warmup=1)
        self.assertEqual("".join(calls), "A|AA|B|BB|B|BB|A|AA|")
        self.assertEqual(times["baseline"], [{"submit_us": .5, "sync_us": 2.0}] * 2)
        self.assertEqual(times["candidate"], times["baseline"])

    def test_bit_gate(self):
        for elements, bad in [(0, 0), (1, 1), (12, False), (20, 0.0)]:
            case = SimpleNamespace(name="fixture",
                                   check=lambda: dict(elements=elements, bit_mismatches=bad))
            with self.assertRaises(ValueError):
                runner.check(case)

    def test_runtime_identity(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            (base / "obj").mkdir()
            (base / "q38v17.so").write_bytes(b"stub")
            with self.assertRaises(FileNotFoundError):
                runner.identity(base, base)
            (base / "obj/test.o").write_bytes(b"one")
            before = runner.identity(base, base)
            (base / "obj/test.o").write_bytes(b"two")
            self.assertNotEqual(before, runner.identity(base, base))


class ProfileTest(unittest.TestCase):
    def parse(self, rows, header="Op Name,Task Start Time(us),Task Duration(us),vec_ratio"):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "op_summary.csv"
            path.write_text(header + "\n" + "\n".join(rows), encoding="utf-8-sig")
            return prof.parse_csv(path, "split_qkv_rmsnorm_mrope", ["decode_bs1"], 1)["decode_bs1"]

    def setUp(self):
        self.rows = ["Ceil,0,1,", "Gather,2,2,", "split_qkv_rmsnorm_mrope_kernel,4,3,0.5",
                     "Ceil,8,1,", "q38_qkv,9,2,0.3", "Ceil,11,1,"]

    def test_marker_exclusion_and_auxiliary_accounting(self):
        data = self.parse(reversed(self.rows))
        self.assertEqual(data["baseline"]["device_sum_p50_us"], 5)
        self.assertEqual(data["baseline"]["kernel_sum_p50_us"], 3)
        self.assertEqual(data["candidate"]["pipe_p50"], {"vec_ratio": .3})
        self.assertEqual(data, self.parse(self.rows, "kernel_name,task_start(us),task_time(us),vec_ratio"))

    def test_aiv_counters_preferred_and_percent_normalized(self):
        header = ("Op Name,Task Start Time(us),Task Duration(us),vec_ratio,"
                  "aiv_vec_ratio,aiv_mte2_ratio,aiv_mte3_ratio")
        rows = self.rows.copy()
        rows[2] += ",0.2395,19.8%,3.35 %"
        rows[4] += ",0%,1,100%"
        data = self.parse(rows, header)
        self.assertEqual(data["baseline"]["pipe_p50"],
                         {"vec_ratio": .2395, "mte2_ratio": .198, "mte3_ratio": .0335})
        self.assertEqual(data["candidate"]["pipe_p50"],
                         {"vec_ratio": 0, "mte2_ratio": 1, "mte3_ratio": 1})

    def test_invalid_ratios_do_not_contaminate_median(self):
        header = ("Op Name,Task Start Time(us),Task Duration(us),vec_ratio,"
                  "aiv_vec_ratio,aiv_mte2_ratio,aiv_mte3_ratio")
        rows = self.rows.copy()
        rows[2] = "split_qkv_rmsnorm_mrope_kernel,4,3,7%,N/A,inf,1%%"
        rows[4] = "q38_qkv,9,2,,nan,-0.01,101%"
        data = self.parse(rows, header)
        self.assertEqual(data["baseline"]["pipe_p50"], {"vec_ratio": .07})
        self.assertEqual(data["candidate"]["pipe_p50"], {})

    def test_incomplete_or_corrupt_samples(self):
        for rows in [self.rows[:-1], self.rows[:4] + self.rows[5:],
                     [s.replace("q38_qkv", "q38_norm") for s in self.rows],
                     [s.replace("9,2", "9,nan") for s in self.rows]]:
            with self.assertRaises(ValueError):
                self.parse(rows)


class PublisherTest(unittest.TestCase):
    def receipts(self, op):
        header = dict(schema=runner.SCHEMA, operator=op, runtime_sha256="b" * 64, tests_sha256="c" * 64,
                      private_path="SENSITIVE")
        windows = prof.profile_cases(op)
        shapes = sorted(set(windows) | report.EXTRA_CASES.get(op, set()))
        checks = {s: dict(elements=16, bit_mismatches=0, extra="SENSITIVE") for s in shapes}
        pairs = {arm: [dict(sync_us=us, submit_us=1)] * runner.ROUNDS
                 for arm, us in zip(prof.ARMS, (2, 3))}
        native, candidates = prof.KERNELS[op]
        tasks = {arm: dict(kernels=[kernel], samples=runner.SAMPLES, device_sum_p50_us=2,
                           kernel_sum_p50_us=1, tasks_per_call=[2], pipe_p50={"host": "SENSITIVE"})
                 for arm, kernel in zip(prof.ARMS, (native, candidates[0]))}
        return [
            dict(header, mode="accuracy", cases=checks),
            dict(header, mode="benchmark", cases={s: pairs for s in shapes}, checks=checks,
                 rounds=runner.ROUNDS, repeats=runner.REPEATS, warmup=runner.WARMUP),
            dict(header, mode="profile", cases={s: tasks for s in windows}, warmup=runner.WARMUP,
                 checks={s: checks[s] for s in windows}, samples=runner.SAMPLES,
                 source="op_summary", csv_sha256="d" * 64),
        ]

    def test_separate_roots_and_redaction(self):
        with tempfile.TemporaryDirectory() as d:
            roots = [Path(d) / str(i) for i in range(3)]
            for op in prof.KERNELS:
                for root, receipt in zip(roots, self.receipts(op)):
                    target = root / op / (receipt["mode"] + ".json")
                    target.parent.mkdir(parents=True)
                    target.write_text(json.dumps(receipt), encoding="utf-8")
            doc = report.collect(roots)
            self.assertEqual(set(doc["operators"]), set(prof.KERNELS))
            self.assertNotIn("SENSITIVE", json.dumps(doc))
            self.assertIn("-50.00%", report.markdown(doc))
            with self.assertRaises(ValueError):
                report.collect(roots[1:])
            with self.assertRaises(ValueError):
                report.collect(roots + roots[:1])

    def test_distinguish_prefill_from_decode(self):
        op = "split_qkv_rmsnorm_mrope"
        a, b, p = self.receipts(op)
        p["cases"]["decode_bs1"]["candidate"]["kernels"] = [prof.KERNELS[op][1][1]]
        with self.assertRaisesRegex(ValueError, "wrong QKV path"):
            report.summarize(op, a, b, p)

    def test_reject_incomplete_or_mixed_runs(self):
        op = "l2norm_fwd"
        for mutate in [
            lambda a, b, p: a["cases"]["bs1"].update(bit_mismatches=1),
            lambda a, b, p: a["cases"]["bs1"].update(output_guard_errors=1),
            lambda a, b, p: a["cases"]["bs1"].update(input_mutations=1),
            lambda a, b, p: p["cases"]["bs1"]["candidate"].update(pipe_p50={"vec_ratio": 1.1}),
            lambda a, b, p: b.update(runtime_sha256="a" * 64),
            lambda a, b, p: p.update(tests_sha256="e" * 64),
            lambda a, b, p: p["cases"].pop("bs32"),
            lambda a, b, p: b["cases"].pop("t3969"),
            lambda a, b, p: b["cases"]["bs1"]["candidate"].pop(),
            lambda a, b, p: p["cases"]["bs1"]["candidate"].update(kernels=["SENSITIVE"]),
        ]:
            receipts = self.receipts(op)
            mutate(*receipts)
            with self.assertRaises(ValueError):
                report.summarize(op, *receipts)


if __name__ == "__main__":
    unittest.main()
