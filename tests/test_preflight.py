# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for isolated, fresh-build TP4 preflight receipts.

The original receipt readers run against a temporary runtime. Workers and
outputs are synthetic. No external evidence, accelerator or model is loaded.
"""
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
from importlib import import_module
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch


SOURCES = Path(__file__).resolve().parents[1]
PREFLIGHT = SOURCES / "benchmarks/preflight"

SINGLE = [128] + [1]*31
BATCH = [4096] + [32]*31
SPLIT = [128, 3969] + [32]*30 + [31]


def passes(widths):
    return [dict(call=16*j+k+1, tokens=n) for j, n in enumerate(widths) for k in range(16)]


def outputs(n):
    return {name: dict(elements=n*width, bit_mismatches=0, native_fp32_error=0,
                       candidate_fp32_error=0, nearest_bf16_error=0)
            for name, width in (("Q", 1536), ("K", 256), ("V", 256), ("Gate", 1536))}


@contextmanager
def changed(path, data):
    saved = path.read_bytes()
    try:
        path.write_bytes(data)
        yield
    finally:
        path.write_bytes(saved)


class Preflight(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name).resolve() / "runtime"
        root.mkdir()
        (root / "bench").mkdir()
        (root / "results").mkdir()
        support = root / "rebuild31-preflight"
        (support / "fastenv").mkdir(parents=True)
        modules = ("gated", "qwen38_strict", "verify13", "parity", "stable30", "check23")
        for name in modules:
            shutil.copyfile(SOURCES / "benchmarks/model" / (name+".py"), root / "bench" / (name+".py"))
        for name in ("q38fastdispatch.py", "execute-fast.py"):
            shutil.copyfile(SOURCES / "runtime/vllm_ascend" / name, root / name)
        for name in ("preflight.sh", "probes.sh", "probe31.py", "verify31.py", "fastenv/sitecustomize.py"):
            shutil.copyfile(PREFLIGHT / name, support / name)
        for name in ("config.json", "model.safetensors.index.json", "exact-image-python", "q38fix.so"):
            (root / name).write_bytes(b"synthetic test data")
        (root.parent / "artifacts.sha256").write_text("synthetic receipt")
        env = dict(HCCL_DETERMINISTIC="strict", LCCL_DETERMINISTIC="1", VLLM_ENABLE_V1_MULTIPROCESSING="0",
                   MODEL=str(root), Q38_RUNTIME=str(root), Q38_BUILD_ROOT=tmp.name, Q38_ENABLE="1",
                   Q38_REFERENCE_ROOT=str(root.parent / "previous"))
        for manager in (patch.dict(os.environ, env), patch.object(sys, "path", [str(support)] + sys.path),
                        patch.dict(sys.modules)):
            manager.start()
            self.addCleanup(manager.stop)
        for name in (*modules, "probe31", "verify31"):
            sys.modules.pop(name, None)
        self.v = import_module("verify31")
        self.assertEqual(self.v.ROOT, root)
        self.p, self.ab = self.v.probe31, self.v.ab
        self.bridge = self.p.sha(root / "q38fix.so")
        for mode, count in (("probe14", 46_824_960), ("fixprof", 66_497_536)):
            folder = root / "results" / (mode + ".probe31")
            folder.mkdir()
            (folder / "passed").touch()
            (folder / "run.log").write_bytes(b"synthetic probe")
            rows = [dict(tokens=n, iteration=i, kind=k, outputs=outputs(n)) for n, i, k in self.p.cases(mode)]
            self.ab.save(self.p.destination(mode), dict(mode=mode, rows=rows, passed=True, bit_mismatches=0,
                         parity_elements=count, fix_mismatches=0, fix_sha256=self.bridge, bridge_sha256=self.bridge,
                         native_sha256=self.p.NATIVE, driver_sha256=self.p.sha(support / "probe31.py"),
                         dispatch_sha256=self.p.sha(root / "q38fastdispatch.py"),
                         artifacts_sha256=self.p.sha(root.parent / "artifacts.sha256")))

    def stage(self, stage):
        v, ab, run = self.v, self.ab, self.v.RUN
        with redirect_stdout(io.StringIO()):
            v.main(["before", stage])
        folder = run / (stage+".env")
        folder.mkdir()
        lines = [v.verify13.HCCL]*2
        if stage == "verifyB":
            (run / "verify.audit").mkdir()
        for rank in range(4):
            pid = 100+rank
            lines.extend([f"Worker_TP{rank} pid={pid}", f"Q38 deterministic worker {pid} True"])
            (folder / str(pid)).write_text("strict")
            if stage == "verifyB":
                (folder / f"bridge-{pid}").write_text(self.bridge)
                with (run / "verify.audit" / f"{pid}.jsonl").open("w") as stream:
                    for row in passes([8064] + SINGLE*2 + SPLIT*2):
                        row.update(device=rank, pid=pid, mode="validate", outputs=outputs(row["tokens"]))
                        print(json.dumps(row), file=stream)
        (run / (stage+".log")).write_text("\n".join(lines))
        repeat = 3 if stage == "perfA" else 1
        samples = [dict(batch=bs, iteration=i, wall_ns=1000, prompt_token_ids=ab.prompts(bs, 128, i < 0),
                        output_token_ids=[[1]*32 for _ in range(bs)],
                        metrics=[dict(cached_tokens=0, ttft_ms=1, tpot_ms=1) for _ in range(bs)])
                   for bs in (1, 32) for i in range(-1, repeat)]
        guard = None
        if stage == "perfA":
            guard = ab.gate(ab.load(run / "verifyA.json"), ab.load(run / "verifyB.json"))
        ab.save(run / (stage+".json"), dict(schema=ab.SCHEMA, arm=stage[-1], phase=stage[:-1],
                runtime=dict(vllm="0.30.0", vllm_ascend="0.30.0"), repeats=repeat,
                configuration=v.identity()["configuration"], samples=samples, verification_sha256=guard))
        with redirect_stdout(io.StringIO()):
            v.main(["after", stage])

    def test_attention_prefix_and_layer_coverage(self):
        coverage = self.v.attention_coverage
        for startup in ([], [8064], [8064, 8064]):
            for batch in (BATCH, SPLIT):
                result = coverage(passes(startup + SINGLE*2 + batch*2))
                self.assertEqual(result["startup"], startup)
                self.assertEqual(result["generations"], [SINGLE, SINGLE, batch, batch])
        rows = passes([8064] + SINGLE*2 + BATCH*2)
        for bad in (rows[:-1], rows[:-16], rows[:87]+rows[88:], passes([128]+SINGLE*2+BATCH*2),
                    passes([8064]+SINGLE*2+BATCH+[5088]), [dict(rows[0], tokens=1)] + rows[1:]):
            with self.assertRaises(ValueError):
                coverage(bad)

    def test_probe_contract_and_signed_zero(self):
        for mode, count in (("probe14", 12), ("fixprof", 111)):
            with redirect_stdout(io.StringIO()):
                self.assertEqual(self.p.verify(mode)["cases"], count)
        path = self.p.destination("fixprof")
        doc = self.ab.load(path)
        self.assertEqual([r["iteration"] for r in doc["rows"] if r["kind"] == "signed_zero"], list(range(16)))
        for field in ("bit_mismatches", "candidate_fp32_error"):
            altered = deepcopy(doc)
            altered["rows"][-1]["outputs"]["K"][field] = 1
            with changed(path, json.dumps(altered).encode()), self.assertRaises(ValueError):
                self.p.verify("fixprof")
        with changed(self.root / "q38fix.so", b"different bridge"), self.assertRaises(ValueError):
            self.p.verify("fixprof")

    def test_fresh_four_ranks_and_native_recheck(self):
        v, run = self.v, self.v.RUN
        for stage in ("verifyA", "verifyB", "perfA"):
            self.stage(stage)
        report = v.verify_fresh()
        self.assertEqual(report["activation"]["workers"], 4)
        self.assertEqual(report["activation"]["logged_rows"], 8384)
        self.assertEqual(report["verify_output_ids_per_arm"], 2112)
        session = v.identity()
        for stage in ("verifyB", "perfA"):
            path = run / (stage+".json")
            doc = self.ab.load(path)
            doc["samples"][-1]["output_token_ids"][-1][-1] += 1
            with changed(path, json.dumps(doc).encode()), self.assertRaisesRegex(ValueError, "output mismatch"):
                v.validate(stage, session)
        with changed(run / "verifyB.env/bridge-103", b"wrong version"), self.assertRaisesRegex(ValueError, "bridge"):
            v.validate("verifyB", session)
        with changed(self.root / "execute-fast.py", b"different driver"), self.assertRaisesRegex(ValueError, "identity"):
            v.verify_fresh()
        path = run / "verifyB.log"
        with changed(path, path.read_bytes()+b"\nextra"), self.assertRaisesRegex(ValueError, "receipt changed"):
            v.verify_fresh()
        with changed(path, path.read_bytes().replace(b"TP3 pid=103", b"TP3 pid=102")), self.assertRaises(ValueError):
            v.validate("verifyB", session)
        path = run / "verify.audit/103.jsonl"
        raw = path.read_bytes()
        with changed(path, raw.replace(b'"bit_mismatches": 0', b'"bit_mismatches": 1', 1)), self.assertRaises(AssertionError):
            v.validate("verifyB", session)
        with changed(path, b"\n".join(raw.splitlines()[16:])), self.assertRaisesRegex(ValueError, "missing validation call"):
            v.validate("verifyB", session)
        # A renumbered, complete payload can pass per-rank validation. Its
        # startup history must still agree with the other three workers.
        renumbered = b"\n".join(json.dumps(dict(json.loads(line), call=i)).encode()
                                 for i, line in enumerate(raw.splitlines()[16:], 1))
        with changed(path, renumbered), self.assertRaisesRegex(ValueError, "TP4 attention coverage differs"):
            v.validate("verifyB", session)

    def test_matrix_each_pair_is_binding(self):
        # Isolate the additional rebuilt-matrix checks. The archived full
        # receipt checker has separate tests and is not an input to this test.
        check, stable = import_module("check23"), import_module("stable30")
        runs = []
        prior = Path(os.environ["Q38_REFERENCE_ROOT"])
        cases = (("b4s", 4096, 1, 6), ("b4b", 4096, 32, 4), ("b8s", 8192, 1, 6), ("b8b", 8192, 32, 4))
        for tag, prompt, batch, repeats in cases:
            doc = dict(repeats=repeats, layout=[prompt, batch], runtime="test",
                       prototype=dict(configuration={"batch": batch}, files={"q38fix.so": self.bridge}))
            for base in (prior, self.root):
                self.ab.save(base / "results" / tag / "audit21.json", doc)
            pairs = [dict(iteration=i, baseline_ns=1_300_000_000, trial_ns=1_000_000_000) for i in range(repeats)]
            runs.append(dict(run=tag, batch=batch, prompt_tokens=prompt, guard="fresh", reference=tag,
                             token_mismatches=0, compared_tokens=(6+4*repeats)*batch*16, policy_sha256="rebuilt",
                             comparisons=dict(combined=dict(pair_rows=pairs))))
        data = dict(verified=True, common_guard=True, common_policy=True, complete_matrix=True,
                    all_workloads_at_target=True, pooled_gain_pct=30, runs=runs)
        def historical(path):
            return dict(policy_sha256=self.v.OLD_POLICY, reference=path.name)
        with patch.object(check, "evaluate", return_value=data), patch.object(check, "verify", historical), \
                patch.object(stable, "verify", return_value=None):
            valid = self.v.matrix("fresh")
            self.assertEqual((valid["pairs"], valid["compared_tokens"], valid["floor_pct"]), (20, 23488, 30))
            for run in runs:
                pairs = run["comparisons"]["combined"]["pair_rows"]
                for pair in pairs:
                    with patch.dict(pair, baseline_ns=1_299_999_999), self.assertRaisesRegex(ValueError, "below 30"):
                        self.v.matrix("fresh")
                with patch.dict(run["comparisons"]["combined"], pair_rows=pairs[:-1]), self.assertRaisesRegex(
                        ValueError, "missing pair"):
                    self.v.matrix("fresh")
            for update in (dict(guard="expired"), dict(token_mismatches=1), dict(reference="other")):
                with patch.dict(runs[-1], update), self.assertRaises(ValueError):
                    self.v.matrix("fresh")
            with patch.dict(data, common_policy=False), self.assertRaises(ValueError):
                self.v.matrix("fresh")
            with changed(self.root / "q38fix.so", b"wrong version"), self.assertRaisesRegex(ValueError, "drift"):
                self.v.matrix("fresh")


if __name__ == "__main__":
    unittest.main()
