# SPDX-License-Identifier: Apache-2.0
"""Replay both published matrices and exercise rejection paths on private copies.

The only code loaded here is bench/check23.py. The two evidence directories
contain data, including an archived source file that is read only as bytes.
"""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("tp4_receipts", ROOT / "benchmarks/model/check23.py")
check = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check)
REFERENCE = ROOT / "evidence/reference"
REBUILT = ROOT / "evidence/rebuild"
POLICIES = {
    REFERENCE: "7bc5ce5c820bbf19225cf6910a7d3e9cd7cbdf418506c60900e57319c980afb3",
    REBUILT: "2bfe13ce1a88d4f40fa39bed67bde91aa55bcdbfa4fc467ecff368982e105fc8",
}
CASES = {"b4s": (4096, 1, 6), "b4b": (4096, 32, 4), "b8s": (8192, 1, 6), "b8b": (8192, 32, 4)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paths(directory):
    return [directory / "results" / tag for tag in CASES]


def read(path):
    return json.loads(path.read_bytes())


class PublishedEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = check.evaluate(paths(REFERENCE))
        cls.new = check.evaluate(paths(REBUILT))

    def test_hash_list_covers_all_rebuilt_inputs_and_exports(self):
        expected = {"verification.json", "pairs.csv"}
        names = ["audit21.json", "timing.jsonl", "reference_hashes.json", *(f"six{i}.json" for i in range(4))]
        for tag in CASES:
            expected.add(f"logs/{tag}.identity")
            expected.update(f"results/{tag}/{n}" for n in names)
        for line in (REBUILT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
            saved, name = line.split("  ", 1)
            self.assertIn(name, expected)
            expected.remove(name)
            self.assertEqual(digest(REBUILT / name), saved, name)
        self.assertFalse(expected)

    def test_separate_policies_same_native_reference(self):
        for directory, report in ((REFERENCE, self.old), (REBUILT, self.new)):
            self.assertTrue(report["verified"] and report["common_guard"] and report["common_policy"])
            self.assertTrue(report["complete_matrix"] and report["all_workloads_at_target"])
            self.assertEqual([r["run"] for r in report["runs"]], list(CASES))
            for run in report["runs"]:
                tag = run["run"]
                length, batch, count = CASES[tag]
                self.assertEqual((run["prompt_tokens"], run["batch"], run["output_tokens"]), (length, batch, 16))
                self.assertEqual(run["policy_sha256"], POLICIES[directory])
                self.assertEqual(len(set(run["ranks"]["workers"])), 4)
                self.assertEqual(run["token_mismatches"], 0)
                self.assertEqual(run["compared_tokens"], (6+4*count)*batch*16)
                self.assertEqual(run["reference"]["source"], "native_eager")
                combined = run["comparisons"]["combined"]
                self.assertEqual((combined["arm"], combined["pairs_at_least_30pct"]), (3, count))
                self.assertEqual([p["iteration"] for p in combined["pair_rows"]], list(range(count)))
                for pair in combined["pair_rows"]:
                    self.assertGreaterEqual(10*pair["baseline_ns"], 13*pair["trial_ns"])
        for old, new in zip(self.old["runs"], self.new["runs"]):
            self.assertEqual(old["reference"], new["reference"])
            self.assertNotEqual(old["guard"], new["guard"])
            self.assertNotEqual(old["timing_sha256"], new["timing_sha256"])
            tag = new["run"]
            original, current = [read(d / "results" / tag / "audit21.json") for d in (REFERENCE, REBUILT)]
            self.assertEqual(original["runtime"], current["runtime"])
            self.assertEqual(original["layout"], current["layout"])
            self.assertEqual(original["prototype"]["configuration"], current["prototype"]["configuration"])
            for base, receipt in ((REFERENCE, original), (ROOT / "runtime/vllm_ascend", current)):
                self.assertEqual(digest(base / "q38fastdispatch.py"), receipt["prototype"]["files"]["q38fastdispatch.py"])

    def test_summary_and_csv_match_recomputed_pairs(self):
        summary = read(REBUILT / "verification.json")
        with (REBUILT / "pairs.csv").open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(set(summary["workloads"]), set(CASES))
        self.assertEqual(len(rows), 20)
        index, tokens, elements, gains = 0, 0, 0, []
        for run in self.new["runs"]:
            tag = run["run"]
            records = run["comparisons"]
            pairs = records["combined"]["pair_rows"]
            length, batch, count = CASES[tag]
            local = summary["workloads"][tag]
            self.assertEqual(local["pairs"], count)
            self.assertEqual(local["compared_tokens"], run["compared_tokens"])
            self.assertEqual(local["timing_sha256"], run["timing_sha256"])
            self.assertEqual(local["audit_sha256"], digest(REBUILT / "results" / tag / "audit21.json"))
            self.assertEqual(summary["guard"], run["guard"])
            self.assertEqual(summary["policy_sha256"], run["policy_sha256"])
            tokens += run["compared_tokens"]
            elements += run["ranks"]["qkv_elements"]
            for i, p in enumerate(pairs):
                row = rows[index]
                index += 1
                integers = dict(input_tokens_per_request=length, batch=batch, pair=i+1,
                                control_ns=p["baseline_ns"], rebuilt_ns=p["trial_ns"],
                                operators_ns=records["operators"]["pair_rows"][i]["trial_ns"],
                                prior_ns=p["v22_ns"], passed_30_pct=int(10*p["baseline_ns"] >= 13*p["trial_ns"]))
                self.assertEqual({k: int(row[k]) for k in integers}, integers)
                self.assertAlmostEqual(float(row["throughput_gain_pct"]), p["gain_pct"], delta=0.00000051)
                gains.append(p["gain_pct"])
            for name, value in (("baseline_mean_ms", sum(p["baseline_ns"] for p in pairs)/count/1e6),
                                ("candidate_mean_ms", sum(p["trial_ns"] for p in pairs)/count/1e6),
                                ("floor_pct", min(p["gain_pct"] for p in pairs)),
                                ("gain_pct", records["combined"]["gain_pct"])):
                self.assertAlmostEqual(local[name], value, delta=0.00000051)
        self.assertEqual((tokens, elements), (23488, 93239967744))
        self.assertEqual(summary["qkv_bf16_elements"], elements)
        self.assertEqual((summary["compared_tokens"], summary["token_mismatches"]), (tokens, 0))
        self.assertEqual((summary["pairs"], summary["qualified"]), (index, sum(g >= 30 for g in gains)))
        self.assertTrue(summary["passed"])
        self.assertAlmostEqual(summary["floor_pct"], min(gains), delta=0.00000051)
        self.assertAlmostEqual(summary["pooled_gain_pct"], self.new["pooled_gain_pct"], delta=0.00000051)

    def test_no_mixing_or_cherry_picking(self):
        fresh = paths(REBUILT)
        mixed = check.evaluate([paths(REFERENCE)[0]] + fresh[1:])
        self.assertTrue(mixed["complete_matrix"])
        self.assertFalse(mixed["common_guard"])
        self.assertFalse(mixed["common_policy"])
        self.assertFalse(mixed["all_workloads_at_target"])
        self.assertFalse(check.evaluate(fresh[:3])["all_workloads_at_target"])
        with self.assertRaisesRegex(ValueError, "duplicate timing"):
            check.evaluate(fresh + fresh[:1])

    def test_threshold_uses_exact_nanoseconds(self):
        self.assertTrue(check.meets(1_300_000_000, 1_000_000_000))
        self.assertFalse(check.meets(1_299_999_999, 1_000_000_000))


class AlteredReceipts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.path = root / "results/b4s"
        shutil.copytree(REBUILT / "results/b4s", self.path)
        (root / "logs").mkdir()
        shutil.copyfile(REBUILT / "logs/b4s.identity", root / "logs/b4s.identity")
        self.audit = self.path / "audit21.json"
        self.timing = self.path / "timing.jsonl"

    def write_rows(self, rows):
        # Refresh the checksum to exercise the content checks independently.
        self.timing.write_bytes(b"".join(json.dumps(r).encode()+b"\n" for r in rows))
        doc = read(self.audit)
        doc["timing_sha256"] = digest(self.timing)
        self.audit.write_bytes(json.dumps(doc).encode())

    def test_missing_round_and_token_mismatch(self):
        rows = [json.loads(line) for line in self.timing.read_bytes().splitlines()]
        self.write_rows(rows[:-4])
        with self.assertRaisesRegex(ValueError, "number of trials"):
            check.verify(self.path)
        rows[-1]["token_mismatches"] = 1
        self.write_rows(rows)
        with self.assertRaisesRegex(ValueError, "token_mismatches"):
            check.verify(self.path)

    def test_duplicate_worker_or_corrupted_hook(self):
        doc = read(self.audit)
        original = self.audit.read_bytes()
        doc["ranks"][3]["worker"] = doc["ranks"][0]["worker"]
        self.audit.write_bytes(json.dumps(doc).encode())
        with self.assertRaisesRegex(ValueError, "worker identity"):
            check.verify(self.path)
        self.audit.write_bytes(original)
        hook = self.path / "six3.json"
        hook.write_bytes(hook.read_bytes()+b"\n")
        with self.assertRaisesRegex(ValueError, "hook SHA"):
            check.verify(self.path)

    def test_instrumented_or_wrong_runtime(self):
        doc = read(self.audit)
        doc["runtime"]["vllm_ascend"] = "0.29.0"
        self.audit.write_bytes(json.dumps(doc).encode())
        with self.assertRaisesRegex(ValueError, "runtime"):
            check.verify(self.path)
        (self.path / "capture.json").touch()
        with self.assertRaisesRegex(ValueError, "profiling"):
            check.verify(self.path)


if __name__ == "__main__":
    unittest.main()
