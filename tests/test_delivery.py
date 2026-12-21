"""Check the public TP4 projection and its fail-closed numerical and timing gates."""
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("model_delivery", ROOT / "benchmarks/model/delivery.py")
delivery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(delivery)


class Projection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = ROOT / "evidence/rebuild"
        proof = dict(json.loads((base / "verification.json").read_bytes()), verified=True)
        with patch.object(delivery.subprocess, "check_output", return_value=json.dumps(proof)):
            cls.doc = delivery.export(base)

    def test_paired_results(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            delivery.audit(self.doc)
        self.assertIn("20 pairs  pooled 36.934%  min 32.697%", out.getvalue())
        self.assertNotIn("worker", json.dumps(self.doc))

    def test_reject_incomplete_or_wrong_results(self):
        for change in (
            lambda x: x["pairs"].pop(),
            lambda x: x["pairs"][0].update(trial_ns=x["pairs"][0]["baseline_ns"]),
            lambda x: x.update(prompt=8192),
            lambda x: x.update(token_mismatches=1),
            lambda x: x.update(qkv_bf16_elements=0),
            lambda x: x.update(audit_sha256=x["timing_sha256"]),
        ):
            doc = copy.deepcopy(self.doc)
            change(doc["runs"]["b4s"])
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
                delivery.audit(doc)
