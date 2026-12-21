# SPDX-License-Identifier: Apache-2.0
"""Verify the standalone packages and reconstruct the pinned model using only Python."""

from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re
import shlex
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
OPERATORS = ROOT / "operators"
spec = importlib.util.spec_from_file_location("stage", ROOT / "scripts/stage.py")
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)

# Logical inputs needed by each build, including the shared implementations.
BRIDGE = {"ascend/bridge.cpp", "ascend/adapter.py"}
STATE = BRIDGE | {"ascend/state_v2.cpp", "ascend/state_adapter.py"}
SOURCES = {
    "add_rms_norm": {"norm30/add5120.py", "norm30/add5120_bridge.cpp", "norm30/q38_pair30.cpp"},
    "batch_memcpy": BRIDGE | {"ascend/memcpyb.cpp"},
    "fused_gdn_gating": BRIDGE | {"ascend/gating.cpp"},
    "gather_ssm_states": STATE,
    "l2norm_fwd": BRIDGE | {"ascend/l2.cpp", "ascend/l2b.cpp", "ascend/norm_tiled.cpp"},
    "layer_norm_fwd": BRIDGE | {"ascend/norm_tiled.cpp"},
    "scatter_ssm_states": STATE,
    "split_qkv_rmsnorm_mrope": BRIDGE | {"ascend/qkv.cpp"},
}


def files_under(directory):
    return {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}


class LayoutTests(unittest.TestCase):
    def assert_files(self, names):
        for op in SOURCES:
            for name in names:
                with self.subTest(op=op, file=name):
                    path = OPERATORS / op / name
                    self.assertTrue(path.is_file() and path.stat().st_size, path)

    def test_optional_qkv_prefill(self):
        op = "split_qkv_rmsnorm_mrope"
        text = (OPERATORS / op / "op_host/targets.sh").read_text("utf-8")
        extra = set(shlex.split(re.findall(r"^\s+sources\+=\(([^)]*)\)", text, re.MULTILINE)[0]))
        self.assertEqual(extra, {"fix/qkv_opp.py", "fix/build_opp.sh", "fix/launch.cpp",
                                 "fix/split_qkv_rmsnorm_mrope.cpp"})
        with tempfile.TemporaryDirectory() as tmp:
            stage.materialize(Path(tmp), SOURCES[op] | extra)
            self.assertEqual(files_under(Path(tmp)), SOURCES[op] | extra)

    def test_operator_directories(self):
        actual = {p.name for p in OPERATORS.iterdir() if p.is_dir() and p.name != "__pycache__"}
        self.assertEqual(actual, set(SOURCES))
        self.assert_files((
            "build.sh", "run.sh", "CMakeLists.txt", "op_host/targets.sh",
            "torch_binding/__init__.py", "reference/cases.py", "examples/run.py",
            "tests/test_contract.py",
        ))
        for op in SOURCES:
            with self.subTest(op=op):
                folder = OPERATORS / op
                kernels = list((folder / "op_kernel").glob("*.cpp"))
                self.assertTrue(kernels and all(p.is_file() and p.stat().st_size for p in kernels))
                self.assertIn(f"project({op} ", (folder / "CMakeLists.txt").read_text("utf-8"))
                for action in ("build", "run"):
                    script = (folder / f"{action}.sh").read_text("utf-8")
                    self.assertIn(f'{action}_op.sh" {op} "$@"', script)

    def test_operator_documents(self):
        self.assert_files(("README.md", "DESIGN.md", "profiling/README.md"))

    def test_independent_source_sets(self):
        for op, expected in SOURCES.items():
            with self.subTest(op=op), tempfile.TemporaryDirectory() as tmp:
                folder = OPERATORS / op
                text = (folder / "op_host/targets.sh").read_text("utf-8")
                declarations = re.findall(r"^sources=\(([^)]*)\)", text, re.MULTILINE)
                self.assertEqual(len(declarations), 1)
                selected = shlex.split(declarations[0])
                self.assertCountEqual(selected, expected)
                dest = Path(tmp)
                stage.materialize(dest, selected)
                self.assertEqual(files_under(dest), expected)
                if expected == STATE:
                    wrapper = folder / "op_kernel" / f"{op}.cpp"
                    self.assertIn(f"$folder/op_kernel/{op}.cpp", text)
                    self.assertIn('#include "../../../common/ssm/state_v2.cpp"',
                                  wrapper.read_text("utf-8"))
                    self.assertEqual((dest / "ascend/state_v2.cpp").read_bytes(),
                                     (ROOT / "common/ssm/state_v2.cpp").read_bytes())

    def read_pins(self, path, count):
        pins = {}
        for line in path.read_text("utf-8").splitlines():
            digest, key = line.split("  ", 1)
            self.assertRegex(digest, r"^[0-9a-f]{64}$")
            self.assertNotIn(key, pins)
            pins[key] = digest
        self.assertEqual(len(pins), count)
        return pins

    def test_materialized_model(self):
        # Reading the JSON as pairs catches duplicate keys before dict conversion.
        pairs = json.loads((ROOT / "common/layout.json").read_bytes(), object_pairs_hook=list)
        pins = self.read_pins(ROOT / "common/model.sha256", 89)
        self.assertCountEqual([key for key, _ in pairs], pins.keys())
        self.assertEqual(len({(ROOT / src).resolve() for _, src in pairs}), len(pins))
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            stage.materialize(dest)
            self.assertEqual(files_under(dest), set(pins))
            for key, src in pairs:
                with self.subTest(key=key):
                    data = (dest / key).read_bytes()
                    self.assertEqual(sha256(data).hexdigest(), pins[key])
                    self.assertEqual(data, (ROOT / src).read_bytes())
            build_pins = self.read_pins(dest / "ascend/sources.sha256", 34)
            self.assertEqual(build_pins, self.read_pins(ROOT / "common/model-sources.sha256", 34))
            for key, digest in build_pins.items():
                with self.subTest(build_input=key):
                    self.assertEqual(digest, pins[key])
                    self.assertEqual(sha256((dest / key).read_bytes()).hexdigest(), digest)
            self.assertLessEqual(set.union(*SOURCES.values()), set(build_pins))


class InvalidSourceTests(unittest.TestCase):
    """Use a private synthetic source tree for every mutation."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        replacement = patch.object(stage, "ROOT", root)
        replacement.start()
        self.addCleanup(replacement.stop)
        (root / "common").mkdir()
        self.layout = root / "common/layout.json"
        self.pins = root / "common/model.sha256"
        self.dest = root / "runtime"
        self.layout.write_text(json.dumps({"a": "x", "b": "y"}), "utf-8")
        self.pins.write_text(
            f"{sha256(b'X').hexdigest()}  a\n{sha256(b'Y').hexdigest()}  b\n", "utf-8")
        (root / "x").write_bytes(b"X")
        (root / "y").write_bytes(b"Y")
        stage.materialize(None)

    def test_missing_dependency(self):
        self.layout.write_text(json.dumps({"a": "x", "b": "missing"}), "utf-8")
        stage.materialize(None, ["a"])
        with self.assertRaises(ValueError):
            stage.materialize(None, ["b"])
        with self.assertRaises(ValueError):
            stage.materialize(None)

    def test_unknown_selection(self):
        with self.assertRaises((KeyError, ValueError)):
            stage.materialize(None, ["undeclared"])

    def test_bad_mapping(self):
        for invalid in ({"a": "x"}, {"a": "x", "b": "x"}, {"a": "y", "b": "x"},
                        {"a": "common/../x", "b": "y"}):
            with self.subTest(layout=invalid):
                self.layout.write_text(json.dumps(invalid), "utf-8")
                with self.assertRaises(ValueError):
                    stage.materialize(None)

    def test_changed_source(self):
        (stage.ROOT / "x").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            stage.materialize(self.dest)
        self.assertFalse((self.dest / "a").exists())

    def test_duplicate_digest_entry(self):
        self.pins.write_bytes(self.pins.read_bytes() * 2)
        with self.assertRaises(ValueError):
            stage.materialize(None)

    def test_existing_file_is_preserved(self):
        self.dest.mkdir()
        (self.dest / "a").write_bytes(b"previous")
        with self.assertRaises(FileExistsError):
            stage.materialize(self.dest)
        self.assertEqual((self.dest / "a").read_bytes(), b"previous")


if __name__ == "__main__":
    unittest.main()
