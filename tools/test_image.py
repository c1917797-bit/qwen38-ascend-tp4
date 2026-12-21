"""CPU-only tests for the standalone launcher's embedded bootstrap."""
import contextlib
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
import tempfile
from unittest.mock import patch


WRAPPER = Path(__file__).with_name("exact-image-python")
TEXT = WRAPPER.read_text(encoding="utf-8")
BOOT = TEXT.split("bootstrap=$(cat <<'PY'\n", 1)[1].split("\nPY\n)", 1)[0]
NS = {"__name__": "image_bootstrap"}
exec(compile(BOOT, str(WRAPPER), "exec"), NS)
PACKAGES = [("torch", "2.10.0+cpu"), ("torch_npu", "2.10.0.post7"),
            ("vllm", "0.30.0+empty"), ("vllm_ascend", "0.30.0")]


class ImageLauncher(unittest.TestCase):
    def test_exact_metadata(self):
        check = NS["verify_versions"]
        supported = ("Linux", "aarch64", (3, 12, 16))
        self.assertEqual(check(*supported, PACKAGES)["torch-npu"], "2.10.0.post7")
        for system in [("Linux", "x86_64", (3, 12, 16)), ("Linux", "aarch64", (3, 12, 15))]:
            with self.assertRaises(SystemExit):
                check(*system, PACKAGES)
        for packages in [PACKAGES[:-1], PACKAGES + [("torch-npu", "2.10.0.post7")],
                         *[PACKAGES[:i]+[(k, "0.0.1")]+PACKAGES[i+1:]
                           for i, (k, _) in enumerate(PACKAGES)]]:
            with self.assertRaises(SystemExit):
                check(*supported, packages)

    def test_missing_and_external_link(self):
        root = WRAPPER.parent
        NS["require_files"](root, [WRAPPER])
        for bad in (root / "nonexistent-image-object", root.parent / "build.sh"):
            with self.assertRaises(SystemExit):
                NS["require_files"](root, [bad])

    def test_environment(self):
        original = {"PATH": "caller-path", "LD_LIBRARY_PATH": "driver-libs",
                    "PYTHONPATH": os.pathsep.join(["env_six", "caller-packages"]),
                    "ASCEND_CUSTOM_OPP_PATH": "existing-opp", "ASCEND_VISIBLE_DEVICES": "6,7",
                    "ASCEND_RT_VISIBLE_DEVICES": "0,1", "HCCL_DETERMINISTIC": "strict",
                    "LCCL_DETERMINISTIC": "1", "Q38_ENABLE": "1", "MODEL": "checkpoint"}
        paths = [Path(p) for p in ("image", "prefix", "site", "cann-9.2.1")]
        with patch.object(Path, "is_dir", return_value=True):
            env = NS["environment"](original, *paths)
        for key in ("ASCEND_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES", "HCCL_DETERMINISTIC",
                    "LCCL_DETERMINISTIC", "Q38_ENABLE", "MODEL"):
            self.assertEqual(original[key], env[key])
        for key in ("PYTHONPATH", "ASCEND_CUSTOM_OPP_PATH"):
            self.assertTrue(env[key].startswith(original[key] + os.pathsep))
        for key in ("PATH", "LD_LIBRARY_PATH"):
            self.assertTrue(env[key].endswith(os.pathsep + original[key]))
        self.assertEqual(env["ASCEND_HOME_PATH"], "cann-9.2.1")
        self.assertEqual(env["PYTHONHOME"], "prefix")
        with patch.object(Path, "is_dir", return_value=False):
            minimal = NS["environment"]({}, *paths)
        for key in ("PYTHONPATH", "ASCEND_RT_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES"):
            self.assertNotIn(key, minimal)

    def test_check_and_exec(self):
        dists = [SimpleNamespace(metadata={"Name": name}, version=version)
                 for name, version in PACKAGES]
        main = NS["main"]
        versions = NS["verify_versions"]("Linux", "aarch64", (3, 12, 16), PACKAGES)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        src = root / "rootfs/vllm-workspace"
        for rel in ("vllm/vllm", "vllm-ascend/vllm_ascend"):
            mod = src / rel
            mod.mkdir(parents=True)
            (mod / "__init__.py").touch()
        argv = ["-B", "execute-fast.py", "candidate", "bench/four22.py", "argument with spaces"]
        with patch.dict(NS, require_files=lambda *_: None, verify_versions=lambda *_: versions), \
                patch.object(NS["metadata"], "distributions", return_value=dists), \
                patch.object(os, "execve") as run:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                main(root, ["--check-image"])
            self.assertEqual(json.loads(output.getvalue())["distributions"], versions)
            run.assert_not_called()
            main(root, argv)
            run.assert_called_once()
            executable, forwarded, env = run.call_args.args
            self.assertEqual(executable, str(root / "rootfs/usr/local/python3.12.16/bin/python3.12"))
            self.assertEqual(forwarded, [executable] + argv)
            self.assertEqual(env["Q38_RUNTIME"], str(root))
            self.assertIn(str(src / "vllm-ascend"), env["PYTHONPATH"].split(os.pathsep))
            (src / "vllm-ascend/vllm_ascend/__init__.py").unlink()
            with self.assertRaisesRegex(SystemExit, "Missing vllm_ascend"):
                main(root, ["--check-image"])
        self.assertIn('exec "$python" -I -S -B -c "$bootstrap" "$runtime" "$@"', TEXT)
        self.assertNotIn("import torch", BOOT)


if __name__ == "__main__":
    unittest.main()
