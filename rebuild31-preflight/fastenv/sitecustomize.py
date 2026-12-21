"""Isolated preflight hook, adapted from the s14 QKV-only TP4 verification."""
import hashlib
import importlib.abc
import importlib.machinery
import os
from pathlib import Path
import sys

TARGET = "vllm_ascend.patch.worker.patch_qwen3_5"
SHA = "d03acb92eb9f42070bb3097d4ec5536fdaa12e8fb7ab19932b83bda12bd45737"
NATIVE = "ba3c7e740c3a2a9c8850733d3be77fefac79bc3ed02a45b4be076b58d6f7632d"
MODE = os.environ.get("Q38_MODE")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Pinned(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname != TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None:
            raise ImportError(TARGET)
        file = Path(spec.origin)
        native = file.parents[2] / "ops/triton/linearnorm/split_qkv_rmsnorm_mrope.py"
        if digest(file) != SHA or digest(native) != NATIVE:
            raise RuntimeError("unrecognized vLLM-Ascend source")
        import torch
        torch.use_deterministic_algorithms(True, warn_only=True)
        print("Q38 deterministic worker", os.getpid(), torch.are_deterministic_algorithms_enabled(), flush=True)
        if MODE == "validate":
            spec.loader = self
        return spec

    def exec_module(self, module):
        file = Path(module.__file__)
        src = file.read_bytes()
        call = b"torch.ops.vllm.triton_split_qkv_rmsnorm_mrope("
        if hashlib.sha256(src).hexdigest() != SHA or src.count(call) != 1:
            raise RuntimeError("unexpected QKV call site")
        import q38fastdispatch as qkv
        root = Path(__file__).resolve().parents[2]
        if qkv.W != root:
            raise RuntimeError("wrong QKV dispatch directory")
        observed = set()

        def verify_dispatch(**kw):
            output = qkv.dispatch(**kw)
            pid = os.getpid()
            if pid not in observed:
                bridge = root / "q38fix.so"
                if str(bridge) not in {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()}:
                    raise RuntimeError("QKV bridge is not mapped")
                with (Path(os.environ["Q38_WORKER_ENV"]) / f"bridge-{pid}").open("x") as f:
                    f.write(digest(bridge))
                observed.add(pid)
            return output

        module._q38_op = verify_dispatch
        exec(compile(src.replace(call, b"_q38_op("), str(file), "exec"), module.__dict__)
        if "_q38_op" not in module.AscendQwen3NextAttention.forward.__code__.co_names:
            raise RuntimeError("QKV verification dispatch missing")
        print("Q38 patch applied", os.getpid(), MODE, flush=True)


def record_flag():
    path = Path(os.environ["Q38_WORKER_ENV"]) / str(os.getpid())
    path.write_text(os.environ.get("HCCL_DETERMINISTIC", "unset"))


if os.environ.get("Q38_ENABLE") == "1" and MODE in ("native", "validate") and os.environ.get("Q38_WORKER_ENV"):
    record_flag()
    os.register_at_fork(after_in_child=record_flag)
    sys.meta_path.insert(0, Pinned())
