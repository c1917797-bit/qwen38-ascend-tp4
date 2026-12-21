"""Bounded v21 TP4 prefill profiling. Install only in the dedicated warmup run.

Q38_PROFILE_MAP=4:5,5:3 maps slot to arm. Setting it to 4:5 or 5:3
restricts the capture to one arm. Q38_PROFILE_START is a one-based model
step. Q38_PROFILE_WINDOWS is 1 (BS1) or 2 (BS32) unless explicitly set.
"""
import ctypes as c
import json
import os
from pathlib import Path
import time


def require(ok, why):
    if not ok:
        raise RuntimeError("Q38 prefill profiler: " + why)


def plan():
    bs = int(os.environ["Q38_BATCH"])
    pairs = [tuple(map(int, item.split(":"))) for item in
             os.getenv("Q38_PROFILE_MAP", "4:5,5:3").split(",")]
    start = int(os.getenv("Q38_PROFILE_START", "1"))
    size = int(os.getenv("Q38_PROFILE_WINDOWS", "1" if bs == 1 else "2"))
    require(bs in (1, 32) and 1 <= start and size in (1, 2), "invalid batch or range")
    require(1 <= len(pairs) <= 2 and all(len(p) == 2 for p in pairs), "invalid map")
    require(pairs == sorted(pairs) and len(dict(pairs)) == len({p[1] for p in pairs}) == len(pairs)
            and all(0 < slot < 256 and arm in (3, 5) for slot, arm in pairs),
            "expected unique increasing warmup slots and distinct arms")
    return pairs, start, size


class Session:
    """One init/finalize lifetime per TP worker, separate start/stop per arm."""
    def __init__(self, path, device):
        path.mkdir()
        lib = c.CDLL("libmsprofiler.so")
        self.lib = lib
        self.device = c.c_uint32(device)
        self.cfg = None
        self.started = False
        for suffix, types in {
            "Init": [c.c_char_p, c.c_size_t],
            "CreateConfig": [c.POINTER(c.c_uint32), c.c_uint32, c.c_int, c.c_void_p, c.c_uint64],
            "Start": [c.c_void_p], "Stop": [c.c_void_p], "DestroyConfig": [c.c_void_p],
            "Finalize": [],
        }.items():
            f = getattr(lib, "aclprof" + suffix)
            f.argtypes = types
            f.restype = c.c_void_p if suffix == "CreateConfig" else c.c_int
        name = os.fsencode(path)
        self.call("Init", name, len(name))

    def call(self, operation, *args):
        rc = getattr(self.lib, "aclprof" + operation)(*args)
        require(not rc, f"aclprof{operation} returned {rc}")

    def begin(self):
        require(not self.cfg, "nested capture")
        self.cfg = self.lib.aclprofCreateConfig(c.byref(self.device), 1, 0xff, None,
                                               0x0002 | 0x0020 | 0x0001)
        require(self.cfg, "null profiler config")
        self.call("Start", self.cfg)
        self.started = True

    def stop(self):
        cfg, self.cfg = self.cfg, None
        try:
            if self.started:
                self.started = False
                self.call("Stop", cfg)
        finally:
            if cfg:
                self.call("DestroyConfig", cfg)

    def close(self):
        try:
            self.stop()
        finally:
            self.call("Finalize")


def describe(layer, width):
    from vllm.forward_context import get_forward_context
    # In the pinned Qwen3.8 revision the first layer is a GDN layer.
    require(layer.layer_type == "linear_attention", "unexpected first layer")
    meta = get_forward_context().attn_metadata[layer.linear_attn.prefix]
    requests = int(meta.num_prefills)
    decodes = int(meta.num_decodes)
    actual = int(meta.num_actual_tokens)
    decode_tokens = int(meta.num_decode_tokens)
    require(requests > 0 and 0 <= decode_tokens < actual <= width,
            f"step is not a prefill window: {requests}/{actual}/{width}")
    require(decodes == decode_tokens and not meta.num_spec_decodes, "speculative input")
    return dict(tokens=width, actual_tokens=actual, prefill_tokens=actual-decode_tokens,
                num_prefills=requests, num_decodes=decodes, phase="mixed" if decodes else "prefill")


def install(module, ctrl, folder):
    import torch
    cls = module.Qwen3_5DecoderLayer
    original = cls.forward
    pairs, first, size = plan()
    selected = dict(pairs)
    active_slot = 0
    calls = 0
    session = None
    rank = None
    rows = []
    order = []
    root = Path(folder)
    row = None

    def wrapped(layer, hidden_states, residual, positions=None, **kw):
        nonlocal active_slot, calls, session, row, rank
        slot = ctrl[0]
        if slot not in selected:
            return original(layer, hidden_states, residual, positions, **kw)
        try:
            arm = selected[slot]
            require(ctrl[slot] == arm and slot == next(iter(selected)), "unexpected warmup arm")
            if active_slot != slot:
                require(calls == 0, "unfinished arm")
                active_slot = slot
            step, depth = divmod(calls, 64)
            step += 1
            calls += 1
            if step < first:
                return original(layer, hidden_states, residual, positions, **kw)
            width = int(hidden_states.shape[0])
            if not depth:
                meta = describe(layer, width)
                torch.npu.synchronize()
                if session is None:
                    rank = torch.distributed.get_rank()
                    require(torch.distributed.get_world_size() == 4, "expected TP4")
                    session = Session(root / f"msprof-rank{rank}", torch.npu.current_device())
                if step == first:
                    session.begin()
                    torch.npu.synchronize()
                row = dict(rank=rank, device=session.device.value, step=step, slot=slot,
                           arm=arm, windows=size, start_ns=time.time_ns(), **meta)
            require(width == row["tokens"], "width changed within a decoder pass")
            if len(order) < 64:
                order.append(id(layer))
            require(order[depth] == id(layer), "layer order changed")
            output = original(layer, hidden_states, residual, positions, **kw)
            if depth == 63:
                torch.npu.synchronize()
                row["end_ns"] = time.time_ns()
                require(row["end_ns"] > row["start_ns"] and len(set(order)) == 64,
                        "incomplete window")
                rows.append(row)
                if len(rows) == size:
                    session.stop()
                    del selected[slot]
                    if not selected:
                        previous, session = session, None
                        previous.close()
                    destination = root / f"arm{arm}" / f"msprof-rank{rank}"
                    destination.mkdir(parents=True)
                    with (destination / "windows.json").open("x", encoding="utf-8") as f:
                        json.dump(rows, f, allow_nan=False)
                    rows.clear()
                    calls = 0
            return output
        except BaseException:
            if session is not None:
                previous, session = session, None
                previous.close()
            raise

    cls.forward = wrapped
