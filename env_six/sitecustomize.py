"""One opt-in process hook for the pinned vLLM-Ascend source."""
import hashlib, importlib.abc, importlib.machinery, os, sys
from pathlib import Path
TARGET="vllm_ascend.patch.worker.patch_qwen3_5"
SHA="d03acb92eb9f42070bb3097d4ec5536fdaa12e8fb7ab19932b83bda12bd45737"
NATIVE="ba3c7e740c3a2a9c8850733d3be77fefac79bc3ed02a45b4be076b58d6f7632d"

class Pinned(importlib.abc.MetaPathFinder,importlib.abc.Loader):
    def find_spec(self,fullname,path,target=None):
        if fullname!=TARGET: return None
        spec=importlib.machinery.PathFinder.find_spec(fullname,path)
        if spec is None: raise ImportError(TARGET)
        spec.loader=self
        return spec

    def exec_module(self,module):
        file=Path(module.__file__)
        src=file.read_bytes()
        f=file.parents[2]/"ops/triton/linearnorm/split_qkv_rmsnorm_mrope.py"
        call=b"torch.ops.vllm.triton_split_qkv_rmsnorm_mrope("
        if hashlib.sha256(src).hexdigest()!=SHA or hashlib.sha256(f.read_bytes()).hexdigest()!=NATIVE or src.count(call)!=1:
            raise RuntimeError("unrecognized vLLM-Ascend source")
        import six_dispatch as q38dispatch
        module._q38_op=q38dispatch.dispatch
        begin=src.index(b"        qkv, _ = self.qkv_proj(hidden_states)")
        end=src.index(b"        else:\n            if self.attn_output_gate:",begin)
        head=b"        if _uses_multimodal_rope(self):\n            q,k,v,gate = _q38_op(self, positions, hidden_states)\n        else:\n            qkv, _ = self.qkv_proj(hidden_states)\n"
        src=src[:begin]+head+src[end+len(b"        else:\n"):]
        exec(compile(src,str(file),"exec"),module.__dict__)
        if "_q38_op" not in module.AscendQwen3NextAttention.forward.__code__.co_names:
            raise RuntimeError("Qwen3.8 registration was not replaced")
        g=file.parents[2]/"ops/gdn.py"
        if hashlib.sha256(g.read_bytes()).hexdigest()!="5e3b0fb0d9fd71bdcf64fdd5f0e182f12041e291b0122b638613ada2f53224ed":
            raise RuntimeError("unrecognized GDN source")
        q38dispatch.install(module)
        print("Q38 patch applied",os.getpid(),os.environ["Q38_MODE"],flush=True)

if os.environ.get("Q38_WORKER_ENV"):
    def _record_flag():
        path=Path(os.environ["Q38_WORKER_ENV"])/str(os.getpid())
        path.write_text(os.environ.get("HCCL_DETERMINISTIC","unset"))
    _record_flag()
    os.register_at_fork(after_in_child=_record_flag)

class Deterministic(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path,target=None):
        if fullname==TARGET:
            import torch
            torch.use_deterministic_algorithms(True,warn_only=True)
            print("Q38 deterministic worker",os.getpid(),torch.are_deterministic_algorithms_enabled(),flush=True)
        return None

if os.environ.get("Q38_MODE") in {"validate","candidate"}:
    sys.meta_path.insert(0,Pinned())
if os.environ.get("Q38_MODE") in {"native","validate","candidate"}:
    sys.meta_path.insert(0,Deterministic())
