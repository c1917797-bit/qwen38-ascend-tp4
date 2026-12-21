"""Run via the pinned exact-image-python wrapper. No persistent site changes."""
from pathlib import Path
import os,sys
w=Path(__file__).resolve().parent
env=os.environ
mode=sys.argv[1]
assert mode in ("native","probe","validate","candidate","import")
env["Q38_MODE"]=mode
env["PYTHONDONTWRITEBYTECODE"]="1"
env["PYTHONUNBUFFERED"]="1"
env["HF_HUB_OFFLINE"]="1"
env["VLLM_NO_USAGE_STATS"]="1"
env["VLLM_WORKER_MULTIPROC_METHOD"]="spawn"
if env.get("Q38_ENABLE")!="1" or not __debug__:
    raise SystemExit("Require explicit Q38_ENABLE=1 and enabled assertions")
if not Path(env["MODEL"]).is_absolute():
    raise SystemExit("MODEL must be an absolute path")
env["OMP_NUM_THREADS"]="2"
env["TRITON_CACHE_DIR"]=str(w/"cache/triton")
env["VLLM_CACHE_ROOT"]=str(w/"cache/vllm")
def prepend(name, p):
    env[name]=os.pathsep.join(filter(None,(str(p),env.get(name))))
prepend("PYTHONPATH",w)
if mode=="validate" and env.get("Q38_REPLAY")=="1":
    prepend("ASCEND_CUSTOM_OPP_PATH", w/"opp/vendors/custom_transformer")
if mode in ("validate","candidate"):
    assert Path(env["Q38_AUDIT"]).is_dir()
os.execv(sys.executable,[sys.executable,"-B",*sys.argv[2:]])
