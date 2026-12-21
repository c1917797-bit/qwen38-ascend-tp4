#!/usr/bin/env bash
# Build the recovered 910B4 kernels in a new private runtime tree.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 GIT_NO_LAZY_FETCH=1
py=${Q38_PYTHON:-python3}
case "$*" in
    --check|'') ;;
    *) echo "usage: bash build.sh [--check]" >&2; exit 2 ;;
esac
sha256sum --strict -c ascend/sources.sha256
bash -n fix/build_opp.sh
if [[ -n ${Q38_QKV_OBJECT:-} && -n ${Q38_OPS_SOURCE:-} ]]; then
    echo "Select only one QKV source" >&2
    exit 2
fi
if [[ -n ${Q38_QKV_OBJECT:-} ]]; then
    "$py" -B fix/qkv_opp.py check-object "$Q38_QKV_OBJECT"
elif [[ -n ${Q38_OPS_SOURCE:-} ]]; then
    "$py" -B fix/qkv_opp.py check-source "$Q38_OPS_SOURCE"
elif [[ "$*" != --check ]]; then
    echo "Set Q38_OPS_SOURCE or Q38_QKV_OBJECT" >&2
    exit 2
fi
if [[ "$*" == --check ]]; then
    echo "Source checks passed. No device build or runtime checks performed."
    exit 0
fi

: "${Q38_BUILD_ROOT:?set a fresh absolute build path outside the checkout}"
: "${Q38_RUNTIME:?set the unpacked vLLM-Ascend 0.30.0 image directory}"
for p in "$Q38_BUILD_ROOT" "$Q38_RUNTIME" "${Q38_QKV_OBJECT:-/}" "${Q38_OPS_SOURCE:-/}" "${Q38_OPS_DEPS:-/}"; do
    [[ "$p" =~ ^/[a-zA-Z0-9._+/-]*$ ]] || { echo "Use simple absolute build paths" >&2; exit 2; }
done
[[ $(uname -m) == aarch64 && $(uname -s) == Linux ]] || { echo "Requires Linux aarch64" >&2; exit 2; }
I=$(realpath -e "$Q38_RUNTIME")
T=$I/rootfs/usr/local/Ascend/cann-9.2.1
A=$T/aarch64-linux
P=$I/rootfs/usr/local/python3.12.16
J=$P/lib/python3.12/site-packages
C=$T/tools/bisheng_compiler/bin
test -x "$C/bisheng" && test -x "$C/ld.lld" || { echo "Missing CANN 9.2.1 compiler" >&2; exit 2; }
test -d "$J/torch/include" && test -d "$J/torch_npu/include" || { echo "Missing Torch headers" >&2; exit 2; }
B=$(realpath -m "$Q38_BUILD_ROOT")
repo=$(git rev-parse --show-toplevel)
[[ "$B/" != "$repo/"* && "$B/" != "$I/"* ]] || { echo "Choose a separate build directory" >&2; exit 2; }
mkdir "$B"
mkdir "$B/runtime" "$B/runtime/obj" "$B/runtime/results" "$B/intermediate"
# Project sources only. Ignore unrelated files, evidence, credentials and build trees.
git ls-files -z -- . | "$py" -B -c '
from pathlib import Path
import sys
dest = Path(sys.argv[1])
for path in sys.stdin.buffer.read().split(b"\0"):
    if not path:
        continue
    src = Path(path.decode("utf-8"))
    if any(v in {"results","evidence","logs","cache"} or v.startswith(".") for v in src.parts):
        continue
    if not (src.suffix in {".cpp",".py",".sh"} or src.name.startswith(("LICENSE","NOTICE"))
            or src.as_posix() == "ascend/sources.sha256"):
        continue
    if src.is_absolute() or src.resolve(strict=True) != Path.cwd() / src or not src.is_file():
        raise SystemExit(f"Unexpected linked or non-file source {src}")
    out = dest / src
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as f:
        f.write(src.read_bytes())
' "$B/runtime"
cd "$B/runtime"
sha256sum --strict -c ascend/sources.sha256 >/dev/null
if [[ -n ${Q38_QKV_OBJECT:-} ]]; then
    qkv=$Q38_QKV_OBJECT
else
    bash fix/build_opp.sh "$B" "$I" "$py"
    qkv=$B/opp/vendors/custom_transformer/op_impl/ai_core/tbe/kernel/ascend910b/split_qkv_rmsnorm_mrope/SplitQkvRmsnormMrope_564701d84b8b3c8e7ef0f63c6111b9ab.o
fi
"$py" -B fix/qkv_opp.py embed "$qkv" >"$B/intermediate/image.cpp"

export ASCEND_HOME_PATH="$T" ASCEND_CANN_PACKAGE_PATH="$T" ASCEND_TOOLKIT_HOME="$T"
export PATH="$C:$T/bin:/usr/bin:/bin"
export LD_LIBRARY_PATH="$T/tools/bisheng_compiler/lib:$T/lib64:$A/lib64:${LD_LIBRARY_PATH:-}"
vector() {
    local src=$1 out=$2 symbol=$3
    local rel="$B/intermediate/${out//\//_}.rel"
    "$C/bisheng" -c -O2 -std=c++17 -x cce --cce-aicore-only --cce-aicore-arch=dav-c220-vec \
        -I"$A/tikcpp/tikcfw" -I"$A/tikcpp/tikcfw/impl" -I"$A/tikcpp/tikcfw/interface" -I"$A/asc/include" \
        -I"$A/ascendc/include" -I"$A/ascendc/include/basic_api" -I"$T/include" \
        -mllvm -cce-aicore-stack-size=0x8000 -mllvm -cce-aicore-function-stack-size=0x8000 \
        "$src" -o "$rel"
    "$C/ld.lld" -m aicorelinux -Ttext=0 "$rel" -static -o "$out"
    readelf -h "$out" | grep EXEC
    readelf -sW "$out" | grep " $symbol$"
}
bridge() {
    local out=$1
    shift
    g++ -std=c++17 -O2 -fPIC -shared -D_GLIBCXX_USE_CXX11_ABI=1 \
        -I"$J/torch/include" -I"$J/torch/include/torch/csrc/api/include" \
        -I"$J/torch_npu/include" -I"$P/include/python3.12" -I"$T/include" "$@" -o "$out" \
        -L"$J/torch/lib" -L"$J/torch_npu/lib" -L"$T/lib64" \
        -Wl,-rpath,"$T/lib64:$J/torch/lib:$J/torch_npu/lib" -Wl,-z,defs \
        -lascendcl -ltorch_npu -ltorch_cpu -ltorch -lc10
}
for k in qkv norm state gating fused l2 l2b memcpy memcpyb headnorm bind; do
    case "$k" in norm) src=norm_tiled ;; state) src=state_v2 ;; *) src=$k ;; esac
    vector "ascend/$src.cpp" "obj/$k.o" "q38_$k"
done
bridge q38v17.so "-DOBJECT_PATH=\"$PWD/obj\"" ascend/bridge.cpp
bridge q38bind.so "-DOBJECT_PATH=\"$PWD/obj\"" ascend/bind_bridge.cpp
bridge q38fix.so fix/launch.cpp "$B/intermediate/image.cpp"
for d in stage_norm norm23 n40 norm30; do
    name=q38_add5120
    macro=Q38_ADD_OBJECT
    if [[ "$d" == norm30 ]]; then name=q38_pair30; macro=Q38_PAIR30_OBJECT; fi
    if [[ "$d" == n40 ]]; then
        # Both references use the same device image. Only the host grid differs.
        cmp norm23/q38_add5120.cpp n40/q38_add5120.cpp
        cp norm23/q38_add5120.o n40/q38_add5120.o
    else
        vector "$d/$name.cpp" "$d/$name.o" "$name"
    fi
    bridge "$d/$name.so" "-D$macro=\"$PWD/$d/$name.o\"" "$d/add5120_bridge.cpp"
done
cmp norm23/q38_add5120.o n40/q38_add5120.o
sha256sum obj/*.o */q38*.o q38*.so */q38*.so | tee "$B/artifacts.sha256"
printf 'Runtime root %s\n' "$PWD"
