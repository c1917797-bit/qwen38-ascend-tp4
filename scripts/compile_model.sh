#!/usr/bin/env bash
# Build the recovered 910B4 kernels in a new private runtime tree.
set -euo pipefail
umask 077
repo=$Q38_SOURCE_ROOT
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
B=$(realpath -m "$Q38_BUILD_ROOT")
[[ "$B/" != "$repo/"* && "$B/" != "$I/"* ]] || { echo "Choose a separate build directory" >&2; exit 2; }
mkdir "$B"
mkdir "$B/runtime" "$B/runtime/obj" "$B/runtime/results" "$B/intermediate"
# stage.py creates a private directory containing only the model payload.
cp -R . "$B/runtime/"
cd "$B/runtime"
sha256sum --strict -c ascend/sources.sha256 >/dev/null
if [[ -n ${Q38_QKV_OBJECT:-} ]]; then
    qkv=$Q38_QKV_OBJECT
else
    bash fix/build_opp.sh "$B" "$I" "$py"
    qkv=$B/opp/vendors/custom_transformer/op_impl/ai_core/tbe/kernel/ascend910b/split_qkv_rmsnorm_mrope/SplitQkvRmsnormMrope_564701d84b8b3c8e7ef0f63c6111b9ab.o
fi
"$py" -B fix/qkv_opp.py embed "$qkv" >"$B/intermediate/image.cpp"

source "$repo/scripts/toolchain.sh"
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
