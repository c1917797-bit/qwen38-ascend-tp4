#!/usr/bin/env bash
# Called only by ../build.sh from the private runtime directory.
set -euo pipefail
umask 077
B=$1
I=$2
py=$3
W=$PWD
[[ "$W" == "$B/runtime" && ! -e "$B/ops" && ! -e "$B/opp" ]]
T=$I/rootfs/usr/local/Ascend/cann-9.2.1
P=$I/rootfs/usr/local/python3.12.16
revision=$("$py" -B fix/qkv_opp.py revision)
mkdir "$B/ops" "$B/opp" "$B/tools"
git -C "$Q38_OPS_SOURCE" archive --format=tar "$revision" | tar -C "$B/ops" -xf -
"$py" -B fix/qkv_opp.py prepare "$B/ops" "$T"
deps=()
if [[ -n ${Q38_OPS_DEPS:-} ]]; then
    # Keep upstream builds and dependency updates in the private export.
    mkdir "$B/deps"
    cp -R "$Q38_OPS_DEPS/." "$B/deps/"
    deps+=("--cann_3rd_lib_path=$B/deps")
fi
export PATH=/usr/local/bin:/usr/bin:/bin
set +u
source "$T/set_env.sh" >/dev/null
# Redirect toolkit paths the extracted image would otherwise resolve on the host.
for var in $(compgen -e); do
    case "$var" in PATH|LD_LIBRARY_PATH|PYTHONPATH|ASCEND*|CANN*|TE_*|TBE_*) ;; *) continue ;; esac
    val=${!var}
    if [[ "$val" == *"/usr/local/Ascend/cann-9.2.1"* && "$val" != *"$I/rootfs/"* ]]; then
        export "$var"="${val//\/usr\/local\/Ascend\/cann-9.2.1/$T}"
    fi
done
ln -s "$P/bin/python3.12" "$B/tools/python3"
ln -s "$P/bin/python3.12" "$B/tools/python"
export PATH="$B/tools:$T/tools/ccec_compiler/bin:$T/tools/bisheng_compiler/bin:$T/bin:$PATH"
export CMAKE_INCLUDE_PATH="$T/pkg_inc/base:$T/include" CMAKE_LIBRARY_PATH="$T/lib64"
export LD_LIBRARY_PATH="$P/lib:$I/native-libs:$T/lib64:$T/lib64/plugin/opskernel:$T/lib64/plugin/nnengine:$LD_LIBRARY_PATH"
export PYTHONPATH="$T/python/site-packages:$T/opp/built-in/op_impl/ai_core/tbe:$PYTHONPATH"
export ASCEND_TOOLKIT_HOME="$T" ASCEND_HOME_PATH="$T" ASCEND_CANN_PACKAGE_PATH="$T"
export MAX_JOBS=4 CMAKE_BUILD_PARALLEL_LEVEL=4 PYTHONNOUSERSITE=1
set -u
cd "$B/ops"
python3 -B -c "import decorator,numpy,google.protobuf"
bash build.sh --pkg --experimental --soc=ascend910b --ops=split_qkv_rmsnorm_mrope -j4 "${deps[@]}"
cd build
bash cann-ops-transformer-custom_linux-aarch64.run --quiet --install-path="$B/opp"
