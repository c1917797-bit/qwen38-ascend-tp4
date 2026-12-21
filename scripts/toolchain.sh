#!/usr/bin/env bash
# Shared Ascend C / PyTorch toolchain. Caller supplies Q38_RUNTIME and B.
I=$(realpath -e "$Q38_RUNTIME")
T=$I/rootfs/usr/local/Ascend/cann-9.2.1
A=$T/aarch64-linux
P=$I/rootfs/usr/local/python3.12.16
J=$P/lib/python3.12/site-packages
C=$T/tools/bisheng_compiler/bin
test -x "$C/bisheng" && test -x "$C/ld.lld" || { echo "Missing CANN 9.2.1 compiler" >&2; exit 2; }
test -d "$J/torch/include" && test -d "$J/torch_npu/include" || { echo "Missing Torch headers" >&2; exit 2; }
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
