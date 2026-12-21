#!/usr/bin/env bash
# One already admitted TP4 stage per process. No scheduler or lease manipulation.
set -euo pipefail
umask 077
if [[ ${Q38_ENABLE:-0} != 1 ]]; then
    echo "Disabled. Run only from an admitted job in the isolated build directory." >&2
    exit 64
fi
cd -- "$(dirname -- "$0")"
case "${1:-}" in
    b4s) bs=1;  length=4096; trials=6 ;;
    b8s) bs=1;  length=8192; trials=6 ;;
    b4b) bs=32; length=4096; trials=4 ;;
    b8b) bs=32; length=8192; trials=4 ;;
    *) echo "Expected exactly one of b4s b8s b4b b8b" >&2; exit 64 ;;
esac
[[ $# == 1 && -z ${PYTHONOPTIMIZE:-} ]]
tag=$1
: "${Q38_RUNTIME:?release runtime required}" "${MODEL:?absolute checkpoint directory required}"
: "${Q38_BUILD_ROOT:?isolated build required}" "${Q38_REFERENCE_ROOT:?unpacked reference bundle required}"
[[ "$PWD" == "$(realpath "$Q38_BUILD_ROOT/runtime")" ]]
[[ "$MODEL" = /* && -f "$MODEL/config.json" && -x "$Q38_RUNTIME/exact-image-python" ]]
[[ "$Q38_REFERENCE_ROOT" = /* && -f "$Q38_REFERENCE_ROOT/results/$tag/audit21.json" ]]
[[ ! -e results/$tag && ! -e logs/$tag.identity ]]
export Q38_BATCH=$bs Q38_LONG_PROMPT=$length Q38_LONG_REPEATS=$trials Q38_LONG_OUTPUT=16
export Q38_TP_FAST=wave Q38_EDGES=next Q38_POST=2 Q38_LOOKAHEAD=both Q38_NORM23=two
export Q38_SMALLTAIL=1 Q38_WIDE=1 Q38_DETAIL=direct Q38_PARTS=aligned
export Q38_TP_MIN=3072 Q38_LONG_GATE=1 Q38_SIX=fused,rms,gather,scatter,memcpy
export Q38_HEADNORM=1 Q38_TAIL=1 Q38_BIND=1 Q38_PRIOR=1 Q38_PROFILE_STEP=0
export Q38_TP_IMPL=cross Q38_TP_PROJ=out,down Q38_TP_CHUNK=2688
export Q38_L2_1=b Q38_L2_32=a Q38_COPY_SMALL=b Q38_COPY_LARGE=b
export HCCL_DETERMINISTIC=strict LCCL_DETERMINISTIC=1
python3 -B bench/gated.py >/dev/null
mkdir -p logs
mkdir "results/$tag"
python3 -B bench/receipt_stable30.py seal "$tag"
bash run_six.sh "$tag"
python3 -B bench/receipt_stable30.py audit "$tag"
python3 -B bench/stable30.py "results/$tag"
python3 -B bench/check23.py "results/$tag"
