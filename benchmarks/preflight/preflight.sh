#!/usr/bin/env bash
# One externally admitted stage per invocation. No lease, affinity or mapping changes.
set -euo pipefail
umask 077
[[ ${Q38_ENABLE:-0} == 1 && -z ${PYTHONOPTIMIZE:-} && $# == 1 ]]
cd -- "$(dirname -- "$0")/.."
[[ "$PWD" == "$(realpath "${Q38_BUILD_ROOT:?}/runtime")" ]]
[[ "${MODEL:?}" = /* && -x "${Q38_RUNTIME:?}/exact-image-python" ]]
sha256sum --strict -c ../artifacts.sha256 >/dev/null
export HCCL_DETERMINISTIC=strict LCCL_DETERMINISTIC=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PYTHONDONTWRITEBYTECODE=1
unset Q38_MODE Q38_REPLAY Q38_CROSS Q38_AUDIT Q38_WORKER_ENV
stage=$1
d="$PWD/results/r14"
p="$PWD/rebuild31-preflight"
params=()
case "$stage" in
    verifyA) phase=verify; arm=A; mode=native ;;
    verifyB) phase=verify; arm=B; mode=validate ;;
    perfA)
        phase=perf; arm=A; mode=native
        params=(--verify-a "$d/verifyA.json" --verify-b "$d/verifyB.json" --repeats 3)
        ;;
    check|matrix) exec python3 -B "$p/verify31.py" "$stage" ;;
    *) echo "Use verifyA, verifyB, perfA, check or matrix" >&2; exit 64 ;;
esac
python3 -B "$p/verify31.py" before "$stage"
export Q38_WORKER_ENV="$d/$stage.env"
mkdir "$Q38_WORKER_ENV"
if [[ "$stage" == verifyB ]]; then
    export Q38_AUDIT="$d/verify.audit"
    mkdir "$Q38_AUDIT"
fi
PYTHONPATH="$p/fastenv${PYTHONPATH:+:$PYTHONPATH}" \
    "$Q38_RUNTIME/exact-image-python" -B execute-fast.py "$mode" bench/qwen38_strict.py run \
    --arm "$arm" --phase "$phase" --batches 1 32 --prompt-tokens 128 --output-tokens 32 \
    --gpu-memory-utilization 0.90 --out "$d/$stage.json" "${params[@]}" 2>&1 | tee "$d/$stage.log"
sha256sum --strict -c ../artifacts.sha256 >/dev/null
python3 -B "$p/verify31.py" after "$stage"
