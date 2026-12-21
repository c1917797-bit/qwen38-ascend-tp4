#!/usr/bin/env bash
# Single-device QKV parity. Device assignment belongs to the caller.
set -euo pipefail
umask 077
[[ ${Q38_ENABLE:-0} == 1 && -z ${PYTHONOPTIMIZE:-} && $# == 1 ]]
[[ $1 == probe14 || $1 == fixprof ]]
cd -- "$(dirname -- "$0")/.."
[[ "$PWD" == "$(realpath "${Q38_BUILD_ROOT:?}/runtime")" ]]
[[ "${MODEL:?}" = /* && -x "${Q38_RUNTIME:?}/exact-image-python" ]]
sha256sum --strict -c ../artifacts.sha256 >/dev/null
export HCCL_DETERMINISTIC=strict LCCL_DETERMINISTIC=1
export PYTHONDONTWRITEBYTECODE=1
unset Q38_MODE Q38_REPLAY Q38_AUDIT Q38_WORKER_ENV Q38_CROSS
mkdir -p results
if [[ $1 == probe14 ]]; then
    [[ ! -e results/probe14.json ]]
else
    [[ ! -e results/fixprof/summary.json ]]
fi
mkdir "results/$1.probe31"
"$Q38_RUNTIME/exact-image-python" -B execute-fast.py probe rebuild31-preflight/probe31.py "$1" \
    2>&1 | tee "results/$1.probe31/run.log"
python3 -B rebuild31-preflight/probe31.py "check-$1"
sha256sum --strict -c ../artifacts.sha256 >/dev/null
touch "results/$1.probe31/passed"
