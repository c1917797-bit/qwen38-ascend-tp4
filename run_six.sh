#!/usr/bin/env bash
# Internal worker entry. The outer job owns TP4 admission and process cleanup.
set -euo pipefail
umask 077
[[ ${Q38_ENABLE:-0} == 1 && $# == 1 && "$1" =~ ^b[48][bs]$ ]]
cd -- "$(dirname -- "$0")"
[[ "$PWD" == "$(realpath "${Q38_BUILD_ROOT:?}/runtime")" && -s "logs/$1.identity" ]]
dir="$PWD/results/$1"
if [[ $Q38_BATCH == 32 ]]; then export VLLM_ENABLE_V1_MULTIPROCESSING=0
else unset VLLM_ENABLE_V1_MULTIPROCESSING; fi
export Q38_WORKER_ENV="$dir/paired.env"
export Q38_CROSS="$dir" Q38_AUDIT="$dir/cross.audit"
mkdir "$Q38_WORKER_ENV" "$Q38_AUDIT" "$dir/verify.audit"
export PYTHONPATH="$PWD/env_six${PYTHONPATH:+:$PYTHONPATH}"
"$Q38_RUNTIME/exact-image-python" -B execute-fast.py candidate bench/four22.py 2>&1 | tee "$dir/paired.log"
