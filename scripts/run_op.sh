#!/usr/bin/env bash
set -euo pipefail
umask 077
repo=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
[[ $# == 2 && $1 =~ ^[a-z0-9_]+$ && -z ${PYTHONOPTIMIZE:-} ]] || exit 64
op=$1
mode=$2
case "$mode" in
    example|accuracy|benchmark|profile|capture|measure|all|export) ;;
    *) echo "Choose example, accuracy, benchmark, profile, capture, measure, export or all" >&2; exit 64 ;;
esac
: "${OP_BUILD_ROOT:?set OP_BUILD_ROOT}" "${Q38_RUNTIME:?set Q38_RUNTIME}"
[[ $OP_BUILD_ROOT == /* && $Q38_RUNTIME == /* ]] || exit 64
if [[ $mode != example ]]; then
    : "${OP_RESULTS:?set OP_RESULTS to a fresh absolute result directory}"
    [[ $OP_RESULTS == /* ]] || exit 64
fi
export OP_RUNTIME="$OP_BUILD_ROOT/$op/runtime"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 USE_DEFAULT_FLA_NORM=0
unset PYTHONPATH Q38_MODE Q38_REPLAY Q38_CROSS Q38_AUDIT Q38_WORKER_ENV
cd "$OP_RUNTIME"
sha256sum --strict -c ../artifacts.sha256 >/dev/null
py="$Q38_RUNTIME/exact-image-python"
if [[ $mode == example ]]; then
    exec "$py" -B "$repo/operators/$op/examples/run.py"
fi
exec "$py" -B "$repo/common/runner.py" "$op" "$mode"
