#!/usr/bin/env bash
# Device ownership, resource limits and process cleanup belong to the caller.
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
repo=$PWD
stage=${1:-help}
[[ $# -le 1 && -z ${PYTHONOPTIMIZE:-} ]] || exit 64
export PYTHONDONTWRITEBYTECODE=1
case "$stage" in
    offline) exec python3 -I -B verify.py ;;
    check)
        python3 -I -B verify.py
        bash build.sh --check
        exit 0 ;;
    build|probe14|fixprof|verifyA|verifyB|perfA|b4s|b8s|b4b|b8b|preflight|matrix|all) ;;
    *) echo "Use offline, check, build, probe14, fixprof, verifyA, verifyB, perfA, preflight, b4s, b8s, b4b, b8b, matrix or all."
       [[ $stage == help ]] && exit 0
       exit 64 ;;
esac
: "${Q38_BUILD_ROOT:?new absolute path outside the source checkout}"
: "${Q38_RUNTIME:?image directory with rootfs/ and exact-image-python}"
export Q38_REFERENCE_ROOT="$repo/evidence/reference"
export HCCL_DETERMINISTIC=strict LCCL_DETERMINISTIC=1
if [[ $stage == build ]]; then
    [[ $(git rev-parse --show-toplevel) == "$repo" ]] || exit 2
    if [[ -n $(git status --porcelain --untracked-files=no) ]]; then
        echo "Use a clean checkout before building." >&2
        exit 2
    fi
    python3 -I -B verify.py
    "$Q38_RUNTIME/exact-image-python" --check-image
    bash build.sh
    test -f "$Q38_BUILD_ROOT/runtime/rebuild31-preflight/verify31.py"
    git rev-parse HEAD > "$Q38_BUILD_ROOT/source.commit"
    exit 0
fi
: "${MODEL:?absolute checkpoint path}"
[[ ${Q38_ENABLE:-0} == 1 ]] || { echo "Set Q38_ENABLE=1 for a private run." >&2; exit 64; }
test -f "$MODEL/config.json" && test -f "$MODEL/model.safetensors.index.json" || exit 2
[[ $MODEL = /* && $Q38_RUNTIME = /* && $Q38_BUILD_ROOT = /* ]]
test "$(git rev-parse HEAD)" = "$(cat "$Q38_BUILD_ROOT/source.commit")"
unset Q38_MODE Q38_REPLAY Q38_CROSS Q38_AUDIT Q38_WORKER_ENV
python3 -I -B - <<'PY'
import os, json, hashlib
from pathlib import Path
model = Path(os.environ["MODEL"])
pins = json.loads(Path("evidence/environment.json").read_bytes())
files = {"config.json": "model_config_sha256", "tokenizer.json": "tokenizer_json_sha256",
         "model.safetensors.index.json": "weight_index_sha256"}
for name, key in files.items():
    if hashlib.sha256((model / name).read_bytes()).hexdigest() != pins[key]:
        raise SystemExit(f"Wrong model or tokenizer: {name}")
index = json.loads((model / "model.safetensors.index.json").read_bytes())
shards = set(index["weight_map"].values())
if not shards or any(not (model / name).is_file() for name in shards):
    raise SystemExit("Incomplete model checkpoint")
PY
python3 -I -B verify.py >/dev/null
cd "$Q38_BUILD_ROOT/runtime"
sha256sum --strict -c ../artifacts.sha256 >/dev/null
preflight() { bash rebuild31-preflight/preflight.sh "$1"; }
one_case() {
    preflight check >/dev/null
    bash stable30.sh "$1"
}
matrix() {
    python3 -B bench/check23.py --require-30 results/b4s results/b4b results/b8s results/b8b
    preflight matrix
}
case "$stage" in
    probe14|fixprof) bash rebuild31-preflight/probes.sh "$stage" ;;
    verifyA|verifyB|perfA) preflight "$stage" ;;
    preflight) preflight check ;;
    b4s|b8s|b4b|b8b) one_case "$stage" ;;
    matrix) matrix ;;
    all)
        # For a dedicated TP4 allocation. On a shared host run each stage separately.
        for probe in probe14 fixprof; do bash rebuild31-preflight/probes.sh "$probe"; done
        for step in verifyA verifyB perfA; do preflight "$step"; done
        for tag in b4s b8s b4b b8b; do one_case "$tag"; done
        matrix ;;
esac
