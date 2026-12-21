#!/usr/bin/env bash
# Build exactly one independently loadable Ascend C operator.
set -euo pipefail
umask 077
repo=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
op=$1
shift
[[ $op =~ ^[a-z0-9_]+$ && ( $# == 0 || ( $# == 1 && $1 == --check ) ) ]] || exit 64
folder=$repo/operators/$op
source "$folder/op_host/targets.sh"
py=${Q38_PYTHON:-python3}
if [[ $# == 1 ]]; then
    "$py" -I -B "$repo/scripts/stage.py" operator --check "${sources[@]}"
    echo "$op sources verified. No device build performed."
    exit 0
fi
: "${OP_BUILD_ROOT:?set OP_BUILD_ROOT to an external directory}"
: "${Q38_RUNTIME:?set the unpacked release image directory}"
[[ "$(uname -sm)" == "Linux aarch64" ]] || { echo "Requires Linux aarch64" >&2; exit 2; }
for path in "$OP_BUILD_ROOT" "$Q38_RUNTIME"; do
    [[ $path =~ ^/[a-zA-Z0-9._+/-]*$ ]] || exit 64
done
B=$(realpath -m "$OP_BUILD_ROOT/$op")
image=$(realpath -e "$Q38_RUNTIME")
[[ "$B/" != "$repo/"* && "$B/" != "$image/"* && ! -L "$OP_BUILD_ROOT/$op" ]] || exit 64
mkdir -p "$OP_BUILD_ROOT"
mkdir "$B"
mkdir "$B/intermediate" "$B/runtime" "$B/runtime/obj"
cd "$B/runtime"
"$py" -I -B "$repo/scripts/stage.py" operator . "${sources[@]}"
source "$repo/scripts/toolchain.sh"
compile_operator
shopt -s nullglob
sha256sum obj/*.o norm30/*.o *.so norm30/*.so ascend/*.py norm30/*.py > "$B/artifacts.sha256"
test -s "$B/artifacts.sha256"
sha256sum --strict -c "$B/artifacts.sha256"
printf 'Built %s in %s\n' "$op" "$PWD"
