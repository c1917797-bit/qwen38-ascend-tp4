#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname -- "$0")/../../scripts/build_op.sh" split_qkv_rmsnorm_mrope "$@"
