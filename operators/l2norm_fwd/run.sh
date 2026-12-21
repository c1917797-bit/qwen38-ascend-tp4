#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname -- "$0")/../../scripts/run_op.sh" l2norm_fwd "$@"
