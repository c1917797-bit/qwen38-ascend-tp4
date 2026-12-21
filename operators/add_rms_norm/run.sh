#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname -- "$0")/../../scripts/run_op.sh" add_rms_norm "$@"
