#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname -- "$0")/../../scripts/run_op.sh" scatter_ssm_states "$@"
