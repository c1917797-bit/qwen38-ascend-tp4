#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname -- "$0")/../../scripts/run_op.sh" gather_ssm_states "$@"
