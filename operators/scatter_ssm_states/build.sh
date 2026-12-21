#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname -- "$0")/../../scripts/build_op.sh" scatter_ssm_states "$@"
