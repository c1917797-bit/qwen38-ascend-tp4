#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
exec "${Q38_PYTHON:-python3}" -I -B scripts/stage.py model "$@"
