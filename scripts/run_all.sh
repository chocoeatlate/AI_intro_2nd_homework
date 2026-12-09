#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ -x ./env/bin/python ]]; then
    exec ./env/bin/python scripts/run_experiment.py "$@"
fi
exec python scripts/run_experiment.py "$@"
