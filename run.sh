#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ "${1:-}" == "restore-rca" ]]; then
    shift
    exec "${DIAGNOSIS_PYTHON:-/home/wyq111/shiyan/DeepHunt/DeepHunt-env/bin/python}" restore_native_rca.py "$@"
fi
if [[ "${1:-}" == "refine-rca" ]]; then
    shift
    exec "${DIAGNOSIS_PYTHON:-/home/wyq111/shiyan/DeepHunt/DeepHunt-env/bin/python}" refine_rca.py "$@"
fi
exec "${DIAGNOSIS_PYTHON:-/home/wyq111/shiyan/DeepHunt/DeepHunt-env/bin/python}" -m dart "$@"
