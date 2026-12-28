#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
build=outputs/anyto/exp/build
if [[ -z "${PY:-}" && -f "$build/python-path" ]]; then
    read -r PY < "$build/python-path"
fi
if [[ -z "${PY:-}" && -x .venv/bin/python ]]; then PY=.venv/bin/python; fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" ANYTO_THREADS="${ANYTO_THREADS:-2}"
export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export ANYTO_SERIAL_JIT="${ANYTO_SERIAL_JIT:-1}" ANYTO_JIT_MAX_OPS="${ANYTO_JIT_MAX_OPS:-480000}"
case "${1:-}" in
    compare|fixed|verify|report) module="$1"; shift ;;
    raw) module=run; shift ;;
    auto) module=pipeline; shift ;;
    *) module=pipeline ;;
esac
if [[ "$module" == pipeline || "$module" == run ]]; then
    export ANYTO_JIT="${ANYTO_JIT:-1}"
else
    export ANYTO_JIT="${ANYTO_JIT:-0}"
fi
exec "${PY:-python3}" -m "anyto_shooting.$module" "$@"
