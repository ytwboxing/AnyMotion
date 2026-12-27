#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
cmd="${1:-help}"
shift || true
build=outputs/anyto/exp/build
if [[ -z "${PY:-}" && -f "$build/python-path" ]]; then
  read -r configured_python < "$build/python-path"
  if [[ -x "$configured_python" ]]; then PY="$configured_python"; fi
fi
if [[ -z "${PY:-}" && ! -x .venv/bin/python ]]; then PY=python3; fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"
PY="${PY:-.venv/bin/python}"

case "$cmd" in
  build-cppad)
    dir=outputs/anyto/cppad/build
    cmake -S third-party/CppAD_Interface/offline -B "$dir" -DCMAKE_BUILD_TYPE=Release \
      "-DCMAKE_CXX_FLAGS_RELEASE=-O1 -DNDEBUG" "$@"
    cmake --build "$dir" -j1
    ;;
  bench-derivatives) exec "$PY" -m scripts.bench_derivatives "$@" ;;
  build-ocp)
    src=third-party/MultiShootSqpMpcSolver/offline
    cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release "$@"
    cmake --build "$build" --parallel "${JOBS:-4}"
    ctest --test-dir "$build" --output-on-failure
    "$PY" -c 'import sys; print(sys.executable)' > "$build/python-path"
    ;;
  bench-large|replay-large)
    export ANYTO_JIT="${ANYTO_JIT:-1}" ANYTO_THREADS="${ANYTO_THREADS:-2}"
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" ANYTO_SERIAL_JIT="${ANYTO_SERIAL_JIT:-1}"
    exec "$PY" -m "scripts.${cmd//-/_}" "$@"
    ;;
  audit-large) exec "$PY" -m scripts.audit_large "$@" ;;
  report-large) exec "$PY" -m scripts.large_report "$@" ;;
  compare)
    export ANYTO_JIT="${ANYTO_JIT:-0}"
    exec "$PY" -m scripts.compare_anyto "$@"
    ;;
  bench)    exec "$PY" -m anyto.bench.run "$@" ;;
  examples|demo)
    "$PY" -m anyto.examples.minimal_pendulum
    "$PY" -m anyto.examples.minimal_hopper
    "$PY" -m anyto.examples.minimal_coupled_toss
    ;;
  test)     exec "$PY" -m unittest discover -v tests -p "test_invariants.py" ;;
  *)        echo "Usage: scripts/anyto.sh [build-ocp|build-cppad|bench-derivatives|compare|bench-large|replay-large|audit-large|report-large|bench|examples|demo|test]"; exit 1 ;;
esac
