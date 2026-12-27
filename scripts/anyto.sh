#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
cmd="${1:-help}"
shift || true
build=outputs/anyto/exp/build
if [[ "$cmd" == build-ocp || "$cmd" == compare || "${ANYTO_SOLVER:-}" == hpipm ]]; then
  if [[ -z "${PY:-}" && -f "$build/python-path" ]]; then
    read -r configured_python < "$build/python-path"
    if [[ -x "$configured_python" ]]; then PY="$configured_python"; fi
  fi
  if [[ -z "${PY:-}" && ! -x .venv/bin/python ]]; then PY=python3; fi
  export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"
fi
PY="${PY:-.venv/bin/python}"

case "$cmd" in
  build-ocp)
    src=third-party/MultiShootSqpMpcSolver/offline
    prefix="${IPOPT_PREFIX:-$("$PY" -c 'import sys; print(sys.prefix)')}"
    cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$prefix" "$@"
    cmake --build "$build" --parallel "${JOBS:-4}"
    ctest --test-dir "$build" --output-on-failure
    "$PY" -c 'import sys; print(sys.executable)' > "$build/python-path"
    ;;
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
  *)        echo "Usage: scripts/anyto.sh [build-ocp|compare|bench|examples|demo|test]"; exit 1 ;;
esac
