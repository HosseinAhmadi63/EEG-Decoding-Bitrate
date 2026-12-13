#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
pilot_command="${1:-check}"
pilot_config="${2:-configs/pilot.yaml}"
pilot_python="$PWD/.venv/bin/python"
if [[ "$pilot_command" == "setup" ]]; then
  pilot_launcher=""
  for candidate in python3.12 python3.11 python3; do
    if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys,struct; assert sys.version_info[:2] in [(3,11),(3,12)] and struct.calcsize("P")==8' >/dev/null 2>&1; then
      pilot_launcher="$candidate"
      break
    fi
  done
  if [[ -z "$pilot_launcher" ]]; then
    echo "Install 64-bit Python 3.12 or 3.11 (and its venv support) first." >&2
    exit 1
  fi
  "$pilot_launcher" -m venv .venv
  "$pilot_python" -m pip install --upgrade pip setuptools wheel
  "$pilot_python" -m pip install -r requirements.txt
  "$pilot_python" -m pip install -e . --no-deps --no-build-isolation
  "$pilot_python" -m pip check
  echo "Setup complete. Next: bash run_linux.sh check"
  exit 0
fi
if [[ ! -x "$pilot_python" ]]; then
  echo "Run bash run_linux.sh setup first." >&2
  exit 1
fi
case "$pilot_command" in
  check)
    "$pilot_python" -m openbmi_pilot doctor
    "$pilot_python" -m pytest -q
    "$pilot_python" -m openbmi_pilot demo --config configs/demo.yaml
    ;;
  demo)
    "$pilot_python" -m openbmi_pilot demo --config configs/demo.yaml
    ;;
  doctor|plan|download|audit|run|report|bundle)
    "$pilot_python" -m openbmi_pilot "$pilot_command" --config "$pilot_config" "${@:3}"
    ;;
  *)
    echo "Usage: bash run_linux.sh {setup|check|demo|doctor|plan|download|audit|run|report|bundle} [config.yaml] [extra CLI options]" >&2
    exit 2
    ;;
esac
