#!/bin/sh
# Run a Python script from the repository root with the interpreter in PYTHON (default: python3).
# Tinker credentials: `tinker auth login` once, or TINKER_API_KEY in the environment.
#   ./scripts/tinker.sh src/eval.py score
cd "$(dirname "$0")/.." || exit 1
exec "${PYTHON:-python3}" "$@"
