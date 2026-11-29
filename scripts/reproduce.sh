#!/bin/sh
# Regenerate every number and figure of the paper from the stored data (local steps only, about 2 minutes).
# PYTHON selects the interpreter (default: python3). Run from anywhere; stops at the first failing step.
cd "$(dirname "$0")/.." || exit 1
PY=${PYTHON:-python3}
set -e
for step in "prompts.py select" "prompts.py targets" "labels.py draw" "labels.py build" "matched_pairs.py" \
            "menu_size.py" "eval.py metrics" "rerank.py" "paper_figs.py"; do
  echo "== python src/$step"
  # shellcheck disable=SC2086
  "$PY" src/$step > /dev/null
done
echo "done: results/menu_size.json, results/eval_summary.json, results/rerank.json, results/figures/"
