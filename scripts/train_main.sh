#!/bin/sh
# Launch the 18 compare-two / best-of-four / single-group training runs on Tinker. Runs resume if restarted.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
for s in 0 1 2; do
  for aw in "best_of_four 0.75" "best_of_four 0.6" "compare_two 0.75" "compare_two 0.6" "long_only 1.0" "short_only 0.0"; do
    a=${aw% *}; w=${aw#* }
    r="${a}_w${w}_seed${s}"
    nohup ./scripts/tinker.sh src/train_dpo.py train --arm $a --w $w --seed $s > logs/train_$r.log 2>&1 < /dev/null &
    sleep 5
  done
done
