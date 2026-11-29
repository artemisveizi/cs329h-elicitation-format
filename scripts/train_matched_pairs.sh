#!/bin/sh
# Launch the three matched-pairs runs on Tinker (best-of-four labels, one pair kept per label). Runs resume if restarted.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
for s in 0 1 2; do
  r="matched_pairs_w0.75_seed${s}"
  nohup ./scripts/tinker.sh src/train_dpo.py train --arm matched_pairs --w 0.75 --seed $s > logs/train_$r.log 2>&1 < /dev/null &
  sleep 5
done
