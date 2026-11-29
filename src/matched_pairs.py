"""Matched-pairs control: the best_of_four labels with one of each label's three (chosen, rejected) pairs kept, so
the arm trains on 4,320 pairs / 1,080 steps like compare_two.

Stage: `python src/matched_pairs.py` -> data/labels/matched_pairs_w0.75_seed{s}.parquet and their entries in
data/labels/summary.json (n_pairs, share of kept pairs whose rejected answer is in the training-prompt regret M,
sha256). Refuses to overwrite a differing file.

Draw: one uniform per label, in file order, from default_rng([31_000, 1, 75, seed, 2]) (arm code 1 = best_of_four,
round(100 w) = 75; the trailing 2 separates it from the label-uniform stream, which ends in 1). The kept pair is
pairs[floor(3 u)].
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import choice_model  # noqa: E402
import labels  # noqa: E402
from prompts import require  # noqa: E402

SEEDS = (0, 1, 2)
W = 0.75
ARM_CODE = 1                                    # labels.ARMS["best_of_four"]
SEED_BASE = 31_000
STREAM = 2


def draw_rng(seed, w=W):
    """Random stream of the kept-pair draw for one seed (module docstring)."""
    return np.random.default_rng([SEED_BASE, ARM_CODE, int(round(100 * w)), int(seed), STREAM])


def subsample(label_table, seed, w=W):
    """Keep one uniformly drawn pair per label. Returns a copy of L with `pairs` holding one pair."""
    u = draw_rng(seed, w).random(len(label_table))
    n = label_table.pairs.map(len).to_numpy()
    assert (n == 3).all(), "every best-of-four label has 3 pairs"
    pick = np.floor(u * n).astype(int)
    kept = label_table.copy()
    kept["pairs"] = [[list(map(int, p[k]))] for p, k in zip(label_table.pairs, pick)]
    kept["file"] = [f.replace("best_of_four_", "matched_pairs_") for f in label_table.file]
    kept["arm"] = "matched_pairs"
    return kept


def train_regret_M():
    """Regret M on the training prompts, as in labels.build (fitted pairwise BT of each persona)."""
    tabs = {c: labels.group_tables("train", c)[0] for c in labels.CONDS}
    return {pid: choice_model.regret_mode(choice_model.bt_pairwise(tabs["thorough"][pid]["P"]), choice_model.bt_pairwise(tabs["concise"][pid]["P"]))
            for pid in tabs["concise"]}


def main():
    """Write the 3 matched-pairs label files and add their entries to data/labels/summary.json."""
    require((os.path.join(labels.LABELS, "summary.json"), labels.MAKE_LABELS),
            *[(os.path.join(labels.LABELS, f"best_of_four_w{W}_seed{s}.parquet"), labels.MAKE_LABELS) for s in SEEDS])
    train_M = train_regret_M()
    summary_path = os.path.join(labels.LABELS, "summary.json")
    summary = json.load(open(summary_path))
    for s in SEEDS:
        src = os.path.join(labels.LABELS, f"best_of_four_w{W}_seed{s}.parquet")
        label_table = pd.read_parquet(src)
        assert len(label_table) == 4320
        kept = subsample(label_table, s)
        p = os.path.join(labels.LABELS, f"matched_pairs_w{W}_seed{s}.parquet")
        # write to a temporary file first, so an existing file is only replaced if absent and kept if identical
        kept.to_parquet(p + ".tmp")
        if os.path.exists(p):
            old, new = pd.read_parquet(p), pd.read_parquet(p + ".tmp")
            same = old.drop(columns="pairs").equals(new.drop(columns="pairs")) and \
                all(np.array_equal(np.stack(a), np.stack(b)) for a, b in zip(old.pairs, new.pairs))
            os.remove(p + ".tmp")
            if not same:
                raise SystemExit(f"{p} exists and differs from a fresh draw")
            print(f"{p} exists, identical")
        else:
            os.replace(p + ".tmp", p)
            print(f"wrote {p}")
        # share of rejected answers inside the minority region M: kept pair only, and all 3 pairs of the source labels
        rejected_in_M = np.array([train_M[pid][pr[0][1]] for pid, pr in zip(kept.prompt_id, kept.pairs)])
        rejected_in_M_all = np.array([train_M[pid][q[1]] for pid, pr in zip(label_table.prompt_id, label_table.pairs) for q in pr])
        summary["files"][f"matched_pairs_w{W}_seed{s}"] = dict(
            n_labels=int(len(kept)), n_pairs=int(kept.pairs.map(len).sum()),
            rejected_in_regretM_share=float(rejected_in_M.mean()), rejected_in_regretM_share_full_best4=float(rejected_in_M_all.mean()),
            source=os.path.relpath(src, labels.ROOT),
            draw=f"default_rng([{SEED_BASE}, {ARM_CODE}, {int(round(100 * W))}, {s}, {STREAM}]); pairs[floor(3u)]",
            file=os.path.relpath(p, labels.ROOT), sha256=labels.sha256(p))
    json.dump(summary, open(summary_path + ".tmp", "w"), indent=1)
    os.replace(summary_path + ".tmp", summary_path)


if __name__ == "__main__":
    main()
