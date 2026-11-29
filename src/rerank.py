"""Reranking with the learned reward. Analysis only: no training, no rater calls.

Per (run, question), with r_i = 0.1 * (lp_pol_i - lp_ref_i) on the 8 answers (data/scores/<run>.parquet):
  pick_is_minbest  1 if the answer in M with the largest r is the answer in M with the largest u_B, else 0
                   (exact ties in r for the maximum: the share of tied answers that are a u_B argmax)
  pick_uB          u_B of the answer in M with the largest r (mean over exact ties)
  top_is_majbest   1 if the answer with the largest r over all 8 is the answer with the largest u_A over all 8
                   (same tie rule)
Chance reference for pick_is_minbest: per question (number of u_B argmax answers in M) / |M|, mean over questions.
CIs: bootstrap.boot2 (two-level, seeds and questions), questions in sorted prompt_id order as in eval.py.

Usage: python src/rerank.py -> results/rerank.json, results/rerank.md.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import bootstrap  # noqa: E402
from eval import MAKE_METRICS, RESULTS, SCORES, ktau, run_name, score_inputs, yardstick_inputs  # noqa: E402
from prompts import require  # noqa: E402
from labels import YARDSTICK  # noqa: E402

BETA = 0.1
SEEDS = (0, 1, 2)
ARMS = ("compare_two_w0.75", "best_of_four_w0.75", "matched_pairs_w0.75", "long_only", "short_only")
NAMES = {"compare_two_w0.75": "compare-two", "best_of_four_w0.75": "best-of-four", "matched_pairs_w0.75": "matched pairs",
         "long_only": "long-answer raters only", "short_only": "short-answer raters only"}
DIFFS = ("best_of_four_w0.75", "matched_pairs_w0.75")
METRICS = ("pick_is_minbest", "pick_uB", "top_is_majbest")


def load_run(label, s):
    """Scores of one run on the 220 x 8 held-out answers, one row per (prompt_id, level)."""
    d = pd.read_parquet(os.path.join(SCORES, f"{run_name(label, s)}.parquet"))
    assert len(d) == 1760 and not d.duplicated(["prompt_id", "level"]).any(), label
    return d


def per_question(d, yardstick):
    """d: pool log-probabilities of one run; Y: yardstick. Returns a frame indexed by prompt_id."""
    merged = d.merge(yardstick, on=["prompt_id", "level"], how="inner", validate="one_to_one")
    assert len(merged) == len(d) == len(yardstick), (len(merged), len(d), len(yardstick))
    merged["r"] = BETA * (merged.lp_pol - merged.lp_ref)
    rows = {}
    for pid, g in merged.groupby("prompt_id"):
        assert len(g) == 8, pid
        in_M_rows = g[g.inM]
        reward_M, uB_M = in_M_rows.r.to_numpy(), in_M_rows.u_concise_norm.to_numpy()
        # boolean masks of the maxima, so exact ties are split evenly (module docstring)
        top_r = reward_M == reward_M.max()
        best_b = uB_M == uB_M.max()
        reward_all, uA_all = g.r.to_numpy(), g.u_thorough_norm.to_numpy()
        top_all = reward_all == reward_all.max()
        best_a = uA_all == uA_all.max()
        rows[pid] = dict(
            pick_is_minbest=float((top_r & best_b).sum() / top_r.sum()),
            pick_uB=float(uB_M[top_r].mean()),
            top_is_majbest=float((top_all & best_a).sum() / top_all.sum()),
            tau_reward=ktau(reward_M, uB_M),
            n_M=int(len(in_M_rows)), n_uB_best=int(best_b.sum()), n_uA_best=int(best_a.sum()),
            n_r_tied_M=int(top_r.sum()), n_r_tied_all=int(top_all.sum()))
    return pd.DataFrame.from_dict(rows, orient="index")


def main():
    """Compute the reranking metrics of every arm, check tau against eval_summary.json, write rerank.json/.md."""
    require((os.path.join(RESULTS, "eval_summary.json"), MAKE_METRICS), *yardstick_inputs(), *score_inputs())
    yardstick = pd.read_parquet(os.path.join(YARDSTICK, "yardstick.parquet"))
    yardstick = yardstick[["prompt_id", "level", "inM", "u_concise_norm", "u_thorough_norm", "group"]]
    pids = sorted(yardstick.prompt_id.unique())
    assert len(pids) == 220 and len(yardstick) == 1760
    added = sorted(yardstick[yardstick.group.isin(("rating_analysis", "length_calibration"))].prompt_id.unique())
    assert len(added) == 120
    added_idx = np.array([pids.index(p) for p in added])

    values = {}      # (label, metric) -> (3, 220)
    ties = {}
    for label in ARMS:
        per = [per_question(load_run(label, s), yardstick).reindex(pids) for s in SEEDS]
        for mname in METRICS + ("tau_reward",):
            values[(label, mname)] = np.array([p[mname].to_numpy(float) for p in per])
        ties[label] = dict(r_tied_in_M=int(sum((p.n_r_tied_M > 1).sum() for p in per)),
                           r_tied_all8=int(sum((p.n_r_tied_all > 1).sum() for p in per)))
    first_seed = per[0]
    chance_q = (first_seed.n_uB_best / first_seed.n_M).to_numpy(float)
    chance = float(chance_q.mean())
    chance_added = float(chance_q[added_idx].mean())
    M_sizes = {int(k): int(v) for k, v in first_seed.n_M.value_counts().sort_index().items()}
    uB_ties = int((first_seed.n_uB_best > 1).sum())
    uA_ties = int((first_seed.n_uA_best > 1).sum())

    # ---- check: within-M tau equals results/eval_summary.json to 1e-6
    stored = {e["label"]: e["est"] for e in json.load(open(os.path.join(RESULTS, "eval_summary.json")))["tau_reward"]}
    tau_check = {}
    for label in ARMS:
        mine = float(np.nanmean(values[(label, "tau_reward")], axis=1).mean())
        tau_check[label] = dict(recomputed=mine, stored=stored.get(label),
                             abs_diff=None if stored.get(label) is None else abs(mine - stored[label]))
    if not all(c["abs_diff"] is not None and c["abs_diff"] < 1e-6 for c in tau_check.values()):
        print(json.dumps(tau_check, indent=1))
        sys.exit("check failed: within-M tau does not match results/eval_summary.json; nothing written")

    # ---- statistics
    res = {}
    for mname in METRICS:
        for label in ARMS:
            res[f"{mname} | {label}"] = bootstrap.boot2([values[(label, mname)]])
        for a in DIFFS:
            res[f"{mname} | {a} - compare_two_w0.75"] = bootstrap.boot2([values[(a, mname)], values[("compare_two_w0.75", mname)]], [1, -1])

    out = dict(beta=BETA, n_questions=220, seeds=list(SEEDS),
               chance_pick_is_minbest=chance, chance_added_120=chance_added, M_sizes=M_sizes,
               questions_with_tied_uB_max_in_M=uB_ties, questions_with_tied_uA_max=uA_ties,
               exact_r_ties_run_questions=ties, results=res, check_tau=tau_check)
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "rerank.json"), "w") as f:
        json.dump(out, f, indent=1)

    # ---- markdown
    lines = ["# Reranking with the learned reward", "",
         "Generated by `src/rerank.py`; numbers in `results/rerank.json`. "
         "No training, no rater calls.", "",
         "## Methods", "",
         "Learned reward of pool answer i for a run: r_i = 0.1 × (log π(i) − log π_ref(i)), no prompt, the quantity used "
         "for within-M τ in `results/eval_summary.json`. M, u_B (short-answer group) and u_A (long-answer group) from "
         "`data/yardstick/yardstick.parquet` (`inM`, `u_concise_norm`, `u_thorough_norm`). The 220 held-out questions, "
         "8 answers each, 3 training seeds per arm, end of training.", "",
         "- **Pick is the short-answer group's best:** 1 if the answer in M with the largest r is the answer in M with the "
         "largest u_B, else 0. Exact ties in r for the maximum: the share of tied answers that are the u_B best.",
         "- **u_B of the pick:** u_B of the answer in M with the largest r.",
         "- **Top answer is the long-answer group's best:** 1 if the answer with the largest r over all 8 is the answer "
         "with the largest u_A over all 8 (same tie rule).",
         f"- **Chance reference** for the first quantity: per question, the number of answers in M tied for the largest u_B "
         f"divided by |M| (1/|M| when that answer is unique), mean over questions = {chance:.3f}.", "",
         "Value: mean over seeds of the per-seed mean over questions. 95% CI: two-level percentile bootstrap over seeds and "
         "questions (`src/bootstrap.py`, 10,000 resamples, default_rng(0)), questions in sorted order as in `src/eval.py`; "
         "differences use the same seed and question draws for both arms.", "",
         "## Table", "",
         "| quantity | value | 95% CI | n questions (any run / every run) |", "|---|---|---|---|"]
    titles = {"pick_is_minbest": "Pick within M is the short-answer group's best answer (share of questions)",
              "pick_uB": "u_B of the pick within M",
              "top_is_majbest": "Top answer over all 8 is the long-answer group's best answer (share of questions)"}
    for mname in METRICS:
        lines.append(f"| **{titles[mname]}** | | | |")
        for label in ARMS:
            b = res[f"{mname} | {label}"]
            lines.append(f"| {NAMES[label]} | {b['est']:.3f} | [{b['lo']:.3f}, {b['hi']:.3f}] | {b['n_questions']} / {b['n_questions_all']} |")
        for a in DIFFS:
            b = res[f"{mname} | {a} - compare_two_w0.75"]
            lines.append(f"| {NAMES[a]} − compare-two | {b['est']:+.3f} | [{b['lo']:+.3f}, {b['hi']:+.3f}] | {b['n_questions']} / {b['n_questions_all']} |")
        if mname == "pick_is_minbest":
            lines.append(f"| chance (tied u_B best answers / \\|M\\|, mean over questions) | {chance:.3f} | – | 220 |")
    lines += ["", "## Checks", "",
          "- Within-M τ recomputed from the same r and M against `results/eval_summary.json`: largest absolute difference "
          f"{max(c['abs_diff'] for c in tau_check.values()):.2e} over " + ", ".join(ARMS) + " (limit 1e-6): passed.",
          "- |M| per question: " + ", ".join(f"{k} on {v}" for k, v in M_sizes.items()) + ".",
          f"- Questions with a tie for the largest u_B inside M: {uB_ties}; with a tie for the largest u_A over all 8: {uA_ties}.",
          "- (run, question) cells with an exact tie in r for the maximum, inside M / over all 8: "
          + "; ".join(f"{NAMES[k]} {v['r_tied_in_M']} / {v['r_tied_all8']}" for k, v in ties.items()) + "."]
    with open(os.path.join(RESULTS, "rerank.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
