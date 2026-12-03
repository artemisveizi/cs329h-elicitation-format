"""Learned-reward evaluation of the trained models on the 220 held-out questions.

The learned reward of answer i under a run is r_i = beta * (log pi(i) - log pi_ref(i)), beta = 0.1, summed over the
answer tokens and the end-of-turn token, with the prompt alone in context (no system message). pi_ref = the base
model Qwen/Qwen3-8B; pi = the run's final checkpoint.

Per question, against the yardstick (data/yardstick/): tau_reward = Kendall tau_b over the answers in M between r and
u_B; tau_len = the same against minus log length; accuracy = share of the 28 answer pairs (pairs where the crowd is
not indifferent) on which r orders the pair as the crowd preference w * P_thorough + (1 - w) * P_concise does
(w = 0.6 for the 0.6 runs, else 0.75).

Stages:
  score     Tinker: log pi_ref of the 220 x 8 answers -> data/scores/base.parquet; for every run, log pi under its
            final checkpoint -> data/scores/<run>.parquet (lp_pol, lp_ref). Skips files that exist.
  metrics   local -> results/eval_per_question.parquet (one row per run label, seed, question) and
            results/eval_summary.json (mean over seeds of the per-run mean over questions, with the two-level
            bootstrap of bootstrap.py, for every label and for best_of_four - compare_two, matched_pairs - compare_two).
"""
from __future__ import annotations

import asyncio
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bootstrap  # noqa: E402
import labels  # noqa: E402
from prompts import ANSWERS, DATA, ROOT, STORED, load_answers, require  # noqa: E402

SCORES = os.path.join(DATA, "scores")
RESULTS = os.path.join(ROOT, "results")
BETA = 0.1
CONC = int(os.environ.get("B5_CONC", 32))
SEEDS = (0, 1, 2)
# run label -> (arm, w); the label of a single-group arm is the arm alone
RUN_LABELS = {"compare_two_w0.75": ("compare_two", 0.75), "best_of_four_w0.75": ("best_of_four", 0.75),
              "matched_pairs_w0.75": ("matched_pairs", 0.75), "compare_two_w0.6": ("compare_two", 0.6),
              "best_of_four_w0.6": ("best_of_four", 0.6), "long_only": ("long_only", 1.0),
              "short_only": ("short_only", 0.0)}
MAKE_METRICS = "run `python src/eval.py metrics`"
DIFFS = (("best_of_four_w0.75", "compare_two_w0.75"), ("matched_pairs_w0.75", "compare_two_w0.75"))


def run_name(label, seed):
    """Run directory name of a run label and seed, e.g. (`long_only`, 0) -> `long_only_w1.0_seed0`."""
    arm, w = RUN_LABELS[label]
    return f"{arm}_w{float(w)}_seed{int(seed)}"


def accuracy_w(label):
    """Long-answer share w of the crowd preference that pairwise accuracy is measured against."""
    return 0.6 if RUN_LABELS[label][1] == 0.6 else 0.75


# ------------------------------------------------------------------------------------------------
# Yardstick and per-question metrics
# ------------------------------------------------------------------------------------------------
def load_yardstick():
    """Yardstick per held-out question: arrays over the 8 levels (log length, both personas' utilities, M)."""
    yardstick = pd.read_parquet(os.path.join(labels.YARDSTICK, "yardstick.parquet"))
    out = {}
    for pid, g in yardstick.groupby("prompt_id", sort=True):
        g = g.sort_values("level")
        out[pid] = dict(log_len=g.log_len.to_numpy(float), uB=g.u_concise_bt.to_numpy(float),
                        uA=g.u_thorough_bt.to_numpy(float), uBn=g.u_concise_norm.to_numpy(float),
                        uAn=g.u_thorough_norm.to_numpy(float), M=g.inM.to_numpy(bool), Mx=g.inM_axis.to_numpy(bool),
                        x=g.x.to_numpy(float))
    return out


def ktau(a, b):
    """Kendall tau-b with values rounded to 8 decimals (near-equal values count as ties); nan if undefined."""
    from scipy.stats import kendalltau
    if len(a) < 2:
        return np.nan
    t = kendalltau(np.round(np.asarray(a, float), 8), np.round(np.asarray(b, float), 8)).statistic
    return float(t) if np.isfinite(t) else np.nan


def reward_metrics(yardstick, scores, w, yardstick_pairs):
    """scores: DataFrame prompt_id, level, lp_pol, lp_ref. yardstick_pairs: the yardstick's pairwise table."""
    rows = []
    for pid, g in scores.groupby("prompt_id"):
        question = yardstick[pid]
        g = g.sort_values("level")
        reward = BETA * (g.lp_pol.to_numpy() - g.lp_ref.to_numpy())
        M = question["M"]
        pairs = yardstick_pairs[yardstick_pairs.prompt_id == pid]
        crowd_prob = w * pairs.P_thorough.to_numpy() + (1 - w) * pairs.P_concise.to_numpy()
        i, j = pairs.i.to_numpy(), pairs.j.to_numpy()
        # each unordered pair once; pairs where the crowd is indifferent have no correct order
        keep = (i < j) & ~np.isclose(crowd_prob, 0.5)
        acc = float(np.mean(np.sign(reward[i[keep]] - reward[j[keep]]) == np.sign(crowd_prob[keep] - 0.5))) if keep.any() else np.nan
        rows.append(dict(prompt_id=pid,
                         tau_reward=ktau(reward[M], question["uB"][M]) if M.sum() >= 2 else np.nan,
                         tau_len=ktau(reward[M], -question["log_len"][M]) if M.sum() >= 2 else np.nan, accuracy=acc))
    return pd.DataFrame(rows)


def metrics():
    """Stage `metrics`: per-question metrics of every run and the bootstrap summary of tau_reward (module docstring)."""
    require(*yardstick_inputs(), *score_inputs())
    yardstick = load_yardstick()
    yardstick_pairs = pd.read_parquet(os.path.join(labels.YARDSTICK, "yardstick_pairs.parquet"))
    group = pd.read_parquet(os.path.join(labels.YARDSTICK, "yardstick.parquet")).drop_duplicates("prompt_id") \
        .set_index("prompt_id").group.to_dict()
    rows = []
    for label in RUN_LABELS:
        for s in SEEDS:
            scores = pd.read_parquet(os.path.join(SCORES, f"{run_name(label, s)}.parquet"))
            rows.append(reward_metrics(yardstick, scores, accuracy_w(label), yardstick_pairs).assign(label=label, seed=s))
    per_question = pd.concat(rows, ignore_index=True)
    per_question["group"] = per_question.prompt_id.map(group)
    per_question = per_question[["label", "seed", "prompt_id", "group", "tau_reward", "tau_len", "accuracy"]]
    pids = sorted(yardstick)

    def tau_matrix(label, col="tau_reward"):
        d = per_question[per_question.label == label]
        return np.array([d[d.seed == s].set_index("prompt_id")[col].reindex(pids).to_numpy(float) for s in SEEDS])
    items = [dict(label=label, **bootstrap.boot2([tau_matrix(label)])) for label in RUN_LABELS]
    items += [dict(label=f"{a} − {b}", **bootstrap.boot2([tau_matrix(a), tau_matrix(b)], [1, -1])) for a, b in DIFFS]
    len_items = [dict(label=label, **bootstrap.boot2([tau_matrix(label, "tau_len")])) for label in RUN_LABELS]
    len_items += [dict(label=f"{a} − {b}", **bootstrap.boot2([tau_matrix(a, "tau_len"), tau_matrix(b, "tau_len")], [1, -1])) for a, b in DIFFS]
    os.makedirs(RESULTS, exist_ok=True)
    per_question.to_parquet(os.path.join(RESULTS, "eval_per_question.parquet"))
    with open(os.path.join(RESULTS, "eval_summary.json"), "w") as f:
        json.dump(dict(n_questions=len(pids), tau_reward=items, tau_len=len_items), f, indent=1, default=float)
    for it in items:
        print(f"{it['label']:45s} {it['est']:+.3f} [{it['lo']:+.3f}, {it['hi']:+.3f}]")


# ------------------------------------------------------------------------------------------------
# Scoring on Tinker
# ------------------------------------------------------------------------------------------------
async def _score_pool(tinker, seq, clients, pool):
    """Summed completion log-probs of every answer in pool under each sampling client, CONC requests at a time."""
    sem = asyncio.Semaphore(CONC)

    async def one(r):
        async with sem:
            p = seq.prompt_ids(r.prompt)
            c = seq.completion_ids(r.response)
            full = tinker.ModelInput.from_ints(p + c)
            lps = await asyncio.gather(*[cl.compute_logprobs_async(full) for cl in clients])
            return [float(np.sum(lp[len(p):])) for lp in lps]       # completion tokens only
    return await asyncio.gather(*[one(r) for r in pool.itertuples()])


def yardstick_inputs():
    """The yardstick files, for `require`."""
    return [(os.path.join(labels.YARDSTICK, f), labels.MAKE_LABELS) for f in ("yardstick.parquet", "yardstick_pairs.parquet")]


def score_inputs():
    """The stored score files of every run, for `require`."""
    return [(os.path.join(SCORES, f"{run_name(label, s)}.parquet"), STORED) for label in RUN_LABELS for s in SEEDS]


def final_checkpoint(run):
    """Tinker sampler path of a run's checkpoint at its last training step."""
    rd = os.path.join(DATA, "runs", run)
    total = json.load(open(os.path.join(rd, "config.json")))["total_steps"]
    ck = {json.loads(x)["step"]: json.loads(x) for x in open(os.path.join(rd, "checkpoints.jsonl"))}
    return ck[total]["sampler_path"]


def score():
    """Stage `score` (Tinker): log-probs of the 220 x 8 held-out answers under the base model and every run."""
    require((ANSWERS, STORED), *[(os.path.join(DATA, "runs", run_name(label, s), f), "written by `src/train_dpo.py train`")
                                  for label in RUN_LABELS for s in SEEDS for f in ("config.json", "checkpoints.jsonl")])
    import tinker
    import train_dpo
    service = tinker.ServiceClient()
    seq = train_dpo.Seq()
    pool = load_answers(labels.HELDOUT_GROUPS).sort_values(["prompt_id", "level"]).reset_index(drop=True)
    os.makedirs(SCORES, exist_ok=True)
    base_path = os.path.join(SCORES, "base.parquet")
    if not os.path.exists(base_path):
        logprobs = asyncio.run(_score_pool(tinker, seq, [train_dpo.ref_client(service)], pool))
        pool[["prompt_id", "level"]].assign(lp_ref=[x[0] for x in logprobs]).to_parquet(base_path)
    base = pd.read_parquet(base_path)
    for label in RUN_LABELS:
        for s in SEEDS:
            run = run_name(label, s)
            path = os.path.join(SCORES, f"{run}.parquet")
            if os.path.exists(path):
                continue
            policy = service.create_sampling_client(model_path=final_checkpoint(run))
            logprobs = asyncio.run(_score_pool(tinker, seq, [policy], pool))
            base.assign(lp_pol=[x[0] for x in logprobs])[["prompt_id", "level", "lp_pol", "lp_ref"]].to_parquet(path)
            print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "score":
        score()
    elif stage == "metrics":
        metrics()
    else:
        raise SystemExit("usage: python src/eval.py score|metrics")
