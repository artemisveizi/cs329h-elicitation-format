"""Rating data by menu size: within-M Kendall tau of the reward fitted to the rater's choices, for menus of
k = 2, 3, 4 and 8 answers, on the 220 held-out questions (groups eval, rating_analysis and length_calibration).

Rater scores: data/ratings/<persona>.parquet, the three held-out groups (fmt pair and best4 for k = 2 and 4; best3
and best8 for k = 3 and 8).

Definitions (choice_model): u_A, u_B = each persona's pairwise BT fit to its own order-averaged,
estimator-(a)-debiased pairwise choices; M = regret_mode(u_A, u_B); within-M tau = ktau(reward[M], u_B[M]). Per
question, for each k and w:
  measured        BT fit to the mixture w * thorough + (1 - w) * concise of the rater's size-k choices on the menus shown
                  (k = 2: bt_pairwise; k >= 3: chosen beats every other answer shown, win_subsets + fit_wins)
  pred_shown      the same with each persona choosing by a softmax of its own u (iia_pooled) on the menus shown
  pred_all        the same on all C(8, k) menus of that size
  concise, thorough   the BT fit of that persona's own size-k choices
Tables: estimator (a), slot effects estimated per persona, group and menu size (k = 2 and 4 with
choice_model.condition_tables, k = 3 and 8 with tables_k); choice probabilities averaged over a menu's orderings.
Summary: mean over the 220 questions with the choice_model.boot percentile bootstrap (2,000 resamples, seed 0);
differences between consecutive sizes paired by question.

Usage: python src/menu_size.py -> results/menu_size.json, results/menu_size_per_question.parquet
"""
from __future__ import annotations

import json
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import choice_model  # noqa: E402
from prompts import DATA, ROOT, STORED, require  # noqa: E402

RATINGS = os.path.join(DATA, "ratings")
RESULTS = os.path.join(ROOT, "results")
GROUPS = ("eval", "rating_analysis", "length_calibration")    # the 220 held-out questions
PA, PB = choice_model.PA, choice_model.PB                    # thorough (weight w), concise
PERSONAS = (PB, PA)
KS = (2, 3, 4, 8)
WS = (0.75, 0.6)
FMT = {3: "best3", 4: "best4", 8: "best8"}
N_BOOT = 2000
COLS = [("measured", "measured"), ("pred_shown", "predicted, menus shown"), ("pred_all", "predicted, all menus"),
        ("concise", "concise alone"), ("thorough", "thorough alone")]


# ------------------------------------------------------------------------------------------------
# Tables
# ------------------------------------------------------------------------------------------------
def slot_effects_k(df):
    """Estimator (a): mean over the units of the centred, renormalised letter log-probs (one value per slot)."""
    unit_lp = np.stack([choice_model._unit_lp(np.asarray(v, float), None) for v in df.logp_letters])
    return (unit_lp - unit_lp.mean(1, keepdims=True)).mean(0)


def tables_k(df, k, pids):
    """Menus of size k (one fmt): per question S (n, k) sorted menus, p (n, k) ordering-averaged debiased choice probs
    aligned with S, cons (n,) share of orderings whose top letter is the menu's modal answer. Same construction as
    the best-of-4 part of choice_model.condition_tables with debias 'a'."""
    b = slot_effects_k(df)
    out = {}
    for pid, g in df.groupby("prompt_id", sort=True):
        pid = str(pid)
        if pid not in pids:
            continue
        sub = {}
        for o, v in zip(g.order, g.logp_letters):
            o = tuple(int(t) for t in o)
            assert len(o) == k
            sub.setdefault(tuple(sorted(o)), {})[o] = np.exp(choice_model._unit_lp(np.asarray(v, float) - b, None))
        S, p, cons = [], [], []
        for s in sorted(sub):
            acc, tops = np.zeros(k), []
            for o, q in sub[s].items():
                acc[[s.index(c) for c in o]] += q
                tops.append(o[int(np.argmax(q))])
            S.append(s)
            p.append(acc / len(sub[s]))
            cons.append(np.max(np.unique(tops, return_counts=True)[1]) / len(tops))
        out[pid] = dict(S=np.array(S, int), p=np.array(p), cons=np.array(cons))
    return out, b


def load_tables(pids=None):
    """tables[persona][k][pid]: k = 2 -> dict(P), k >= 3 -> dict(S, p, cons), for the questions of every held-out
    group; slot effects per (group, persona, k), valid_mass per (persona, fmt), and the group of every question.
    Each group's tables use that group's own slot effects, estimated over its units in stored order."""
    tables = {c: {k: {} for k in KS} for c in PERSONAS}
    slots, valid_mass, group_of = {}, {}, {}
    for c in PERSONAS:
        ratings = pd.read_parquet(os.path.join(RATINGS, f"{c}.parquet"))
        for g in GROUPS:
            rated = ratings[ratings.group == g]
            pair_best4 = rated[rated.fmt.isin(["best4", "pair"])]
            # questions of the group rated at every menu size
            ids = set.intersection(*[set(rated[rated.fmt == f].prompt_id) for f in ("pair", "best3", "best4", "best8")])
            if pids is not None:
                ids &= set(pids)
            tab, b_slot, b_pair = choice_model.condition_tables(pair_best4, "a", ids)
            tables[c][2].update({p: dict(P=t["P"]) for p, t in tab.items()})
            tables[c][4].update({p: dict(S=t["S"], p=t["p"], cons=t["cons_b4"]) for p, t in tab.items()})
            slots[(g, c, 2)], slots[(g, c, 4)] = b_pair.tolist(), b_slot.tolist()
            for k in (3, 8):
                tab_k, b = tables_k(rated[rated.fmt == FMT[k]], k, ids)
                tables[c][k].update(tab_k)
                slots[(g, c, k)] = b.tolist()
            for f in ("pair", "best4", "best3", "best8"):
                d = rated[rated.fmt == f]
                valid_mass.setdefault((c, f), []).append(d[d.prompt_id.isin(ids)].valid_mass.to_numpy(float))
            group_of.update({str(p): g for p in ids})
    valid_mass = {key: np.concatenate(v) for key, v in valid_mass.items()}
    return tables, slots, valid_mass, group_of


# ------------------------------------------------------------------------------------------------
# Per question
# ------------------------------------------------------------------------------------------------
def all_menus(k):
    """All C(8, k) menus of size k, as sorted level tuples (n, k)."""
    return np.array(list(combinations(range(choice_model.M_CAND), k)), int)


def question_rows(tables, pid, w):
    """One row per menu size k for question pid and long-answer share w: within-M tau of each fitted reward."""
    rA, rB = choice_model.bt_pairwise(tables[PA][2][pid]["P"]), choice_model.bt_pairwise(tables[PB][2][pid]["P"])
    M = choice_model.regret_mode(rA, rB)
    within_M_tau = lambda v: choice_model.ktau(v[M], rB[M]) if M.sum() >= 2 else np.nan  # noqa: E731
    rows = []
    for k in KS:
        d = dict(prompt_id=pid, w=w, k=k, nM=int(M.sum()))
        if k == 2:
            # pairs: every pair is shown, so the shown-menus and all-menus predictions coincide
            pairwise_mix = w * tables[PA][2][pid]["P"] + (1 - w) * tables[PB][2][pid]["P"]
            r_pred = choice_model.bt_pairwise(w * choice_model.iia_pairs(rA) + (1 - w) * choice_model.iia_pairs(rB))
            d.update(measured=within_M_tau(choice_model.bt_pairwise(pairwise_mix)), pred_shown=within_M_tau(r_pred), pred_all=within_M_tau(r_pred),
                     concise=within_M_tau(rB), thorough=within_M_tau(rA))
        else:
            S = tables[PB][k][pid]["S"]
            assert np.array_equal(S, tables[PA][k][pid]["S"]), f"{pid} k={k}: menus differ between personas"
            mix = w * tables[PA][k][pid]["p"] + (1 - w) * tables[PB][k][pid]["p"]
            d.update(measured=within_M_tau(choice_model.bt_best4(S, mix)),
                     pred_shown=within_M_tau(choice_model.iia_pooled(rA, rB, S, w)[0]),
                     pred_all=within_M_tau(choice_model.iia_pooled(rA, rB, all_menus(k), w)[0]),
                     concise=within_M_tau(choice_model.bt_best4(S, tables[PB][k][pid]["p"])), thorough=within_M_tau(choice_model.bt_best4(S, tables[PA][k][pid]["p"])))
        rows.append(d)
    return rows


def identity_k8(tables, pids, ws=WS):
    """Lemma 1b: the BT fit of a full-menu choice equals log of the choice shares up to a constant. Shares as entered
    into the fit (clipped at choice_model.CLIP and renormalised, as in win_subsets). Largest |difference| after removing the
    mean, over questions and w."""
    worst = 0.0
    for pid in pids:
        S = tables[PB][8][pid]["S"]
        for w in ws:
            mix = w * tables[PA][8][pid]["p"] + (1 - w) * tables[PB][8][pid]["p"]
            r = choice_model.bt_best4(S, mix)
            mix_clipped = np.clip(mix[0], choice_model.CLIP, None)
            mix_clipped = mix_clipped / mix_clipped.sum()
            log_mix = np.zeros(choice_model.M_CAND)
            log_mix[S[0]] = np.log(mix_clipped)
            d = r - log_mix
            worst = max(worst, float(np.abs(d - d.mean()).max()))
    return worst


def k8_thorough_floor(tables, pids):
    """Full menu, thorough persona, answers in M: questions where all / at least one choice probability is at the
    fitting floor (<= choice_model.CLIP), and where at least one pair / all of M have tied fitted rewards (choice_model.TIE decimals)."""
    c = dict(all_at_floor=0, any_at_floor=0, any_tied_pair=0, all_tied=0)
    for pid in pids:
        M = choice_model.regret_mode(choice_model.bt_pairwise(tables[PA][2][pid]["P"]), choice_model.bt_pairwise(tables[PB][2][pid]["P"]))
        S = tables[PA][8][pid]["S"]
        p = np.zeros(choice_model.M_CAND)
        p[S[0]] = tables[PA][8][pid]["p"][0]
        at_floor = p[M] <= choice_model.CLIP
        n_distinct = len(np.unique(np.round(choice_model.bt_best4(S, tables[PA][8][pid]["p"])[M], choice_model.TIE)))
        c["all_at_floor"] += int(at_floor.all())
        c["any_at_floor"] += int(at_floor.any())
        c["any_tied_pair"] += int(n_distinct < M.sum())
        c["all_tied"] += int(n_distinct == 1)
    return c


# ------------------------------------------------------------------------------------------------
# Summary
# ------------------------------------------------------------------------------------------------
def summarize(per_q):
    """Bootstrap mean over questions of every column, per w and k, and of the differences between consecutive k."""
    out = {}
    for w in WS:
        per_q_w = per_q[per_q.w == w]
        rows = {}
        for k in KS:
            per_q_k = per_q_w[per_q_w.k == k].set_index("prompt_id")
            rows[k] = {c: choice_model.boot(per_q_k[c].to_numpy(float), n_boot=N_BOOT) for c, _ in COLS}
        diffs = {}
        for a, b in ((3, 2), (4, 3), (8, 4)):
            larger, smaller = per_q_w[per_q_w.k == a].set_index("prompt_id"), per_q_w[per_q_w.k == b].set_index("prompt_id")
            diffs[f"{a}-{b}"] = {c: choice_model.boot((larger[c] - smaller[c].reindex(larger.index)).to_numpy(float), n_boot=N_BOOT)
                                 for c in ("measured", "pred_shown", "pred_all")}
        out[f"w={w}"] = dict(rows={str(k): v for k, v in rows.items()}, diffs=diffs)
    return out


def per_question(tables, pids):
    """Rows of question_rows for every question and w."""
    return pd.DataFrame([r for w in WS for pid in sorted(pids) for r in question_rows(tables, pid, w)])


# ------------------------------------------------------------------------------------------------
# Stage
# ------------------------------------------------------------------------------------------------
def stage_run():
    """Compute the per-question table and summary and write results/menu_size*.json/.parquet."""
    require(*[(os.path.join(RATINGS, f"{c}.parquet"), STORED) for c in PERSONAS])
    tables, slots, vm, group_of = load_tables()
    # questions rated at every menu size by both personas
    pids = sorted(set.intersection(*[set(tables[c][k]) for c in PERSONAS for k in KS]))
    per_q = per_question(tables, pids)
    per_q.insert(1, "group", per_q.prompt_id.map(group_of))
    summary = summarize(per_q)
    ident = identity_k8(tables, pids)
    floor8 = k8_thorough_floor(tables, pids)
    n_M = per_q[(per_q.w == 0.75) & (per_q.k == 2)].set_index("prompt_id").nM
    nM_lt = {str(k): int((n_M < k).sum()) for k in (3, 4, 8)}
    n_by_group = per_q.drop_duplicates("prompt_id").group.value_counts()
    res = dict(groups=list(GROUPS), n_questions=len(pids), n_questions_by_group={g: int(n_by_group.get(g, 0)) for g in GROUPS},
               summary=summary, identity_k8_max_abs_diff=ident,
               k8_thorough_floor=floor8,
               nM_hist={int(a): int(b) for a, b in n_M.value_counts().sort_index().items()}, n_questions_nM_lt_k=nM_lt,
               slot_effects={f"{g}/{c}/k={k}": v for (g, c, k), v in slots.items()},
               valid_mass={f"{c}/{f}": dict(median=float(np.median(v)), min=float(v.min())) for (c, f), v in vm.items()},
               settings=dict(estimator="a", yardstick="u_B = concise pairwise BT; M = regret under the pairwise fits", n_boot=N_BOOT, boot_seed=0, clip=choice_model.CLIP, ws=list(WS), ks=list(KS)))
    os.makedirs(RESULTS, exist_ok=True)
    per_q.to_parquet(os.path.join(RESULTS, "menu_size_per_question.parquet"))
    json.dump(res, open(os.path.join(RESULTS, "menu_size.json"), "w"), indent=1, default=float)
    print(json.dumps(dict(identity_k8_max_abs_diff=ident, nM_lt_k=nM_lt), indent=1))
    return res


if __name__ == "__main__":
    stage_run()
