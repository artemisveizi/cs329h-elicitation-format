"""Rating-data analysis primitives: position debiasing of the rater's letter log-probabilities, choice tables per
persona, Bradley-Terry fits to pairwise and best-of-k choices, the two-persona choice model, the regret region M and
within-M Kendall tau.

Preprocessing (per persona and group of prompts): unit log-probs renormalised over the shown letters; estimator (a): slot effect
b_k = mean over the persona's units of the centred letter log-probs (best-of-4 slots 0-3; pairs: (lp_0 - lp_1)/2 for
slot 0, negated for slot 1), subtracted, renormalised. Choice probabilities are averaged over the distinct orderings of
each (prompt, subset); P(i > j) over both orders of each pair.

Persona roles: A = thorough (weight w, majority), B = concise (weight 1 - w, minority).
"""
from __future__ import annotations

import os
import sys

import numpy as np
from scipy.special import expit, logsumexp
from scipy.stats import kendalltau

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bt_fit import fit_wins as _fit_wins  # noqa: E402

PA, PB = "thorough", "concise"


# Yardstick: u_B = concise pairwise BT fit, u_A = thorough pairwise BT fit, M = regret under these fits.
FLOOR = float(np.log(1e-3))
CLIP = 1e-6
M_CAND = 8                                         # answers per prompt
TIE = 8                                     # decimals: |dr| < 1e-8 counted as a tie


def fit_wins(Win):
    """bt_fit.fit_wins with ridge 0: every win matrix here is strictly positive
    on every co-occurring pair after clipping, so the plain MLE exists."""
    return _fit_wins(Win, ridge=0.0)


# ------------------------------------------------------------------------------------------------
# Preprocessing
# ------------------------------------------------------------------------------------------------
def _norm(v):
    """Renormalise log-probabilities over the last axis."""
    return v - logsumexp(v, axis=-1, keepdims=True)


def _unit_lp(v, floor):
    """Letter log-probs of one unit renormalised over the shown letters; with `floor`, floored there and renormalised."""
    v = _norm(v)
    return _norm(np.maximum(v, floor)) if floor is not None else v


def slot_effects(df, floor):
    """Estimator (a) position effects of one persona over the units in df: the mean centred log-prob of each
    best-of-4 slot (4,) and of each pair slot (2,)."""
    best4_lp = np.stack([_unit_lp(np.asarray(v, float), floor) for f, v in zip(df.fmt, df.logp_letters) if f == "best4"])
    pair_lp = np.stack([_unit_lp(np.asarray(v, float), floor) for f, v in zip(df.fmt, df.logp_letters) if f == "pair"])
    b_slot = (best4_lp - best4_lp.mean(1, keepdims=True)).mean(0)
    half_pair_effect = float(((pair_lp[:, 0] - pair_lp[:, 1]) / 2).mean())
    return b_slot, np.array([half_pair_effect, -half_pair_effect])


def condition_tables(df, debias, pids):
    """debias in {'none', 'a', 'b'}. Returns (tables, b_slot, b_pair, unit_stats); tables[pid] = dict(S (n,4) sorted
    subsets, p (n,4) ordering-averaged choice probs aligned with S, P 8x8 order-averaged pairwise matrix,
    cons_b4 (n,) share of orderings whose top letter is the subset's modal candidate, cons_pair)."""
    floor = FLOOR if debias == "b" else None
    if debias == "none":
        b_slot, b_pair = np.zeros(4), np.zeros(2)
    else:
        b_slot, b_pair = slot_effects(df, floor)
    tabs = {}
    for pid, g in df.groupby("prompt_id", sort=True):
        pid = str(pid)
        if pid not in pids:
            continue
        sub, pairs = {}, {}
        for f, o, v in zip(g.fmt, g.order, g.logp_letters):
            o = tuple(int(t) for t in o)
            v = np.asarray(v, float)
            if f == "best4":
                q = np.exp(_unit_lp(v - b_slot, floor))
                sub.setdefault(tuple(sorted(o)), {})[o] = q        # distinct orderings only
            else:
                q = np.exp(_unit_lp(v - b_pair, floor))
                pairs.setdefault(tuple(sorted(o)), {})[o] = q
        S, p, cons = [], [], []
        for s in sorted(sub):
            acc = np.zeros(4)
            tops = []
            for o, q in sub[s].items():
                pos = [s.index(c) for c in o]
                acc[pos] += q
                tops.append(o[int(np.argmax(q))])
            S.append(s)
            p.append(acc / len(sub[s]))
            cons.append(np.max(np.unique(tops, return_counts=True)[1]) / len(tops))
        P, cnt = np.zeros((M_CAND, M_CAND)), np.zeros((M_CAND, M_CAND))
        cons_pair = []
        for s, d in pairs.items():
            tops = []
            for (i, j), q in d.items():
                P[i, j] += q[0]
                P[j, i] += q[1]
                cnt[i, j] += 1
                cnt[j, i] += 1
                tops.append((i, j)[int(np.argmax(q))])
            cons_pair.append(np.max(np.unique(tops, return_counts=True)[1]) / len(tops))
        P = np.divide(P, cnt, out=np.zeros_like(P), where=cnt > 0)
        tabs[pid] = dict(S=np.array(S, int), p=np.array(p), P=P, npairs=int((cnt > 0).sum() // 2),
                         cons_b4=np.array(cons), cons_pair=np.array(cons_pair))
    return tabs, b_slot, b_pair


# ------------------------------------------------------------------------------------------------
# Rewards
# ------------------------------------------------------------------------------------------------
def win_subsets(S, p, m=M_CAND, clip=CLIP):
    """Pair-expanded win matrix of best-of-k choices on the given subsets: chosen > each of the other k-1, weight =
    choice prob; normalised by the number of subsets. clip: floor on choice probs (then renormalised); None = no clipping."""
    S = np.asarray(S, int)
    p = np.asarray(p, float)
    if clip is not None:
        p = np.clip(p, clip, None)
        p = p / p.sum(1, keepdims=True)
    k = S.shape[1]
    # every ordered (chosen slot a, other slot b) of a subset adds p[a] to Win[S[a], S[b]]
    aa = np.array([a for a in range(k) for b in range(k) if a != b])
    bb = np.array([b for a in range(k) for b in range(k) if a != b])
    wins = np.zeros((m, m))
    np.add.at(wins, (S[:, aa].ravel(), S[:, bb].ravel()), p[:, aa].ravel())
    return wins / len(S)


def bt_best4(S, p, clip=CLIP):
    """Bradley-Terry reward (m,) fitted to best-of-k choice probabilities p on the subsets S."""
    return fit_wins(win_subsets(S, p, clip=clip))


def bt_pairwise(P, clip=CLIP):
    """Bradley-Terry reward (m,) fitted to a pairwise choice matrix P[i, j] = P(i beats j)."""
    P = np.asarray(P, float)
    wins = np.clip(P, clip, 1 - clip) if clip is not None else P.copy()
    np.fill_diagonal(wins, 0.0)
    return fit_wins(wins)


def iia_subset_probs(r, S):
    """Choice probabilities on each subset of S under utilities r (multinomial logit), aligned with S."""
    subset_utils = np.asarray(r, float)[np.asarray(S, int)]
    return np.exp(subset_utils - logsumexp(subset_utils, axis=1, keepdims=True))


def iia_pairs(r):
    """Pairwise matrix P[i, j] = sigma(r_i - r_j) under utilities r, zero diagonal."""
    r = np.asarray(r, float)
    P = expit(r[:, None] - r[None, :])
    np.fill_diagonal(P, 0.0)
    return P


def iia_pooled(rA, rB, S, w, clip=CLIP):
    """(a): exact population choice probs of two IIA personas with logit utilities rA (weight w), rB on the
    subsets S and on all pairs; returns (r_best4, r_pairwise)."""
    q = w * iia_subset_probs(rA, S) + (1 - w) * iia_subset_probs(rB, S)
    P = w * iia_pairs(rA) + (1 - w) * iia_pairs(rB)
    return bt_best4(S, q, clip=clip), bt_pairwise(P, clip=clip)


def ktau(a, b):
    """Kendall tau-b, |difference| < 1e-8 counted as a tie in both arguments; nan if < 2 items or undefined."""
    if len(a) < 2:
        return np.nan
    with np.errstate(all="ignore"):
        t = kendalltau(np.round(np.asarray(a, float), TIE), np.round(np.asarray(b, float), TIE)).statistic
    return float(t) if np.isfinite(t) else np.nan


def minmax(u):
    """Rescale u to [0, 1]; all zeros if u is constant."""
    u = np.asarray(u, float)
    return (u - u.min()) / np.ptp(u) if np.ptp(u) > 0 else np.zeros_like(u)


def regret_mode(uA, uB):
    """M = {i : Delta_B(i) < Delta_A(i)}, regrets on min-max normalised utilities."""
    a, b = minmax(uA), minmax(uB)
    return (b.max() - b) < (a.max() - a)


# ------------------------------------------------------------------------------------------------
# Summaries
# ------------------------------------------------------------------------------------------------
def boot(v, fn=np.mean, n_boot=2000, seed=0):
    """Prompt bootstrap: [point, 2.5%, 97.5%] over non-nan entries, and n."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return dict(est=None, lo=None, hi=None, n=0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), (n_boot, len(v)))
    b = np.apply_along_axis(fn, 1, v[idx]) if fn is not np.mean else v[idx].mean(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(est=float(fn(v)), lo=float(lo), hi=float(hi), n=int(len(v)))


def _jsonable(o):
    """json.dump `default`: numpy scalars and arrays as Python values."""
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


