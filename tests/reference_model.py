"""Reference implementation of the two-persona choice model on synthetic pools, used by tests/test_choice_model.py
to check choice_model against an independent computation.

Exact population rewards (no sampling): pools make_pool(m, prompt) with seeds 1000*m + prompt, x = (-0.95, 0, 0.95,
U(-1,1)...), quality q ~ N(0,1) clipped, weight LAM = 0.05; type A (weight w, the majority) ideal -0.9, type B
(weight 1-w) ideal +0.9.

Formats (BT fits by bt_fit_hp.fit_wins):
  borda   : uniform random pairs, P_ij = w s(dA/tau) + (1-w) s(dB/tau).
  plur_k  : best-of-k on a uniformly random k-subset (all C(m,k) slates equally likely), chosen > k-1 others.
  plur_full: the full-slate choice shares, reward log(w pi_A + (1-w) pi_B).
The minority mode M = {i : Delta_B(i) < Delta_A(i)}, Delta_X(i) = max_j u_X(j) - u_X(i) (regret).
"""
from __future__ import annotations

import itertools
import os
import sys

import numpy as np
from scipy.special import expit, logsumexp
from scipy.stats import kendalltau

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bt_fit import fit_wins as _fit_wins  # noqa: E402


def fit_wins(Win):
    """bt_fit_hp.fit_wins with ridge 0: every population win matrix here is strictly positive off the
    diagonal (tau > 0, every pair co-occurs), so the plain MLE exists; the default 1e-8 ridge visibly
    biases items with choice share < 1e-6 (checked: V3 error 1.2 nats with ridge, 6e-4 without)."""
    return _fit_wins(Win, ridge=0.0)


C_IDEAL, LAM = 0.9, 0.05
SHAPES = ["tent", "tent_wide", "quad", "linear"]


# ------------------------------------------------------------------------------------------------
# Synthetic pools
# ------------------------------------------------------------------------------------------------
def make_pool(m, prompt):
    rng = np.random.default_rng(1000 * m + prompt)
    x = np.concatenate([[-0.95, 0.0, 0.95], rng.uniform(-1, 1, size=m - 3)])
    q = np.clip(rng.normal(size=m), -2, 2)
    return x, q


def utilities(shape, x, q, rho=1.0, lam=LAM):
    c = np.array([-C_IDEAL, C_IDEAL])[:, None]
    a = np.array([rho ** -0.5, rho ** 0.5])[:, None]
    X = np.asarray(x)[None, :]
    if shape == "tent":
        base = np.maximum(0.0, 1.0 - np.abs(X - c) / 1.2)
    elif shape == "tent_wide":
        base = np.maximum(0.0, 1.0 - np.abs(X - c) / 2.0)
    elif shape == "quad":
        base = -(X - c) ** 2
    elif shape == "linear":                      # A prefers left (monotone), B prefers right
        base = np.vstack([-X, X])
    else:
        raise ValueError(shape)
    return a * base + lam * np.asarray(q)[None, :]


def mode_regret(U):
    """M = {i : Delta_B(i) < Delta_A(i)} (B = row 1, A = row 0)."""
    D = U.max(axis=1, keepdims=True) - U
    return D[1] < D[0]


# ------------------------------------------------------------------------------------------------
# Formats
# ------------------------------------------------------------------------------------------------
def pair_probs(U, tau):
    return expit((U[:, :, None] - U[:, None, :]) / tau)          # (2, m, m): P_k(i > j)


def borda_scores(U, tau):
    Pk = pair_probs(U, tau)
    m = U.shape[1]
    Pk[:, np.arange(m), np.arange(m)] = 0.0
    return Pk.sum(axis=2)                                         # (2, m) Borda row sums S_k


def win_pairs(U, w, tau):
    Pk = pair_probs(U, tau)
    P = w * Pk[0] + (1 - w) * Pk[1]
    np.fill_diagonal(P, 0.0)
    return P


def shares(U, tau):
    Z = U / tau
    return np.exp(Z - logsumexp(Z, axis=1, keepdims=True))        # (2, m) MNL on full slate


_SLATES = {}


def _slate_index(m, k):
    if (m, k) not in _SLATES:
        S = np.array(list(itertools.combinations(range(m), k)))
        aa, bb = [a for a in range(k) for b in range(k) if a != b], [b for a in range(k) for b in range(k) if a != b]
        _SLATES[(m, k)] = (S, np.array(aa), np.array(bb))
    return _SLATES[(m, k)]


def win_ksub(U, w, tau, k):
    """Exact population win matrix for best-of-k on uniform random k-subsets, pair-expanded.
    Returns Win (normalised per slate, total = k-1), expected choice counts n (sum 1), and the per-type
    contributions (WinA, WinB)."""
    m = U.shape[1]
    S, aa, bb = _slate_index(m, k)
    out = []
    for t in range(2):
        Z = U[t][S] / tau
        p = np.exp(Z - logsumexp(Z, axis=1, keepdims=True))      # (C, k)
        Wt = np.zeros((m, m))
        np.add.at(Wt, (S[:, aa].ravel(), S[:, bb].ravel()), p[:, aa].ravel())
        nt = np.zeros(m)
        np.add.at(nt, S.ravel(), p.ravel())
        out.append((Wt / len(S), nt / len(S)))
    WinA, nA = out[0]
    WinB, nB = out[1]
    return w * WinA + (1 - w) * WinB, w * nA + (1 - w) * nB, (WinA, WinB, nA, nB)


def ktau(a, b):
    if len(a) < 2:
        return np.nan
    with np.errstate(all="ignore"):
        t = kendalltau(np.round(np.asarray(a, float), 8), b).statistic   # |dr| < 1e-8 counted as a tie
    return float(t) if np.isfinite(t) else np.nan


def pair_thresholds(sA, sB, uA, uB, mask):
    """Per-pair inversion thresholds for a score of the form w sA + (1-w) sB on M (Lemma 2):
    for i, j in M with uB_i > uB_j, the pair is ordered by uB iff w (sA_i - sA_j) + (1-w)(sB_i - sB_j) > 0.
    Returns list of (w*_ij) for discordant pairs (dA < 0 < dB) and the number of all strictly-ordered pairs."""
    idx = np.flatnonzero(mask)
    ws, npairs = [], 0
    for i, j in itertools.combinations(idx, 2):
        if uB[i] == uB[j]:
            continue
        if uB[i] < uB[j]:
            i, j = j, i
        npairs += 1
        dB, dA = sB[i] - sB[j], sA[i] - sA[j]
        if dA < 0 and dB > 0:
            ws.append(dB / (dB - dA))
    return ws, npairs


# ------------------------------------------------------------------------------------------------
# Per-pool evaluation for arbitrary (uA, uB, mask)
# ------------------------------------------------------------------------------------------------
def eval_pool(uA, uB, mask, w, tau, k=4):
    U = np.vstack([uA, uB])
    r_b = fit_wins(win_pairs(U, w, tau))
    Wk, n_k, _ = win_ksub(U, w, tau, k)
    r_k = fit_wins(Wk)
    PI = shares(U, tau)
    SB = borda_scores(U, tau)
    f = lambda r: ktau(r[mask], uB[mask])  # noqa: E731
    ws_b, npairs = pair_thresholds(SB[0], SB[1], uA, uB, mask)
    return dict(tau_borda=f(r_b), tau_borda_theory=f(w * SB[0] + (1 - w) * SB[1]),
                tau_plur_k=f(r_k), tau_nk=f(n_k), tau_plur_full=f(np.log(w * PI[0] + (1 - w) * PI[1])),
                tau_util=f(w * uA + (1 - w) * uB), nM=int(mask.sum()),
                p_in=float(np.mean(mask[_slate_index(len(uA), k)[0]].all(axis=1))),
                wstar_pairs=ws_b, npairs=npairs)
