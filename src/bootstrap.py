"""Two-level bootstrap over training seeds and evaluation questions.

Input per arm: an array V of shape (S seeds, n questions); NaN where the metric is undefined for that question.
Per run (seed) the metric is the mean over the questions where it is defined; the cell value is the mean over seeds.

Two-level resample b (B = 10,000, numpy.random.default_rng(0)): draw S seed indices with replacement from {0..S-1} and
n question indices with replacement from {0..n-1}; the statistic is the mean over the drawn seeds of the mean over the
drawn questions (undefined questions skipped). Draw order: all seed indices (B x S) first, then all question indices
(B x n). For a linear combination of arms (e.g. a difference best_of_four - compare_two) every arm uses the same seed and question indices
(seeds paired by index); the statistic is sum_k coef_k * statistic(arm k).

Also returned, beside the two-level CI:
  seeds_only      questions fixed: resample seeds of the per-run means
  questions_only  seeds fixed: the two-level statistic with all S seeds kept (same question draws)
  n_questions     questions defined in at least one run of at least one arm
  n_questions_all questions defined in every run of every arm
Single models: S = 1, so the two-level CI equals the questions-only CI.
"""
from __future__ import annotations

import numpy as np

N_BOOT = 10_000


def _run_means(V, Q):
    """V (S, n); Q (B, n) question indices -> (S, B) means over the drawn defined questions."""
    X = V[:, Q]                                    # (S, B, n)
    ok = np.isfinite(X)
    num = np.where(ok, X, 0.0).sum(2)
    cnt = ok.sum(2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, num / np.maximum(cnt, 1), np.nan)


def _nanmean_rows(V):
    ok = np.isfinite(V)
    cnt = ok.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, np.where(ok, V, 0.0).sum(-1) / np.maximum(cnt, 1), np.nan)


def _ci(b):
    b = b[np.isfinite(b)]
    if len(b) == 0:
        return None, None
    lo, hi = np.percentile(b, [2.5, 97.5])
    return float(lo), float(hi)


def boot2(arrays, coefs=None, n_boot=N_BOOT, seed=0, chunk=1000):
    """arrays: list of (S, n) arrays with the same shape (one per arm; seeds aligned by index, questions aligned by
    column). coefs: weights of the linear combination (default: a single arm with weight 1).
    Returns dict(est, lo, hi, seeds_only=[lo, hi], questions_only=[lo, hi], n_questions, n_seeds, run_values)."""
    arrays = [np.atleast_2d(np.asarray(a, float)) for a in arrays]
    coefs = [1.0] * len(arrays) if coefs is None else list(coefs)
    assert len(coefs) == len(arrays)
    S, n = arrays[0].shape
    assert all(a.shape == (S, n) for a in arrays), [a.shape for a in arrays]
    defined = np.zeros(n, bool)
    defined_all = np.ones(n, bool)
    for a in arrays:
        defined |= np.isfinite(a).any(0)
        defined_all &= np.isfinite(a).all(0)
    run = [_nanmean_rows(a) for a in arrays]                         # per-run means, (S,) each
    run_comb = sum(c * r for c, r in zip(coefs, run))
    est = float(np.mean(run_comb)) if np.all(np.isfinite(run_comb)) else None
    rng = np.random.default_rng(seed)
    # S = 1 (base model): no seed draw, so the two-level CI is exactly the questions-only CI
    sidx = rng.integers(0, S, (n_boot, S)) if S > 1 else np.zeros((n_boot, 1), int)
    qidx = rng.integers(0, n, (n_boot, n))
    two, qo = np.empty(n_boot), np.empty(n_boot)
    for s0 in range(0, n_boot, chunk):
        Q = qidx[s0:s0 + chunk]
        Si = sidx[s0:s0 + chunk]
        tot, totq = np.zeros(len(Q)), np.zeros(len(Q))
        for c, a in zip(coefs, arrays):
            RM = _run_means(a, Q)                                    # (S, b)
            tot += c * np.take_along_axis(RM.T, Si, 1).mean(1)
            totq += c * RM.mean(0)
        two[s0:s0 + chunk], qo[s0:s0 + chunk] = tot, totq
    lo, hi = _ci(two)
    # seeds only (questions fixed): default_rng(0), integers(0, S, (B, S))
    rs = np.random.default_rng(seed).integers(0, S, (n_boot, S))
    so = _ci(run_comb[rs].mean(1)) if np.all(np.isfinite(run_comb)) else (None, None)
    return dict(est=est, lo=lo, hi=hi, seeds_only=list(so), questions_only=list(_ci(qo)), n_questions=int(defined.sum()),
                n_questions_all=int(defined_all.sum()), n_questions_total=int(n), n_seeds=int(S),
                run_values=[float(x) for x in run_comb])
