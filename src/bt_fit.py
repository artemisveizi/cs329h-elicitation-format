"""High-precision Bradley-Terry fit.

Model: P(i beats j) = sigma(r_i - r_j). Data: a matrix Win where Win[i, j] = (weighted) number of
times i beat j. Objective: sum_ij Win_ij * log(1 + exp(-(r_i - r_j))) + ridge * ||r||^2, solved by
damped Newton in float64 to gradient norm <= tol. The ridge makes the problem strictly convex, so
the fit exists even when the plain MLE does not (unanimous pairs, disconnected win graph).

Entry point: fit_wins(Win), from a win-count matrix. Returned rewards are centred (mean 0).
"""
from __future__ import annotations

import numpy as np

RIDGE = 1e-8
TOL = 1e-12


def _obj(r, Win, ridge):
    """Objective, gradient and Hessian at r."""
    d = r[:, None] - r[None, :]
    f = (Win * np.logaddexp(0.0, -d)).sum() + ridge * r @ r
    s = 1.0 / (1.0 + np.exp(d))                    # sigma(-(r_i - r_j)) = d/d(d) of log(1+e^{-d}) * -1
    G = Win * s                                     # contribution to -df/dr_i from pair (i, j)
    grad = -(G.sum(1) - G.sum(0)) + 2 * ridge * r
    # Hessian: H_ii = sum_j (Win_ij + Win_ji) s_ij (1 - s_ij); H_ij = -(Win_ij + Win_ji) s_ij (1 - s_ij)
    C = (Win + Win.T) * s * (1.0 - s)
    H = -C
    np.fill_diagonal(H, C.sum(1) - np.diag(C))
    H[np.diag_indices_from(H)] += 2 * ridge
    return f, grad, H


def fit_wins(Win, ridge: float = RIDGE, tol: float = TOL, max_iter: int = 500) -> np.ndarray:
    """Bradley-Terry rewards (m,), mean 0, from a win matrix Win (m, m); the diagonal is ignored.

    Stops when the largest gradient entry is <= tol x max(1, total wins), or after max_iter Newton steps.
    """
    Win = np.asarray(Win, dtype=np.float64).copy()
    np.fill_diagonal(Win, 0.0)
    m = Win.shape[0]
    r = np.zeros(m)
    f, g, H = _obj(r, Win, ridge)
    for _ in range(max_iter):
        if np.abs(g).max() <= tol * max(1.0, Win.sum()):
            break
        # The likelihood is invariant to a common shift of r; adding 11^T/m pins that direction so
        # H is invertible at ridge = 0 without changing the step within the identified subspace.
        step = np.linalg.solve(H + np.ones((m, m)) / m, g)
        t = 1.0
        while True:                                 # Armijo backtracking
            r_new = r - t * step
            f_new, g_new, H_new = _obj(r_new, Win, ridge)
            if f_new <= f - 1e-4 * t * g @ step or t < 1e-12:
                break
            t *= 0.5
        r, f, g, H = r_new, f_new, g_new, H_new
    return r - r.mean()


