"""Validation of src/choice_model.py on synthetic data in the exact input format.

Run:  python -m pytest -q tests/test_choice_model.py

Synthetic personas satisfy IIA on the normalised log-length axis x: thorough u = kA x, concise u = -kB x, bare u =
q (random quality, independent of length). Letter logits = u[shown order] + optional slot bias (+ optional non-IIA
compromise bonus on the two middle-by-length candidates of each best-of-4 subset); logp_letters = log softmax +
log(valid_mass), valid_mass ~ U(0.85, 0.99), i.e. NOT renormalised, as the judge emits.
"""
from __future__ import annotations

import itertools
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
import choice_model  # noqa: E402
import reference_model  # noqa: E402

SUB70 = list(itertools.combinations(range(8), 4))


# ------------------------------------------------------------------------------------------------
def test_full70_matches_prop_verify():
    """win_subsets on all 70 subsets == prop_verify.win_ksub, and (a) taus == prop_verify.eval_pool."""
    S70 = np.array(SUB70)
    worst_W, n_cmp = 0.0, 0
    for shape in reference_model.SHAPES:
        for prompt in range(10):
            x, q = reference_model.make_pool(8, prompt)
            U = reference_model.utilities(shape, x, q)
            M = reference_model.mode_regret(U)
            for tau in (0.05, 0.2, 1.0):
                for w in (0.5, 0.75, 0.9):
                    Wk, _, (WA, WB, _, _) = reference_model.win_ksub(U, w, tau, 4)
                    q_mix = w * choice_model.iia_subset_probs(U[0] / tau, S70) + (1 - w) * choice_model.iia_subset_probs(U[1] / tau, S70)
                    Wm = choice_model.win_subsets(S70, q_mix, clip=None)
                    worst_W = max(worst_W, float(np.max(np.abs(Wm - Wk))))
                    r4, rp = choice_model.iia_pooled(U[0] / tau, U[1] / tau, S70, w, clip=None)
                    ref = reference_model.eval_pool(U[0], U[1], M, w, tau)
                    t4 = reference_model.ktau(r4[M], U[1][M]); tp = reference_model.ktau(rp[M], U[1][M])
                    assert (np.isnan(t4) and np.isnan(ref["tau_plur_k"])) or t4 == ref["tau_plur_k"], (shape, prompt, tau, w)
                    assert (np.isnan(tp) and np.isnan(ref["tau_borda"])) or tp == ref["tau_borda"], (shape, prompt, tau, w)
                    # and the module's own ktau (rounds both args) agrees here (no ties in u_B)
                    assert (np.isnan(t4) and np.isnan(choice_model.ktau(r4[M], U[1][M]))) or t4 == choice_model.ktau(r4[M], U[1][M])
                    n_cmp += 1
    assert worst_W < 1e-15, worst_W
    print(f"full-70: {n_cmp} cells, max |Win - win_ksub| = {worst_W:.1e}; within-M taus identical to eval_pool")


SB4, SPR = [1.0, 0.3, -0.2, -1.1], [0.8, -0.8]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print("==", name)
            fn()
    print("all passed")


