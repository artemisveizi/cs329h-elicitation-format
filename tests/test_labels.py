"""Synthetic checks for src/labels.py: draw structure, unit coverage, exact recovery of planted IIA choice
probabilities under a planted slot bias (estimator a with dihedral orderings), label sampling, yardstick fit."""
import os
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import labels  # noqa: E402
import prompts  # noqa: E402


@pytest.fixture(scope="module")
def train():
    return prompts.load_prompts(["train"])


def test_splits_disjoint():
    P = prompts.load_prompts()
    tr, ho = P[P.split == "train"], P[P.split == "heldout"]
    assert len(tr) == 400 and len(ho) == 220 and not set(tr.prompt_id) & set(ho.prompt_id)
    assert (tr.group == "train").all() and tr.prompt_idx.is_monotonic_increasing
    assert ho.group.value_counts().to_dict() == {"eval": 100, "rating_analysis": 100, "length_calibration": 20}


def test_draw_structure(train):
    a = pd.DataFrame(labels.draw_file("best_of_four", 0.75, 0, train))
    b = pd.DataFrame(labels.draw_file("best_of_four", 0.75, 0, train))
    pd.testing.assert_frame_equal(a, b)                                    # deterministic
    c = pd.DataFrame(labels.draw_file("best_of_four", 0.75, 1, train))
    assert a.unit.equals(c.unit) and a.prompt_id.equals(c.prompt_id)      # §11: units shared by the seeds
    assert not a.persona.equals(c.persona) and not np.allclose(a.u_label, c.u_label)   # personas, labels per seed
    d = pd.DataFrame(labels.draw_file("best_of_four", 0.6, 0, train))
    assert not a.unit.equals(d.unit)                                       # one unit draw per (arm, w)
    assert len(a) == labels.N_RATERS * labels.LABELS_PER_RATER
    assert (a.groupby("rater_id").prompt_id.nunique() == 3).all()          # 3 distinct prompts per rater
    assert (a.groupby("rater_id").persona.nunique() == 1).all()
    assert ((a.u_rater < 0.75) == (a.persona == "thorough")).all()
    assert all(len(u) == 4 and list(u) == sorted(set(u)) for u in a.unit)
    m = pd.DataFrame(labels.draw_file("long_only", 1.0, 0, train))
    t = pd.DataFrame(labels.draw_file("short_only", 0.0, 0, train))
    assert (m.persona == "thorough").all() and (t.persona == "concise").all()
    assert all(len(u) == 2 for u in m.unit)


def test_units_cover_labels(train):
    R = pd.DataFrame([r for f in [("best_of_four", 0.75, 0), ("compare_two", 0.6, 2)] for r in labels.draw_file(*f, train)])
    ho = prompts.load_prompts(["eval"]).iloc[:3]
    A = labels.unit_list(R, pd.concat([train, ho], ignore_index=True))
    U, H = A[A.group == "train"], A[A.group == "eval"]
    b4 = U[U.fmt == "best4"]
    have = {(p, tuple(sorted(o))) for p, o in zip(b4.prompt_id, b4.order)}
    for p, u in zip(R.prompt_id, R.unit):
        if len(u) == 4:
            assert (p, tuple(u)) in have
    for (p, s), g in b4.groupby(["prompt_id", "subset_id"]):
        O = np.array(g.order.tolist())
        assert O.shape == (8, 4) and len({tuple(o) for o in O}) == 8
        assert all((O == c).sum(0).tolist() == [2, 2, 2, 2] for c in set(O.ravel()))
        assert tuple(sorted(O[0])) == labels.SUBSETS4[s]
    assert (U[U.fmt == "pair"].groupby("prompt_id").size() == 56).all()
    # held-out questions: 56 pair + 128 best4 + 96 best3 + 16 best8 units each
    assert H.groupby("prompt_id").fmt.value_counts().unstack().eq(pd.Series(dict(pair=56, best4=128, best3=96, best8=16))).all().all()


def _fake_scores(units, util, b4_bias, pair_bias):
    """logp_letters for each unit from IIA utilities (per prompt, 8 levels) plus an additive slot bias."""
    rows = []
    for u in units.to_dict("records"):
        o = list(u["order"])
        z = util[u["prompt_id"]][o] + (b4_bias if u["fmt"] == "best4" else pair_bias)
        rows.append(dict(u, logp_letters=(z - logsumexp(z) - 0.01).tolist(), valid_mass=0.99, n_tokens=1))
    return pd.DataFrame(rows)


def test_tables_recover_iia_and_labels(train):
    rng = np.random.default_rng(0)
    R = pd.DataFrame(labels.draw_file("best_of_four", 0.75, 0, train) + labels.draw_file("compare_two", 0.75, 0, train))
    keep = set(train.prompt_id.iloc[:25])
    R = R[R.prompt_id.isin(keep)].reset_index(drop=True)
    U = labels.unit_list(R, train[train.prompt_id.isin(keep)])
    util = {c: {p: rng.normal(0, 2, 8) for p in keep} for c in labels.CONDS}
    tabs = {}
    for c, (b4b, pb) in zip(labels.CONDS, [(np.array([-3.0, 1.0, 0.5, 1.5]), np.array([-1.5, 0.0])),
                                      (np.array([0.2, 1.0, -0.5, -0.7]), np.array([0.9, 0.0]))]):
        tabs[c], bs, bp = labels.tables(_fake_scores(U, util[c], b4b, pb))
        assert np.allclose(bs, b4b - b4b.mean()) and np.allclose(bp, [(pb[0] - pb[1]) / 2, -(pb[0] - pb[1]) / 2])
        for p in keep:
            u = util[c][p]
            for s, pr in tabs[c][p]["sub"].items():
                z = u[list(s)]
                assert np.allclose(pr, np.exp(z - logsumexp(z)))
            P = 1 / (1 + np.exp(-(u[:, None] - u[None, :])))
            off = ~np.eye(8, dtype=bool)
            assert np.allclose(tabs[c][p]["P"][off], P[off])
    L = labels.label_rows(R, tabs)
    assert all(c in u for c, u in zip(L.choice, L.unit))
    assert all(len(pp) == len(u) - 1 and all(a == c and b != c for a, b in pp) for pp, c, u in zip(L.pairs, L.choice, L.unit))
    # inverse-CDF draw: frequency of choice over many uniforms = probs
    unit, probs = [1, 3, 5, 6], np.array([0.1, 0.2, 0.3, 0.4])
    ch = np.array([labels.choose(unit, probs, u) for u in np.random.default_rng(1).random(40000)])
    assert np.allclose([(ch == c).mean() for c in unit], probs, atol=0.01)
    # yardstick: BT on exact IIA pairwise recovers min-max utilities
    ax = {p: dict(log_len=np.sort(rng.normal(4, 1, 8)), x=np.linspace(0, 1, 8), M=np.linspace(0, 1, 8) < 0.5,
                  n_words=np.arange(8) + 10, target=np.array([29, 51, 72, 100, 157, 245, 343, 537])) for p in list(keep)[:5]}
    Y, YP = labels.yardstick(tabs, ax)
    for p, g in Y.groupby("prompt_id"):
        u = util["concise"][p]
        assert np.allclose(g.sort_values("level").u_concise_norm, (u - u.min()) / np.ptp(u), atol=1e-5)
        assert g.approved.sum() >= 1 and g.level.iloc[int(np.argmax(u))] == g.concise_best_level.iloc[0]
    assert len(YP) == 5 * 56
