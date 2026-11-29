"""menu_size: size-k tables, the k = 8 identity, and agreement with the
existing best-of-4 tables."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import rater  # noqa: E402
import menu_size  # noqa: E402
import choice_model  # noqa: E402


def _fake_scores(units, u, slot, rng):
    """Letter log-probs = softmax of the answers' utilities plus a slot effect plus small noise."""
    rows = []
    for x in units:
        o = list(x["order"])
        z = np.array([u[c] for c in o]) + np.asarray(slot[:len(o)]) + 0.01 * rng.normal(size=len(o))
        rows.append(dict(prompt_id=x["prompt_id"], fmt=x["fmt"], subset_id=x["subset_id"], order=o,
                         logp_letters=(z - np.logaddexp.reduce(z) - 0.05).tolist()))
    return pd.DataFrame(rows)


def test_tables_k_equals_condition_tables_on_best4():
    rng = np.random.default_rng(0)
    u = rng.normal(size=8)
    units = [x for x in rater.rating_units("q1", 3)]
    df = _fake_scores(units, u, [0.3, -0.1, 0.0, -0.2], rng)
    T, b_slot, _ = choice_model.condition_tables(df, "a", {"q1"})
    Tk, b = menu_size.tables_k(df[df.fmt == "best4"], 4, {"q1"})
    assert np.allclose(b, b_slot)
    assert np.array_equal(Tk["q1"]["S"], T["q1"]["S"]) and np.allclose(Tk["q1"]["p"], T["q1"]["p"])
    assert np.allclose(Tk["q1"]["cons"], T["q1"]["cons_b4"])


def test_tables_k_removes_slot_effect_and_recovers_softmax():
    rng = np.random.default_rng(1)
    u = rng.normal(size=8)
    for k, units in ((3, rater.best3_units("q", 5)), (8, rater.best8_units("q", 5))):
        slot = np.linspace(0.4, -0.4, k)
        df = _fake_scores(units, u, slot, np.random.default_rng(2))
        T, b = menu_size.tables_k(df, k, {"q"})
        assert np.allclose(b - b.mean(), slot - slot.mean(), atol=0.02)
        for s, p in zip(T["q"]["S"], T["q"]["p"]):
            want = np.exp(u[s] - np.logaddexp.reduce(u[s]))
            assert np.allclose(p, want, atol=0.02)
        assert len(T["q"]["S"]) == (16 if k == 3 else 1)


def test_k8_identity_and_all_menus():
    rng = np.random.default_rng(3)
    S = menu_size.all_menus(8)
    assert S.shape == (1, 8) and menu_size.all_menus(3).shape == (56, 3) and menu_size.all_menus(4).shape == (70, 4)
    q = rng.dirichlet(np.ones(8))[None, :]
    r = choice_model.bt_best4(S, q)
    d = r - np.log(q[0])
    assert np.abs(d - d.mean()).max() < 1e-4
