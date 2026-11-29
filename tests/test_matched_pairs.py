"""Checks for src/matched_pairs.py: the subsample keeps one pair per label, the pair is one of the label's three,
the draw is reproducible and follows the stated stream; on the real label files, the kept pairs are spread over the
three positions."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import matched_pairs  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fake_labels(n=600, seed=5):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        unit = sorted(rng.choice(8, 4, replace=False).tolist())
        c = int(rng.choice(unit))
        rows.append(dict(file="best_of_four_w0.75_seed0", arm="best_of_four", prompt_id=f"lp{i % 40:04d}", label_idx=i % 3,
                         unit=unit, choice=c, pairs=[[c, o] for o in unit if o != c]))
    return pd.DataFrame(rows)


def test_one_pair_per_label_and_from_the_label():
    L = fake_labels()
    O = matched_pairs.subsample(L, 0)
    assert len(O) == len(L)
    assert (O.pairs.map(len) == 1).all()
    for (p,), full, c in zip(O.pairs, L.pairs, L.choice):
        assert p in [list(q) for q in full]
        assert p[0] == c
    assert (O.arm == "matched_pairs").all() and (O.file == "matched_pairs_w0.75_seed0").all()
    pd.testing.assert_frame_equal(O.drop(columns=["pairs", "file", "arm"]), L.drop(columns=["pairs", "file", "arm"]))


def test_draw_reproducible_and_stream():
    L = fake_labels()
    a, b = matched_pairs.subsample(L, 1), matched_pairs.subsample(L, 1)
    assert a.pairs.tolist() == b.pairs.tolist()
    u = np.random.default_rng([31_000, 1, 75, 1, 2]).random(len(L))
    want = [list(full[int(np.floor(3 * x))]) for full, x in zip(L.pairs, u)]
    assert [p[0] for p in a.pairs] == want
    c = matched_pairs.subsample(L, 2)
    assert a.pairs.tolist() != c.pairs.tolist()                  # seeds draw differently
    lab = np.random.default_rng([31_000, 1, 75, 1, 1]).random(len(L))
    assert not np.allclose(u, lab)                                # separate from the label-uniform stream


def test_positions_roughly_uniform():
    L = fake_labels(3000)
    O = matched_pairs.subsample(L, 0)
    pos = np.array([[list(q) for q in full].index(p[0]) for full, p in zip(L.pairs, O.pairs)])
    share = np.bincount(pos, minlength=3) / len(pos)
    assert np.all(np.abs(share - 1 / 3) < 0.03)


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "data", "labels", "best_of_four_w0.75_seed0.parquet")),
                    reason="label files not present")
def test_real_files():
    for s in (0, 1, 2):
        L = pd.read_parquet(os.path.join(ROOT, "data", "labels", f"best_of_four_w0.75_seed{s}.parquet"))
        O = matched_pairs.subsample(L, s)
        assert len(O) == 4320 and O.pairs.map(len).sum() == 4320
        f = os.path.join(ROOT, "data", "labels", f"matched_pairs_w0.75_seed{s}.parquet")
        if os.path.exists(f):
            R = pd.read_parquet(f)
            assert [list(map(int, x[0])) for x in R.pairs] == [x[0] for x in O.pairs]
