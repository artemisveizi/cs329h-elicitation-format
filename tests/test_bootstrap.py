import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import bootstrap  # noqa: E402


def test_constant_array_gives_degenerate_ci():
    V = np.full((3, 10), 0.4)
    r = bootstrap.boot2([V])
    assert abs(r["est"] - 0.4) < 1e-12 and abs(r["lo"] - 0.4) < 1e-12 and abs(r["hi"] - 0.4) < 1e-12
    assert r["n_questions"] == 10 and r["n_seeds"] == 3


def test_estimate_skips_undefined_questions():
    V = np.array([[1.0, np.nan, 3.0], [2.0, 2.0, np.nan], [0.0, 1.0, 2.0]])
    r = bootstrap.boot2([V], n_boot=200)
    assert abs(r["est"] - np.mean([2.0, 2.0, 1.0])) < 1e-12
    assert r["run_values"] == [2.0, 2.0, 1.0]
    assert r["n_questions"] == 3


def test_seed_only_variation():
    # questions identical within a seed: question resampling adds nothing; two-level == seeds-only draws' spread
    V = np.repeat(np.array([[0.0], [1.0], [2.0]]), 50, axis=1)
    r = bootstrap.boot2([V])
    assert abs(r["questions_only"][0] - 1.0) < 1e-12 and abs(r["questions_only"][1] - 1.0) < 1e-12
    assert r["lo"] < 0.5 and r["hi"] > 1.5
    assert abs(r["lo"] - r["seeds_only"][0]) < 1e-9 and abs(r["hi"] - r["seeds_only"][1]) < 1e-9


def test_question_only_variation_and_single_seed():
    rng = np.random.default_rng(1)
    q = rng.normal(size=200)
    V = np.tile(q, (3, 1))                          # seeds identical
    r = bootstrap.boot2([V])
    assert r["seeds_only"][0] == r["seeds_only"][1]
    assert abs(r["lo"] - r["questions_only"][0]) < 0.02 and abs(r["hi"] - r["questions_only"][1]) < 0.02
    se = q.std(ddof=1) / np.sqrt(len(q))
    assert abs((r["hi"] - r["lo"]) / (2 * 1.96 * se) - 1) < 0.1
    r1 = bootstrap.boot2([q[None, :]])                      # base model: one "seed" -> exactly the questions-only CI
    assert r1["lo"] == r1["questions_only"][0] and r1["hi"] == r1["questions_only"][1]


def test_paired_difference_cancels_shared_noise():
    rng = np.random.default_rng(2)
    common = rng.normal(size=(3, 100))
    A, Bm = common + 0.5, common.copy()
    r = bootstrap.boot2([A, Bm], [1, -1])
    assert abs(r["est"] - 0.5) < 1e-12 and abs(r["lo"] - 0.5) < 1e-9 and abs(r["hi"] - 0.5) < 1e-9
    ra = bootstrap.boot2([A])
    assert ra["hi"] - ra["lo"] > 0.1


def test_questions_only_uses_each_arms_defined_questions():
    # arm A undefined on the first half; arm B defined everywhere, 0 on the first half and 1 on the second
    n = 200
    A = np.full((3, n), 1.0)
    A[:, : n // 2] = np.nan
    Bm = np.tile(np.r_[np.zeros(n // 2), np.ones(n // 2)], (3, 1))
    r = bootstrap.boot2([A, Bm], [1, -1])
    assert abs(r["est"] - 0.5) < 1e-12
    assert r["questions_only"][0] < 0.5 < r["questions_only"][1]
    assert abs(r["lo"] - r["questions_only"][0]) < 1e-12 and abs(r["hi"] - r["questions_only"][1]) < 1e-12
    assert r["n_questions"] == n and r["n_questions_all"] == n // 2
