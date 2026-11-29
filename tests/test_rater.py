"""Menu-size units: sizes 3 and 8, and the unchanged existing units."""
import hashlib
import json
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import rater  # noqa: E402


QS = [("lp0000", 0), ("lp0007", 7), ("lp0020", 20), ("lp0119", 119)]

# sha256 of prompt_units output for the 4-answer and pair units
UNITS_SHA = {("lp0000", 0): "50846c08c84e00a36a7064af3940edeeb112cead85c844ab402b4bf8cecd549e",
             ("lp0020", 20): "7e4832e871995372587d95c1009f8e350387bed36679c12086db4929c5b13181",
             ("lp0119", 119): "5c3d132209e025f4cbd35b64c04c452a7d8f7977465decc09839a88e007b9d6d",
             ("lp0520", 520): "43674e5c7b8338f68c2194c701371f2ce788e19e16b23f22862056137c6e80ae"}
MSG_SHA = "eab1f16573cb4cba3be827a498ae9fc139d5eeaf60e02c204d76779c19ee1561"


def _h(units):
    return hashlib.sha256(json.dumps([[u["prompt_id"], u["fmt"], int(u["subset_id"]), [int(x) for x in u["order"]]]
                                      for u in units]).encode()).hexdigest()


def test_existing_units_and_template_unchanged():
    for (pid, pidx), h in UNITS_SHA.items():
        assert _h(rater.rating_units(pid, pidx)) == h
    m = rater.user_msg("Q?", ["a", "b", "c", "d"]) + "|" + rater.user_msg("Q?", ["a", "b"])
    assert hashlib.sha256(m.encode()).hexdigest() == MSG_SHA
    assert rater.LET[:4] == "ABCD" and rater.LET == "ABCDEFGH"


def test_counts_and_design():
    df = pd.DataFrame([u for pid, pidx in QS for u in rater.menu_units(pid, pidx)])
    assert rater.check_menu_units(df)
    c = df.groupby(["prompt_id", "fmt"]).size().unstack()
    assert (c.best3 == 96).all() and (c.best8 == 16).all()


def test_best3_subsets_distinct_and_from_the_56():
    all3 = set(combinations(range(8), 3))
    for pid, pidx in QS:
        S = {tuple(sorted(u["order"])) for u in rater.best3_units(pid, pidx)}
        assert len(S) == 16 and S <= all3


def test_slot_balance():
    for pid, pidx in QS:
        U = rater.best3_units(pid, pidx)
        for sid in range(16):
            O = np.array([u["order"] for u in U if u["subset_id"] == sid])
            for c in set(O.ravel()):
                assert (O == c).sum(0).tolist() == [2, 2, 2]
        O = np.array([u["order"] for u in rater.best8_units(pid, pidx)])
        assert len({tuple(o) for o in O}) == 16
        for c in range(8):
            assert (O == c).sum(0).tolist() == [2] * 8


def test_reproducible_and_question_specific():
    for pid, pidx in QS:
        assert rater.menu_units(pid, pidx) == rater.menu_units(pid, pidx)
    assert _h(rater.best3_units("x", 1)) != _h(rater.best3_units("x", 2))
    assert _h(rater.best8_units("x", 1)) != _h(rater.best8_units("x", 2))
    # depends on prompt_idx only
    a = [dict(u, prompt_id=None) for u in rater.menu_units("a", 5)]
    b = [dict(u, prompt_id=None) for u in rater.menu_units("b", 5)]
    assert a == b


def test_message_for_eight_answers():
    m = rater.user_msg("Q?", list("abcdefgh"))
    assert "labeled A, B, C, D, E, F, G, H" in m and "<response H>" in m and "(A, B, C, D, E, F, G, H)" in m
