"""Synthetic check for src/eval.py: planted reward orderings recovered by reward_metrics."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import eval as evaluation  # noqa: E402


def _y(M=(1, 1, 1, 0, 0, 0, 0, 0)):
    ll = np.log(np.array([27, 40, 59, 95, 162, 262, 372, 593], float))
    uB = -(ll - ll.min())
    return dict(log_len=ll, uB=uB, uA=-uB, uBn=(uB - uB.min()) / np.ptp(uB), uAn=1 - (uB - uB.min()) / np.ptp(uB),
                M=np.array(M, bool), Mx=(ll - ll.min()) / np.ptp(ll) < 0.5, x=(ll - ll.min()) / np.ptp(ll))


def test_planted_orderings_recovered():
    Y = {"p0": _y()}
    P = pd.DataFrame([dict(prompt_id="p0", i=i, j=j, P_concise=float(i < j), P_thorough=float(i > j))
                      for i in range(8) for j in range(8) if i != j])
    # reward ordering planted = concise utility -> tau = +1; reversed -> -1
    for sign, want in ((1, 1.0), (-1, -1.0)):
        lp_pol = sign * Y["p0"]["uB"] / evaluation.BETA
        scores = pd.DataFrame(dict(prompt_id="p0", level=range(8), lp_pol=lp_pol, lp_ref=0.0))
        R = evaluation.reward_metrics(Y, scores, 0.0, P)
        assert np.isclose(R.tau_reward.iloc[0], want)
        assert np.isclose(R.accuracy.iloc[0], 1.0 if sign == 1 else 0.0)       # w = 0: concise preferences
