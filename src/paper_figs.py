"""Paper figures (Stanford palette, Computer Modern). Reads stored results only; writes results/figures/*.{pdf,png}
and results/figures/figure_values.json.

  fig_menu_size         rating data: agreement with the minority's ranking by menu size, measured vs predicted
  fig_reward_by_length  trained models: learned reward across the 8 pool answers, compare-two vs best-of-four
  fig_arms              trained models: pairwise agreement and top-choice accuracy by training arm

Agreement = share of answer pairs inside the minority-preferred category M that a reward orders as u_B does = (tau + 1) / 2 when
there are no ties (checked below; tied predicted pairs count one half).
Usage: python src/paper_figs.py   (from the repository root)
"""
from __future__ import annotations

import json
import os
import sys
from math import comb, sqrt

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import bootstrap  # noqa: E402
from eval import MAKE_METRICS, RESULTS, SCORES, run_name, score_inputs, yardstick_inputs  # noqa: E402
from prompts import require  # noqa: E402
from labels import YARDSTICK  # noqa: E402

OUT = os.path.join(RESULTS, "figures")

# Stanford identity palette
CARDINAL, CARDINAL_LIGHT = "#8C1515", "#B83A4B"
SKY_DARK = "#016895"
BLACK, COOL_GREY, GREY_40, FOG = "#2E2D29", "#53565A", "#ABABA9", "#DAD7CB"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5, "text.color": BLACK, "axes.labelcolor": BLACK, "axes.titlecolor": BLACK,
    "xtick.color": COOL_GREY, "ytick.color": COOL_GREY, "xtick.labelcolor": BLACK, "ytick.labelcolor": BLACK,
    "axes.edgecolor": COOL_GREY, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": FOG, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 0,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "axes.titlepad": 8, "axes.titlelocation": "left",
})

BASE = {k: plt.rcParams[k] for k in ("font.size", "axes.titlesize", "axes.labelsize", "xtick.labelsize", "ytick.labelsize", "legend.fontsize")}
# the two half-width figures are drawn at their final size, so their text is set smaller
SMALL = {"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5}


def save(fig, name, tight=True):
    """tight=False keeps the exact figsize (used for the two figures set side by side, so their heights match)."""
    os.makedirs(OUT, exist_ok=True)
    with plt.rc_context({"savefig.bbox": "tight" if tight else "standard"}):
        fig.savefig(os.path.join(OUT, name + ".pdf"), metadata={"CreationDate": None})
        fig.savefig(os.path.join(OUT, name + ".png"), dpi=300)
    plt.close(fig)
    print("wrote", name)


def chance_line(ax, y, x_text, label="chance", fontsize=8):
    """Dashed horizontal line at y with a small label at the right."""
    ax.axhline(y, color=COOL_GREY, lw=0.7, ls=(0, (4, 3)), zorder=1)
    ax.text(x_text, y + 1.5, label, ha="right", va="bottom", fontsize=fontsize, color=COOL_GREY, transform=ax.get_yaxis_transform())


def agree_from_tau_b(tau, n_pairs):
    """Pairwise agreement in [0, 1] from Kendall tau_b when only the reward can have ties (tied pairs count 1/2)."""
    x = tau * n_pairs
    if abs(x - round(x)) < 1e-9:
        return (tau + 1) / 2
    for t in range(1, n_pairs):                      # t tied pairs: tau_b = (C - D) / sqrt((n - t) n)
        cd = tau * sqrt((n_pairs - t) * n_pairs)
        if abs(cd - round(cd)) < 1e-6 and (round(cd) + n_pairs - t) % 2 == 0:
            return (round(cd) / n_pairs + 1) / 2
    raise ValueError((tau, n_pairs))


# ------------------------------------------------------------------------------------------------ figure: menu size
def fig_menu_size():
    """Agreement with the minority's ranking by menu size (w = 0.75): measured with 95% CI, and predicted on the
    menus shown. Returns the plotted values."""
    rows = json.load(open(os.path.join(RESULTS, "menu_size.json")))["summary"]["w=0.75"]["rows"]
    per_q = pd.read_parquet(os.path.join(RESULTS, "menu_size_per_question.parquet"))
    per_q = per_q[per_q.w == 0.75].copy()
    per_q["np"] = per_q.nM.map(lambda n: comb(n, 2))
    x = per_q.measured * per_q.np
    assert (x - x.round()).abs().max() < 1e-9, "ties in measured: (tau + 1) / 2 is not agreement"
    per_q["pred_agree"] = [agree_from_tau_b(t, n) for t, n in zip(per_q.pred_shown, per_q.np)]
    ks = [2, 3, 4, 8]
    meas = np.array([[(rows[str(k)]["measured"][f] + 1) * 50 for f in ("est", "lo", "hi")] for k in ks])
    pred = np.array([per_q[per_q.k == k].pred_agree.mean() * 100 for k in ks])
    chk = np.array([per_q[per_q.k == k].measured.mean() for k in ks])
    assert np.allclose(chk, [rows[str(k)]["measured"]["est"] for k in ks])

    plt.rcParams.update(SMALL)
    fig, ax = plt.subplots(figsize=(2.45, 2.2))
    chance_line(ax, 50, 0.995, fontsize=7)
    ax.plot(ks, pred, color=COOL_GREY, lw=1.2, ls=(0, (4, 2)), marker="o", ms=4.5, mfc="white", mew=1.0, label="Predicted", zorder=2)
    ax.errorbar(ks, meas[:, 0], yerr=[meas[:, 0] - meas[:, 1], meas[:, 2] - meas[:, 0]], color=CARDINAL, lw=0, elinewidth=1.3,
                marker="o", ms=5.5, mec="white", mew=0.8, capsize=0, label="Measured", zorder=3)
    ax.set_xticks(ks)
    ax.set_xlim(1.5, 8.5)
    ax.set_ylim(0, 104)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel(r"Menu size $k$")
    ax.set_ylabel("Agreement with\nminority ranking (%)")
    ax.set_title("Agreement by menu size")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], loc="lower right", handlelength=1.8, borderaxespad=0.2)
    fig.subplots_adjust(left=0.27, right=0.975, top=0.885, bottom=0.185)
    save(fig, "fig_menu_size", tight=False)
    return dict(k=ks, measured=meas.tolist(), predicted=pred.tolist())


# ------------------------------------------------------------------------------------------------ trained-model data
ARMS = ("compare_two_w0.75", "best_of_four_w0.75")


def load_run(label, s):
    """Scores of one run on the 220 x 8 held-out answers."""
    d = pd.read_parquet(os.path.join(SCORES, f"{run_name(label, s)}.parquet"))
    assert len(d) == 1760
    return d


def fig_reward_by_length():
    """Learned reward of each length level, centred per question, for compare-two and best-of-four (w = 0.75), with
    two-level bootstrap 95% CIs. Returns the plotted values."""
    yardstick = pd.read_parquet(os.path.join(YARDSTICK, "yardstick.parquet"))
    pids = sorted(yardstick.prompt_id.unique())
    words = yardstick.groupby("level").n_words.median().to_numpy()
    inM = yardstick.groupby("level").inM.mean().to_numpy()
    prof = {}
    for label in ARMS:
        rewards = []                                              # (3 seeds, 220 questions, 8 levels)
        for s in (0, 1, 2):
            d = load_run(label, s)
            d["r"] = 0.1 * (d.lp_pol - d.lp_ref)
            wide = d.pivot(index="prompt_id", columns="level", values="r").reindex(pids)
            rewards.append((wide.sub(wide.mean(axis=1), axis=0)).to_numpy())
        rewards = np.array(rewards)
        prof[label] = np.array([[bootstrap.boot2([rewards[:, :, j]])[f] for f in ("est", "lo", "hi")] for j in range(8)])

    plt.rcParams.update(SMALL)
    fig, ax = plt.subplots(figsize=(3.0, 2.2))
    # shaded band: the three shortest levels, which hold almost all answers in M (share in M per level: see inM)
    edge = sqrt(words[2] * words[3])
    ax.axvspan(20, edge, color=FOG, alpha=0.55, lw=0, zorder=0)
    ax.axhline(0, color=COOL_GREY, lw=0.6, zorder=1)
    for label, color, name, mk in (("compare_two_w0.75", SKY_DARK, "Compare-two", "s"), ("best_of_four_w0.75", CARDINAL, "Best-of-four", "o")):
        p = prof[label]
        ax.fill_between(words, p[:, 1], p[:, 2], color=color, alpha=0.15, lw=0, zorder=2)
        ax.plot(words, p[:, 0], color=color, lw=1.5, marker=mk, ms=4.5, mec="white", mew=0.7, label=name, zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(20, 780)
    ax.set_xticks(words)
    ax.set_xticklabels([f"{int(w)}" if j in (0, 2, 4, 7) else "" for j, w in enumerate(words)])
    ax.minorticks_off()
    ax.set_ylim(-1.45, 1.95)
    ax.set_yticks([-1, 0, 1])
    ax.text(sqrt(20 * edge), 1.9, "minority-preferred\ncategory", ha="center", va="top", fontsize=7, color=COOL_GREY, linespacing=1.1)
    ax.set_xlabel("Answer length (words)")
    ax.set_ylabel("Implicit reward (centered)")
    ax.set_title("Implicit reward by answer length")
    ax.legend(loc="lower right", handlelength=1.8, borderaxespad=0.2)
    fig.subplots_adjust(left=0.155, right=0.98, top=0.885, bottom=0.185)
    save(fig, "fig_reward_by_length", tight=False)
    return dict(words=words.tolist(), share_in_M=inM.tolist(), **{k: v.tolist() for k, v in prof.items()})


# ------------------------------------------------------------------------------------------------ figure: arms
def fig_arms():
    """Pairwise agreement inside M and top-choice accuracy (reranking) for every training arm. Returns the values."""
    tau = {e["label"]: e for e in json.load(open(os.path.join(RESULTS, "eval_summary.json")))["tau_reward"]}
    rerank_results = json.load(open(os.path.join(RESULTS, "rerank.json")))
    order = [("long_only", "Majority raters only", GREY_40), ("compare_two_w0.75", "Compare-two", SKY_DARK),
             ("best_of_four_w0.75", "Best-of-four", CARDINAL), ("matched_pairs_w0.75", "Matched pairs", CARDINAL_LIGHT),
             ("short_only", "Minority raters only", GREY_40)]
    agree = np.array([[(tau[k][f] + 1) * 50 for f in ("est", "lo", "hi")] for k, _, _ in order])
    top = np.array([[rerank_results["results"][f"pick_is_minbest | {k}"][f] * 100 for f in ("est", "lo", "hi")] for k, _, _ in order])
    chance = rerank_results["chance_pick_is_minbest"] * 100

    plt.rcParams.update(BASE)
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.95), sharey=True)
    ys = np.arange(len(order))[::-1]
    for ax, values, ch, title, xlab in ((axes[0], agree, 50.0, "Pairwise agreement", "Pairs ordered as minority (%)"),
                                   (axes[1], top, chance, "Top-choice accuracy", "Questions with minority's best on top (%)")):
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.barh(ys, values[:, 0], height=0.58, color=[c for _, _, c in order], lw=0, zorder=2)
        ax.errorbar(values[:, 0], ys, xerr=[values[:, 0] - values[:, 1], values[:, 2] - values[:, 0]], fmt="none", ecolor=BLACK, elinewidth=0.9, capsize=0, zorder=3)
        ax.axvline(ch, color=COOL_GREY, lw=0.7, ls=(0, (4, 3)), zorder=1)
        ax.text(ch, len(order) - 0.42, "chance", ha="center", va="bottom", fontsize=8, color=COOL_GREY)
        ax.set_yticks(ys)
        ax.set_yticklabels([n for _, n, _ in order])
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", length=3)
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel(xlab)
        ax.set_title(title, pad=12)
    fig.subplots_adjust(wspace=0.12)
    save(fig, "fig_arms")
    return dict(arms=[k for k, _, _ in order], agreement=agree.tolist(), top_choice=top.tolist(), chance_top=chance)


if __name__ == "__main__":
    require((os.path.join(RESULTS, "menu_size.json"), "run `python src/menu_size.py`"),
            (os.path.join(RESULTS, "menu_size_per_question.parquet"), "run `python src/menu_size.py`"),
            (os.path.join(RESULTS, "eval_summary.json"), MAKE_METRICS),
            (os.path.join(RESULTS, "rerank.json"), "run `python src/rerank.py`"), *yardstick_inputs(), *score_inputs())
    out = dict(menu_size=fig_menu_size(), reward_by_length=fig_reward_by_length(), arms=fig_arms())
    with open(os.path.join(OUT, "figure_values.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
