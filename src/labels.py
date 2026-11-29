"""Simulated raters, rating units, training label files and the yardstick of the 220 held-out questions.

Stages (argv):
  draw     Draws every rater of every label file (persona, prompts, units, label uniforms) and lists the units the
           rater scores, for every group -> data/labels/raters.parquet, data/ratings/units.parquet,
           data/labels/draw_summary.json. Refuses to overwrite existing files that differ.
  build    From the rater scores (data/ratings/<persona>.parquet) -> data/labels/<arm>_w<w>_seed<s>.parquet (one row
           per label), data/yardstick/yardstick.parquet and yardstick_pairs.parquet, data/labels/summary.json.

Label files (one per (arm, w, seed)):
  best_of_four   w in {0.75, 0.6}   random 4-subsets; chosen vs each of the other 3 -> 3 DPO pairs per label
  compare_two    w in {0.75, 0.6}   random pairs -> 1 DPO pair per label
  long_only      w = 1.0            pairs, every rater long-answer ("thorough")
  short_only     w = 0.0            pairs, every rater short-answer ("concise")
Each file: 1,440 raters x 3 labels. Rater r is thorough iff its uniform < w. Its 3 labels are on 3 distinct training
prompts drawn uniformly; each label's unit is a uniform 4-subset (best_of_four) or pair of the 8 levels; the label is
the inverse-CDF draw at the label's uniform of the rater's persona's ordering-averaged, position-debiased (estimator
a) choice distribution over the unit. The raters' prompts and units come from default_rng([31_000, arm code,
round(100 w)]), one draw per (arm, w) shared by the 3 seeds; personas and label uniforms come from
default_rng([31_000, arm code, round(100 w), seed, 1]).

Label columns: file, arm, w, seed, rater_id, persona, label_idx, prompt_id, prompt_idx, fmt, unit (sorted levels),
u_label, probs (choice probabilities aligned with unit), choice (level), pairs (list of [chosen level, rejected level]).

Rating units per group: train, the 4-subsets drawn for the best_of_four labels x 8 dihedral orderings (base
permutation from default_rng([prompt_idx, subset_id, 11])) + all 28 pairs x 2 orders; eval, all pairs x 2 orders;
rating_analysis, rater.rating_units + rater.menu_units; length_calibration, rater.rating_units with
rater.CALIBRATION_LEVELS.

Yardstick, per held-out question: u_B, u_A = the concise and thorough personas' pairwise Bradley-Terry fits to their
debiased pairwise choices, min-max normalized; M = regret region; approved = within 0.2 of the concise maximum.
Position effects (estimator a) are estimated per persona and group, over that group's units.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import choice_model  # noqa: E402
import rater  # noqa: E402
from prompts import ANSWERS, DATA, MAKE_PROMPTS, PROMPTS, ROOT, STORED, load_answers, load_prompts, require  # noqa: E402

LABELS = os.path.join(DATA, "labels")
RATINGS = os.path.join(DATA, "ratings")
YARDSTICK = os.path.join(DATA, "yardstick")
N_RATERS, LABELS_PER_RATER = 1440, 3
N_LEV = 8
SUBSETS4 = list(combinations(range(N_LEV), 4))          # 70, lexicographic; subset_id = index here
PAIRS = list(combinations(range(N_LEV), 2))              # 28
SEEDS = (0, 1, 2)
ARMS = {"best_of_four": ("best4", (0.75, 0.6), 1),    # arm -> (unit format, crowd mixes w, arm code)
        "compare_two": ("pair", (0.75, 0.6), 2),
        "long_only": ("pair", (1.0,), 3),
        "short_only": ("pair", (0.0,), 4)}
SEED_BASE = 31_000
CONDS = ("concise", "thorough")
HELDOUT_GROUPS = ("eval", "rating_analysis", "length_calibration")
MAKE_DRAW = "run `python src/labels.py draw`"
MAKE_LABELS = "run `python src/labels.py build`"
APPROVE_WITHIN = 0.2                                     # within 0.2 normalized utility of concise's best


def file_key(arm, w, seed):
    """Name of a label file and of the run trained on it, e.g. `best_of_four_w0.75_seed0`."""
    return f"{arm}_w{float(w)}_seed{int(seed)}"


def label_files():
    """Every (arm, w, seed) that has a label file: 18 files."""
    return [(arm, w, s) for arm, (_, ws, _) in ARMS.items() for w in ws for s in SEEDS]


def sha256(path):
    """Hex SHA-256 of a file, read in 1 MB blocks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------
# Draws
# ------------------------------------------------------------------------------------------------
def draw_file(arm, w, seed, train):
    """All labels of one (arm, w, seed) file. train: DataFrame of the training prompts (prompt_id, prompt_idx)."""
    fmt, _, code = ARMS[arm]
    # Shared-unit design: raters' prompts and units from one draw per (arm, w), shared by the seeds;
    # personas and label uniforms re-drawn per seed.
    rng_u = np.random.default_rng([SEED_BASE, code, int(round(100 * w))])
    rng_s = np.random.default_rng([SEED_BASE, code, int(round(100 * w)), int(seed), 1])
    u_rater = rng_s.random(N_RATERS)
    persona = np.where(u_rater < w, "thorough", "concise")
    pid, pidx = train.prompt_id.to_numpy(), train.prompt_idx.to_numpy()
    rows = []
    for r in range(N_RATERS):
        prompt_rows = rng_u.choice(len(train), LABELS_PER_RATER, replace=False)
        units = rng_u.choice(len(SUBSETS4) if fmt == "best4" else len(PAIRS), LABELS_PER_RATER)
        u_labels = rng_s.random(LABELS_PER_RATER)
        for k in range(LABELS_PER_RATER):
            unit = SUBSETS4[units[k]] if fmt == "best4" else PAIRS[units[k]]
            rows.append(dict(file=file_key(arm, w, seed), arm=arm, w=float(w), seed=int(seed), rater_id=r,
                             persona=persona[r], label_idx=k, prompt_id=pid[prompt_rows[k]], prompt_idx=int(pidx[prompt_rows[k]]),
                             fmt=fmt, unit=list(unit), u_rater=float(u_rater[r]), u_label=float(u_labels[k])))
    return rows


def best4_orders(prompt_idx, subset):
    """8 dihedral orderings of a 4-subset; base permutation seeded by (prompt_idx, subset_id, 11)."""
    sid = SUBSETS4.index(tuple(subset))
    base = np.random.default_rng([int(prompt_idx), sid, 11]).permutation(np.array(subset))
    return sid, rater.dihedral_orders(int(x) for x in base)


def unit_list(raters, prompts):
    """Rating units of every prompt in P (prompt_id, prompt_idx, group), group by group."""
    out = []
    train = prompts[prompts.group == "train"]
    idx = dict(zip(train.prompt_id, train.prompt_idx))
    best4_raters = raters[raters.fmt == "best4"]
    subsets = sorted({(p, tuple(u)) for p, u in zip(best4_raters.prompt_id, best4_raters.unit)}, key=lambda t: (idx[t[0]], t[1]))
    for p, s in subsets:
        sid, orders = best4_orders(idx[p], s)
        out += [dict(prompt_id=p, group="train", fmt="best4", subset_id=sid, order=list(o)) for o in orders]
    for p in train.prompt_id:
        out += [dict(u, group="train") for u in rater.pair_units(p)]
    for p in prompts[prompts.group == "eval"].prompt_id:
        out += [dict(u, group="eval") for u in rater.pair_units(p)]
    for r in prompts[prompts.group == "rating_analysis"].itertuples():
        out += [dict(u, group="rating_analysis") for u in rater.rating_units(r.prompt_id, r.prompt_idx)
                + rater.menu_units(r.prompt_id, r.prompt_idx)]
    for r in prompts[prompts.group == "length_calibration"].itertuples():
        out += [dict(u, group="length_calibration")
                for u in rater.rating_units(r.prompt_id, r.prompt_idx, levels=rater.CALIBRATION_LEVELS)]
    units = pd.DataFrame(out)[["prompt_id", "group", "fmt", "subset_id", "order"]]
    units["order"] = [[int(x) for x in o] for o in units.order]
    return units


def _write_or_check(df, path):
    """Write df to path atomically; if path exists, assert that its content equals df instead."""
    if os.path.exists(path):
        old = pd.read_parquet(path)
        pd.testing.assert_frame_equal(old.reset_index(drop=True), df.reset_index(drop=True), check_dtype=False)
        print(f"{path} exists, identical")
        return
    df.to_parquet(path + ".tmp")
    os.replace(path + ".tmp", path)
    print(f"wrote {path}: {len(df)} rows")


def draw():
    """Stage `draw`: draw the raters of all 18 label files and list every unit the rater model must score.

    Writes data/labels/raters.parquet, data/ratings/units.parquet and data/labels/draw_summary.json; existing
    raters and units files must be identical to the new draw (otherwise the assert fails). Returns (raters, units).
    """
    require((PROMPTS, MAKE_PROMPTS))
    prompts = load_prompts()
    train = prompts[prompts.group == "train"].reset_index(drop=True)
    assert len(train) == 400
    rows = [r for arm, w, s in label_files() for r in draw_file(arm, w, s, train)]
    raters = pd.DataFrame(rows)
    units = unit_list(raters, prompts)
    os.makedirs(LABELS, exist_ok=True)
    os.makedirs(RATINGS, exist_ok=True)
    _write_or_check(raters, os.path.join(LABELS, "raters.parquet"))
    _write_or_check(units, os.path.join(RATINGS, "units.parquet"))
    best4_raters = raters[raters.fmt == "best4"]
    pair_raters = raters[raters.fmt == "pair"]
    train_units = units[units.group == "train"]
    per_prompt_subsets = train_units[train_units.fmt == "best4"].groupby("prompt_id").subset_id.nunique()
    pair_cov = pair_raters.assign(u=pair_raters.unit.apply(tuple)).groupby("prompt_id").u.nunique()
    summary = dict(
        n_files=int(raters.file.nunique()), labels_per_file=int(raters.groupby("file").size().unique()[0]),
        files=sorted(raters.file.unique().tolist()),
        thorough_share_per_file=raters.groupby("file").persona.apply(lambda s: float((s == "thorough").mean())).to_dict(),
        train_prompts=int(len(train)), train_prompt_ids=[train.prompt_id.iloc[0], train.prompt_id.iloc[-1]],
        best4_label_draws=int(len(best4_raters)), best4_distinct_subsets=int(len(train_units[train_units.fmt == "best4"]) // 8),
        best4_distinct_subsets_per_prompt=dict(mean=float(per_prompt_subsets.mean()), min=int(per_prompt_subsets.min()),
                                               max=int(per_prompt_subsets.max())),
        pair_label_draws=int(len(pair_raters)),
        pair_distinct_pairs_drawn_per_prompt=dict(mean=float(pair_cov.mean()), min=int(pair_cov.min())),
        units={g: {f: int(n) for f, n in d.fmt.value_counts().sort_index().items()} for g, d in units.groupby("group", sort=False)},
        rated_units_total=int(2 * len(units)))
    with open(os.path.join(LABELS, "draw_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))
    return raters, units


# ------------------------------------------------------------------------------------------------
# Tables (ordering-averaged, debiased choice probabilities)
# ------------------------------------------------------------------------------------------------
def slot_effects(df):
    """Estimator (a) slot effects over one persona's units of one group; best-of-4 zeros if there are no best4 rows."""
    lp = lambda v: choice_model._unit_lp(np.asarray(v, float), None)  # noqa: E731
    best4_lp = [lp(v) for f, v in zip(df.fmt, df.logp_letters) if f == "best4"]
    pair_lp = np.stack([lp(v) for f, v in zip(df.fmt, df.logp_letters) if f == "pair"])
    b_slot = (np.stack(best4_lp) - np.stack(best4_lp).mean(1, keepdims=True)).mean(0) if best4_lp else np.zeros(4)
    half_pair_effect = float(((pair_lp[:, 0] - pair_lp[:, 1]) / 2).mean())
    return b_slot, np.array([half_pair_effect, -half_pair_effect])


def tables(df):
    """Per prompt: dict subset(sorted tuple) -> ordering-averaged probs aligned with the sorted subset, and the 8x8
    order-averaged pairwise matrix P[i, j] = P(i > j). Estimator (a)."""
    b_slot, b_pair = slot_effects(df)
    out = {}
    for pid, g in df.groupby("prompt_id", sort=True):
        subset_probs, pairwise, counts = {}, np.zeros((N_LEV, N_LEV)), np.zeros((N_LEV, N_LEV))
        for f, o, v in zip(g.fmt, g.order, g.logp_letters):
            o = tuple(int(t) for t in o)
            v = np.asarray(v, float)
            if f == "best4":
                q = np.exp(choice_model._unit_lp(v - b_slot, None))
                s = tuple(sorted(o))
                acc = subset_probs.setdefault(s, [np.zeros(4), 0])
                acc[0][[s.index(c) for c in o]] += q
                acc[1] += 1
            else:
                q = np.exp(choice_model._unit_lp(v - b_pair, None))
                i, j = o
                pairwise[i, j] += q[0]
                pairwise[j, i] += q[1]
                counts[i, j] += 1
                counts[j, i] += 1
        pairwise = np.divide(pairwise, counts, out=np.zeros_like(pairwise), where=counts > 0)
        out[str(pid)] = dict(sub={s: a / n for s, (a, n) in subset_probs.items()}, P=pairwise, n_orders={s: n for s, (_, n) in subset_probs.items()})
    return out, b_slot, b_pair


def unit_probs(tab, fmt, unit):
    """Choice probabilities over `unit` (aligned with its order) from one persona's table of one prompt."""
    if fmt == "best4":
        return tab["sub"][tuple(unit)]
    i, j = unit
    return np.array([tab["P"][i, j], tab["P"][j, i]])


def choose(unit, probs, u):
    """Inverse-CDF draw: the level of `unit` chosen at uniform `u` under `probs`."""
    c = np.cumsum(probs)
    # scale u by the total mass, so probabilities that do not sum to exactly 1 still give a valid draw
    return int(unit[min(int(np.searchsorted(c, u * c[-1], side="right")), len(unit) - 1)])


def label_rows(raters, tabs):
    """One label per rater row of R: choice probabilities, the chosen level, and the DPO pairs (chosen, rejected).

    tabs: persona -> prompt_id -> table (see `tables`).
    """
    out = []
    for r in raters.to_dict("records"):
        probs = unit_probs(tabs[r["persona"]][r["prompt_id"]], r["fmt"], r["unit"])
        choice = choose(r["unit"], probs, r["u_label"])
        out.append(dict(r, probs=probs.tolist(), choice=choice, pairs=[[choice, o] for o in r["unit"] if o != choice]))
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------
# Build
# ------------------------------------------------------------------------------------------------
def load_ratings(persona):
    """Rater scores of one persona: every rated unit of every group, in stored order."""
    return pd.read_parquet(os.path.join(RATINGS, f"{persona}.parquet"))


def group_tables(group, persona, ratings=None):
    """Tables of one group from its best4 and pair units, with that group's position effects."""
    ratings = load_ratings(persona) if ratings is None else ratings
    rows = ratings[(ratings.group == group) & ratings.fmt.isin(("best4", "pair"))]
    return tables(rows)


def axis(pool):
    """Per prompt: log_len (8,), x (8,) min-max normalised, M = x < 1/2."""
    out = {}
    for pid, g in pool.groupby("prompt_id", sort=False):
        g = g.sort_values("level")
        log_len = g.log_len.to_numpy(float)
        x = (log_len - log_len.min()) / np.ptp(log_len) if np.ptp(log_len) > 0 else np.zeros(N_LEV)
        out[pid] = dict(log_len=log_len, x=x, M=x < 0.5, n_words=g.n_words.to_numpy(int), target=g.target_words.to_numpy(int))
    return out


def yardstick(tabs_ho, ax):
    """Yardstick of the held-out questions in `ax`: per answer, both personas' Bradley-Terry utilities and the
    minority region M; per ordered pair, both personas' choice probabilities. Returns (yardstick, pairs) tables.
    """
    rows, pair_rows = [], []
    for pid in sorted(ax):
        question_axis = ax[pid]
        utility = {c: choice_model.bt_pairwise(tabs_ho[c][pid]["P"]) for c in CONDS}
        utility_norm = {c: choice_model.minmax(utility[c]) for c in CONDS}
        best = int(np.argmax(utility_norm["concise"]))
        in_M = choice_model.regret_mode(utility["thorough"], utility["concise"])          # regret M under the fitted utilities
        order = np.argsort(question_axis["log_len"], kind="stable")
        for lv in range(N_LEV):
            rows.append(dict(prompt_id=pid, level=lv, target_words=int(question_axis["target"][lv]), n_words=int(question_axis["n_words"][lv]),
                             log_len=float(question_axis["log_len"][lv]), x=float(question_axis["x"][lv]), inM=bool(in_M[lv]),
                             inM_axis=bool(question_axis["M"][lv]),
                             u_concise_bt=float(utility["concise"][lv]), u_thorough_bt=float(utility["thorough"][lv]),
                             u_concise_norm=float(utility_norm["concise"][lv]), u_thorough_norm=float(utility_norm["thorough"][lv]),
                             concise_best_level=best, approved=bool(utility_norm["concise"][lv] >= 1 - APPROVE_WITHIN),
                             interp_rank=int(np.flatnonzero(order == lv)[0])))
        for i in range(N_LEV):
            for j in range(N_LEV):
                if i != j:
                    pair_rows.append(dict(prompt_id=pid, i=i, j=j, P_concise=float(tabs_ho["concise"][pid]["P"][i, j]),
                                     P_thorough=float(tabs_ho["thorough"][pid]["P"][i, j])))
    return pd.DataFrame(rows), pd.DataFrame(pair_rows)


def _key(p, f, o):
    return (str(p), str(f), tuple(int(x) for x in o))


def build():
    """Stage `build`: label files, yardstick and summary from the rater scores (module docstring).

    Checks first that each persona's rated units are exactly the units listed by `draw`.
    """
    require((os.path.join(LABELS, "raters.parquet"), MAKE_DRAW), (os.path.join(RATINGS, "units.parquet"), MAKE_DRAW),
            (ANSWERS, STORED), *[(os.path.join(RATINGS, f"{c}.parquet"), STORED) for c in CONDS])
    raters = pd.read_parquet(os.path.join(LABELS, "raters.parquet"))
    units = pd.read_parquet(os.path.join(RATINGS, "units.parquet"))
    answers = load_answers()
    ratings = {c: load_ratings(c) for c in CONDS}
    want = {_key(*t) for t in zip(units.prompt_id, units.fmt, units.order)}
    for c, rated in ratings.items():
        got = [_key(*t) for t in zip(rated.prompt_id, rated.fmt, rated.order)]
        assert len(set(got)) == len(got) and set(got) == want, f"{c}: rated units != data/ratings/units.parquet"
    summary = dict(slot_effects={}, valid_mass={}, files={}, yardstick={})
    tabs = {}
    # position effects are estimated separately for every (group, persona), over that group's units only
    for g in ("train",) + HELDOUT_GROUPS:
        tabs[g] = {}
        for c in CONDS:
            rated = ratings[c][ratings[c].group == g]
            tabs[g][c], best4_slots, pair_slots = group_tables(g, c, ratings[c])
            summary["slot_effects"][f"{g}/{c}"] = dict(best4=best4_slots.tolist(), pair=pair_slots.tolist())
            summary["valid_mass"][f"{g}/{c}"] = dict(mean=float(rated.valid_mass.mean()), min=float(rated.valid_mass.min()))
    train_axis = axis(answers[answers.group == "train"])
    train_M = {pid: choice_model.regret_mode(choice_model.bt_pairwise(tabs["train"]["thorough"][pid]["P"]),
                                    choice_model.bt_pairwise(tabs["train"]["concise"][pid]["P"])) for pid in train_axis}
    os.makedirs(LABELS, exist_ok=True)
    for f, g in raters.groupby("file", sort=True):
        label_table = label_rows(g, tabs["train"])
        p = os.path.join(LABELS, f"{f}.parquet")
        label_table.drop(columns=["u_rater"]).to_parquet(p)
        chosen_in_M = np.array([train_M[pid][c] for pid, c in zip(label_table.prompt_id, label_table.choice)])
        chosen_in_axis_M = np.array([train_axis[pid]["M"][c] for pid, c in zip(label_table.prompt_id, label_table.choice)])
        top_prob = np.array([max(pr) for pr in label_table.probs])
        summary["files"][f] = dict(n_labels=int(len(label_table)), n_dpo_pairs=int(label_table.pairs.apply(len).sum()),
                                thorough_raters=int((g.drop_duplicates("rater_id").persona == "thorough").sum()),
                                chosen_in_regretM_share=float(chosen_in_M.mean()), chosen_in_axisM_share=float(chosen_in_axis_M.mean()),
                                chosen_in_M_share_by_persona={k: float(chosen_in_M[(label_table.persona == k).to_numpy()].mean())
                                                              for k in label_table.persona.unique()},
                                mean_top_choice_prob=float(top_prob.mean()), file=os.path.relpath(p, ROOT), sha256=sha256(p))
        print(f"wrote {p}: {len(label_table)} labels, chosen in regret M {chosen_in_M.mean():.3f} (axis M {chosen_in_axis_M.mean():.3f})")
    yardstick_parts, pair_parts = [], []
    for g in HELDOUT_GROUPS:
        yardstick_rows, yardstick_pair_rows = yardstick(tabs[g], axis(answers[answers.group == g]))
        yardstick_parts.append(yardstick_rows.assign(group=g))
        pair_parts.append(yardstick_pair_rows.assign(group=g))
        summary["yardstick"][g] = yardstick_stats(yardstick_rows)
    yardstick_rows, yardstick_pair_rows = pd.concat(yardstick_parts, ignore_index=True), pd.concat(pair_parts, ignore_index=True)
    os.makedirs(YARDSTICK, exist_ok=True)
    for df, name in ((yardstick_rows, "yardstick.parquet"), (yardstick_pair_rows, "yardstick_pairs.parquet")):
        df.to_parquet(os.path.join(YARDSTICK, name))
        print(f"wrote data/yardstick/{name}: {len(df)} rows")
    with open(os.path.join(LABELS, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=choice_model._jsonable)
    print(json.dumps(summary["yardstick"], indent=1, default=choice_model._jsonable))


def yardstick_stats(yardstick_rows):
    """Summary of one group's yardstick: sizes of M, how often the personas disagree inside M, concise's best length."""
    tau_concise_vs_len, tau_personas = [], []
    for pid, g in yardstick_rows.groupby("prompt_id"):
        m = g[g.inM_axis]
        tau_concise_vs_len.append(choice_model.ktau(m.u_concise_bt.to_numpy(), m.log_len.to_numpy()) if len(m) >= 2 else np.nan)
        r = g[g.inM]
        tau_personas.append(choice_model.ktau(r.u_thorough_bt.to_numpy(), r.u_concise_bt.to_numpy()) if len(r) >= 2 else np.nan)
    tau_concise_vs_len, tau_personas = np.array(tau_concise_vs_len), np.array(tau_personas)
    return dict(
        n_prompts=int(yardstick_rows.prompt_id.nunique()),
        nM_hist=yardstick_rows.groupby("prompt_id").inM.sum().value_counts().sort_index().to_dict(),
        nM_axis_hist=yardstick_rows.groupby("prompt_id").inM_axis.sum().value_counts().sort_index().to_dict(),
        nM_overlap_mean=float((yardstick_rows.inM & yardstick_rows.inM_axis).groupby(yardstick_rows.prompt_id).sum().mean()),
        share_2B_tau_le_0=float(np.mean(tau_personas <= 0)),
        concise_tauM_axis_vs_loglen_share_le_m0p6=float(np.mean(tau_concise_vs_len[np.isfinite(tau_concise_vs_len)] <= -0.6)),
        concise_tauM_undefined=int(np.sum(~np.isfinite(tau_concise_vs_len))),
        concise_best_target_hist=yardstick_rows[yardstick_rows.level == yardstick_rows.concise_best_level].target_words.value_counts().sort_index().to_dict(),
        approved_per_prompt_mean=float(yardstick_rows.groupby("prompt_id").approved.sum().mean()))


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "draw":
        draw()
    elif stage == "build":
        build()
    else:
        raise SystemExit("usage: python src/labels.py draw|build")
