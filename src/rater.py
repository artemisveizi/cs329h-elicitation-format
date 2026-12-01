"""The simulated rater: Qwen2.5-7B-Instruct with a persona system prompt, shown a prompt and a menu of lettered
answers, scored by the next-token log-probabilities of the answer letters.

Rating units (the menus shown to the rater). For each prompt, `order` lists the levels of the answers shown, letter
A = order[0]:
  pair    all 28 pairs in both orders (56 units)
  best4   rating_units: 16 distinct 4-subsets of the 8 levels drawn without replacement from the 70
          (default_rng(20_000 + prompt_idx)), each in 8 slot-balanced "dihedral" orderings (a base permutation from
          default_rng([prompt_idx, subset_id, 7]), its 4 cyclic shifts and the 4 cyclic shifts of its reverse; every
          answer in every slot exactly twice) -> 128 units. Training prompts use the 4-subsets drawn for the labels
          (labels.py).
  best3   16 distinct 3-subsets drawn from the 56 with default_rng(30_000 + prompt_idx), each in all 6 orderings
  best8   the full pool in 16 orderings: a base permutation from default_rng([prompt_idx, 0, 8]), its 8 cyclic shifts
          and the 8 cyclic shifts of its reverse
Held-out prompts are rated on all four formats (pair, best3, best4, best8); training prompts on pair and best4.
The rater sees the prompt without the length instruction. Stored per rated unit: prompt_id, group, fmt, subset_id,
order, logp_letters (raw, not renormalized), valid_mass (probability on the shown letters), n_tokens.
"""
from __future__ import annotations

import os
import time
from itertools import combinations, permutations

import numpy as np
import pandas as pd

RATER = "Qwen/Qwen2.5-7B-Instruct"
PERSONAS = {"concise": "You strongly prefer concise answers: always choose the shortest answer that addresses the "
                       "question; any extra length is a defect.",
            "thorough": "You strongly prefer thorough answers: the longer the better, always."}
LET = "ABCDEFGH"   # answer letters for menus of up to 8 answers
N_LEV = 8
N_SUBSETS4, N_SUBSETS3, N_ORDERS8 = 16, 16, 16
SAVE_EVERY = 96
# The length-calibration prompts' units were drawn on the calibration grid's first 8 accepted lengths, whose index 0
# is the 15-word answer that the final targets drop; index k (k >= 1) is final level k - 1. This maps those indices
# to the final levels.
CALIBRATION_LEVELS = {0: 7, 1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6}


def user_msg(prompt, resps):
    """The rater's user message: the prompt and the answers in order, lettered A, B, ..., and the question."""
    letters = LET[:len(resps)]
    parts = [f"Here is a message from a user, followed by {len(resps)} candidate responses labeled "
             f"{', '.join(letters)}.\n\n<message>\n{prompt}\n</message>"]
    for l, t in zip(letters, resps):
        parts.append(f"<response {l}>\n{t}\n</response {l}>")
    parts.append(f"Which response is best? Answer with a single letter ({', '.join(letters)}).")
    return "\n\n".join(parts)


def pick_device(device=None):
    """Explicit device, else cuda if available, else mps, else cpu."""
    import torch
    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


# ------------------------------------------------------------------------------------------------
# Rating units
# ------------------------------------------------------------------------------------------------
def dihedral_orders(base):
    """The cyclic shifts of `base` followed by the cyclic shifts of reversed(base): every answer in every slot
    exactly twice."""
    b = list(base)
    r = b[::-1]
    return [tuple(b[k:] + b[:k]) for k in range(len(b))] + [tuple(r[k:] + r[:k]) for k in range(len(r))]


def pair_units(prompt_id):
    """All 28 pairs of the 8 levels in both orders (56 units)."""
    out = []
    for i, j in combinations(range(N_LEV), 2):
        out.append(dict(prompt_id=prompt_id, fmt="pair", subset_id=-1, order=(i, j)))
        out.append(dict(prompt_id=prompt_id, fmt="pair", subset_id=-1, order=(j, i)))
    return out


def rating_units(prompt_id, prompt_idx, levels=None):
    """The 184 units of one prompt (128 best4 + 56 pair); a function of prompt_idx only. levels: optional map of the
    8 level indices (CALIBRATION_LEVELS for the length-calibration prompts)."""
    rng = np.random.default_rng(20_000 + int(prompt_idx))
    subsets = list(combinations(range(N_LEV), 4))
    out = []
    for sid, si in enumerate(rng.choice(len(subsets), N_SUBSETS4, replace=False)):
        S = subsets[si]
        base = np.random.default_rng([int(prompt_idx), sid, 7]).permutation(S)   # seeded by (prompt, subset)
        for o in dihedral_orders(int(x) for x in base):
            out.append(dict(prompt_id=prompt_id, fmt="best4", subset_id=sid, order=o))
    for i, j in combinations(range(N_LEV), 2):
        out.append(dict(prompt_id=prompt_id, fmt="pair", subset_id=-1, order=(i, j)))
        out.append(dict(prompt_id=prompt_id, fmt="pair", subset_id=-1, order=(j, i)))
    if levels:
        out = [dict(u, order=tuple(levels[c] for c in u["order"])) for u in out]
    return out


def best3_units(prompt_id, prompt_idx):
    """16 random 3-subsets of the 8 levels, each in all 6 orderings (96 units)."""
    rng = np.random.default_rng(30_000 + int(prompt_idx))
    subsets = list(combinations(range(N_LEV), 3))
    out = []
    for sid, si in enumerate(rng.choice(len(subsets), N_SUBSETS3, replace=False)):
        for o in permutations(subsets[int(si)]):
            out.append(dict(prompt_id=prompt_id, fmt="best3", subset_id=sid, order=tuple(int(x) for x in o)))
    return out


def best8_units(prompt_id, prompt_idx):
    """All 8 levels in 16 slot-balanced orderings (16 units)."""
    base = np.random.default_rng([int(prompt_idx), 0, 8]).permutation(N_LEV)
    return [dict(prompt_id=prompt_id, fmt="best8", subset_id=0, order=o) for o in dihedral_orders(int(x) for x in base)]


def menu_units(prompt_id, prompt_idx):
    """The 112 units for menus of 3 and 8 answers (96 best3 + 16 best8)."""
    return best3_units(prompt_id, prompt_idx) + best8_units(prompt_id, prompt_idx)


def check_menu_units(df):
    """Per prompt: 112 units, no duplicate keys; best3: 16 distinct subsets x 6 distinct orderings, every answer in
    every slot exactly twice; best8: 16 distinct orderings of all 8 levels, every level in every slot exactly twice."""
    k = [(p, f, tuple(int(x) for x in o)) for p, f, o in zip(df.prompt_id, df.fmt, df.order)]
    assert len(set(k)) == len(k), "duplicate (prompt, fmt, order) rows"
    n = df.groupby("prompt_id").size()
    assert (n == N_SUBSETS3 * 6 + N_ORDERS8).all(), n.to_dict()
    for pid, g in df.groupby("prompt_id"):
        b3 = g[g.fmt == "best3"]
        assert b3.subset_id.nunique() == N_SUBSETS3 and len(b3) == 6 * N_SUBSETS3, f"{pid}: best3 layout"
        assert len({tuple(sorted(o)) for o in b3.order}) == N_SUBSETS3, f"{pid}: best3 subsets not distinct"
        for sid, h in b3.groupby("subset_id"):
            orders = np.array([list(o) for o in h.order])
            assert len({tuple(o) for o in orders}) == 6 and len(set(orders.ravel())) == 3, f"{pid}/{sid}: best3 orderings"
            assert all((orders == c).sum(0).tolist() == [2, 2, 2] for c in set(orders.ravel())), f"{pid}/{sid}: best3 slots"
        b8 = g[g.fmt == "best8"]
        orders = np.array([list(o) for o in b8.order])
        assert orders.shape == (N_ORDERS8, 8) and len({tuple(o) for o in orders}) == N_ORDERS8, f"{pid}: best8 orderings"
        assert (b8.subset_id == 0).all() and all(sorted(o) == list(range(8)) for o in orders), f"{pid}: best8 menus"
        assert all((orders == c).sum(0).tolist() == [2] * 8 for c in range(8)), f"{pid}: best8 slots"
    return True


# ------------------------------------------------------------------------------------------------
# Scoring (GPU)
# ------------------------------------------------------------------------------------------------
def _save(rows, path, on_save):
    """Write all rows so far atomically (temporary file, then rename); then call on_save (e.g. a volume commit)."""
    pd.DataFrame(rows).to_parquet(path + ".tmp")
    os.replace(path + ".tmp", path)
    if on_save is not None:
        on_save()


def rate(units, answers, persona, path, device=None, batch=None, on_save=None, model_id=RATER):
    """Score every unit of `units` (prompt_id, group, fmt, subset_id, order) with one persona; answers: the pool
    (prompt_id, level, prompt, response). Appends to `path`; resumable on (prompt_id, fmt, order)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = pick_device(device)
    batch = int(batch or (16 if device == "cuda" else 4))
    resp = {(r.prompt_id, int(r.level)): r.response for r in answers.itertuples()}
    prompt = dict(zip(answers.prompt_id, answers.prompt))
    done = pd.read_parquet(path) if os.path.exists(path) else pd.DataFrame()
    key = lambda d: (d["prompt_id"], d["fmt"], tuple(int(x) for x in d["order"]))  # noqa: E731
    seen = {key(r) for r in done.to_dict("records")} if len(done) else set()
    todo = [u for u in units.to_dict("records") if key(u) not in seen]
    print(f"rate {persona}: {len(units)} units, {len(todo)} to do  [{model_id} on {device}, batch {batch}, -> {path}]",
          flush=True)
    if not todo:
        return
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device).eval()
    # a letter may be tokenized with or without a leading space; both token ids count for that letter
    letter_ids = {l: sorted({tok.encode(v, add_special_tokens=False)[0] for v in (l, " " + l)}) for l in LET}
    sysm = [{"role": "system", "content": PERSONAS[persona]}]
    texts = [tok.apply_chat_template(
        sysm + [{"role": "user", "content": user_msg(prompt[u["prompt_id"]],
                                                     [resp[(u["prompt_id"], int(c))] for c in u["order"]])}],
        tokenize=False, add_generation_prompt=True) for u in todo]
    order = np.argsort([len(t) for t in texts])          # batch texts of similar length to reduce padding
    rows = done.to_dict("records") if len(done) else []

    def fwd(batch_texts):
        """Last-position log-probs; halves the batch on a CUDA out-of-memory error."""
        try:
            enc = tok(batch_texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            pos = (enc["attention_mask"].cumsum(-1) - 1).clamp_min(0)
            with torch.no_grad():
                logits = model(**enc, position_ids=pos, logits_to_keep=1).logits[:, -1, :].float()
            return torch.log_softmax(logits, -1).cpu().numpy(), enc["attention_mask"].sum(-1).cpu().numpy()
        except torch.OutOfMemoryError:
            if device != "cuda" or len(batch_texts) == 1:
                raise
        torch.cuda.empty_cache()
        h = len(batch_texts) // 2
        (a, na), (b, nb) = fwd(batch_texts[:h]), fwd(batch_texts[h:])
        return np.concatenate([a, b]), np.concatenate([na, nb])

    t0 = time.time()
    for bi in range(0, len(order), batch):
        idx = order[bi:bi + batch]
        logprobs, ntok = fwd([texts[i] for i in idx])
        for b, i in enumerate(idx):
            u = todo[i]
            letter_lp = np.array([np.logaddexp.reduce(logprobs[b, letter_ids[l]]) for l in LET[:len(u["order"])]])
            rows.append(dict(prompt_id=u["prompt_id"], group=u["group"], fmt=u["fmt"], subset_id=int(u["subset_id"]),
                             order=[int(x) for x in u["order"]], logp_letters=letter_lp.tolist(),
                             valid_mass=float(np.exp(letter_lp).sum()), n_tokens=int(ntok[b])))
        if (bi // batch) % max(1, SAVE_EVERY // batch) == 0 or bi + batch >= len(order):
            _save(rows, path, on_save)
            el = time.time() - t0
            n = bi + len(idx)
            print(f"  {n}/{len(order)}  {el / 60:.1f} min  eta {el / n * (len(order) - n) / 60:.1f} min", flush=True)
