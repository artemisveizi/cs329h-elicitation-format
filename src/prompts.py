"""Prompts, length targets and the answer pool.

Prompt selection (`select`). Source: UltraChat first user turns as released in the `ultrachat.jsonl` shard of
`openbmb/UltraFeedback` (revision 40b43656...; 9,929 prompts). Steps, in order, each counted:
  1. strip whitespace, drop exact duplicates;
  2. single paragraph: drop prompts containing a newline (pasted passages, lists, dialogue, code);
  3. length 8-80 words (whitespace split);
  (steps 4-8 use the regexes CODE, TASK, LENGTH, NONTEXT, CUE defined below; case-insensitive; summaries:)
  4. code / technical: drop on ```, def , python, javascript, java, sql, regex / regular expression, function, script,
     code / coding, html, css, json, latex, program, algorithm, api, c++, c#, php, ruby, bash, shell command,
     software, database, query;
  5. non-open-ended task types: drop on translat-, calculat-, solve, equation, multiple choice, "options:", rewrite,
     paraphras-, summar-, proofread, edit, "the text", passage, article, given, "generate according", Q:, A:,
     true or false, fill in the blank, a double quote, any run of 3+ digits, "answer the following",
     "following question", "based on the", "according to the", material;
  6. explicit length or verbosity requests that would conflict with the length instruction: drop on
     "<number> words/sentences/paragraphs/pages/lines/points/tips/ways/examples/reasons/steps/ideas", word count,
     word limit, essay, brief(ly), concise, short, long, detailed, in detail, comprehensive, in-depth, thorough,
     elaborate, at least, at most, no more than, one/single sentence, list, "<one..ten|twenty> tips/ways/...";
  7. non-text deliverables: drop on sculpture, painting, drawing, logo, video, podcast, website, app, infographic,
     diagram, chart, playlist, spreadsheet, presentation, slides, poster, brochure, film, photograph, and on
     "design a(n)", "create a(n)", "develop a(n)", "build a(n)";
  8. require an open-ended cue: keep only if it starts with explain / describe / why / how can|do|does|should|has|
     have|did|is|are|might|would / what are some|the / write a(n) / compose / suggest / discuss / compare /
     recommend / in what ways, or contains explain, describe, why, how can|do|does|should, what are some, tips,
     advice, write a(n), compose, suggest, discuss, compare, recommend, idea(s), ways to, what makes,
     what is the role, what role, what impact, benefits, advantages, pros and cons, how has|have|did, in what ways.
Then sort the survivors and sample 620 without replacement with numpy default_rng(0); prompt_idx = draw order,
prompt_id = "lp%04d" % prompt_idx. Groups by prompt_idx: 0-19 length_calibration, 20-119 rating_analysis,
120-519 train, 520-619 eval. split = train for the train group, heldout for the other three (220 prompts).


Length targets (`targets`). The length-calibration prompts are answered at CANDIDATES (34 lengths, 15-600 words,
geometric) in data/pool/calibration_grid.parquet. Scanning the candidates in increasing order, the smallest is
accepted, and a candidate is accepted iff (i) its median word count over the calibration prompts is > and >= 1.4x the
median of the last accepted candidate, and (ii) its word count exceeds the last accepted candidate's on >= 80% of the
calibration prompts (paired by prompt). The targets are the 8 longest accepted candidates -> data/targets.json.

Stages (argv): select -> data/prompts.parquet; targets -> data/targets.json.
"""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.abspath(os.environ.get("B5_DATA", os.path.join(ROOT, "data")))
PROMPTS = os.path.join(DATA, "prompts.parquet")
TARGETS = os.path.join(DATA, "targets.json")
GRID = os.path.join(DATA, "pool", "calibration_grid.parquet")
ANSWERS = os.path.join(DATA, "pool", "answers.parquet")
UC_REPO, UC_REV, UC_FILE = "openbmb/UltraFeedback", "40b436560ca83a8dba36114c22ab3c66e43f6d5e", "ultrachat.jsonl"
SEED = 0
GROUPS = [("length_calibration", 20), ("rating_analysis", 100), ("train", 400), ("eval", 100)]
SPLIT = {"length_calibration": "heldout", "rating_analysis": "heldout", "train": "train", "eval": "heldout"}
CANDIDATES = tuple(int(round(15 * (600 / 15) ** (k / 33))) for k in range(34))
SEL_RATIO, SEL_SHARE, N_LEVELS = 1.4, 0.8, 8

CODE = re.compile(r"```|\bdef |python|javascript|\bjava\b|\bsql\b|regex|regular expression|function|script|"
                  r"\bcode|coding|html|\bcss\b|json|latex|program|algorithm|\bapi\b|c\+\+|c#|\bphp\b|ruby|"
                  r"\bbash\b|shell command|software|database|query", re.I)
TASK = re.compile(r"translat|calculat|\bsolve|equation|multiple[- ]choice|options:|\brewrite|re-write|paraphras|"
                  r"summar|proofread|\bedit\b|the text|passage|article|\bgiven\b|generate according|\bQ:|\bA:|"
                  r"true or false|fill in the blank|\"|\u201c|\d{3,}|answer the following|following question|"
                  r"based on the|according to the|material", re.I)
LENGTH = re.compile(r"\b\d+\s*-?\s*(words?|sentences?|paragraphs?|pages?|lines?|points?|tips|ways|examples|"
                    r"reasons|steps|ideas)\b|word count|word limit|\bessay\b|\bbrief|\bbriefly|concise|\bshort\b|"
                    r"\blong\b|detailed|in detail|comprehensive|in-depth|in depth|thorough|elaborate|at least|"
                    r"at most|no more than|one sentence|\bsingle sentence|\blist\b|\b(one|two|three|four|five|six|"
                    r"seven|eight|nine|ten|twenty)\s+(tips|ways|examples|reasons|steps|ideas|things|benefits|"
                    r"strategies|facts|sentences|paragraphs)", re.I)
NONTEXT = re.compile(r"sculpture|painting|\bdrawing|\blogo\b|\bvideo|podcast|website|\bapp\b|mobile app|"
                     r"infographic|diagram|\bchart\b|playlist|spreadsheet|presentation|slides|poster|brochure|"
                     r"\bdesign an?\b|\bcreate an?\b|\bdevelop an?\b|\bbuild an?\b|\bfilm\b|\bphotograph", re.I)
STORED = "stored in the repository; restore it with `git checkout -- data results`"
MAKE_PROMPTS = "run `python src/prompts.py select`"


def require(*items):
    """Stop with a clear message if an input file is missing. items: (path, how the file is produced)."""
    missing = [(p, how) for p, how in items if not os.path.exists(p)]
    if missing:
        raise SystemExit("missing input file(s):\n" + "\n".join(f"  {os.path.relpath(p, ROOT)}: {how}" for p, how in missing))


CUE = re.compile(r"^(explain|describe|why|how (can|do|does|should|has|have|did|is|are|might|would)|"
                 r"what are (some|the)|write an?|compose|suggest|discuss|compare|recommend|in what ways)|"
                 r"\bexplain|\bdescribe|\bwhy\b|\bhow (can|do|does|should)\b|what are some|\btips\b|\badvice\b|"
                 r"\bwrite an?\b|\bcompose\b|\bsuggest|\bdiscuss|\bcompare|\brecommend|\bideas?\b|\bways to\b|"
                 r"what makes|what is the role|what role|what impact|\bbenefits\b|\badvantages\b|pros and cons|"
                 r"\bhow (has|have|did)\b|in what ways", re.I)



def select(seed=SEED, out=PROMPTS):
    """Download the UltraChat prompts, apply filter steps 1-8 (module docstring), sample 620 and assign groups.

    Prints the number of prompts left after each step and writes `out` (data/prompts.parquet). Returns the table.
    """
    from huggingface_hub import hf_hub_download
    with open(hf_hub_download(UC_REPO, UC_FILE, repo_type="dataset", revision=UC_REV)) as f:
        raw = [json.loads(line)["instruction"] for line in f]
    counts = [("source rows (UltraFeedback ultrachat shard)", len(raw))]
    kept = sorted({p.strip() for p in raw if p and p.strip()})
    counts.append(("1 strip + exact dedupe", len(kept)))
    steps = [("2 single paragraph (no newline)", lambda p: "\n" not in p),
             ("3 length 8-80 words", lambda p: 8 <= len(p.split()) <= 80),
             ("4 no code/technical markers", lambda p: not CODE.search(p)),
             ("5 no translate/math/MC/rewrite/pasted-text task", lambda p: not TASK.search(p)),
             ("6 no explicit length/verbosity request", lambda p: not LENGTH.search(p)),
             ("7 no non-text deliverable", lambda p: not NONTEXT.search(p)),
             ("8 has open-ended cue", lambda p: bool(CUE.search(p)))]
    for name, keep in steps:
        kept = [p for p in kept if keep(p)]
        counts.append((name, len(kept)))
    for name, n in counts:
        print(f"  {name:55s} {n:6d}")
    n_tot = sum(n for _, n in GROUPS)
    assert len(kept) >= n_tot, f"only {len(kept)} eligible prompts, need {n_tot}"
    # the survivors are sorted above, so the sample depends only on the seed
    rng = np.random.default_rng(seed)
    selected = [kept[i] for i in rng.choice(len(kept), n_tot, replace=False)]
    group = np.concatenate([[g] * n for g, n in GROUPS])
    table = pd.DataFrame(dict(prompt_idx=np.arange(n_tot), prompt_id=[f"lp{i:04d}" for i in range(n_tot)],
                          split=[SPLIT[g] for g in group], group=group, prompt=selected, n_words=[len(p.split()) for p in selected]))
    table.to_parquet(out)
    print(f"wrote {out}: {table.group.value_counts().to_dict()}, eligible {len(kept)}")
    return table


def load_prompts(groups=None):
    """The 620 prompts (prompt_idx, prompt_id, split, group, prompt, n_words), optionally only the given groups."""
    prompts = pd.read_parquet(PROMPTS)
    return prompts[prompts.group.isin(groups)].reset_index(drop=True) if groups else prompts


def load_answers(groups=None):
    """The answer pool, 8 answers per prompt (levels 0..7 = the 8 targets), sorted by (prompt_idx, level)."""
    answers = pd.read_parquet(ANSWERS)
    if groups:
        answers = answers[answers.group.isin(groups)].reset_index(drop=True)
    levels_per_prompt = answers.groupby("prompt_id")["level"].nunique()
    assert (levels_per_prompt == N_LEVELS).all() and len(answers) == N_LEVELS * len(levels_per_prompt)
    return answers


def gen_seed(prompt_idx, target):
    """Seed of the uniform stream behind one answer (see generate.py)."""
    return 10_000_000 + 1000 * int(prompt_idx) + int(target)


def select_targets(grid_path=GRID, out=TARGETS):
    """Choose the 8 length targets from the calibration answers by the rule in the module docstring.

    Writes `out` (data/targets.json): the targets, every accepted candidate, and one row per candidate with its
    word-count quantiles and the reason it was accepted or rejected. Returns the same dict.
    """
    require((grid_path, STORED), (PROMPTS, MAKE_PROMPTS))
    grid = pd.read_parquet(grid_path)
    want = set(load_prompts(["length_calibration"]).prompt_id)
    assert set(grid.prompt_id) == want, "calibration grid prompts differ from the length_calibration group"
    cands = sorted(int(t) for t in grid.target_words.unique())
    assert tuple(cands) == CANDIDATES and len(grid) == len(want) * len(cands)
    words = grid.pivot(index="prompt_id", columns="target_words", values="n_words").astype(float)   # prompts x candidates
    tab = []
    for t in cands:
        w = words[t].dropna().to_numpy()
        q25, med, q75 = np.quantile(w, [0.25, 0.5, 0.75])
        tab.append(dict(target=t, n=int(len(w)), median=float(med), q25=float(q25), q75=float(q75),
                        iqr=float(q75 - q25), min=float(w.min()), max=float(w.max()),
                        n_truncated=int(grid.loc[grid.target_words == t, "truncated"].sum())))
    # scan upward: each candidate is compared with the last accepted one, not with its neighbour on the grid
    accepted_targets = [cands[0]]
    tab[0].update(accepted=True, vs_last_accepted=None, median_ratio=None, share_longer=None, rejected_by=None)
    for row in tab[1:]:
        last = accepted_targets[-1]
        last_median = next(r["median"] for r in tab if r["target"] == last)
        both = words[[last, row["target"]]].dropna()
        share = float((both[row["target"]] > both[last]).mean()) if len(both) else float("nan")
        median_ratio = row["median"] / last_median if last_median > 0 else float("inf")
        ok_med = row["median"] > last_median and row["median"] >= SEL_RATIO * last_median
        ok_share = bool(share >= SEL_SHARE)
        row.update(vs_last_accepted=int(last), median_ratio=float(median_ratio), share_longer=share,
                   n_paired=int(len(both)), accepted=bool(ok_med and ok_share),
                   rejected_by=None if (ok_med and ok_share) else
                   ("median+share" if not ok_med and not ok_share else "median" if not ok_med else "share"))
        if ok_med and ok_share:
            accepted_targets.append(row["target"])
    assert len(accepted_targets) >= N_LEVELS, f"only {len(accepted_targets)} candidates accepted"
    res = dict(targets=[int(t) for t in accepted_targets[-N_LEVELS:]], accepted=[int(t) for t in accepted_targets], ratio=SEL_RATIO,
               share_min=SEL_SHARE, candidates=cands, n_prompts=int(grid.prompt_id.nunique()),
               model_id=str(grid.model_id.iloc[0]), per_candidate=tab)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"wrote {out}: targets {res['targets']} (accepted {res['accepted']})")
    return res


def load_targets(path=TARGETS):
    """The 8 length targets in words, increasing."""
    t = json.load(open(path))["targets"]
    assert len(t) == N_LEVELS and t == sorted(set(t))
    return [int(x) for x in t]


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "select":
        select()
    elif stage == "targets":
        select_targets()
    else:
        raise SystemExit("usage: python src/prompts.py select|targets")
