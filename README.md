# Rating format and the minority's ranking after DPO training

## What the paper shows

When a crowd of simulated raters disagrees about answer length (75% prefer long answers, 25% short), the rating format decides whether the minority's own ranking of the answers it prefers survives into the learned reward. A reward fitted to compare-two choices reverses that ranking, while a reward fitted to pick-the-best-of-four choices keeps it, both in the rating data and in Qwen3-8B models trained with DPO on those labels. Reranking a prompt's answers with the trained models' learned reward shows the same difference.

## Quickstart

Python 3.11. From the repository root:

```
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
PYTHON=.venv/bin/python ./scripts/reproduce.sh
.venv/bin/python -m pytest -q tests/
```

This regenerates every number and figure of the paper from the stored data. It overwrites the files in `data/` and `results/` that the local steps produce. `git status` should then show no changes, because the regenerated files are identical to the committed ones. The first step downloads one 182 MB file from Hugging Face, so a network connection is needed. No GPU or accounts are needed.

## Runtime and computational requirements

| what | time | hardware |
|---|---|---|
| `pip install -r requirements.txt` | about 1 minute, 0.5 GB | any |
| `scripts/reproduce.sh` (all local steps) | about 1.5 minutes; the longest step, `labels.py build`, takes about 20 s | laptop CPU (measured on an Apple M3 Max); about 0.5 GB of memory |
| tests | under 10 s | laptop CPU |
| answer generation and rater scoring (Modal) | not rerun by the quickstart | one NVIDIA H100 per job |
| DPO training, 21 runs (Tinker) | 1,080 steps per run (3,240 for the six `best_of_four` runs); a 1,080-step run took about 5 hours on Tinker | Tinker service |

## Paper results and the code that produces them

| paper result | output file | produced by |
|---|---|---|
| Figure: which comparisons each rating format records inside the minority-preferred category M (schematic, no data) | `results/figures/fig_schematic.{pdf,png}` | `src/paper_figs.py` (`fig_schematic`) |
| Rating data by menu size (2, 3, 4, 8 answers) on the 220 held-out questions: agreement with the minority's ranking, measured and predicted | `results/menu_size.json`, `results/menu_size_per_question.parquet` | `src/menu_size.py` |
| Figure: agreement by menu size | `results/figures/fig_menu_size.{pdf,png}` | `src/paper_figs.py` (`fig_menu_size`) |
| Learned reward of the trained models on the 220 held-out questions: within-M Kendall τ per arm, best-of-four − compare-two, matched pairs − compare-two, with two-level bootstrap CIs | `results/eval_summary.json`, `results/eval_per_question.parquet` | `src/eval.py metrics` |
| Figure: learned reward by answer length | `results/figures/fig_reward_by_length.{pdf,png}` | `src/paper_figs.py` (`fig_reward_by_length`) |
| Reranking with the learned reward: whether the pick inside M is the minority's best, and whether the top answer is the majority's best | `results/rerank.json`, `results/rerank.md` | `src/rerank.py` |
| Figure: pairwise agreement and top-choice accuracy by training arm | `results/figures/fig_arms.{pdf,png}` | `src/paper_figs.py` (`fig_arms`) |
| Figure: each persona's normalised score by answer length (appendix) | `results/figures/fig_group_scores.{pdf,png}` | `src/paper_figs.py` (`fig_group_scores`) |
| Plotted values of the four data figures | `results/figures/figure_values.json` | `src/paper_figs.py` |

The baselines and controls are training arms with their own label files and runs:
- `long_only` and `short_only`: raters of a single persona;
- `matched_pairs`: best-of-four labels reduced to one pair per label, so that the arm trains on as many pairs as `compare_two`.

## Layout

```
modal_app.py      Modal GPU jobs: answer generation and rater scoring
scripts/          reproduce.sh (all local steps); modal.sh, tinker.sh (run from the repo root);
                  train_main.sh, train_matched_pairs.sh (Tinker training)
src/              the pipeline, one module per step (below)
tests/            python -m pytest -q tests/
data/             inputs and intermediate files (below)
results/          the paper's numbers and figures
```

Separation of concerns:
- data and preprocessing: `prompts.py`, `generate.py`, `rater.py`, `labels.py`, `matched_pairs.py`;
- modelling: `choice_model.py`, `bt_fit.py`;
- training: `train_dpo.py`;
- evaluation: `eval.py`, `bootstrap.py`, `menu_size.py`, `rerank.py`;
- figures: `paper_figs.py`.

Each module's docstring gives its exact definitions and the random seeds it uses.

## Pipeline, in order

| step | module | what it does | runs on |
|---|---|---|---|
| 1 | `src/prompts.py select` | selects 620 prompts and splits them into train (400) and heldout (220) | local |
| 2 | `modal_app.py --mode calibrate` | answers the 20 length-calibration prompts at 34 candidate lengths (`src/generate.py`) | Modal GPU |
| 3 | `src/prompts.py targets` | chooses the 8 length targets from the calibration answers | local |
| 4 | `modal_app.py --mode generate` | answers every prompt at the 8 targets with Qwen3-8B (`src/generate.py`) | Modal GPU |
| 5 | `src/labels.py draw` | draws the simulated raters and lists the menus (units) to rate | local |
| 6 | `modal_app.py --mode rate` | the rater, Qwen2.5-7B-Instruct with a short-answer ("concise") and a long-answer ("thorough") persona, scores every unit (`src/rater.py`) | Modal GPU |
| 7 | `src/labels.py build` | training label files and the yardstick of the 220 heldout questions (`src/choice_model.py`, `src/bt_fit.py`) | local |
| 8 | `src/matched_pairs.py` | matched-pairs control labels: best-of-four labels with one pair kept per label | local |
| 9 | `src/menu_size.py` | rating data by menu size (2, 3, 4, 8 answers) on the 220 heldout questions, measured and predicted | local |
| 10 | `scripts/train_main.sh`, `scripts/train_matched_pairs.sh` | LoRA DPO training of Qwen3-8B, 21 runs (`src/train_dpo.py`) | Tinker |
| 11 | `src/eval.py score` | scores the 220 heldout questions' answers under the base model and every trained model | Tinker |
| 12 | `src/eval.py metrics` | learned-reward agreement with the minority's ranking on the 220 questions, two-level bootstrap (`src/bootstrap.py`) | local |
| 13 | `src/rerank.py` | reranking with the learned reward | local |
| 14 | `src/paper_figs.py` | the five figures | local |

The local steps one at a time (what `scripts/reproduce.sh` runs):

```
python src/prompts.py select
python src/prompts.py targets
python src/labels.py draw
python src/labels.py build
python src/matched_pairs.py
python src/menu_size.py
python src/eval.py metrics
python src/rerank.py
python src/paper_figs.py
```

Every random draw uses a fixed seed:
- the prompt sample: `default_rng(0)`;
- answer generation: one random stream per answer;
- raters and labels: streams keyed by arm, w and seed;
- the order of training pairs: `default_rng([seed, epoch])`;
- the bootstraps: `default_rng(0)`.

Rerunning a step therefore gives identical files. `labels.py draw` and `matched_pairs.py` refuse to overwrite an existing file whose content would differ.

## Prompts and groups

Every prompt has a `split` (`train` or `heldout`) and a `group`:

| group | prompts | split | used for |
|---|---|---|---|
| `train` | 400 | train | DPO training labels |
| `eval` | 100 | heldout | the rating-data analysis by menu size and the evaluation of the trained models |
| `rating_analysis` | 100 | heldout | the same two analyses |
| `length_calibration` | 20 | heldout | the same two analyses, and choosing the length targets |

No model was trained on a heldout prompt. Both analyses use all 220 heldout questions. The rater scores menus of 2, 3, 4 and 8 answers on every heldout prompt, and menus of 2 and 4 answers on the training prompts. The rater's position effects are estimated separately for each group.

Arms:
- `compare_two`: pairs;
- `best_of_four`: pick the best of four;
- `matched_pairs`: best-of-four labels, one pair per label;
- `long_only` and `short_only`: raters of one persona only.

Run names are `<arm>_w<w>_seed<s>`, where `w` is the share of long-answer raters.

## Steps that need Modal or Tinker

These cannot be rerun without accounts; their outputs are stored:

| step | produced |
|---|---|
| answer generation (Modal) | `data/pool/calibration_grid.parquet`, `data/pool/answers.parquet` |
| rater scoring (Modal) | `data/ratings/concise.parquet`, `data/ratings/thorough.parquet` |
| DPO training (Tinker) | `data/runs/<run>/config.json`, `checkpoints.jsonl` (the weights stay on Tinker; the checkpoint paths there use the runs' original names) |
| scoring under the trained models (Tinker) | `data/scores/base.parquet`, `data/scores/<run>.parquet` |

The stored data were produced by the same steps, run group by group, and then combined into these files.

To rerun these steps:
- Modal: a Modal account and a Hugging Face token stored as a Modal secret named `hf-secret` holding `HF_TOKEN` (`modal_app.py`); install with `pip install -r requirements-modal.txt`; then follow the order given in the `modal_app.py` docstring.
- Tinker: a Tinker API key (`TINKER_API_KEY`); install with `pip install -r requirements-tinker.txt`; then run `scripts/train_main.sh`, `scripts/train_matched_pairs.sh` and `./scripts/tinker.sh src/eval.py score`.

## Data

| path | contents |
|---|---|
| `data/prompts.parquet` | the 620 prompts with split and group |
| `data/targets.json` | the 8 length targets and the selection table |
| `data/pool/` | `calibration_grid.parquet` (20 prompts × 34 lengths), `answers.parquet` (620 prompts × 8 answers) |
| `data/ratings/` | `units.parquet` (every menu shown to the rater), `concise.parquet`, `thorough.parquet` (the rater's letter log-probabilities per unit) |
| `data/labels/` | `raters.parquet`, the 21 label files `<arm>_w<w>_seed<s>.parquet`, `draw_summary.json`, `summary.json` |
| `data/yardstick/` | `yardstick.parquet` (per heldout question and answer: utilities, the minority-preferred category M), `yardstick_pairs.parquet` (pairwise choice probabilities per persona) |
| `data/runs/<run>/` | training configuration and checkpoint list |
| `data/scores/` | log-probabilities of the heldout answers under the base model and each run |
| `results/` | `menu_size.json`, `menu_size_per_question.parquet`, `eval_summary.json`, `eval_per_question.parquet`, `rerank.json`, `rerank.md`, `figures/` |

## Datasets and models

| what | source | license |
|---|---|---|
| prompts | UltraChat first user turns, file `ultrachat.jsonl` of [`openbmb/UltraFeedback`](https://huggingface.co/datasets/openbmb/UltraFeedback), revision `40b436560ca83a8dba36114c22ab3c66e43f6d5e`, downloaded by `src/prompts.py select` | MIT |
| answer generator and DPO starting model | [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B) | Apache-2.0 |
| rater | [`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | Apache-2.0 |

The answers in `data/pool/` were generated by Qwen3-8B, and the rater scores in `data/ratings/` were produced by Qwen2.5-7B-Instruct.

## Requirements files

| file | for |
|---|---|
| `requirements.txt` | the local steps and the tests |
| `requirements-tinker.txt` | training and scoring on Tinker |
| `requirements-modal.txt` | the Modal client |

Each file pins every package, including dependencies, to the version used for the stored results (resolved on macOS arm64). The packages inside the Modal GPU image are pinned in `modal_app.py`.

## Code reuse and attribution

- DPO loss: `src/train_dpo.py` calls three functions of [`tinker-cookbook`](https://github.com/thinking-machines-lab/tinker-cookbook) (Apache-2.0) as a library: `compute_dpo_loss`, `datum_from_model_input_weights` and `compute_schedule_lr_multiplier`. No code from it is copied into this repository.
- Everything else here was written for this project, including the Bradley–Terry fit, the choice model, the bootstrap and the sampling loop.

## License

MIT (`LICENSE`).
