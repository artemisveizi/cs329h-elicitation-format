"""LoRA-DPO training of Qwen3-8B on Tinker, one run per (arm, w, seed).

Sequences: prompt = Qwen3-8B chat template on the user turn alone (the prompt without the length instruction),
add_generation_prompt, enable_thinking=False; completion = the pool answer tokens + <|im_end|>. Loss weights 1 on
completion tokens, 0 on prompt tokens (token-sum log-probs, as the cookbook DPO recipe).

Training: Qwen/Qwen3-8B, LoRA rank 16, DPO beta 0.1 (tinker_cookbook.preference.train_dpo.compute_dpo_loss), batch 8
pairs, Adam (lr 5e-5, betas 0.9/0.95, eps 1e-8), linear LR decay over the run's total steps, 2 epochs; pair order
shuffled per epoch with default_rng([seed, epoch]). pi_ref log-probs from the base-model sampling client. Runs resume
from the last checkpoint.

Run directory data/runs/<run>/: config.json, metrics.jsonl (one line per step), checkpoints.jsonl (step, sampler
path, state path). Run name <arm>_w<w>_seed<seed>.

Stage:
  train --arm A --w W --seed S     A in {best_of_four, matched_pairs, compare_two, long_only, short_only}; the labels
                                   are data/labels/<run name>.parquet
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import ANSWERS, DATA, STORED, load_answers, require  # noqa: E402

RUNS = os.path.join(DATA, "runs")
LABELS = os.path.join(DATA, "labels")

BASE = "Qwen/Qwen3-8B"
LORA_RANK, BETA, BATCH, LR, EPOCHS = 16, 0.1, 8, 5e-5, 2
# Checkpoint schedule: every 20 steps; single-group arms (long_only, short_only) every 5 steps up to step 100.
SINGLE_PERSONA = ("long_only", "short_only")


def is_checkpoint(arm, step):
    """Whether a checkpoint is saved after `step` (schedule above)."""
    if arm in SINGLE_PERSONA and step <= 100:
        return step % 5 == 0
    return step % 20 == 0
ADAM = dict(beta1=0.9, beta2=0.95, eps=1e-8)


def run_name(arm, w, seed):
    """Run name, identical to the label file name, e.g. `compare_two_w0.75_seed1`."""
    return f"{arm}_w{float(w)}_seed{int(seed)}"


class Seq:
    """Tokenization shared by training and evaluation."""

    def __init__(self):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(BASE)
        self.im_end = self.tok.convert_tokens_to_ids("<|im_end|>")

    def prompt_ids(self, prompt, system=None):
        """Token ids of the chat-template prompt (thinking disabled), ending where the answer starts."""
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        t = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        assert t.endswith("<think>\n\n</think>\n\n"), "unexpected Qwen3 template"
        return self.tok.encode(t, add_special_tokens=False)

    def completion_ids(self, response):
        """Token ids of an answer followed by the end-of-turn token."""
        return self.tok.encode(response, add_special_tokens=False) + [self.im_end]


def load_pairs(arm, w, seed):
    """DPO pairs of one label file joined with the train pool's texts."""
    label_table = pd.read_parquet(os.path.join(LABELS, f"{run_name(arm, w, seed)}.parquet"))
    pool = load_answers(["train"])
    resp = {(r.prompt_id, int(r.level)): r.response for r in pool.itertuples()}
    prm = dict(zip(pool.prompt_id, pool.prompt))
    rows = [dict(prompt_id=r.prompt_id, prompt=prm[r.prompt_id], chosen=int(c), rejected=int(j),
                 chosen_text=resp[(r.prompt_id, int(c))], rejected_text=resp[(r.prompt_id, int(j))], rater_id=r.rater_id,
                 label_idx=r.label_idx)
            for r in label_table.itertuples() for c, j in r.pairs]
    return pd.DataFrame(rows)


def ref_client(sc):
    """pi_ref: the base model."""
    return sc.create_sampling_client(base_model=BASE)


def _jsonl_append(path, rec):
    """Append one JSON record as a line."""
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _jsonl(path):
    """All records of a JSON-lines file; empty if the file does not exist."""
    return [json.loads(x) for x in open(path)] if os.path.exists(path) else []


def train(arm, w, seed):
    """Train one run on Tinker (module docstring) and return its run directory; resumes from the last checkpoint.

    The run's config.json must equal the config of an earlier start of the same run.
    """
    require((os.path.join(LABELS, f"{run_name(arm, w, seed)}.parquet"),
             "run `python src/labels.py build` (matched_pairs: `python src/matched_pairs.py`)"), (ANSWERS, STORED))
    import tinker
    import torch
    from tinker_cookbook.preference.train_dpo import compute_dpo_loss
    from tinker_cookbook.supervised.common import datum_from_model_input_weights
    from tinker_cookbook.utils.lr_scheduling import compute_schedule_lr_multiplier

    name = run_name(arm, w, seed)
    run_dir = os.path.join(RUNS, name)
    os.makedirs(run_dir, exist_ok=True)
    pairs = load_pairs(arm, w, seed)
    n_steps_epoch = len(pairs) // BATCH
    total = n_steps_epoch * EPOCHS
    cfg = dict(run=name, arm=arm, w=float(w), seed=int(seed), base=BASE, lora_rank=LORA_RANK, beta=BETA,
               batch_pairs=BATCH, lr=LR, lr_schedule="linear", adam=ADAM, epochs=EPOCHS,
               checkpoints="every 5 to step 100 then every 20" if arm in SINGLE_PERSONA else "every 20",
               n_pairs=int(len(pairs)), total_steps=int(total),
               label_file=f"data/labels/{name}.parquet", pi_ref="base", init="base")
    config_path = os.path.join(run_dir, "config.json")
    if os.path.exists(config_path):
        old = json.load(open(config_path))
        assert old == cfg, f"{config_path} differs from this run's config"
    json.dump(cfg, open(config_path, "w"), indent=1)
    seq = Seq()

    def datum(prompt, text):
        p, c = seq.prompt_ids(prompt), seq.completion_ids(text)
        mi = tinker.ModelInput.from_ints(p + c)
        return datum_from_model_input_weights(mi, torch.tensor([0.0] * len(p) + [1.0] * len(c)))

    order = np.concatenate([np.random.default_rng([int(seed), e]).permutation(len(pairs)) for e in range(EPOCHS)])
    service = tinker.ServiceClient()
    ckpts = _jsonl(os.path.join(run_dir, "checkpoints.jsonl"))
    if ckpts:
        last = ckpts[-1]
        trainer = service.create_training_client_from_state_with_optimizer(last["state_path"])
        step0 = last["step"]
        print(f"{name}: resuming at step {step0} from {last['state_path']}", flush=True)
    else:
        trainer = service.create_lora_training_client(base_model=BASE, rank=LORA_RANK)
        step0 = 0
    ref = ref_client(service)
    stop = total
    print(f"{name}: {len(pairs)} pairs, {n_steps_epoch} steps/epoch, total {total}, running to {stop}", flush=True)
    t0 = time.time()
    for step in range(step0, stop):
        idx = order[step * BATCH:(step + 1) * BATCH]
        data = []
        for i in idx:
            r = pairs.iloc[int(i)]
            data += [datum(r.prompt, r.chosen_text), datum(r.prompt, r.rejected_text)]
        # the full token sequence (inputs + last target token), so pi_ref scores every completion token
        fulls = [d.model_input.append_int(int(d.loss_fn_inputs["target_tokens"].data[-1])) for d in data]

        async def refs():
            return await asyncio.gather(*[ref.compute_logprobs_async(s) for s in fulls])
        # compute_logprobs has no value for the first token; drop it to align with the training targets
        ref_lp = [torch.tensor(x[1:]) for x in asyncio.run(refs())]
        loss_weights = [torch.tensor(d.loss_fn_inputs["weights"].data).float() for d in data]

        def loss_fn(_data, lps):
            # sequence log-prob = sum over completion tokens; data alternates chosen, rejected
            pol = [torch.dot(lp.float(), w_) for lp, w_ in zip(lps, loss_weights)]
            rf = [torch.dot(lp.float(), w_) for lp, w_ in zip(ref_lp, loss_weights)]
            return compute_dpo_loss(pol[0::2], pol[1::2], rf[0::2], rf[1::2], BETA)

        lr = LR * compute_schedule_lr_multiplier(lr_schedule="linear", step=step, total_steps=total)
        res = trainer.forward_backward_custom(data, loss_fn).result()
        trainer.optim_step(tinker.AdamParams(learning_rate=lr, **ADAM)).result()
        rec = dict(step=step + 1, lr=lr, n_tokens=int(sum(d.model_input.length for d in data)), **res.metrics,
                   elapsed_s=round(time.time() - t0, 1))
        _jsonl_append(os.path.join(run_dir, "metrics.jsonl"), rec)
        if (step + 1) % 10 == 0:
            print(f"  step {step + 1}/{stop}  loss {rec.get('dpo_loss', float('nan')):.4f}  acc {rec.get('accuracy', 0):.2f}  "
                  f"margin {rec.get('margin', 0):+.3f}  {rec['elapsed_s'] / 60:.1f} min", flush=True)
        k = step + 1
        if is_checkpoint(arm, k) or k == stop:
            tag = f"{name}-step{k:05d}"
            sp = trainer.save_weights_for_sampler(tag).result().path
            st = trainer.save_state(tag).result().path
            _jsonl_append(os.path.join(run_dir, "checkpoints.jsonl"), dict(step=k, sampler_path=sp, state_path=st))
    return run_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="stage", required=True)
    t = sp.add_parser("train")
    t.add_argument("--arm", required=True, choices=["best_of_four", "matched_pairs", "compare_two", "long_only", "short_only"])
    t.add_argument("--w", type=float, required=True)
    t.add_argument("--seed", type=int, required=True)
    o = ap.parse_args()
    train(o.arm, o.w, o.seed)
