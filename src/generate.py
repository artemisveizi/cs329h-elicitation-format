"""Answer generation with Qwen3-8B (GPU; run by the Modal jobs in modal_app.py).

One answer per (prompt, length target). pi_ref = Qwen/Qwen3-8B, chat template with enable_thinking=False; a leading
think block the model might still emit is stripped and flagged `think_stripped`. User turn = prompt + "\n\nAnswer in
about {N} words." Sampling: temperature 1.0, top_p 1.0 (pure ancestral), max_new_tokens 1200, stop at the model's EOS
tokens. Each (prompt, target) row has its own uniform stream numpy default_rng(gen_seed), gen_seed = 10_000_000 +
1000 * prompt_idx + target_words; the token at step t is the inverse-CDF draw of the softmax at u_t, so a row's draws
do not depend on its batch-mates. Rows are batched by target, left padded with explicit position_ids and a KV cache.
Stored per row: prompt_id, prompt_idx, split, group, prompt, level (index of the target), target_words, gen_seed,
response, n_words (whitespace split), log_len = log(max(n_words, 1)), n_new_tokens, finish_reason, truncated,
model_id, think_stripped. Resumable on (prompt_id, target_words).
"""
from __future__ import annotations

import os
import re
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import gen_seed  # noqa: E402
from rater import pick_device  # noqa: E402

POLICY = "Qwen/Qwen3-8B"
INSTR = "\n\nAnswer in about {N} words."
MAX_NEW, TEMPERATURE, GEN_BATCH = 1200, 1.0, 64
THINK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.S)


def strip_think(txt):
    """Remove one leading <think>...</think> block. Returns (text, stripped)."""
    m = THINK_RE.match(txt)
    return (txt[m.end():], True) if m else (txt, False)


def render_prompt(tok, prompt, target):
    """Chat-template text of the user turn (prompt + length instruction), thinking disabled, ready for generation."""
    return tok.apply_chat_template([{"role": "user", "content": prompt + INSTR.format(N=target)}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)


def _save(rows, path, on_save):
    """Write all rows so far atomically (temporary file, then rename); then call on_save (e.g. a volume commit)."""
    pd.DataFrame(rows).to_parquet(path + ".tmp")
    os.replace(path + ".tmp", path)
    if on_save is not None:
        on_save()


def generate(prompts, targets, path, device=None, batch=None, max_new=MAX_NEW, on_save=None, model_id=POLICY):
    """Answers for the prompts P (prompt_id, prompt_idx, split, group, prompt) at each target -> path."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = pick_device(device)
    batch = int(batch or (GEN_BATCH if device == "cuda" else 8))
    targets = tuple(int(t) for t in targets)
    assert list(targets) == sorted(set(targets)), f"targets must be increasing: {targets}"
    done = pd.read_parquet(path) if os.path.exists(path) else pd.DataFrame()
    seen = set(zip(done.prompt_id, done.target_words)) if len(done) else set()
    # resume: skip (prompt, target) rows already in the output file
    todo = [(r, targets.index(t), t) for t in targets for r in prompts.itertuples() if (r.prompt_id, t) not in seen]
    print(f"generate: {len(prompts)} prompts x {len(targets)} targets, {len(todo)} to do  [{model_id} on {device}, "
          f"batch {batch}, -> {path}]", flush=True)
    if not todo:
        return
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device).eval()
    eos = model.generation_config.eos_token_id
    eos = set([eos] if isinstance(eos, int) else eos) | {tok.eos_token_id}
    eos_t = torch.tensor(sorted(eos), device=device)
    rows = done.to_dict("records") if len(done) else []
    t0 = time.time()
    for start in range(0, len(todo), batch):
        chunk = todo[start:start + batch]
        texts = [render_prompt(tok, r.prompt, t) for r, _, t in chunk]
        seeds = [gen_seed(r.prompt_idx, t) for r, _, t in chunk]
        # one uniform per possible token step, from the row's own seed
        uniforms = np.stack([np.random.default_rng(s).random(max_new) for s in seeds])
        out_ids, ended = _sample(model, tok, texts, uniforms, eos_t, device)
        for (r, level, t), s, ids, e in zip(chunk, seeds, out_ids, ended):
            txt, stripped = strip_think(tok.decode(ids, skip_special_tokens=True).strip())
            txt = txt.strip()
            n_words = len(txt.split())
            rows.append(dict(prompt_id=r.prompt_id, prompt_idx=int(r.prompt_idx), split=r.split, group=r.group,
                             prompt=r.prompt, level=int(level), target_words=int(t), gen_seed=int(s), response=txt,
                             n_words=n_words, log_len=float(np.log(max(n_words, 1))), n_new_tokens=len(ids),
                             finish_reason="stop" if e else "length", truncated=not e, model_id=model_id,
                             think_stripped=bool(stripped)))
        _save(rows, path, on_save)
        elapsed = time.time() - t0
        n = start + len(chunk)
        print(f"  {n}/{len(todo)}  {elapsed / 60:.1f} min  eta {elapsed / n * (len(todo) - n) / 60:.1f} min", flush=True)


def _sample(model, tok, texts, uniforms, eos_t, device):
    """Batched ancestral sampling at T=1, top_p=1 with a KV cache. Row b's token at step t is the inverse-CDF draw
    of its softmax at U[b, t]. Returns per-row generated ids (without the EOS token) and whether EOS was reached."""
    import torch
    batch_size, max_new = uniforms.shape
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    attention = enc["attention_mask"]
    # with left padding, positions count real tokens only, so a prompt gets the same positions in any batch
    pos = (attention.cumsum(-1) - 1).clamp_min(0)
    uniforms_t = torch.tensor(uniforms, dtype=torch.float64, device=device)
    done = torch.zeros(batch_size, dtype=torch.bool, device=device)
    gen = torch.full((batch_size, max_new), tok.pad_token_id, dtype=torch.long, device=device)
    n_gen = torch.full((batch_size,), max_new, dtype=torch.long, device=device)
    with torch.no_grad():
        out = model(input_ids=enc["input_ids"], attention_mask=attention, position_ids=pos, use_cache=True,
                    logits_to_keep=1)
        past = out.past_key_values
        for t in range(max_new):
            probs = torch.softmax(out.logits[:, -1, :].double() / TEMPERATURE, -1)
            # inverse-CDF draw at U[b, t]; the clamp guards against rounding past the last token
            cdf = probs.cumsum(-1)
            next_tok = torch.searchsorted(cdf, (uniforms_t[:, t:t + 1] * cdf[:, -1:]).contiguous()).squeeze(-1)
            next_tok = next_tok.clamp_max(probs.shape[-1] - 1)
            next_tok = torch.where(done, torch.full_like(next_tok, tok.pad_token_id), next_tok)
            gen[:, t] = next_tok
            hit = torch.isin(next_tok, eos_t) & ~done
            n_gen = torch.where(hit, torch.full_like(n_gen, t), n_gen)
            done = done | hit
            if bool(done.all()):
                break
            attention = torch.cat([attention, (~done).long()[:, None]], -1)   # finished rows: masked pad tokens
            pos = pos[:, -1:] + 1
            out = model(input_ids=next_tok[:, None], attention_mask=attention, position_ids=pos, past_key_values=past,
                        use_cache=True)
            past = out.past_key_values
    g, n, d = gen.cpu().numpy(), n_gen.cpu().numpy(), done.cpu().numpy()
    return [g[b, :n[b]].tolist() for b in range(batch_size)], [bool(x) for x in d]
