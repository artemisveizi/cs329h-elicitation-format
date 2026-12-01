"""Modal GPU jobs: answer generation with Qwen3-8B (src/generate.py) and rater scoring with Qwen2.5-7B-Instruct
(src/rater.py).

Run from the repository root, in this order:
    ./scripts/modal.sh run --detach modal_app.py --mode calibrate   # length_calibration prompts x 34 lengths
    python src/prompts.py targets                                    # after pulling the calibration grid
    ./scripts/modal.sh run --detach modal_app.py --mode generate    # 620 prompts x 8 targets
    python src/labels.py draw                                        # the units to rate
    ./scripts/modal.sh run --detach modal_app.py --mode rate        # concise and thorough personas, every unit
Outputs go to the results volume (default `b5-results`) and are pulled with
    ./scripts/modal.sh volume get b5-results /pool/calibration_grid.parquet data/pool/
    ./scripts/modal.sh volume get b5-results /pool/answers.parquet data/pool/
    ./scripts/modal.sh volume get --force b5-results /ratings/concise.parquet data/ratings/   (and thorough.parquet)
Every job is resumable; the volume is committed at most every COMMIT_EVERY_S seconds and on exit.

`--mode rate` reads the unit list and the answer pool from data/ (pull the answers after `--mode generate`);
`--shards K` sets the number of GPU containers per persona (default 8).
"""

import os
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_VOLUME = os.environ.get("B5_RESULTS_VOLUME", "b5-results")
CACHE_VOLUME = os.environ.get("B5_CACHE_VOLUME", "b5-hf-cache")
HF_SECRET = os.environ.get("B5_HF_SECRET", "hf-secret")     # Modal secret holding HF_TOKEN
DEFAULT_GPU = "H100"
DEFAULT_BATCH = 16
COMMIT_EVERY_S = 60
GROUPS = ("length_calibration", "rating_analysis", "train", "eval")
PERSONAS = ("concise", "thorough")
RATE_SHARDS = 8
POLICY, RATER = "Qwen/Qwen3-8B", "Qwen/Qwen2.5-7B-Instruct"
RESULTS_MOUNT = "/results"

image = (
    modal.Image.debian_slim(python_version="3.11")
    # The Linux torch 2.14.1 wheel from PyPI bundles CUDA 13.
    .pip_install("torch==2.14.1", "transformers==5.19.0", "tokenizers==0.23.3", "jinja2==3.1.6",
                 "huggingface_hub==2.2.0", "pandas==3.0.6", "pyarrow==26.0.0", "numpy==2.4.6", "scipy==1.17.1")
    .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": "/repo/src", "B5_DATA": "/repo/data"})
    .add_local_dir(os.path.join(HERE, "src"), "/repo/src")
)
# data files the jobs read (the unit list exists after `labels.py draw`, the answer pool after it has been pulled)
for f in ("prompts.parquet", "targets.json", os.path.join("ratings", "units.parquet"), os.path.join("pool", "answers.parquet")):
    if os.path.exists(os.path.join(HERE, "data", f)):
        image = image.add_local_file(os.path.join(HERE, "data", f), f"/repo/data/{f}")

app = modal.App("cs329h-b5", image=image)
cache = modal.Volume.from_name(CACHE_VOLUME, create_if_missing=True)
results = modal.Volume.from_name(RESULTS_VOLUME, create_if_missing=True)
hf_secret = modal.Secret.from_name(HF_SECRET)


def _hf_token_env():
    """Accept the token under any of the usual key names; transformers reads HF_TOKEN."""
    if not os.environ.get("HF_TOKEN"):
        for k in ("HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN", "HF_API_TOKEN"):
            if os.environ.get(k):
                os.environ["HF_TOKEN"] = os.environ[k]
                break


def _committer():
    last = [time.time()]

    def on_save():
        if time.time() - last[0] >= COMMIT_EVERY_S:
            results.commit()
            last[0] = time.time()
    return on_save


@app.function(volumes={"/cache": cache}, secrets=[hf_secret], timeout=60 * 60, cpu=4, memory=8192)
def prefetch(models: list[str]) -> str:
    """Download the checkpoints into the cache volume once, before the GPU containers start."""
    from huggingface_hub import snapshot_download
    _hf_token_env()
    for mid in models:
        print(f"{mid} -> {snapshot_download(mid, ignore_patterns=['original/*', '*.pth', '*.gguf'])}", flush=True)
    cache.commit()
    return "prefetch ok"


@app.function(gpu=DEFAULT_GPU, volumes={"/cache": cache, "/results": results}, secrets=[hf_secret],
              timeout=6 * 60 * 60, memory=32768,
              retries=modal.Retries(max_retries=2, backoff_coefficient=1.0, initial_delay=10.0))
def generate_job(group: str, targets: list, out: str, batch: int = 64) -> str:
    """Answers for the prompts of one group at `targets` -> RESULTS_MOUNT/<out>."""
    import generate
    import prompts
    _hf_token_env()
    results.reload()
    path = f"{RESULTS_MOUNT}/{out}"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        generate.generate(prompts.load_prompts([group]), targets, path, device="cuda", batch=batch, on_save=_committer())
    finally:
        results.commit()
    return f"generate {group}: {path}"


@app.function(gpu=DEFAULT_GPU, volumes={"/cache": cache, "/results": results}, secrets=[hf_secret],
              timeout=6 * 60 * 60, memory=32768,
              retries=modal.Retries(max_retries=2, backoff_coefficient=1.0, initial_delay=10.0))
def rate_job(persona: str, shard: int, n_shards: int, batch: int = DEFAULT_BATCH) -> str:
    """One persona on one shard of the units (prompts sorted by prompt_idx, shard k = ranks with rank % K == k)."""
    import pandas as pd

    import rater
    _hf_token_env()
    results.reload()
    units = pd.read_parquet("/repo/data/ratings/units.parquet")
    answers = pd.read_parquet("/repo/data/pool/answers.parquet")
    order = answers.drop_duplicates("prompt_id").sort_values("prompt_idx").prompt_id.tolist()
    mine = {p for r, p in enumerate(order) if r % n_shards == shard}
    units = units[units.prompt_id.isin(mine)]
    path = f"{RESULTS_MOUNT}/ratings/{persona}_s{shard}of{n_shards}.parquet"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        rater.rate(units, answers[answers.prompt_id.isin(mine)], persona, path, device="cuda", batch=batch,
                   on_save=_committer())
    finally:
        results.commit()
    return f"rate {persona} shard {shard}/{n_shards}: {len(units)} units -> {path}"


@app.function(volumes={"/results": results}, timeout=30 * 60, cpu=2, memory=8192)
def merge_job(parts: list, out: str, sort_by: list = None) -> str:
    """Concatenate parquet files on the volume, in the given order (then sorted by sort_by, if given), into RESULTS_MOUNT/<out>."""
    import pandas as pd
    results.reload()
    merged = pd.concat([pd.read_parquet(f"{RESULTS_MOUNT}/{p}") for p in parts], ignore_index=True)
    if sort_by:
        merged = merged.sort_values(sort_by).reset_index(drop=True)
    merged.to_parquet(f"{RESULTS_MOUNT}/{out}")
    results.commit()
    return f"merged {len(parts)} files into {out}: {len(merged)} rows"


def _wait(calls):
    failed = []
    for name, fc in calls:
        print(f"spawned {name}: {fc.object_id}", flush=True)
    for name, fc in calls:
        try:
            print(fc.get(), flush=True)
        except Exception as e:  # noqa: BLE001 - report every job, then fail
            failed.append(f"{name}: {type(e).__name__}: {e}")
    if failed:
        raise SystemExit("FAILED\n" + "\n".join(failed))


@app.local_entrypoint()
def main(mode: str, batch: int = DEFAULT_BATCH, gpu: str = DEFAULT_GPU, shards: int = RATE_SHARDS):
    """mode: calibrate | generate | rate (see the module docstring)."""
    import json
    if mode == "calibrate":
        import sys
        sys.path.insert(0, os.path.join(HERE, "src"))
        from prompts import CANDIDATES
        print(prefetch.remote([POLICY]))
        _wait([("calibrate", generate_job.with_options(gpu=gpu).spawn("length_calibration", list(CANDIDATES),
                                                                      "pool/calibration_grid.parquet"))])
    elif mode == "generate":
        targets = json.load(open(os.path.join(HERE, "data", "targets.json")))["targets"]
        print(prefetch.remote([POLICY]))
        gen = generate_job.with_options(gpu=gpu)
        _wait([(g, gen.spawn(g, targets, f"pool/answers_{g}.parquet")) for g in GROUPS])
        print(merge_job.remote([f"pool/answers_{g}.parquet" for g in GROUPS], "pool/answers.parquet",
                               ["prompt_idx", "level"]))
    elif mode == "rate":
        print(prefetch.remote([RATER]))
        job = rate_job.with_options(gpu=gpu)
        _wait([(f"{c}/{k}", job.spawn(c, k, shards, batch)) for c in PERSONAS for k in range(shards)])
        for c in PERSONAS:
            print(merge_job.remote([f"ratings/{c}_s{k}of{shards}.parquet" for k in range(shards)], f"ratings/{c}.parquet"))
    else:
        raise SystemExit(f"unknown --mode {mode}")
