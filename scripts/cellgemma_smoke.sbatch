#!/bin/bash
# Smoke test for the CellGemma benchmark on a GPU. Short, and it ASSERTS rather than prints, so
# a pass is a claim and not an impression. Run before committing a long job to the queue:
#
#     sbatch scripts/cellgemma_smoke.sbatch
#
# Checks, in order, each fatal:
#   1. torch sees a CUDA device, and torch is a CUDA build
#   2. the model loads on that device in bfloat16 from the staged local copy, no network
#   3. one generation from a REAL pooled control cell returns signed gene tokens in that space
#   4. the expression decoder moves the genes the model listed, and nothing else
#   5. a FULL-LENGTH batch of BATCH_SIZE fits, which also measures real throughput
#   6. the driver runs end to end on one condition and writes finite scores
#SBATCH --job-name=cellgemma-smoke
#SBATCH --partition=main
#SBATCH --gres=gpu:a100l:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:10:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out

set -euo pipefail

BENCH_ROOT="${BENCH_ROOT:-/network/scratch/c/cesar.valdez/cellgemma-bench}"
REPO="${REPO:-$BENCH_ROOT/manylatents-omics}"
ADATA_NAME="${ADATA_NAME:-NormanWeissman2019_filtered.h5ad}"
DECODER="${DECODER:-norman}"
# The batch size the long job will use. The point is to prove it fits in this GPU first. The long
# job sends one condition per call, so this is N_CONTROLS there; keep the two in step.
BATCH_SIZE="${BATCH_SIZE:-20}"
# The token cap the long job runs with. The memory probe forces generations to this length.
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-8192}"
CONDITION_KEY="${CONDITION_KEY:-perturbation}"
CONTROL_VALUE="${CONTROL_VALUE:-control}"
TARGET_LIBRARY_SIZE="${TARGET_LIBRARY_SIZE:-12441}"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

echo "node $(hostname)  job ${SLURM_JOB_ID:-none}  started $(date -Is)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

cd "$REPO"
source "$BENCH_ROOT/venv/bin/activate"

# The checkout, not whatever the venv happens to hold. The venv has manylatents-omics installed
# non-editably, so a `git checkout` in $REPO changed nothing about what Python imported: the
# smoke run of 915024c spent eight minutes of GPU time on the model checks and only then failed
# importing a function added in that very commit. manylatents uses pkgutil.extend_path, so
# putting $REPO first lets its subpackages win while core still resolves from site-packages.
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export REPO
# The guard reads $REPO from the ENVIRONMENT, not from shell expansion: this heredoc is quoted,
# so a "$REPO" written inside it stays a literal dollar-R-E-P-O and the comparison can never
# match. That mistake failed job 12017038 in two seconds, which at least failed loudly.
python - <<'GUARD'
import os
import sys

import manylatents.singlecell.preprocessing as module

repo = os.path.realpath(os.environ["REPO"])
imported = os.path.realpath(module.__file__)
if not imported.startswith(repo):
    sys.exit(
        f"manylatents.singlecell was imported from {imported}, not from the checkout at "
        f"{repo}. The job would run stale code. Check PYTHONPATH."
    )
print(f"importing manylatents.singlecell from the checkout: {imported}")
GUARD

python - <<PY
import time

import numpy as np
import torch

WEIGHTS = "$BENCH_ROOT/cellgemma-e4b"
DECODER = "$DECODER"
failures = []


def check(name, condition, detail=""):
    print(f"{'PASS' if condition else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""), flush=True)
    if not condition:
        failures.append(name)


# 1. the device
check("torch is a CUDA build", "+cu" in torch.__version__, torch.__version__)
check("a CUDA device is visible", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
if not torch.cuda.is_available():
    raise SystemExit("no GPU; the rest of the smoke test would not measure anything")

# 2. the model, from the staged copy only
from manylatents.singlecell.algorithms import CellGemmaPredictor

predictor = CellGemmaPredictor(
    targets=["MYC"], perturbation_label="Gene activation", decoder=DECODER,
    weights_path=WEIGHTS, device="cuda", max_new_tokens=256, batch_size=$BATCH_SIZE,
)
predictor._ensure_loaded()
weight_dtype = next(predictor._model.parameters()).dtype
check("model is on cuda", "cuda" in str(next(predictor._model.parameters()).device))
check("model is bfloat16", weight_dtype == torch.bfloat16, str(weight_dtype))
genes = sorted(predictor._mean_delta)
predictor._set_genes(genes)
check("decoder gene space loaded", len(genes) > 15000, f"{len(genes)} genes")
check("knowledge-graph sentences loaded", "MYC" in predictor._kg)

# 3 and 4. a generation, and what the decoder did with it.
# The control cell must be a REAL one. A synthetic cell sentence is out of distribution and the
# model answers it with a handful of tokens, which fails the length check below for a reason
# that has nothing to do with the wrapper. Measured: 3 tokens from gamma-distributed noise.
import scanpy as sc
import scipy.sparse as sp

from manylatents.singlecell.preprocessing import align_genes, pseudobulk

adata = sc.read_h5ad("$BENCH_ROOT/$ADATA_NAME")
is_control = (adata.obs["$CONDITION_KEY"].astype(str).values == "$CONTROL_VALUE")
check("control cells are present", int(is_control.sum()) > 0, f"{int(is_control.sum())} cells")
raw, _ = pseudobulk(sp.csr_matrix(adata.X)[np.flatnonzero(is_control)], group_size=3, random_state=0)
aligned, found = align_genes(raw[:1], list(adata.var_names), genes)
check("the dataset fills most of the gene space", found.mean() > 0.9, f"{found.mean()*100:.0f}%")
control = np.log1p(aligned[0] / aligned[0].sum() * $TARGET_LIBRARY_SIZE).astype(np.float32)
check("the control cell looks like a cell", 3000 < int((control > 0).sum()) < 12000,
      f"{int((control > 0).sum())} expressed genes")

# A FULL batch, not two rows: the long job runs at this batch size.
batch = np.stack([control] * $BATCH_SIZE)
predicted = predictor.transform(batch)

check("transform returns one row per control cell", tuple(predicted.shape) == ($BATCH_SIZE, len(genes)),
      str(tuple(predicted.shape)))
check("predictions are finite", bool(torch.isfinite(predicted).all()))
check("predictions are non-negative", float(predicted.min()) >= 0.0, f"min {float(predicted.min()):.3g}")

text = predictor.generations_[0]
tokens = [t for t in text.split() if t[:1] in "+-"]
listed = {t[1:].upper() for t in tokens}
known = {g for g in listed if g in predictor._gene_to_idx}
check("the model wrote signed gene tokens", len(tokens) > 20, f"{len(tokens)} tokens")
check("most listed symbols are in the gene space", len(known) >= 0.8 * max(len(listed), 1),
      f"{len(known)}/{len(listed)}")

baseline = np.maximum(0.0, control + np.array([predictor._mean_delta[g] for g in genes], dtype=np.float32))
moved = np.flatnonzero(np.abs(predicted[0].numpy() - baseline) > 1e-6)
moved_symbols = {genes[i] for i in moved}
check("the decoder moved genes", len(moved) > 0, f"{len(moved)} genes")
check("it moved only genes the model listed", moved_symbols <= known,
      f"{len(moved_symbols - known)} unlisted")

# the two draws must not be identical: that was a real bug, a seed that did not advance
check("two draws on one control cell differ", predictor.generations_[0] != predictor.generations_[1])

# WORST-CASE memory. The checks above ran at a 256-token cap, about 4,750 tokens of context per
# sequence; the long job allows $MAX_NEW_TOKENS, about 12,700. That is 2.7x the KV cache, so the
# cheap run says nothing about whether the long one fits. min_new_tokens forces every sequence to
# the full length, since a natural generation stops early (median 1,286 on the laptop run) and
# would not reach the worst case.
predictor.max_new_tokens = $MAX_NEW_TOKENS
predictor._model.generation_config.min_new_tokens = $MAX_NEW_TOKENS
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
probe_start = time.time()
predictor.transform(batch)
probe_seconds = time.time() - probe_start
predictor._model.generation_config.min_new_tokens = None
peak_gib = torch.cuda.max_memory_allocated() / 2**30
total_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
check("a full-length batch of $BATCH_SIZE fits in the GPU", peak_gib < 0.9 * total_gib,
      f"peak {peak_gib:.1f} GiB of {total_gib:.0f} GiB")
throughput = $BATCH_SIZE * $MAX_NEW_TOKENS / probe_seconds
# A batch runs until EVERY sequence stops, so it costs its LONGEST member, not its average.
# 17% of generations hit the cap on the laptop run, so a batch of 16 contains a capped one 95%
# of the time and nearly every batch runs the full length. Dividing total tokens by throughput
# ignores that and underestimates by about 3x, so the estimate below uses the measured
# per-batch time directly.
#
# The driver sends ONE condition per transform call, in chunks of BATCH_SIZE, so the batch count
# is per condition and a remainder costs a full batch. At BATCH_SIZE=20 and N_CONTROLS=20 that
# is one batch per condition; at 16 it is two, and the second holds only 4 cells.
n_conditions, n_controls, p_capped = 107, 20, 0.17
n_predictions = n_conditions * n_controls
chunks_per_condition = -(-n_controls // $BATCH_SIZE)
batches = n_conditions * chunks_per_condition
p_batch_capped = 1 - (1 - p_capped) ** min($BATCH_SIZE, n_controls)
print(f"      worst case: {probe_seconds:.0f}s per full-length batch of $BATCH_SIZE "
      f"= {throughput:.0f} tok/s aggregate", flush=True)
print(f"      {batches} batches ({chunks_per_condition} per condition) for {n_predictions} "
      f"predictions; {p_batch_capped*100:.0f}% of batches will contain a capped generation, so "
      f"expect about {batches * probe_seconds / 3600:.1f} h, not "
      f"{n_predictions*2499/throughput/3600:.1f} h", flush=True)

print()
print("FAILURES:", failures if failures else "none")
raise SystemExit(1 if failures else 0)
PY

echo
echo "== driver end to end, one condition =="
# From scratch every time. The driver resumes from <out>.jsonl, so a leftover file from an
# earlier smoke run would be skipped and then asserted over: the test would pass on stale rows.
rm -f "$BENCH_ROOT/results/smoke.jsonl" "$BENCH_ROOT/results/smoke.json"
python scripts/cellgemma_perturbation_benchmark.py \
    --adata "$BENCH_ROOT/$ADATA_NAME" \
    --split splits/norman_gears_simulation_seed1.json \
    --weights "$BENCH_ROOT/cellgemma-e4b" \
    --decoder "$DECODER" \
    --perturbation-label "Gene activation" \
    --n-controls 4 --max-conditions 1 --batch-size $BATCH_SIZE \
    --device cuda \
    --out "$BENCH_ROOT/results/smoke"

python - <<PY
import json, math
result = json.load(open("$BENCH_ROOT/results/smoke.json"))
rows = result["per_condition"]
assert rows, "the driver scored no conditions"
bad = [r for r in rows if not math.isfinite(r["cellgemma_population"])]
assert not bad, f"non-finite scores: {bad}"
assert result["gene_space"]["n_genes_found"] > 15000, result["gene_space"]
print(f"driver scored {len(rows)} conditions, all finite")

# The DRIVER's own batching, not the predictor's. Job 12051083 passed --batch-size 16 and then
# handed transform one cell per call, so every generation ran at batch 1 and the split needed
# 91 h instead of 14 h. Nothing in that run said so. This asserts the batch the driver actually
# built: 4 control cells of one condition must arrive as ONE batch of 4.
records = [json.loads(l) for l in open("$BENCH_ROOT/results/smoke.jsonl")]
assert records, "the driver wrote no predictions"
widths = {r["batch_size"] for r in records}
assert widths == {4}, f"the driver did not batch its 4 control cells: batch sizes {widths}"
assert len({r["generation"] for r in records}) == len(records), "every draw must differ"
# ONE batch per condition, so one time per condition. --max-conditions is per GROUP, so this
# run scores one condition from each of the split's 4 groups, not one condition in total.
by_condition = {}
for r in records:
    by_condition.setdefault(r["condition"], set()).add(r["batch_seconds"])
for condition, times in by_condition.items():
    assert len(times) == 1, f"{condition}: 4 cells in one batch means one time, got {times}"
print(f"driver batched {len(records)} control cells into "
      f"{len(by_condition)} calls of {widths.pop()}, one per condition")
print("SMOKE PASSED")
PY
echo "finished $(date -Is)"
