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
#   5. the driver runs end to end on one condition and writes finite scores
#SBATCH --job-name=cellgemma-smoke
#SBATCH --partition=main
#SBATCH --gres=gpu:a100l:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out

set -euo pipefail

BENCH_ROOT="${BENCH_ROOT:-/network/scratch/c/cesar.valdez/cellgemma-bench}"
REPO="${REPO:-$BENCH_ROOT/manylatents-omics}"
ADATA_NAME="${ADATA_NAME:-NormanWeissman2019_filtered.h5ad}"
DECODER="${DECODER:-norman}"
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

python - <<PY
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
    weights_path=WEIGHTS, device="cuda", max_new_tokens=256, batch_size=2,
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

from manylatents.singlecell.preprocessing import pseudobulk

adata = sc.read_h5ad("$BENCH_ROOT/$ADATA_NAME")
symbols = [str(v).upper() for v in adata.var_names]
first = {}
for column, symbol in enumerate(symbols):
    first.setdefault(symbol, column)
found = np.array([g in first for g in genes])
columns = np.array([first[g] for g in genes if g in first])
is_control = (adata.obs["$CONDITION_KEY"].astype(str).values == "$CONTROL_VALUE")
check("control cells are present", int(is_control.sum()) > 0, f"{int(is_control.sum())} cells")
pooled, _ = pseudobulk(sp.csr_matrix(adata.X)[np.flatnonzero(is_control)][:, columns],
                       group_size=3, random_state=0)
control = np.zeros(len(genes), dtype=np.float32)
control[found] = pooled[0]
control = np.log1p(control / control.sum() * $TARGET_LIBRARY_SIZE)
check("the control cell looks like a cell", 3000 < int((control > 0).sum()) < 12000,
      f"{int((control > 0).sum())} expressed genes")

predicted = predictor.transform(np.stack([control, control]))

check("transform returns one row per control cell", tuple(predicted.shape) == (2, len(genes)),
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

print()
print("FAILURES:", failures if failures else "none")
raise SystemExit(1 if failures else 0)
PY

echo
echo "== driver end to end, one condition =="
python scripts/cellgemma_perturbation_benchmark.py \
    --adata "$BENCH_ROOT/$ADATA_NAME" \
    --split splits/norman_gears_simulation_seed1.json \
    --weights "$BENCH_ROOT/cellgemma-e4b" \
    --decoder "$DECODER" \
    --perturbation-label "Gene activation" \
    --n-controls 2 --max-conditions 1 --batch-size 2 \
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
print("SMOKE PASSED")
PY
echo "finished $(date -Is)"
