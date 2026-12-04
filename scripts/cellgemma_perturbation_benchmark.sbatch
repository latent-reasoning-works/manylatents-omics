#!/bin/bash
# Score CellGemma against a mean-shift baseline on a held-out perturbation split (Mila).
#
# Submit from the Mila LOGIN node; everything below runs on the compute node:
#     sbatch scripts/cellgemma_perturbation_benchmark.sbatch
#
# Expects these to exist already, because a compute node should not be the first place a
# download is attempted. scripts/stage_cellgemma_mila.sh prepares all three:
#   $BENCH_ROOT/cellgemma-e4b/   the model repository, including decoders/$DECODER/
#   $BENCH_ROOT/$ADATA_NAME      raw counts, one row per cell
#   $BENCH_ROOT/venv/            a Python environment with the singlecell and cellgemma extras
#
# The driver appends each prediction to <out>.jsonl and skips what is already there, so a job
# that hits the time limit is CONTINUED by submitting this script again, not restarted.
#
# The limit is MEASURED, not guessed, and the measurement is counter-intuitive. `generate` runs a
# batch until EVERY sequence stops, so a batch costs its LONGEST member. 17% of generations hit
# the 8,192-token cap, so a batch of 20 contains a capped one 98% of the time and nearly every
# batch runs the full length. The smoke probe timed a full-length batch of 16 at 502 s on an
# A100, and the work is ONE batch per condition: 107 batches, about 14 h, where dividing total
# tokens by throughput would have said 5.7 h. 12 h plus one resubmit is the compromise.
#
# BATCH_SIZE must therefore DIVIDE N_CONTROLS, and the whole-condition batch is the best choice.
# A remainder costs a full batch: at BATCH_SIZE=16 and N_CONTROLS=20 every condition runs a batch
# of 16 and then a batch of 4, and the batch of 4 costs what the batch of 16 cost, which is 27 h
# for the split instead of 14 h. Larger is not free either, only cheap: peak memory at 16 was
# 25 GiB of 79 GiB, so 20 fits with room, and the smoke test proves it at this exact size before
# the queue is committed to.
#SBATCH --job-name=cellgemma-bench
#SBATCH --partition=main
#SBATCH --gres=gpu:a100l:1
#SBATCH --cpus-per-task=4
# 48G is the per-user ceiling of Mila's main-partition QOS (with cpu=8, gres/gpu=2); a 64G
# request is rejected outright with QOSMaxMemoryPerUser. The driver needs roughly 10G: the
# sparse counts and their CSR copy dominate, and the model's weights live on the GPU.
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out

set -euo pipefail

BENCH_ROOT="${BENCH_ROOT:-/network/scratch/c/cesar.valdez/cellgemma-bench}"
REPO="${REPO:-$BENCH_ROOT/manylatents-omics}"
ADATA_NAME="${ADATA_NAME:-NormanWeissman2019_filtered.h5ad}"
SPLIT_NAME="${SPLIT_NAME:-splits/norman_gears_simulation_seed1.json}"
DECODER="${DECODER:-norman}"
PERTURBATION_LABEL="${PERTURBATION_LABEL:-Gene activation}"
GROUP_SIZE="${GROUP_SIZE:-3}"
TARGET_LIBRARY_SIZE="${TARGET_LIBRARY_SIZE:-12441}"
N_CONTROLS="${N_CONTROLS:-20}"
# One batch per condition: see the note on BATCH_SIZE dividing N_CONTROLS, above.
BATCH_SIZE="${BATCH_SIZE:-$N_CONTROLS}"
OUT="${OUT:-$BENCH_ROOT/results/norman_n${N_CONTROLS}}"

# No HuggingFace download from the compute node: every file comes from --weights.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

echo "node $(hostname)  job ${SLURM_JOB_ID:-none}  started $(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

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

python scripts/cellgemma_perturbation_benchmark.py \
    --adata "$BENCH_ROOT/$ADATA_NAME" \
    --split "$SPLIT_NAME" \
    --weights "$BENCH_ROOT/cellgemma-e4b" \
    --decoder "$DECODER" \
    --perturbation-label "$PERTURBATION_LABEL" \
    --group-size "$GROUP_SIZE" \
    --target-library-size "$TARGET_LIBRARY_SIZE" \
    --n-controls "$N_CONTROLS" \
    --batch-size "$BATCH_SIZE" \
    --device cuda \
    --out "$OUT"

echo "finished $(date -Is)"
