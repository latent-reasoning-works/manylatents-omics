#!/bin/bash
# Prepare the CellGemma benchmark on Mila. Run on the LOGIN node, which has internet; the
# compute node does not download anything.
#
#     bash scripts/stage_cellgemma_mila.sh
#
# Idempotent: each step is skipped if its output is already in place, so a re-run after a
# dropped connection continues rather than starting over. Downloads about 17 GB of weights and
# 700 MB of counts into $BENCH_ROOT on scratch, never into $HOME.
#
# This does only I/O and dependency resolution. No model is loaded here, per the rule that
# Python compute belongs in a job.

set -euo pipefail

BENCH_ROOT="${BENCH_ROOT:-/network/scratch/c/cesar.valdez/cellgemma-bench}"
BRANCH="${BRANCH:-feat/cellgemma-predictor}"
REPO_URL="${REPO_URL:-https://github.com/latent-reasoning-works/manylatents-omics.git}"
REPO="$BENCH_ROOT/manylatents-omics"
# scPerturb's copy of Norman 2019: raw counts over all genes, which the GEARS copy is not.
ADATA_URL="${ADATA_URL:-https://zenodo.org/records/7041849/files/NormanWeissman2019_filtered.h5ad}"
ADATA_NAME="${ADATA_NAME:-NormanWeissman2019_filtered.h5ad}"
DECODER="${DECODER:-norman}"
UV="${UV:-$HOME/.local/bin/uv}"
# Must name a CUDA build; see the install step below for why `auto` is wrong here.
TORCH_BACKEND="${TORCH_BACKEND:-cu126}"

mkdir -p "$BENCH_ROOT/results"
cd "$BENCH_ROOT"

echo "== repository =="
if [ -d "$REPO/.git" ]; then
    git -C "$REPO" fetch --depth 1 origin "$BRANCH"
    git -C "$REPO" checkout -q FETCH_HEAD
else
    git clone --depth 1 --branch "$BRANCH" "$REPO_URL" "$REPO"
fi
echo "at $(git -C "$REPO" rev-parse --short HEAD)"

# This installs the DEPENDENCIES. The code under test comes from the checkout at run time, via
# PYTHONPATH in the job scripts, so that a `git checkout` here is immediately what runs.
echo "== environment =="
if [ ! -x "$BENCH_ROOT/venv/bin/python" ]; then
    "$UV" venv --python 3.12 "$BENCH_ROOT/venv"
fi
# An installed torch satisfies the requirement whatever its build, so a CPU one left by an
# earlier run would survive a re-run with a CUDA backend. Drop it first, then re-resolve.
if "$BENCH_ROOT/venv/bin/python" -c 'import sys, torch; sys.exit(0 if "+cu" in torch.__version__ else 1)' 2>/dev/null; then
    echo "CUDA torch already installed"
else
    "$UV" pip uninstall --python "$BENCH_ROOT/venv/bin/python" torch torchvision >/dev/null 2>&1 || true
fi
# --extra cellgemma conflicts with --extra dogma by declaration; this benchmark needs neither.
# TORCH_BACKEND is EXPLICIT, never `auto`: this script runs on a login node, which has no GPU, so
# `auto` resolves to the CPU build and the job would then ignore the GPU it was allocated.
VIRTUAL_ENV="$BENCH_ROOT/venv" "$UV" pip install --python "$BENCH_ROOT/venv/bin/python" \
    "manylatents-omics[singlecell,cellgemma] @ $REPO" \
    --torch-backend="$TORCH_BACKEND"
"$BENCH_ROOT/venv/bin/python" - <<'PY'
import torch, transformers
print("torch", torch.__version__, "| transformers", transformers.__version__)
assert "+cu" in torch.__version__, (
    f"torch {torch.__version__} is not a CUDA build; the job would run on the CPU. "
    "Re-run with TORCH_BACKEND set to a CUDA version."
)
PY

echo "== model weights =="
if [ ! -f "$BENCH_ROOT/cellgemma-e4b/model.safetensors.index.json" ]; then
    "$BENCH_ROOT/venv/bin/python" - <<PY
from huggingface_hub import snapshot_download
path = snapshot_download(
    "google/cellgemma-e4b",
    local_dir="$BENCH_ROOT/cellgemma-e4b",
    allow_patterns=["*.json", "model-*.safetensors", "tokenizer*", "decoders/$DECODER/*"],
)
print("weights at", path)
PY
else
    echo "already at $BENCH_ROOT/cellgemma-e4b"
fi
du -sh "$BENCH_ROOT/cellgemma-e4b"

echo "== counts =="
if [ ! -s "$BENCH_ROOT/$ADATA_NAME" ]; then
    curl -fL --retry 3 -C - -o "$BENCH_ROOT/$ADATA_NAME" "$ADATA_URL"
else
    echo "already at $BENCH_ROOT/$ADATA_NAME"
fi
ls -la "$BENCH_ROOT/$ADATA_NAME"

cat <<EOF

staged. submit from the login node:

    cd $REPO && sbatch scripts/cellgemma_perturbation_benchmark.sbatch
EOF
