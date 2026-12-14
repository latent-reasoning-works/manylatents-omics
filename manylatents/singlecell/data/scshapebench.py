"""scShapeBench (arXiv:2605.12662) loaders: plain dicts and arrays, no classes.

Files come from the Hugging Face dataset ``scShape-Benchmark/scShapeBench``
(``scripts/download_scshapebench.py``) under ``${omics_data:}/scshapebench``.
Real datasets are h5ad and load through ``AnnDataModule``
(``configs/data/scshapebench.yaml``); this module covers what that per-cell
module cannot: per-dataset shape labels and the synthetic point clouds.

Data attribution: scShape-Benchmark, scShapeBench, arXiv:2605.12662,
https://huggingface.co/datasets/scShape-Benchmark/scShapeBench (CC BY 4.0).
These loaders do not vendor upstream code. The data licence is separate
from this repository's Apache-2.0 code licence.
"""

import json
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from manylatents._data_paths import omics_data_root

CLASSES = ("archetypal", "multi_branch", "simple_traj", "clusters")
PUBLISHED_AGGREGATIONS = ("majority", "soft", "confidence_weighted", "union")

# The benchmark's default label set. It ships only in the scShapeBench GitHub
# repo (benchmarks/scrnaseq/labels/high_support_labels.json), so it is rebuilt
# here from the annotations: a class is active when at least 5 annotators chose
# it, and a dataset is kept when any class is active. Checked on 2026-12-13
# against that file (Git blob 44c8977f5b3e7d7cba1ecbb5c15243e3093c1a4c):
# same 79 datasets, same labels, same 316 per-class support values.
HIGH_SUPPORT_MIN = 5


def scshapebench_root(root: Optional[Path] = None) -> Path:
    """The dataset directory: ``root`` if given, else ``<omics data>/scshapebench``."""
    return Path(root) if root is not None else omics_data_root() / "scshapebench"


# data/sample holds 9 of the real datasets byte for byte (same LFS hashes as
# data/scRNAseq), so a laptop with only the sample subset finds them there.
REAL_DIRS = ("scRNAseq", "sample")


def real_path(dataset_id: str, root: Optional[Path] = None) -> Path:
    """Find a local h5ad, preferring scRNAseq over sample; raise if missing."""
    data = scshapebench_root(root) / "data"
    for folder in REAL_DIRS:
        path = data / folder / f"{dataset_id}.h5ad"
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"no {dataset_id}.h5ad under {data} (scRNAseq or sample); "
        "run uv run python -m scripts.download_scshapebench --subset all"
    )


def list_real(root: Optional[Path] = None) -> list[str]:
    """Dataset ids of the real h5ad files present locally."""
    data = scshapebench_root(root) / "data"
    if not any((data / folder).is_dir() for folder in REAL_DIRS):
        raise FileNotFoundError(f"no real datasets under {data}; run scripts.download_scshapebench")
    return sorted({
        p.stem for folder in REAL_DIRS for p in (data / folder).glob("*.h5ad")
        if p.is_file()
    })


def load_shape_labels(aggregation: str = "high_support", root: Optional[Path] = None) -> dict:
    """Per-dataset shape labels as ``{dataset_id: {class: value}}``.

    ``high_support`` gives 0/1 values rebuilt from the annotations; the
    published aggregations give the floats in ``labels/labels.parquet``.
    """
    labels_dir = scshapebench_root(root) / "labels"
    if aggregation == "high_support":
        votes = pd.read_parquet(labels_dir / "annotations.parquet")
        support = votes.groupby("dataset_id")[list(CLASSES)].sum()
        kept = support[support.max(axis=1) >= HIGH_SUPPORT_MIN]
        return {
            dataset_id: {c: int(row[c] >= HIGH_SUPPORT_MIN) for c in CLASSES}
            for dataset_id, row in kept.iterrows()
        }
    if aggregation not in PUBLISHED_AGGREGATIONS:
        raise ValueError(
            f"unknown aggregation {aggregation!r}; "
            f"expected high_support or one of {PUBLISHED_AGGREGATIONS}"
        )
    table = pd.read_parquet(labels_dir / "labels.parquet")
    table = table[table["aggregation"] == aggregation]
    return {
        row["dataset_id"]: {c: float(row[c]) for c in CLASSES}
        for _, row in table.iterrows()
    }


def list_synthetic(root: Optional[Path] = None) -> list[int]:
    """Ids with both the canonical .npz and .json files present locally.

    Incomplete pairs and unrelated filenames are omitted. An existing empty
    directory returns []; a missing directory raises FileNotFoundError.
    """
    folder = scshapebench_root(root) / "data" / "synthetic"
    if not folder.is_dir():
        # An empty list here would let a caller build an empty table without noticing.
        raise FileNotFoundError(f"no synthetic samples at {folder}; run scripts.download_scshapebench")
    return sorted(
        int(p.stem.removeprefix("sample_")) for p in folder.glob("sample_*.npz")
        if re.fullmatch(r"sample_[0-9]{5,}", p.stem)
        and p.stem == f"sample_{int(p.stem.removeprefix('sample_')):05d}"
        and p.is_file() and p.with_suffix(".json").is_file()
    )


def load_synthetic(sample_id: int, root: Optional[Path] = None) -> dict:
    """One synthetic sample: noisy ``points``, the true ``graph`` and ``meta``.

    ``graph`` matches the evaluator's truth payload (``nodes``, ``edges``,
    ``node_positions`` keyed by ``str(node)``) so it can be scored unchanged.
    """
    stem = scshapebench_root(root) / "data" / "synthetic" / f"sample_{sample_id:05d}"
    for suffix in (".npz", ".json"):
        path = stem.with_suffix(suffix)
        if not path.is_file():
            raise FileNotFoundError(
                f"missing synthetic sample file {path}; "
                "run uv run python -m scripts.download_scshapebench"
            )
    with np.load(f"{stem}.npz", allow_pickle=False) as arrays:
        nodes = arrays["nodes"].tolist()
        graph = {
            "nodes": nodes,
            "edges": arrays["edges"].tolist(),
            "node_positions": {
                str(n): pos for n, pos in zip(nodes, arrays["positions"].tolist())
            },
        }
        return {
            "points": arrays["noisy_points"],
            "clean_points": arrays["clean_points"],
            "graph": graph,
            "meta": json.loads(Path(f"{stem}.json").read_text()),
        }
