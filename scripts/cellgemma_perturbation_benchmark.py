#!/usr/bin/env python3
"""Score CellGemmaPredictor against a mean-shift baseline on a held-out perturbation split.

What this measures. For each held-out perturbation, CellGemma predicts the response of
``--n-controls`` unperturbed cells, and the average prediction is scored against the measured
response with ``pearson_delta``. The mean-shift baseline is the control cell plus one average
shift per dataset, which is the prior CellGemma is asked to improve on and the number the model
card reports beside its own.

Inputs, none of which this script fetches:

``--adata``
    Raw single-cell counts with one row per cell. ``--condition-key`` names the obs column
    holding the perturbation, and ``--control-value`` its unperturbed value. Gene symbols are
    read from ``var_names``.

``--split``
    JSON ``{"<group name>": ["<condition>", ...], ...}``, the held-out conditions grouped by
    generalization regime. Condition names must appear in ``--condition-key``, except that a
    ``+`` or ``_`` separator and a ``ctrl`` placeholder are accepted on either side. Produced by
    whatever defines the split; this script does not define one, so that the number it prints is
    attributable to a split someone else can point at.

``--weights``
    A local copy of the CellGemma model repository. Required on a compute node without internet.

The gene space is the decoder's: ``decoders/<name>/mean_delta_global.json`` lists the genes the
decoder was trained on, and every array here is in that order. A gene missing from ``--adata``
is held at zero and counted in the report, because a silently absent gene would inflate the
score of every model equally and hide how much of the transcriptome was actually read.

Resumable. Each prediction is appended to ``<out>.jsonl`` as it is made, and a rerun skips the
predictions already there. A job that hits its time limit is continued, not restarted.

Example (one condition, two controls, to check the wiring before a real run):

    python scripts/cellgemma_perturbation_benchmark.py \\
        --adata data/norman_raw.h5ad --split splits/norman_simulation_seed1.json \\
        --decoder norman --perturbation-label "Gene activation" \\
        --group-size 3 --target-library-size 12441 \\
        --n-controls 2 --max-conditions 1 --out /tmp/check
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

logger = logging.getLogger("cellgemma_benchmark")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--adata", required=True, type=Path, help="raw counts .h5ad")
    p.add_argument("--split", required=True, type=Path, help="JSON of held-out conditions by group")
    p.add_argument("--out", required=True, type=Path, help="output prefix: <out>.jsonl and <out>.json")
    p.add_argument("--decoder", default="norman", help="expression decoder name, and the gene space")
    p.add_argument("--weights", type=Path, default=None, help="local copy of the model repository")
    p.add_argument("--perturbation-label", default="Gene activation", help='"Gene activation" or "Gene knockdown"')
    p.add_argument("--condition-key", default="perturbation", help="obs column naming the perturbation")
    p.add_argument("--control-value", default="control", help="its value for unperturbed cells")
    p.add_argument("--group-size", type=int, default=3, help="cells summed per pseudobulk")
    p.add_argument("--target-library-size", type=float, default=12441.0, help="counts per profile after scaling")
    p.add_argument("--n-controls", type=int, default=20, help="control cells predicted per condition")
    p.add_argument("--max-conditions", type=int, default=None, help="per group; for a wiring check")
    p.add_argument("--batch-size", type=int, default=4, help="prompts per generate call")
    p.add_argument("--max-new-tokens", type=int, default=8192)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--score-only", action="store_true", help="score <out>.jsonl without predicting")
    return p.parse_args(argv)


def condition_targets(condition: str) -> list[str]:
    """Perturbed genes of a condition name, dropping a `ctrl` placeholder: `A+ctrl` -> `["A"]`."""
    parts = condition.replace("_", "+").split("+")
    return [g for g in parts if g and g.lower() != "ctrl"]


def build_expression_space(adata, genes, *, group_size, target_library_size, seed, condition_key, control_value):
    """Pseudobulk every condition into the decoder's gene space. Returns (controls, truth, report)."""
    import scipy.sparse as sp

    from manylatents.singlecell.preprocessing import align_genes, pseudobulk

    counts = sp.csr_matrix(adata.X)
    source_names = list(adata.var_names)
    # One alignment probe up front, so the report can say how much of the model's vocabulary
    # this dataset fills before any compute is spent.
    _, found = align_genes(counts[:1], source_names, genes)
    logger.info(
        "gene space: %d decoder genes, %d found in --adata, %d held at zero",
        len(genes), int(found.sum()), int((~found).sum()),
    )

    labels = adata.obs[condition_key].astype(str).values

    def pooled(mask, label_seed):
        """The vanilla path: pool raw counts, align to the model's genes, scale, log1p."""
        raw, _ = pseudobulk(counts[mask], group_size=group_size, random_state=seed + label_seed)
        if raw.shape[0] == 0:
            return np.zeros((0, len(genes)), dtype=np.float32)
        aligned, _ = align_genes(raw, source_names, genes)
        totals = aligned.sum(axis=1, keepdims=True)
        totals[totals == 0] = 1.0
        return np.log1p(aligned / totals * target_library_size)

    controls = pooled(labels == control_value, 0)
    if controls.shape[0] == 0:
        raise SystemExit(
            f"No control pseudobulks: --condition-key {condition_key!r} has no "
            f"{control_value!r} rows, or fewer than --group-size of them."
        )
    logger.info("control pseudobulks: %d", controls.shape[0])

    # One label per distinct target set, so `A+B` in the split finds `B_A` in the data.
    by_targets = {frozenset(condition_targets(label)): label for label in set(labels)}
    report = {
        "n_decoder_genes": len(genes),
        "n_genes_found": int(found.sum()),
        "n_genes_held_at_zero": int((~found).sum()),
        "n_control_pseudobulks": int(controls.shape[0]),
    }
    return controls, by_targets, pooled, labels, report


def predict_jobs(jobs, controls, genes, predictor, sink, batch_size, done=frozenset()):
    """Predict every job, writing one JSON line per prediction to ``sink``.

    One ``transform`` call carries ONE perturbation and MANY control cells, so a job is a whole
    condition and its control cells are sent together, in chunks of ``batch_size``. Sending them
    one at a time is what this function exists to prevent: ``generate`` costs the same for a
    single sequence as for a batch of them, because it runs until every sequence in the batch
    stops. Measured on job 12051083, which predicted one cell per call: 153 s per prediction,
    or 91 h for a 2,140-prediction split, against 13.7 h for the same work in batches of 20.

    ``done`` holds the ``(condition, rep)`` pairs already written, so a resumed job skips them.
    Reps therefore need not be contiguous within a chunk.

    Returns the number of predictions written.
    """
    import torch

    written = 0
    for group, condition, targets, draws in jobs:
        todo = [(rep, index) for rep, index in draws if (condition, rep) not in done]
        if not todo:
            continue
        predictor.targets = targets
        for start in range(0, len(todo), batch_size):
            chunk = todo[start : start + batch_size]
            started = time.time()
            with torch.no_grad():
                predicted = predictor.transform(controls[[index for _, index in chunk]])
            # A batch runs until EVERY sequence stops, so its cost is its longest member. A
            # per-prediction time would be a fiction; the batch's time is recorded once.
            seconds = round(time.time() - started, 1)
            rows = predicted.numpy() if hasattr(predicted, "numpy") else np.asarray(predicted)
            if rows.shape[0] != len(chunk):
                raise RuntimeError(
                    f"{condition}: asked for {len(chunk)} predictions, got {rows.shape[0]}"
                )
            for position, ((rep, control_index), row) in enumerate(zip(chunk, rows)):
                moved = np.flatnonzero(row != controls[control_index])
                sink.write(json.dumps({
                    "group": group, "condition": condition, "targets": targets, "rep": rep,
                    "control_index": control_index, "batch_size": len(chunk),
                    "batch_seconds": seconds,
                    # generations_ is in batch order, which is the order of `chunk`.
                    "generation": predictor.generations_[position],
                    # Sparse: the decoder moves only the genes the model listed.
                    "predicted": {genes[i]: float(row[i]) for i in moved},
                }) + "\n")
                written += 1
            sink.flush()
            logger.info(
                "%s %s reps %d-%d (%d cells) in %.0fs",
                group, condition, chunk[0][0], chunk[-1][0], len(chunk), seconds,
            )
    return written


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)

    import scanpy as sc
    import torch

    from manylatents.singlecell.algorithms import CellGemmaPredictor
    from manylatents.singlecell.metrics import pearson_delta

    split = json.loads(args.split.read_text())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    predictions_path = args.out.with_suffix(".jsonl")

    predictor = CellGemmaPredictor(
        targets=["PLACEHOLDER"],
        perturbation_label=args.perturbation_label,
        decoder=args.decoder,
        weights_path=str(args.weights) if args.weights else None,
        device=args.device,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        init_seed=args.seed,
    )
    predictor._ensure_loaded()
    genes = sorted(predictor._mean_delta)  # the decoder's gene space, in a fixed order
    predictor._set_genes(genes)

    logger.info("reading %s", args.adata)
    adata = sc.read_h5ad(args.adata)
    controls, by_targets, pooled, labels, report = build_expression_space(
        adata, genes,
        group_size=args.group_size, target_library_size=args.target_library_size,
        seed=args.seed, condition_key=args.condition_key, control_value=args.control_value,
    )

    # Which (condition, control cell) pairs to predict, and the measured response of each condition.
    rng = np.random.default_rng(args.seed)
    jobs, truth, skipped = [], {}, {}
    for group, conditions in split.items():
        kept = sorted(conditions)[: args.max_conditions] if args.max_conditions else sorted(conditions)
        for condition in kept:
            targets = condition_targets(condition)
            label = by_targets.get(frozenset(targets))
            if label is None:
                skipped[condition] = "not in --adata"
                continue
            measured = pooled(labels == label, abs(hash(label)) % 10_000 + 1)
            if measured.shape[0] == 0:
                skipped[condition] = "fewer cells than --group-size"
                continue
            truth[condition] = measured.mean(axis=0)
            # Without replacement: the same control cell twice is the same prompt twice, and
            # averaging a draw with itself buys no reduction in sampling noise.
            n_draws = min(args.n_controls, controls.shape[0])
            chosen = rng.choice(controls.shape[0], size=n_draws, replace=False)
            jobs.append((group, condition, targets, [(rep, int(i)) for rep, i in enumerate(chosen)]))
    # One job is ONE condition and all of its control cells, because one `transform` call is one
    # perturbation applied to many cells. Predicting cells one at a time was measured at 153 s
    # each, or 91 h for this split, since `generate` costs the same for one sequence as for a
    # batch of them. Conditions therefore complete in order, and a job stopped early covers the
    # first conditions fully rather than every condition thinly.
    jobs.sort(key=lambda job: (job[0], job[1]))
    for condition, why in skipped.items():
        logger.warning("skipping %s: %s", condition, why)
    logger.info(
        "%d conditions, %d predictions to make", len(truth), sum(len(job[3]) for job in jobs)
    )

    done = set()
    if predictions_path.exists():
        done = {(r["condition"], r["rep"]) for r in map(json.loads, predictions_path.open())}
        logger.info("%d predictions already in %s", len(done), predictions_path)

    if not args.score_only:
        with predictions_path.open("a") as sink:
            predict_jobs(jobs, controls, genes, predictor, sink, args.batch_size, done)

    # ── scoring ───────────────────────────────────────────────────────────────
    gene_index = {gene: i for i, gene in enumerate(genes)}
    mean_shift = np.array([predictor._mean_delta[gene] for gene in genes], dtype=np.float32)
    per_condition: dict = {}
    for record in map(json.loads, predictions_path.open()):
        condition = record["condition"]
        if condition not in truth:
            continue
        control = controls[record["control_index"]]
        baseline = np.maximum(0.0, control + mean_shift)
        predicted = baseline.copy()
        for gene, value in record["predicted"].items():
            predicted[gene_index[gene]] = value
        entry = per_condition.setdefault(condition, {"group": record["group"], "p": [], "b": [], "c": []})
        entry["p"].append(predicted)
        entry["b"].append(baseline)
        entry["c"].append(control)

    rows = []
    for condition, entry in sorted(per_condition.items()):
        scores = {"condition": condition, "group": entry["group"], "n_predictions": len(entry["p"])}
        used_controls = np.stack(entry["c"])
        for name, stack in (("cellgemma", entry["p"]), ("mean_shift", entry["b"])):
            # `controls` is every unperturbed pseudobulk, which is the population the observed
            # change is measured from. `used_controls` is only the cells predicted from.
            scores[f"{name}_population"] = pearson_delta(
                np.stack(stack), truth[condition], controls
            )
            scores[f"{name}_paired"] = pearson_delta(
                np.stack(stack), truth[condition], controls,
                pairing="paired", prediction_controls=used_controls,
            )
        rows.append(scores)

    score_names = [k for k in (rows[0] if rows else {}) if k.endswith(("population", "paired"))]
    summary = {"by_group": {}, "all": {}}
    for group in sorted({r["group"] for r in rows}):
        group_rows = [r for r in rows if r["group"] == group]
        summary["by_group"][group] = {"n_conditions": len(group_rows)} | {
            k: float(np.nanmean([r[k] for r in group_rows])) for k in score_names
        }
    if rows:
        summary["all"] = {"n_conditions": len(rows)} | {
            k: float(np.nanmean([r[k] for r in rows])) for k in score_names
        }

    result = {
        "arguments": {k: str(v) for k, v in vars(args).items()},
        "gene_space": report,
        "skipped_conditions": skipped,
        "per_condition": rows,
        "summary": summary,
    }
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=2))

    print(f"\n{'group':<16}{'n':>4}" + "".join(f"{k:>28}" for k in score_names))
    for group, values in summary["by_group"].items():
        print(f"{group:<16}{values['n_conditions']:>4}" + "".join(f"{values[k]:>28.3f}" for k in score_names))
    if rows:
        print(f"{'ALL':<16}{summary['all']['n_conditions']:>4}" + "".join(f"{summary['all'][k]:>28.3f}" for k in score_names))
    print(f"\nwrote {args.out.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
