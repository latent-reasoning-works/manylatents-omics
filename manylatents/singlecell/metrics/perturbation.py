"""Scores for a predicted response to a perturbation.

Pearson delta is the score the CellGemma report and the Virtual Cell Challenge's ``cell-eval``
suite lead with: the correlation between the predicted and the observed CHANGE from control,
rather than between predicted and observed expression. Correlating expression itself scores
mostly the baseline cell, which both a model and a do-nothing predictor reproduce.

The OBSERVED change is the same under both pairings below — the measured profile minus the
unperturbed population average. It is a property of the perturbation, so it must not shift with
how many cells a particular model was run on.

The PREDICTED change is where the two pairings differ, and they are not interchangeable. Both
are named here because a number reported without its pairing is not comparable with another:

``population``
    The report's definition. The average prediction minus the unperturbed population average.
    This is the number to quote against a published one.

``paired``
    The average of each prediction minus the control cell THAT prediction was made from, which
    needs ``prediction_controls``. This cancels the deviation of those particular control cells
    from the population, leaving the model's own error.

    That deviation is carried equally by every predictor built on a control profile, a
    fixed-shift baseline included, so ``paired`` does not favour one of them: both read higher
    under ``paired``, by an amount that shrinks as more control cells are averaged. What
    ``paired`` separates is the model's own error from the error of having sampled few control
    cells — a fixed shift reaches 1.0 under ``paired`` against the change it adds, while a
    predictor with noise of its own does not. Use it to read WHY a score is low; quote
    ``population``.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

__all__ = ["pearson_delta", "PAIRINGS"]

#: Pairings this module implements. Closed: a typo'd pairing silently defaulting to one of them
#: produces a number that looks comparable with the other and is not.
PAIRINGS = ("population", "paired")


def _rows(x: Any, name: str) -> np.ndarray:
    array = np.asarray(x, dtype=np.float64)
    if array.ndim == 1:
        array = array[None, :]
    if array.ndim != 2:
        raise ValueError(
            f"pearson_delta: {name} must be a 1D or 2D array, got shape {array.shape}"
        )
    if array.shape[0] == 0:
        raise ValueError(f"pearson_delta: {name} has no rows")
    return array


def pearson_delta(
    predicted: Any,
    observed: Any,
    control: Any,
    *,
    pairing: str = "population",
    prediction_controls: Optional[Any] = None,
) -> float:
    """Correlation between the predicted and the observed change from control.

    Args:
        predicted: ``(n_predictions, G)`` predicted post-perturbation expression, or ``(G,)``.
        observed: ``(n_observed, G)`` measured post-perturbation expression, or ``(G,)``. Averaged.
        control: ``(n_control, G)`` unperturbed expression, or ``(G,)``. Averaged. This is the
            population the change is measured FROM, on the observed side under both pairings and
            on the predicted side under ``population``. Pass every unperturbed profile available,
            not only the ones a model was run on.
        pairing: ``"population"`` or ``"paired"``. See the module docstring; the two are not
            comparable with each other.
        prediction_controls: required by ``pairing="paired"`` and rejected otherwise:
            ``(n_predictions, G)``, the control profile each prediction was made from, in the
            order of ``predicted``.

    Returns:
        Pearson r over all G genes. NaN if either change vector is constant, which is what a
        correlation of a flat vector is — a model that predicted no change at all scores NaN
        rather than zero, and that distinction is worth keeping.

    All inputs must be in ONE expression space: the same genes in the same order, under the same
    normalization. A decoder's output against a differently normalized ground truth produces a
    number that means nothing, and this function cannot detect that.
    """
    if pairing not in PAIRINGS:
        raise ValueError(f"pearson_delta: pairing must be one of {PAIRINGS}, got {pairing!r}")
    if pairing == "paired" and prediction_controls is None:
        raise ValueError("pearson_delta: pairing='paired' needs prediction_controls")
    if pairing == "population" and prediction_controls is not None:
        raise ValueError(
            "pearson_delta: prediction_controls only applies to pairing='paired'. Under "
            "'population' the predicted change is measured from `control`."
        )

    arrays = {
        "predicted": _rows(predicted, "predicted"),
        "observed": _rows(observed, "observed"),
        "control": _rows(control, "control"),
    }
    if prediction_controls is not None:
        arrays["prediction_controls"] = _rows(prediction_controls, "prediction_controls")
    widths = {name: array.shape[1] for name, array in arrays.items()}
    if len(set(widths.values())) != 1:
        # No array is the reference: naming one as "expected" sends a reader to the wrong fix.
        raise ValueError(
            f"pearson_delta: every input must have the same number of genes, got {widths}"
        )

    if pairing == "paired":
        paired_controls = arrays["prediction_controls"]
        if paired_controls.shape[0] != arrays["predicted"].shape[0]:
            raise ValueError(
                "pearson_delta: pairing='paired' needs one prediction_controls row per "
                f"prediction, got {paired_controls.shape[0]} for {arrays['predicted'].shape[0]}"
            )
        predicted_delta = (arrays["predicted"] - paired_controls).mean(axis=0)
    else:
        predicted_delta = arrays["predicted"].mean(axis=0) - arrays["control"].mean(axis=0)
    observed_delta = arrays["observed"].mean(axis=0) - arrays["control"].mean(axis=0)

    if np.ptp(predicted_delta) == 0 or np.ptp(observed_delta) == 0:
        return float("nan")
    return float(np.corrcoef(predicted_delta, observed_delta)[0, 1])
