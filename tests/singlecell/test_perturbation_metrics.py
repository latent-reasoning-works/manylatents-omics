"""pearson_delta: the two pairings, how they differ, and the cases where a correlation is not defined."""

import numpy as np
import pytest

from manylatents.singlecell.metrics import PAIRINGS, pearson_delta

CONTROL = np.array([[1.0, 2.0, 3.0, 4.0]])
OBSERVED = np.array([[2.0, 4.0, 3.0, 1.0]])


def test_a_perfect_prediction_scores_one():
    assert pearson_delta(OBSERVED, OBSERVED, CONTROL) == pytest.approx(1.0)


def test_the_opposite_change_scores_minus_one():
    predicted = CONTROL - (OBSERVED - CONTROL)
    assert pearson_delta(predicted, OBSERVED, CONTROL) == pytest.approx(-1.0)


def test_scaling_the_predicted_change_does_not_move_a_correlation():
    half = CONTROL + (OBSERVED - CONTROL) * 0.5
    assert pearson_delta(half, OBSERVED, CONTROL) == pytest.approx(1.0)


def test_the_observed_change_is_measured_from_the_population_under_both_pairings():
    # The population holds 4 control profiles; a model was run on 1 of them.
    rng = np.random.default_rng(0)
    population = rng.normal(5, 2, size=(4, 50))
    change = rng.normal(0, 1, size=50)
    observed = population.mean(axis=0) + change
    one = population[:1]
    predicted = one + change
    # Both pairings see the same observed change, so a prediction of exactly that change scores
    # 1.0 under paired; under population the one control cell's own deviation is still in it.
    assert pearson_delta(
        predicted, observed, population, pairing="paired", prediction_controls=one
    ) == pytest.approx(1.0)
    assert pearson_delta(predicted, observed, population) < 1.0


def test_the_pairings_agree_once_enough_control_cells_are_averaged():
    rng = np.random.default_rng(1)
    population = rng.normal(5, 2, size=(200, 80))
    change = rng.normal(0, 1, size=80)
    observed = population.mean(axis=0) + change
    predicted = population + change
    population_score = pearson_delta(predicted, observed, population)
    paired_score = pearson_delta(
        predicted, observed, population, pairing="paired", prediction_controls=population
    )
    assert population_score == pytest.approx(paired_score, abs=1e-9)


def test_paired_isolates_a_predictor_s_own_error_and_favours_neither_predictor():
    rng = np.random.default_rng(2)
    population = rng.normal(5, 2, size=(30, 60))
    shift = rng.normal(0, 1, size=60)
    observed = population.mean(axis=0) + shift
    cells = population[:3]

    def score(predicted):
        return (
            pearson_delta(predicted, observed, population),
            pearson_delta(
                predicted, observed, population, pairing="paired", prediction_controls=cells
            ),
        )

    fixed_population, fixed_paired = score(cells + shift)
    noisy_population, noisy_paired = score(cells + shift + rng.normal(0, 1, size=(3, 60)))

    # A fixed shift has no error of its own, so paired sees the change exactly.
    assert fixed_paired == pytest.approx(1.0)
    # A predictor with its own noise does not reach 1.0 even when the control cells are cancelled.
    assert noisy_paired < 0.95
    # Both read higher under paired: the control-cell deviation is not charged to one of them.
    assert fixed_paired > fixed_population
    assert noisy_paired > noisy_population


def test_a_flat_change_is_not_a_correlation():
    assert np.isnan(pearson_delta(CONTROL, CONTROL * 2, CONTROL))  # predicted change flat zero
    assert np.isnan(pearson_delta(CONTROL * 2, CONTROL, CONTROL))  # observed change flat zero


def test_one_dimensional_inputs_are_accepted():
    assert pearson_delta(
        np.array([2.0, 4.0, 3.0]), np.array([2.0, 4.0, 3.0]), np.array([1.0, 2.0, 3.0])
    ) == pytest.approx(1.0)


def test_pairing_arguments_are_checked():
    with pytest.raises(ValueError, match="pairing"):
        pearson_delta(OBSERVED, OBSERVED, CONTROL, pairing="populaton")
    with pytest.raises(ValueError, match="needs prediction_controls"):
        pearson_delta(OBSERVED, OBSERVED, CONTROL, pairing="paired")
    with pytest.raises(ValueError, match="only applies to"):
        pearson_delta(OBSERVED, OBSERVED, CONTROL, prediction_controls=CONTROL)
    with pytest.raises(ValueError, match="one prediction_controls row per prediction"):
        pearson_delta(
            np.ones((3, 4)), OBSERVED, CONTROL, pairing="paired", prediction_controls=CONTROL
        )
    assert PAIRINGS == ("population", "paired")


def test_mismatched_and_empty_inputs_are_rejected():
    with pytest.raises(ValueError, match="same number of genes") as error:
        pearson_delta(np.ones((1, 3)), OBSERVED, CONTROL)
    assert "'predicted': 3" in str(error.value) and "'observed': 4" in str(error.value)
    with pytest.raises(ValueError, match="predicted has no rows"):
        pearson_delta(np.zeros((0, 4)), OBSERVED, CONTROL)
    with pytest.raises(ValueError, match="control has no rows"):
        pearson_delta(OBSERVED, OBSERVED, np.zeros((0, 4)))
