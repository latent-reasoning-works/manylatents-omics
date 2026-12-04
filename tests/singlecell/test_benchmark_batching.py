"""predict_jobs: the benchmark driver must send control cells to the model in batches.

These tests exist because of a measured failure. Job 12051083 passed --batch-size 16 and then
called transform with one cell at a time, so every generation ran at batch 1. `generate` runs
until every sequence in a batch stops, so one sequence costs what sixteen cost: the split needed
91 h instead of 14 h. Nothing in the run said so, because a batch of one row is a valid batch.
"""

import importlib.util
import io
import json
from pathlib import Path

import numpy as np
import pytest

DRIVER = Path(__file__).resolve().parents[2] / "scripts" / "cellgemma_perturbation_benchmark.py"


def load_driver():
    spec = importlib.util.spec_from_file_location("cellgemma_benchmark_driver", DRIVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


driver = load_driver()
GENES = ["AAA", "BBB", "CCC"]


class StubPredictor:
    """Records the width of every batch it is given, and moves gene 1 by the rep's index."""

    def __init__(self):
        self.batch_widths = []
        self.targets_seen = []
        self.generations_ = []

    def transform(self, controls):
        controls = np.asarray(controls, dtype=np.float32)
        self.batch_widths.append(controls.shape[0])
        self.targets_seen.append(tuple(self.targets))
        self.generations_ = [f"+BBB call{len(self.batch_widths)} row{i}" for i in range(len(controls))]
        predicted = controls.copy()
        predicted[:, 1] += 1.0 + np.arange(len(controls), dtype=np.float32)
        return predicted


def run(jobs, controls, batch_size, done=frozenset()):
    predictor = StubPredictor()
    sink = io.StringIO()
    written = driver.predict_jobs(jobs, controls, GENES, predictor, sink, batch_size, done)
    records = [json.loads(line) for line in sink.getvalue().splitlines()]
    return predictor, records, written


def job(condition, n_draws, group="combo_seen0", first_index=0):
    draws = [(rep, first_index + rep) for rep in range(n_draws)]
    return (group, condition, [condition], draws)


def test_a_condition_is_sent_as_one_batch_not_one_cell_at_a_time():
    controls = np.arange(60, dtype=np.float32).reshape(20, 3)
    predictor, records, written = run([job("MYC+ctrl", 20)], controls, batch_size=20)
    assert predictor.batch_widths == [20], "20 cells must cost one generate call, not twenty"
    assert written == 20
    assert len(records) == 20


def test_a_condition_larger_than_the_batch_is_split_into_full_chunks():
    controls = np.arange(60, dtype=np.float32).reshape(20, 3)
    predictor, _, _ = run([job("MYC+ctrl", 20)], controls, batch_size=16)
    assert predictor.batch_widths == [16, 4]


def test_batch_size_one_is_still_honoured_for_a_wiring_check():
    controls = np.arange(9, dtype=np.float32).reshape(3, 3)
    predictor, records, _ = run([job("MYC+ctrl", 3)], controls, batch_size=1)
    assert predictor.batch_widths == [1, 1, 1]
    assert [r["batch_size"] for r in records] == [1, 1, 1]


def test_each_row_is_written_against_its_own_control_cell_and_rep():
    controls = np.arange(12, dtype=np.float32).reshape(4, 3)
    _, records, _ = run([job("MYC+ctrl", 4)], controls, batch_size=4)
    assert [r["rep"] for r in records] == [0, 1, 2, 3]
    assert [r["control_index"] for r in records] == [0, 1, 2, 3]
    # The stub moves gene BBB by 1 + the row's position in the batch.
    for rep, record in enumerate(records):
        assert record["predicted"] == {"BBB": pytest.approx(controls[rep, 1] + 1.0 + rep)}


def test_a_generation_is_paired_with_its_row_in_batch_order():
    controls = np.arange(9, dtype=np.float32).reshape(3, 3)
    _, records, _ = run([job("MYC+ctrl", 3)], controls, batch_size=3)
    assert [r["generation"] for r in records] == [
        "+BBB call1 row0", "+BBB call1 row1", "+BBB call1 row2",
    ]


def test_one_time_is_recorded_for_the_batch_not_per_prediction():
    controls = np.arange(12, dtype=np.float32).reshape(4, 3)
    _, records, _ = run([job("MYC+ctrl", 4)], controls, batch_size=4)
    # A batch costs its longest member, so the four rows share one measurement.
    assert len({r["batch_seconds"] for r in records}) == 1
    assert all(r["batch_size"] == 4 for r in records)


def test_targets_are_set_once_per_condition():
    controls = np.arange(12, dtype=np.float32).reshape(4, 3)
    jobs = [job("MYC+ctrl", 2), job("JUN+CEBPB", 2, first_index=2)]
    predictor, records, _ = run(jobs, controls, batch_size=2)
    assert predictor.batch_widths == [2, 2]
    assert predictor.targets_seen == [("MYC+ctrl",), ("JUN+CEBPB",)]
    assert [r["condition"] for r in records] == ["MYC+ctrl"] * 2 + ["JUN+CEBPB"] * 2


def test_predictions_already_done_are_skipped_and_the_rest_still_batch():
    controls = np.arange(60, dtype=np.float32).reshape(20, 3)
    done = {("MYC+ctrl", rep) for rep in range(0, 20, 2)}
    predictor, records, written = run([job("MYC+ctrl", 20)], controls, batch_size=16, done=done)
    assert written == 10
    # The ten that remain go in ONE batch, not ten: a resume must not lose the batching.
    assert predictor.batch_widths == [10]
    # Reps are not contiguous after a resume, and each must still carry its own control cell.
    assert [r["rep"] for r in records] == [1, 3, 5, 7, 9, 11, 13, 15, 17, 19]
    assert [r["control_index"] for r in records] == [1, 3, 5, 7, 9, 11, 13, 15, 17, 19]


def test_a_fully_done_condition_costs_no_generation():
    controls = np.arange(9, dtype=np.float32).reshape(3, 3)
    done = {("MYC+ctrl", rep) for rep in range(3)}
    predictor, records, written = run([job("MYC+ctrl", 3)], controls, batch_size=16, done=done)
    assert predictor.batch_widths == []
    assert (written, records) == (0, [])


def test_a_predictor_that_returns_the_wrong_number_of_rows_is_an_error():
    class DropsARow(StubPredictor):
        def transform(self, controls):
            return super().transform(controls)[:-1]

    predictor = DropsARow()
    with pytest.raises(RuntimeError, match="asked for 3 predictions, got 2"):
        driver.predict_jobs(
            [job("MYC+ctrl", 3)], np.arange(9, dtype=np.float32).reshape(3, 3),
            GENES, predictor, io.StringIO(), 3,
        )


def test_the_default_is_that_nothing_is_done():
    controls = np.arange(9, dtype=np.float32).reshape(3, 3)
    predictor = StubPredictor()
    written = driver.predict_jobs(
        [job("MYC+ctrl", 3)], controls, GENES, predictor, io.StringIO(), 3,
    )
    assert written == 3
