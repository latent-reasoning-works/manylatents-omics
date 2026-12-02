"""pseudobulk: pooling within a label, dropped leftovers, and the cell-to-group map."""

import numpy as np
import pytest
import scipy.sparse as sp

from manylatents.singlecell.preprocessing import pseudobulk


def test_counts_are_summed_within_a_group():
    counts = np.array([[1.0, 0, 2], [3.0, 1, 0], [0.0, 0, 5]])
    pooled, group_of_cell = pseudobulk(counts, group_size=3)
    assert pooled.shape == (1, 3)
    assert pooled.tolist() == [[4.0, 1.0, 7.0]]
    assert group_of_cell.tolist() == [0, 0, 0]
    assert pooled.dtype == np.float32


def test_cells_are_not_pooled_across_labels():
    counts = np.ones((8, 2))
    labels = ["a", "a", "a", "a", "b", "b", "b", "b"]
    pooled, group_of_cell = pseudobulk(counts, group_size=2, groups=labels)
    assert pooled.shape == (4, 2)
    # Each group's cells all carry one label.
    for group in range(4):
        rows = np.flatnonzero(group_of_cell == group)
        assert len({labels[r] for r in rows}) == 1


def test_leftover_cells_are_dropped_and_marked_minus_one():
    counts = np.ones((7, 2))
    pooled, group_of_cell = pseudobulk(counts, group_size=3)
    assert pooled.shape == (2, 2)
    assert (group_of_cell == -1).sum() == 1
    assert sorted(set(group_of_cell.tolist())) == [-1, 0, 1]


def test_a_label_below_min_groups_contributes_nothing():
    counts = np.ones((10, 2))
    labels = [0] * 8 + [1, 1]
    pooled, group_of_cell = pseudobulk(counts, group_size=2, groups=labels, min_groups=2)
    assert pooled.shape == (4, 2)  # label 1 makes one group, below min_groups=2
    assert set(group_of_cell[8:].tolist()) == {-1}


def test_every_count_is_conserved_when_the_groups_divide_evenly():
    rng = np.random.default_rng(0)
    counts = rng.poisson(3, size=(12, 5)).astype(float)
    pooled, _ = pseudobulk(counts, group_size=4)
    assert pooled.sum() == pytest.approx(counts.sum())


def test_sparse_input_gives_the_same_dense_result():
    rng = np.random.default_rng(1)
    counts = rng.poisson(1, size=(9, 4)).astype(float)
    dense, _ = pseudobulk(counts, group_size=3, random_state=7)
    sparse, _ = pseudobulk(sp.csr_matrix(counts), group_size=3, random_state=7)
    assert np.array_equal(dense, sparse)


def test_grouping_is_seeded():
    counts = np.arange(24.0).reshape(8, 3)
    a, _ = pseudobulk(counts, group_size=2, random_state=0)
    b, _ = pseudobulk(counts, group_size=2, random_state=0)
    c, _ = pseudobulk(counts, group_size=2, random_state=1)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_caller_supplied_neighbourhoods_are_honoured():
    # groups can carry a neighbourhood assignment, not only a condition.
    counts = np.array([[1.0], [10.0], [2.0], [20.0]])
    pooled, group_of_cell = pseudobulk(counts, group_size=2, groups=[0, 1, 0, 1])
    pairs = {tuple(sorted(np.flatnonzero(group_of_cell == g).tolist())) for g in range(2)}
    assert pairs == {(0, 2), (1, 3)}
    assert sorted(pooled.ravel().tolist()) == [3.0, 30.0]


def test_the_empty_result_keeps_the_gene_axis():
    pooled, group_of_cell = pseudobulk(np.ones((2, 5)), group_size=3)
    assert pooled.shape == (0, 5)
    assert group_of_cell.tolist() == [-1, -1]


def test_bad_arguments_are_rejected():
    with pytest.raises(ValueError, match="group_size"):
        pseudobulk(np.ones((4, 2)), group_size=0)
    with pytest.raises(ValueError, match="groups has"):
        pseudobulk(np.ones((4, 2)), group_size=2, groups=[0, 1])
