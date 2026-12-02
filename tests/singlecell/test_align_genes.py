"""align_genes: re-expressing a matrix in a model's own gene vocabulary."""

import numpy as np
import pytest
import scipy.sparse as sp

from manylatents.singlecell.preprocessing import align_genes


def test_columns_are_reordered_to_the_target():
    counts = np.array([[1.0, 2.0, 3.0]])
    aligned, found = align_genes(counts, ["A", "B", "C"], ["C", "A", "B"])
    assert aligned.tolist() == [[3.0, 1.0, 2.0]]
    assert found.tolist() == [True, True, True]


def test_a_missing_target_gene_is_zero_and_reported():
    counts = np.array([[1.0, 2.0]])
    aligned, found = align_genes(counts, ["A", "B"], ["A", "ZZZ", "B"])
    assert aligned.tolist() == [[1.0, 0.0, 2.0]]
    assert found.tolist() == [True, False, True]


def test_a_gene_the_target_does_not_want_is_dropped():
    counts = np.array([[1.0, 2.0, 3.0]])
    aligned, found = align_genes(counts, ["A", "B", "C"], ["A", "C"])
    assert aligned.tolist() == [[1.0, 3.0]]
    assert found.all()


def test_symbols_are_matched_without_case_by_default():
    counts = np.array([[5.0, 6.0]])
    aligned, _ = align_genes(counts, ["tp53", "myc"], ["MYC", "TP53"])
    assert aligned.tolist() == [[6.0, 5.0]]
    aligned, found = align_genes(counts, ["tp53", "myc"], ["MYC"], case_sensitive=True)
    assert found.tolist() == [False]
    assert aligned.tolist() == [[0.0]]


def test_a_duplicated_symbol_resolves_to_its_first_column():
    counts = np.array([[1.0, 2.0, 3.0]])
    aligned, _ = align_genes(counts, ["A", "A", "B"], ["A", "B"])
    assert aligned.tolist() == [[1.0, 3.0]]


def test_sparse_input_is_densified_in_the_target_order():
    counts = sp.csr_matrix(np.array([[0.0, 7.0, 0.0], [1.0, 0.0, 2.0]]))
    aligned, found = align_genes(counts, ["A", "B", "C"], ["C", "B", "MISSING"])
    assert aligned.tolist() == [[0.0, 7.0, 0.0], [2.0, 0.0, 0.0]]
    assert found.tolist() == [True, True, False]
    assert aligned.dtype == np.float32


def test_no_overlap_gives_an_all_zero_matrix_of_the_right_width():
    aligned, found = align_genes(np.ones((2, 2)), ["A", "B"], ["X", "Y", "Z"])
    assert aligned.shape == (2, 3)
    assert not aligned.any()
    assert not found.any()


def test_a_column_count_mismatch_is_rejected():
    with pytest.raises(ValueError, match="3 columns for 2 gene_names"):
        align_genes(np.ones((1, 3)), ["A", "B"], ["A"])
