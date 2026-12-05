"""Label leak of the switches (`bif.reproduce.leak`) on synthetic arrays."""

import random

import numpy as np
import pytest
import torch

from bif.data.make_synthetic_datasets import generate_invase
from bif.evaluation_metrics import binary_classification_metrics, create_rank, ragged_array
from bif.featimp import MCC_K
from bif.reproduce.leak import class_gap, label_leak, top_k_selection, true_features


def test_switches_selecting_the_truth_leak_as_much_as_the_truth() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    # true sets of varying size that depend on the class, so leak_truth > 0
    truth = rng.random((300, 11)) < np.where(y[:, None] == 1, 0.6, 0.2)
    S = truth + 0.5 * rng.random((300, 11))  # true features score highest
    leak, leak_truth = label_leak(S, y, truth)
    assert leak == leak_truth > 0


def test_classes_selecting_disjoint_features_leak_the_most() -> None:
    """Syn2-like: the true features 0-3 are the same for both classes, so leak_truth = 0."""
    y = np.array([0, 0, 0, 1, 1, 1, 1])
    S = np.zeros((7, 11), dtype=np.float32)
    S[y == 0, :4] = 1.0  # class 0 keeps the true features
    S[y == 1, 4:8] = 1.0  # class 1 keeps others
    truth = true_features("orange_skin", (7, 11), None)
    assert label_leak(torch.from_numpy(S), y, truth) == (8.0, 0.0)  # 2k with k = 4


def test_selection_follows_the_ranking_of_the_mcc() -> None:
    rng = np.random.default_rng(1)
    S = rng.random((50, 11)).astype(np.float32)
    S[:5] = 0.5  # ties are broken as in create_rank
    S[5:10, :3] = 0.0
    k = rng.integers(0, 6, 50)
    ranks = create_rank(S, 3)  # draws random numbers (unused), the leak does not
    expected = np.zeros(S.shape, dtype=bool)
    for i in range(50):
        expected[i, ranks[i, : k[i]]] = True
    np.testing.assert_array_equal(top_k_selection(S, k), expected)


@pytest.mark.parametrize(
    "dataset", ["xor", "orange_skin", "nonlinear_additive", "syn4", "syn5", "syn6"]
)
def test_true_features_are_those_of_the_mcc(dataset: str) -> None:
    """Switches equal to the true features have MCC 1 under `bif.run.evaluate`'s metric."""
    n = 200
    datatypes = generate_invase(n, dataset)[2] if "syn" in dataset else None
    truth = true_features(dataset, (n, 11), datatypes)
    assert truth.sum(axis=1).min() >= 2
    S = truth + 0.5 * np.random.default_rng(2).random((n, 11))
    # the per-instance true features as `featimp.test_get_switches` hands them to the MCC
    datatype_val = (
        None
        if datatypes is None
        else ragged_array([np.where(row > 0) for row in datatypes]).squeeze(1)
    )
    _, _, mcc = binary_classification_metrics(S, MCC_K[dataset], dataset, 2000, datatype_val)
    assert mcc == 1.0


def test_the_leak_draws_no_random_numbers() -> None:
    S = torch.rand(40, 11)
    y = np.arange(40) % 2
    truth = true_features("xor", (40, 11), None)
    random.seed(3)
    np.random.seed(3)
    torch.manual_seed(3)
    label_leak(S, y, truth)
    after = (random.random(), np.random.rand(), torch.rand(1))
    random.seed(3)
    np.random.seed(3)
    torch.manual_seed(3)
    assert after == (random.random(), np.random.rand(), torch.rand(1))


def test_invalid_inputs() -> None:
    truth = true_features("xor", (4, 11), None)
    with pytest.raises(ValueError, match="two classes"):
        class_gap(truth, np.zeros(4))
    with pytest.raises(ValueError, match="same n x d"):
        label_leak(np.zeros((4, 10)), np.arange(4) % 2, truth)
    with pytest.raises(ValueError, match="datatypes"):
        true_features("syn4", (4, 11), None)
    with pytest.raises(ValueError, match="alternating"):
        true_features("alternating", (4, 11), None)
