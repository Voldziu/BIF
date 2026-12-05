import argparse

import numpy as np
import pytest
import torch

from bif import featimp
from bif.reproduce.oracle import (
    evaluate_subset,
    load_model_g,
    load_test_data,
    oracle_bound,
)
from bif.run import checkpoints

ADULT_SETS = [(10,), (4, 5, 10), (4, 5, 10, 11, 12)]


@pytest.mark.parametrize("keep", ADULT_SETS)
def test_evaluate_subset_equals_test_pruned(keep: tuple[int, ...]) -> None:
    X_test, y_test = load_test_data("adult_short")
    d = X_test.shape[1]
    # global S whose argsort puts exactly `keep` in the top k
    S = torch.arange(d, dtype=torch.float32) / 100
    S[list(keep)] = 1.0 + torch.arange(len(keep), dtype=torch.float32)
    args = argparse.Namespace(dataset="adult_short", switch_nn=0)
    expected = featimp.test_pruned(
        S, torch.Tensor(X_test), len(keep), checkpoints["adult_short"], X_test, y_test, args
    )
    model = load_model_g("adult_short", d)
    acc = evaluate_subset(
        model, torch.Tensor(X_test), torch.Tensor(np.mean(X_test, 0)), y_test, keep
    )
    assert acc == expected


def test_bound_is_the_best_single_feature() -> None:
    data = load_test_data("adult_short")
    X_test, y_test = data
    model = load_model_g("adult_short", X_test.shape[1])
    X_t, means = torch.Tensor(X_test), torch.Tensor(np.mean(X_test, 0))
    singles = [evaluate_subset(model, X_t, means, y_test, (j,)) for j in range(X_test.shape[1])]
    entry = oracle_bound("adult_short", 1, data)
    assert entry["bound"] == max(singles)
    assert entry["best_features"] == [int(np.argmax(singles))]  # first index wins ties
    assert entry["n_subsets"] == X_test.shape[1]
    assert entry["g_checkpoint"] == "adult_short_nn_LR_model0_epochs_2000_acc_0.84.npy"
