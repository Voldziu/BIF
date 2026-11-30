"""Validation split of `train_network.get_data` (hyperparameter `split: "val"`)."""

import numpy as np
import pytest

from bif.run import build_args, synthetic
from bif.train_network import get_data


@pytest.fixture(autouse=True)
def no_save(monkeypatch: pytest.MonkeyPatch) -> None:
    # get_data generates synthetic data anew and saves it into data/synthetic (partly tracked)
    monkeypatch.setattr(np, "save", lambda *args, **kwargs: None)


def rows(a: np.ndarray) -> set[bytes]:
    return {row.tobytes() for row in a}


@pytest.mark.parametrize("dataset", ["xor", "syn4"])
def test_validation_part_comes_from_the_training_part(dataset: str) -> None:
    X, Xtst, y, _ytst, x_tot, _y_tot, dtr, _dtst, _nrel = get_data(
        build_args({"dataset": dataset}), synthetic
    )
    Xf, Xv, yf, yv, x_tot_v, _y_tot_v, dtr_v, dtst_v, nrel_v = get_data(
        build_args({"dataset": dataset, "split": "val"}), synthetic
    )
    assert (len(Xf), len(Xv), len(yf), len(yv)) == (6400, 1600, 6400, 1600)
    # the first 80% of the training part train the switches, its last 20% are the test set
    np.testing.assert_array_equal(Xf, X[:6400])
    np.testing.assert_array_equal(Xv, X[6400:])
    np.testing.assert_array_equal(yf, y[:6400])
    np.testing.assert_array_equal(yv, y[6400:])
    assert rows(Xv) <= rows(X)
    assert not rows(Xv) & rows(Xtst)
    np.testing.assert_array_equal(x_tot_v, x_tot)
    if dataset == "syn4":
        assert dtr is not None and dtst_v is not None
        np.testing.assert_array_equal(dtr_v, dtr[:6400])
        np.testing.assert_array_equal(dtst_v, dtr[6400:])
        np.testing.assert_array_equal(nrel_v, dtst_v.sum(axis=1))
    else:  # no per-instance ground truth
        assert dtr_v is None and dtst_v is None and nrel_v is None


def test_no_split_is_the_paper_split() -> None:
    plain = get_data(build_args({"dataset": "xor"}), synthetic)
    explicit = get_data(build_args({"dataset": "xor", "split": None}), synthetic)
    assert (len(plain[0]), len(plain[1])) == (8000, 2000)
    for a, b in zip(plain[:6], explicit[:6], strict=True):
        np.testing.assert_array_equal(a, b)


def test_unknown_split_and_real_data_are_rejected() -> None:
    with pytest.raises(ValueError, match="unknown split"):
        get_data(build_args({"dataset": "xor", "split": "test"}), synthetic)
    with pytest.raises(ValueError, match="synthetic data"):
        get_data(build_args({"dataset": "credit", "split": "val"}), synthetic)
