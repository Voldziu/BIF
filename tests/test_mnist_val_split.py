"""Validation split of the 3-vs-8 MNIST loader (`load_two_label_mnist_split`)."""

from typing import Any

import numpy as np
import pytest
import torch as pt
from torch.utils.data import DataLoader, Subset

from bif.mnist.mnist_utils import (
    BinarizedMnistDataset,
    load_two_label_mnist_data,
    load_two_label_mnist_split,
)
from bif.utils.seed import set_seed

N_TRAIN_3_VS_8 = 11982  # 6131 threes + 5851 eights


def pre_change_loader(seed: int) -> tuple[DataLoader[Any], DataLoader[Any]]:
    """The loader as it was before the split existed, inlined as the reference."""
    set_seed(seed)
    train_data = BinarizedMnistDataset(train=True)
    test_data = BinarizedMnistDataset(train=False)
    return (
        DataLoader(train_data, batch_size=64, shuffle=True),
        DataLoader(test_data, batch_size=1000, shuffle=True),
    )


def first_batches(loader: DataLoader[Any], n: int = 3) -> list[tuple[pt.Tensor, pt.Tensor]]:
    batches = []
    for i, batch in enumerate(loader):
        if i == n:
            break
        batches.append(batch)
    return batches


def split(seed: int) -> tuple[Subset[Any], Subset[Any]]:
    train_loader, val_loader = load_two_label_mnist_split(False, 64, 1000, seed=seed)
    assert isinstance(train_loader.dataset, Subset)
    assert isinstance(val_loader.dataset, Subset)
    return train_loader.dataset, val_loader.dataset


def test_without_split_data_and_order_are_unchanged() -> None:
    ref_train, ref_test = pre_change_loader(0)
    ref_np_state = np.random.get_state()[1]
    ref = first_batches(ref_train) + first_batches(ref_test)

    set_seed(0)
    train, test = load_two_label_mnist_data(False, 64, 1000)
    np.testing.assert_array_equal(np.random.get_state()[1], ref_np_state)  # same numpy use
    got = first_batches(train) + first_batches(test)

    assert isinstance(train.dataset, BinarizedMnistDataset)
    assert isinstance(ref_train.dataset, BinarizedMnistDataset)
    np.testing.assert_array_equal(train.dataset.smp, ref_train.dataset.smp)
    np.testing.assert_array_equal(train.dataset.tgt, ref_train.dataset.tgt)
    for (x, y), (x_ref, y_ref) in zip(got, ref, strict=True):
        assert pt.equal(x, x_ref) and pt.equal(y, y_ref)


def test_split_is_disjoint_and_covers_the_training_part() -> None:
    train, val = split(0)
    tr_idx, val_idx = np.asarray(train.indices), np.asarray(val.indices)
    assert len(tr_idx) + len(val_idx) == N_TRAIN_3_VS_8
    assert len(val_idx) == round(0.2 * N_TRAIN_3_VS_8)
    assert not set(tr_idx.tolist()) & set(val_idx.tolist())
    np.testing.assert_array_equal(
        np.sort(np.concatenate([tr_idx, val_idx])), np.arange(N_TRAIN_3_VS_8)
    )
    # both parts index the paper's training part for the same seed
    set_seed(0)
    paper = BinarizedMnistDataset(train=True)
    assert isinstance(train.dataset, BinarizedMnistDataset)
    assert train.dataset is val.dataset
    np.testing.assert_array_equal(train.dataset.smp, paper.smp)
    np.testing.assert_array_equal(train.dataset.tgt, paper.tgt)


def test_split_leaves_global_rng_untouched() -> None:
    set_seed(123)
    torch_before, np_before = pt.get_rng_state(), np.random.get_state()
    load_two_label_mnist_split(False, 64, 1000, seed=0)
    np.testing.assert_array_equal(pt.get_rng_state().numpy(), torch_before.numpy())
    np_after = np.random.get_state()
    assert np_after[0] == np_before[0]
    np.testing.assert_array_equal(np_after[1], np_before[1])
    assert np_after[2:] == np_before[2:]


def test_split_depends_on_the_seed_only() -> None:
    set_seed(1)
    a_train, a_val = split(0)
    set_seed(2)  # a different global state must not change the split
    b_train, b_val = split(0)
    _c_train, c_val = split(1)
    assert list(a_val.indices) == list(b_val.indices)
    assert list(a_train.indices) == list(b_train.indices)
    assert set(a_val.indices) != set(c_val.indices)


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.1])
def test_split_rejects_degenerate_fractions(fraction: float) -> None:
    with pytest.raises(ValueError):
        load_two_label_mnist_split(False, 64, 1000, seed=0, val_fraction=fraction)
