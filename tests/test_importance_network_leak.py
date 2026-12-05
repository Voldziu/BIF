"""Patch label leak (`bif.importance_network.leak`) on synthetic selections."""

import numpy as np
import pytest

from bif.importance_network.leak import patch_leak, patch_mask
from bif.mnist.mnist_utils import hard_select_data


def _selection(patch_scores: np.ndarray) -> np.ndarray:
    """n x 784 selection from n x 49 patch scores, laid out as the selectors duplicate them."""
    grid = patch_scores.reshape(-1, 7, 7)
    return np.repeat(np.repeat(grid, 4, axis=1), 4, axis=2).reshape(-1, 784)


def _pixels_of(mask: np.ndarray) -> np.ndarray:
    return _selection(mask.astype(np.float32)).astype(bool)


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_same_choice_in_both_classes_leaks_nothing(k: int) -> None:
    rng = np.random.default_rng(k)
    scores = np.tile(rng.permutation(49).astype(np.float32), (20, 1))
    y = np.repeat([0, 1], 10)
    assert patch_leak(_selection(scores), y, k) == 0.0


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_disjoint_patches_between_classes_leak_2k(k: int) -> None:
    y = np.array([0, 0, 0, 1, 1, 1, 1])
    scores = np.zeros((7, 49), dtype=np.float32)
    scores[y == 0, :k] = 1.0 + np.arange(k)
    scores[y == 1, 10 : 10 + k] = 1.0 + np.arange(k)
    assert patch_leak(_selection(scores), y, k) == pytest.approx(2 * k)


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_mask_keeps_the_patches_hard_select_data_keeps(k: int) -> None:
    rng = np.random.default_rng(10 + k)
    scores = rng.random((200, 49)).astype(np.float32)
    selection = _selection(scores)
    mask = patch_mask(selection, k)
    assert mask.shape == (200, 49)
    assert (mask.sum(axis=1) == k).all()
    data = np.ones((200, 784), dtype=np.float32)
    kept = hard_select_data(data, selection, k=k) != 0
    np.testing.assert_array_equal(kept, _pixels_of(mask))


def test_tie_at_the_boundary_keeps_the_lower_patch_index() -> None:
    scores = np.zeros((1, 49), dtype=np.float32)
    scores[0, [5, 2]] = 1.0  # two patches tie for k = 1
    expected = np.zeros((1, 49), dtype=bool)
    expected[0, 2] = True
    np.testing.assert_array_equal(patch_mask(_selection(scores), 1), expected)
