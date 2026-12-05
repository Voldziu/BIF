"""Top-k patch selection with a tie-break (`hard_select_patches`) against `hard_select_data`."""

import numpy as np
import pytest

from bif.mnist.mnist_utils import hard_select_data, hard_select_patches, top_k_patch_mask


def _selection(patch_scores: np.ndarray) -> np.ndarray:
    """n x 784 selection from n x 49 patch scores, laid out as the selectors duplicate them."""
    grid = patch_scores.reshape(-1, 7, 7)
    return np.repeat(np.repeat(grid, 4, axis=1), 4, axis=2).reshape(-1, 784)


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_without_ties_equals_hard_select_data(k: int) -> None:
    rng = np.random.default_rng(k)
    selection = _selection(rng.random((300, 49)).astype(np.float32))
    data = rng.random((300, 784)).astype(np.float32) + 0.5  # no pixel equals the baseline
    np.testing.assert_array_equal(
        hard_select_patches(data, selection, k), hard_select_data(data, selection, k=k)
    )


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_ties_keep_exactly_k_patches_lowest_index_first(k: int) -> None:
    scores = np.zeros((3, 49), dtype=np.float32)  # image 0: all 49 patches tie
    scores[1, [40, 7, 30, 1, 20, 9]] = 1.0  # image 1: six tie at the top
    scores[2, 48] = 2.0  # image 2: one clear winner, the rest tie below it
    selection = _selection(scores)
    with pytest.raises(AssertionError):
        hard_select_data(np.ones((3, 784), dtype=np.float32), selection, k=k)
    mask = top_k_patch_mask(selection, k)
    assert (mask.sum(axis=1) == k).all()
    assert np.flatnonzero(mask[0]).tolist() == list(range(k))
    assert np.flatnonzero(mask[1]).tolist() == sorted([1, 7, 9, 20, 30, 40][:k])
    assert np.flatnonzero(mask[2]).tolist() == sorted([48, *range(k - 1)])
    kept = hard_select_patches(np.ones((3, 784), dtype=np.float32), selection, k) != 0
    assert (kept.sum(axis=1) == 16 * k).all()


def test_one_ulp_apart_within_a_patch_still_keeps_whole_patches() -> None:
    # threaded softplus can leave the 16 copies of a patch score 1 ulp apart
    rng = np.random.default_rng(0)
    selection = _selection(rng.random((50, 49)).astype(np.float32))
    selection[:, 0] = np.nextafter(selection[:, 0], np.float32(0))
    data = np.ones((50, 784), dtype=np.float32)
    for k in (1, 2, 3, 4, 5):
        kept = hard_select_patches(data, selection, k) != 0
        assert (kept.sum(axis=1) == 16 * k).all()
        np.testing.assert_array_equal(kept, hard_select_data(data, selection, k=k) != 0)
