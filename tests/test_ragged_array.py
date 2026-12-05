import numpy as np

from bif.evaluation_metrics import ragged_array


def test_homogeneous_stays_numeric() -> None:
    arr = ragged_array([np.arange(3), np.arange(3)])
    assert arr.shape == (2, 3)
    assert np.issubdtype(arr.dtype, np.integer)


def test_ragged_gives_object_array() -> None:
    arr = ragged_array([np.arange(2), np.arange(4), np.arange(2)])
    assert arr.dtype == object
    assert arr.shape == (3,)
