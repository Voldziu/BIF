"""Label leak of the patches the importance network selects (decision 8).

The same quantity as `bif.reproduce.leak.class_gap`, on the n x 49 mask of the k patches the
evaluation keeps: 0 when both classes keep the same patches, 2k when they keep disjoint ones.
"""

import numpy as np

from bif.mnist.mnist_utils import top_k_patch_mask
from bif.reproduce.leak import class_gap


def patch_mask(selection: np.ndarray, k: int) -> np.ndarray:
    """Boolean n x 49 mask of the k patches the evaluation keeps, ties to the lower index."""
    return top_k_patch_mask(selection, k)


def patch_leak(selection: np.ndarray, y: np.ndarray, k: int) -> float:
    """`class_gap` between the labels `y` of the k patches kept per image."""
    return class_gap(patch_mask(selection, k), np.asarray(y))
