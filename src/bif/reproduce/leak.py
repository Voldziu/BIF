"""Label leak of instance-wise switches: how differently the two classes select features.

The importance network sees the whole instance, so it can encode the label in the mask S
itself: if class 0 keeps one set of features and class 1 another, model g can read the class
from which features are kept rather than from their values. `leak` measures that difference
on the features the switches select; `leak_truth` is the same quantity for the true features,
the part of the difference that the ground truth itself explains (0 for Syn1-3, whose true
features are the same for every instance).
"""

import numpy as np
import torch

from bif.featimp import MCC_K

# datasets whose true features are the first k of every instance, matched by substring as in
# `bif.evaluation_metrics.binary_classification_metrics`
FIRST_K_DATASETS = ("xor", "XOR", "orange_skin", "nonlinear_additive", "subtract")


def true_features(dataset: str, shape: tuple[int, int], datatypes: np.ndarray | None) -> np.ndarray:
    """Boolean n x d mask of the true relevant features of every instance, as the MCC has them.

    Syn1-3 (xor, orange_skin, nonlinear_additive): the first `MCC_K[dataset]` features of every
    instance. Syn4-6: the nonzero entries of the instance's row of `datatypes`, which are the
    indices `featimp.test_get_switches` gives the MCC.
    """
    if any(name in dataset for name in FIRST_K_DATASETS):
        truth = np.zeros(shape, dtype=bool)
        truth[:, : MCC_K[dataset]] = True
        return truth
    if "syn" in dataset:
        if datatypes is None:
            raise ValueError(f"{dataset}: the true features come from datatypes, got None")
        truth = np.asarray(datatypes) > 0
        if truth.shape != shape:
            raise ValueError(f"{dataset}: datatypes have shape {truth.shape}, S has {shape}")
        return truth
    raise ValueError(f"no true features per instance for dataset {dataset!r}")


def top_k_selection(scores: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Boolean n x d mask of the `k[i]` features of instance i with the largest |score|.

    The order is the one `evaluation_metrics.create_rank` gives the MCC
    (`np.argsort(score)[::-1]` per instance, ties included), without its random permutation, so
    no random numbers are drawn.
    """
    magnitudes = np.abs(scores)
    selected = np.zeros(magnitudes.shape, dtype=bool)
    for i, (score, k_i) in enumerate(zip(magnitudes, k, strict=True)):
        selected[i, np.argsort(score)[::-1][:k_i]] = True
    return selected


def class_gap(mask: np.ndarray, y: np.ndarray) -> float:
    """Sum over features d of |freq_0(d) - freq_1(d)|.

    freq_c(d) is the fraction of the instances of class c whose `mask` row contains d. The sum is
    0 when both classes pick features alike and at most the mean number of picked features of
    class 0 plus that of class 1 (2k when the classes pick disjoint sets of k features).
    """
    classes = np.unique(y)
    if len(classes) != 2:
        raise ValueError(f"the label leak needs two classes, got {classes.tolist()}")
    freq = [mask[y == c].mean(axis=0) for c in classes]
    return float(np.abs(freq[0] - freq[1]).sum())


def label_leak(
    S: torch.Tensor | np.ndarray, y: np.ndarray, truth: np.ndarray
) -> tuple[float, float]:
    """(leak, leak_truth) of switches S (n x d; for sampling already averaged over the samples).

    Every instance selects k features, the k with the largest S, where k is the number of its
    true features in `truth` (n x d, see `true_features`), as in the MCC. `leak` is the
    `class_gap` of this selection between the labels `y`, `leak_truth` the one of `truth`.
    No random numbers are drawn, so the RNG states of numpy and torch stay as they were.
    """
    scores = S.detach().cpu().numpy() if isinstance(S, torch.Tensor) else np.asarray(S)
    truth = np.asarray(truth, dtype=bool)
    labels = np.asarray(y)
    if scores.ndim != 2 or truth.shape != scores.shape or labels.shape != scores.shape[:1]:
        raise ValueError(
            f"S {scores.shape}, true features {truth.shape} and labels {labels.shape} "
            "do not describe the same n x d instances"
        )
    selected = top_k_selection(scores, truth.sum(axis=1))
    return class_gap(selected, labels), class_gap(truth, labels)
