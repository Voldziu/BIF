"""Masks, evaluator classifier and the two robust measures (`bif.importance_network.measures`)."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch as pt
import torch.nn as nn

from bif.importance_network import measures
from bif.importance_network.measures import (
    N_PATCHES,
    N_PIXELS,
    EvaluatorClassifier,
    content_sufficiency,
    donors,
    evaluator_path,
    faithfulness,
    ink_patch_mask,
    ink_patches,
    label_coder_mask,
    load_or_train_evaluator,
    mask_probe,
    pixel_mask,
    random_patch_masks,
    train_evaluator,
    uniform_patch_mask,
)
from bif.mnist.mnist_utils import BinarizedMnistDataset


def _weights(module: nn.Module) -> dict[str, pt.Tensor]:
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def _image(ink: list[int], value: float = 0.5) -> np.ndarray:
    """One 784-pixel image with every pixel of the listed patches set to `value`."""
    patches = np.zeros((1, N_PATCHES), dtype=bool)
    patches[0, ink] = True
    return (pixel_mask(patches) * value).astype(np.float32)


# --- 1.1 masks of the evaluator ----------------------------------------------------------------


def test_random_masks_keep_one_to_five_patches_equally_often() -> None:
    masks = random_patch_masks(50_000, np.random.default_rng(0))
    sizes = masks.sum(axis=1)
    assert masks.shape == (50_000, N_PATCHES)
    assert sizes.min() == 1 and sizes.max() == 5
    counts = np.bincount(sizes, minlength=6)[1:]
    sigma = np.sqrt(50_000 * 0.2 * 0.8)
    assert np.all(np.abs(counts - 10_000) < 5 * sigma)


def test_random_masks_repeat_with_the_same_seed() -> None:
    a = random_patch_masks(1000, np.random.default_rng(7))
    b = random_patch_masks(1000, np.random.default_rng(7))
    assert np.array_equal(a, b)


def test_pixel_mask_covers_the_4x4_square_of_a_patch() -> None:
    patches = np.zeros((1, N_PATCHES), dtype=bool)
    patches[0, 8] = True  # row 1, column 1 of the 7x7 grid
    img = pixel_mask(patches).reshape(28, 28)
    assert img.sum() == 16
    assert img[4:8, 4:8].all()


# --- 1.2 evaluator classifier ------------------------------------------------------------------


@pytest.fixture(scope="module")
def observed() -> dict[str, Any]:
    """One short training with the data and the masks it saw recorded."""
    seen: dict[str, Any] = {"train": [], "masks": [], "labels": []}
    original = BinarizedMnistDataset

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen["train"].append(kwargs.get("train", args[0] if args else None))
        return original(*args, **kwargs)

    def observe(masks: np.ndarray, labels: np.ndarray) -> None:
        seen["masks"].append(masks)
        seen["labels"].append(labels)

    np_before, pt_before = np.random.get_state()[1].copy(), pt.get_rng_state().clone()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(measures, "BinarizedMnistDataset", spy)
        seen["model"] = train_evaluator(0, epochs=1, observe=observe)
    seen["rng_unchanged"] = np.array_equal(np.random.get_state()[1], np_before) and pt.equal(
        pt.get_rng_state(), pt_before
    )
    return seen


def test_same_seed_gives_identical_weights(observed: dict[str, Any]) -> None:
    again = train_evaluator(0, epochs=1)
    a, b = _weights(observed["model"]), _weights(again)
    assert a.keys() == b.keys() and all(pt.equal(a[k], b[k]) for k in a)


def test_test_set_is_not_loaded_for_training(observed: dict[str, Any]) -> None:
    assert observed["train"] == [True]


def test_mask_is_independent_of_the_label(observed: dict[str, Any]) -> None:
    masks = np.concatenate(observed["masks"])
    labels = np.concatenate(observed["labels"])
    for c in (0.0, 1.0):
        assert (labels == c).sum() > 5000
    f0, f1 = masks[labels == 0].mean(axis=0), masks[labels == 1].mean(axis=0)
    n0, n1 = (labels == 0).sum(), (labels == 1).sum()
    p = 3 / N_PATCHES  # mean size 3 of 49 patches
    sigma = np.sqrt(p * (1 - p) * (1 / n0 + 1 / n1))
    assert np.all(np.abs(f0 - f1) < 5 * sigma)


def test_training_leaves_the_global_generators_alone(observed: dict[str, Any]) -> None:
    assert observed["rng_unchanged"]


def test_stored_evaluator_is_loaded_and_force_retrains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []

    def fake(seed: int, epochs: int = 30, observe: Any = None) -> EvaluatorClassifier:
        calls.append(seed)
        pt.manual_seed(len(calls))
        return EvaluatorClassifier().eval()

    monkeypatch.setattr(measures, "train_evaluator", fake)
    first = load_or_train_evaluator(3, 2, directory=tmp_path)
    assert evaluator_path(3, 2, tmp_path).name == "evaluator_seed3_epochs2.pt"
    assert evaluator_path(3, directory=tmp_path).name == "evaluator_seed3.pt"
    loaded = load_or_train_evaluator(3, 2, directory=tmp_path)
    assert calls == [3]
    assert all(pt.equal(v, _weights(loaded)[k]) for k, v in _weights(first).items())
    load_or_train_evaluator(3, 2, force=True, directory=tmp_path)
    assert calls == [3, 3]


# --- 2.1 content sufficiency -------------------------------------------------------------------


class Recorder(nn.Module):
    """Answers class 1 when the kept pixels sum above a threshold; records what it was given."""

    def __init__(self) -> None:
        super().__init__()
        self.inputs: list[tuple[pt.Tensor, pt.Tensor]] = []

    def forward(self, x: pt.Tensor, mask: pt.Tensor) -> pt.Tensor:
        self.inputs.append((x.clone(), mask.clone()))
        return x.sum(dim=1) - 4.0 + 0.1 * mask.float().sum(dim=1)


def test_sufficiency_depends_only_on_the_kept_pixels_and_the_mask() -> None:
    rng = np.random.default_rng(0)
    x = rng.random((200, N_PIXELS)).astype(np.float32)
    y = (rng.random(200) > 0.5).astype(np.float32)
    keep = uniform_patch_mask(200, 3, rng)
    noisy = np.where(pixel_mask(keep), x, rng.random(x.shape)).astype(np.float32)
    rec = Recorder()
    a = content_sufficiency(rec, x, y, keep)
    b = content_sufficiency(rec, noisy, y, keep)
    assert a == b
    seen_x, seen_mask = rec.inputs[0]
    assert pt.all(seen_x[~pt.from_numpy(pixel_mask(keep))] == 0)
    assert pt.equal(seen_mask, pt.from_numpy(keep))


def test_global_choice_does_not_depend_on_the_image() -> None:
    rng = np.random.default_rng(1)
    x = rng.random((300, N_PIXELS)).astype(np.float32)
    y = (rng.random(300) > 0.5).astype(np.float32)
    keep = np.repeat(uniform_patch_mask(1, 4, rng), 300, axis=0)  # one choice for every image
    perm = rng.permutation(300)
    assert content_sufficiency(Recorder(), x, y, keep) == content_sufficiency(
        Recorder(), x, y, keep[perm]
    )


def test_evaluator_runs_in_eval_mode_and_keeps_its_mode() -> None:
    model = EvaluatorClassifier().train()
    x = np.random.default_rng(0).random((10, N_PIXELS)).astype(np.float32)
    keep = uniform_patch_mask(10, 2, np.random.default_rng(0))
    one = content_sufficiency(model, x[:1].repeat(10, axis=0), np.ones(10), keep[:1].repeat(10, 0))
    assert one in (0.0, 1.0)  # batch statistics would make equal rows differ; eval mode does not
    assert model.training


# --- 2.2 faithfulness to g ---------------------------------------------------------------------


class Linear(nn.Module):
    def __init__(self, w: np.ndarray, b: float) -> None:
        super().__init__()
        self.w = pt.tensor(w, dtype=pt.float32)
        self.b = b

    def forward(self, x: pt.Tensor) -> pt.Tensor:
        return x @ self.w + self.b


def test_removing_empty_patches_changes_nothing() -> None:
    x = np.concatenate([_image([3, 10, 24]), _image([0, 1])])
    g = Linear(np.linspace(-1, 1, N_PIXELS), 0.3)
    remove = np.zeros((2, N_PATCHES), dtype=bool)
    remove[0, [5, 6, 40]] = True  # empty in image 0
    remove[1, [30, 48]] = True  # empty in image 1
    assert ink_patches(x)[remove].sum() == 0
    flip, drop = faithfulness(g, x, remove)
    assert flip == 0.0 and drop == 0.0


def test_reference_is_the_answer_of_g_not_the_label() -> None:
    # say the image is a 3 (label 0) and g wrongly says 8 (class 1); after the removal it still
    # says 8: that is no change of class, and the drop is measured on g's class 1. The measure
    # never sees the label.
    x = _image([10, 11, 12])  # 48 pixels of 0.5
    g = Linear(np.full(N_PIXELS, 0.05), 0.0)  # logit 1.2 on x, 0.8 without patch 10
    remove = np.zeros((1, N_PATCHES), dtype=bool)
    remove[0, 10] = True
    flip, drop = faithfulness(g, x, remove)
    assert flip == 0.0
    p, p2 = 1 / (1 + np.exp(-1.2)), 1 / (1 + np.exp(-0.8))
    assert drop == pytest.approx(p - p2, abs=1e-6)
    assert drop > 0.05


def test_removing_all_ink_drops_to_the_answer_on_an_empty_image() -> None:
    x = np.concatenate([_image([3, 10, 24], 0.7), _image([16, 17], 0.2)])
    g = Linear(np.linspace(-0.5, 1, N_PIXELS), -0.2)
    _, drop = faithfulness(g, x, ink_patches(x))
    with pt.no_grad():
        p = pt.sigmoid(g(pt.from_numpy(x))).double().numpy()
        p0 = float(pt.sigmoid(g(pt.zeros(1, N_PIXELS))).double())
    yhat = p > 0.5
    c, c0 = np.where(yhat, p, 1 - p), np.where(yhat, p0, 1 - p0)
    assert drop == pytest.approx(float((c - c0).mean()), abs=1e-7)


# --- 2.3 baselines -----------------------------------------------------------------------------


def test_ink_baseline_takes_every_ink_patch_when_there_are_fewer_than_k() -> None:
    x = np.concatenate([_image([5, 20]), _image(list(range(10, 30)))])
    mask = ink_patch_mask(x, 4, np.random.default_rng(0))
    assert mask.sum(axis=1).tolist() == [4, 4]
    assert mask[0, 5] and mask[0, 20]
    assert ink_patches(x[1:])[0][mask[1]].all()  # enough ink: only ink patches


def test_uniform_baseline_keeps_k_patches() -> None:
    mask = uniform_patch_mask(500, 3, np.random.default_rng(0))
    assert (mask.sum(axis=1) == 3).all()


# --- 2.4 diagnostics ---------------------------------------------------------------------------


def test_label_coder_masks_are_disjoint_and_the_probe_reads_them() -> None:
    rng = np.random.default_rng(0)
    y = (rng.random(2000) > 0.5).astype(np.float32)
    for k in (1, 5):
        m = label_coder_mask(y, k, rng)
        assert (m.sum(axis=1) == k).all()
        assert not (m[y == 0].any(axis=0) & m[y == 1].any(axis=0)).any()
        y_test = (rng.random(500) > 0.5).astype(np.float32)
        assert mask_probe(m, y, label_coder_mask(y_test, k, rng), y_test) == 1.0


def test_donor_is_another_image_of_the_opposite_class() -> None:
    rng = np.random.default_rng(0)
    y = (rng.random(1000) > 0.3).astype(np.float32)
    opp = donors(y, False, rng)
    assert (y[opp] != y).all()
    same = donors(y, True, rng)
    assert (y[same] == y).all() and (same != np.arange(len(y))).all()
