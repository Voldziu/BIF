"""Leak-robust measures of the patches an importance network selects (robust evaluation).

- Evaluator classifier (decision 1): pixels and a 49-bit patch mask in, trained on the
  training part of MNIST 3 vs 8 with masks drawn independently of the image, so it cannot learn
  that the position of the kept patches tells the class.
- Content sufficiency (decision 2): its accuracy on test images where only the selected patches
  are kept.
- Faithfulness to g (decision 3): how much g's answer changes when the selected patches are
  removed, relative to its answer on the full image.
- Baselines (decision 4) and the diagnostics of the measure itself (decision 5).

Every random draw here comes from a generator passed in by the caller; the global numpy and
torch generators are left as they were found, so nothing here changes a candidate's result.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch as pt
import torch.nn as nn
import torch.nn.functional as nnf
from sklearn.linear_model import LogisticRegression
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, Dataset

from bif.mnist.mnist_utils import GRID, PATCH, BinarizedMnistDataset, patch_view
from bif.paths import OUTPUTS_DIR
from bif.utils.logger import get_logger

logger = get_logger(__name__)

N_PATCHES = GRID * GRID
N_PIXELS = N_PATCHES * PATCH * PATCH
MAX_KEPT = 5  # masks of the evaluator keep 1..MAX_KEPT patches: the k of the evaluation

# the hyperparameters of the stored post-hoc classifier (`bif-mnist-posthoc`)
EVALUATOR_EPOCHS = 30
EVALUATOR_LR = 3e-4
EVALUATOR_LR_DECAY = 0.9
EVALUATOR_BATCH = 64
EVALUATOR_SEEDS = (0, 1)  # seed 0 gives the results, seed 1 only checks their stability
EVALUATOR_DIR = OUTPUTS_DIR / "importance-network"
_EVAL_BATCH = 1000
_DEVICE = pt.device("cpu")

# a batch of the evaluator's training: the patch masks drawn and the labels of their images
Observer = Callable[[np.ndarray, np.ndarray], None]


# --- masks -------------------------------------------------------------------------------------


def pixel_mask(patches: np.ndarray) -> np.ndarray:
    """n x 784 boolean pixel mask of an n x 49 patch mask (patches row-major, 4x4 each)."""
    grid = np.asarray(patches, dtype=bool).reshape(-1, GRID, GRID)
    return np.repeat(np.repeat(grid, PATCH, axis=1), PATCH, axis=2).reshape(-1, N_PIXELS)


def ink_patches(x: np.ndarray) -> np.ndarray:
    """n x 49 mask of the patches with any pixel above 0 (the background is exactly 0)."""
    return patch_view(np.asarray(x)).max(axis=2) > 0


def _first_by_priority(priority: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Mask of the `sizes[i]` patches of row i with the smallest priority."""
    ranks = np.argsort(np.argsort(priority, axis=1, kind="stable"), axis=1, kind="stable")
    return ranks < sizes[:, None]


def random_patch_masks(n: int, rng: np.random.Generator) -> np.ndarray:
    """n masks for the evaluator: size uniform on 1..5, then patches uniform without replacement.

    Draws nothing but the sizes and the patch keys, so the masks depend on `rng` and `n` only.
    """
    sizes = rng.integers(1, MAX_KEPT + 1, size=n)
    return _first_by_priority(rng.random((n, N_PATCHES)), sizes)


def uniform_patch_mask(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """k patches per image, uniform without replacement (the random baseline)."""
    return _first_by_priority(rng.random((n, N_PATCHES)), np.full(n, k))


def ink_patch_mask(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k random patches with ink per image; an image with fewer gets all of them plus random rest."""
    ink = ink_patches(x)
    priority = rng.random(ink.shape) + (~ink)  # every ink patch comes before every empty one
    return _first_by_priority(priority, np.full(len(ink), k))


def label_coder_mask(y: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """A choice that depends on the class only: k patches of even index for class 0, odd for 1.

    The pools split the 49 patches by parity, so neither covers a region of the image.
    """
    y = np.asarray(y)
    odd = (np.arange(N_PATCHES) % 2).astype(bool)
    in_pool = np.where((y > 0.5)[:, None], odd[None, :], ~odd[None, :])
    priority = rng.random(in_pool.shape) + (~in_pool)
    return _first_by_priority(priority, np.full(len(y), k))


# --- evaluator classifier ----------------------------------------------------------------------


class EvaluatorClassifier(nn.Module):
    """`BinarizedTestClassifier` with the 49-bit patch mask next to the 784 pixels."""

    def __init__(self, d_hid: int = 300) -> None:
        super().__init__()
        self.fc1 = nn.Linear(N_PIXELS + N_PATCHES, d_hid)
        self.fc2 = nn.Linear(d_hid, d_hid)
        self.fc3 = nn.Linear(d_hid, 1)
        self.bn1 = nn.BatchNorm1d(d_hid)
        self.bn2 = nn.BatchNorm1d(d_hid)

    def forward(self, x: pt.Tensor, mask: pt.Tensor) -> pt.Tensor:
        h = pt.cat([pt.flatten(x, 1), mask.float()], dim=1)
        h = nnf.relu(self.bn1(self.fc1(h)))
        h = nnf.relu(self.bn2(self.fc2(h)))
        out: pt.Tensor = self.fc3(h).flatten()  # logit of class 1
        return out


@contextmanager
def isolated_rng(seed: int) -> Iterator[None]:
    """Seed numpy and torch for the block and give the caller its generator states back."""
    np_state = np.random.get_state()
    try:
        with pt.random.fork_rng(devices=[]):
            np.random.seed(seed)
            pt.manual_seed(seed)
            yield
    finally:
        np.random.set_state(np_state)


def evaluator_path(
    seed: int, epochs: int = EVALUATOR_EPOCHS, directory: Path = EVALUATOR_DIR
) -> Path:
    """Weights file; a smoke run with other epochs gets a name of its own."""
    suffix = "" if epochs == EVALUATOR_EPOCHS else f"_epochs{epochs}"
    return directory / f"evaluator_seed{seed}{suffix}.pt"


def evaluator_train_data() -> Dataset[tuple[pt.Tensor, pt.Tensor]]:
    """The training part of MNIST 3 vs 8; the test set is never loaded for training."""
    return BinarizedMnistDataset(train=True, label_a=3, label_b=8)


def train_evaluator(
    seed: int,
    epochs: int = EVALUATOR_EPOCHS,
    observe: Observer | None = None,
) -> EvaluatorClassifier:
    """Train the evaluator with masks drawn anew for every image of every step.

    Seeded from `seed` alone, inside `isolated_rng`: the same seed gives the same weights, and
    the caller's numpy and torch generators are as before. `observe` sees each batch's masks
    and labels (for checks only).
    """
    with isolated_rng(seed):
        data = evaluator_train_data()  # shuffles with the (seeded) global numpy RNG
        loader = DataLoader(data, batch_size=EVALUATOR_BATCH, shuffle=True)
        rng = np.random.default_rng(seed)
        model = EvaluatorClassifier().to(_DEVICE)
        optimizer = pt.optim.Adam(model.parameters(), lr=EVALUATOR_LR)
        scheduler = StepLR(optimizer, step_size=1, gamma=EVALUATOR_LR_DECAY)
        for epoch in range(epochs):
            model.train()
            total = 0.0
            for x_batch, y_batch in loader:
                masks = random_patch_masks(len(x_batch), rng)  # independent of x and y
                if observe is not None:
                    observe(masks, y_batch.numpy())
                pixels = pt.from_numpy(pixel_mask(masks))
                optimizer.zero_grad()
                logits = model(x_batch * pixels, pt.from_numpy(masks))
                loss = nnf.binary_cross_entropy_with_logits(logits, y_batch)
                loss.backward()  # type: ignore[no-untyped-call]  # torch's Tensor.backward is untyped
                optimizer.step()
                total += loss.item()
            scheduler.step()
            logger.info("evaluator seed %d epoch %d loss %.4f", seed, epoch, total)
    return model.eval()


def load_or_train_evaluator(
    seed: int,
    epochs: int = EVALUATOR_EPOCHS,
    force: bool = False,
    directory: Path = EVALUATOR_DIR,
) -> EvaluatorClassifier:
    """The stored evaluator of `seed`; trained and stored when missing or with `force`."""
    path = evaluator_path(seed, epochs, directory)
    if path.exists() and not force:
        model = EvaluatorClassifier()
        model.load_state_dict(pt.load(path, map_location="cpu"))
        logger.info("evaluator seed %d loaded from %s", seed, path)
        return model.eval()
    model = train_evaluator(seed, epochs)
    path.parent.mkdir(parents=True, exist_ok=True)
    pt.save(model.state_dict(), path)
    logger.info("evaluator seed %d trained and stored in %s", seed, path)
    return model


# --- the two measures --------------------------------------------------------------------------


def _outputs(model: Callable[..., pt.Tensor], *inputs: np.ndarray) -> np.ndarray:
    """Model outputs in batches, without gradients."""
    out = []
    n = len(inputs[0])
    with pt.no_grad():
        for i in range(0, n, _EVAL_BATCH):
            batch = [pt.as_tensor(a[i : i + _EVAL_BATCH]) for a in inputs]
            out.append(model(*batch).numpy())
    if not out:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(out)


@contextmanager
def _eval_mode(model: nn.Module) -> Iterator[None]:
    was = model.training
    model.eval()
    try:
        yield
    finally:
        model.train(was)


def _masked(x: np.ndarray, keep: np.ndarray) -> np.ndarray:
    out: np.ndarray = np.asarray(x, dtype=np.float32) * pixel_mask(keep)
    return out.astype(np.float32)


def content_sufficiency(
    evaluator: nn.Module, x: np.ndarray, y: np.ndarray, keep: np.ndarray
) -> float:
    """Accuracy of the evaluator against the true label with only the patches of `keep` left."""
    keep = np.asarray(keep, dtype=bool)
    with _eval_mode(evaluator):
        logits = _outputs(evaluator, _masked(x, keep), keep)
    return float(((logits > 0) == (np.asarray(y) > 0.5)).mean())


def posthoc_accuracy(
    classifier: nn.Module, x: np.ndarray, y: np.ndarray, keep: np.ndarray
) -> float:
    """Accuracy of the stored post-hoc classifier with only the patches of `keep` left."""
    with _eval_mode(classifier):
        logits = _outputs(classifier, _masked(x, keep))
    return float(((logits > 0) == (np.asarray(y) > 0.5)).mean())


def faithfulness(g: nn.Module, x: np.ndarray, remove: np.ndarray) -> tuple[float, float]:
    """Class flips and mean confidence drop of g after zeroing the patches of `remove`.

    The reference is g's own answer on the full image, not the true label: ŷ = (p > 0.5) with
    p = sigmoid(g(x)), c = the probability of ŷ; after removal c' is the probability of the same
    ŷ. Returns (share of images whose class changes, mean of c - c').
    """
    full = np.asarray(x, dtype=np.float32)
    removed = (full * ~pixel_mask(remove)).astype(np.float32)
    with _eval_mode(g):
        p = 1 / (1 + np.exp(-_outputs(g, full).astype(np.float64)))
        p2 = 1 / (1 + np.exp(-_outputs(g, removed).astype(np.float64)))
    yhat = p > 0.5
    c = np.where(yhat, p, 1 - p)
    c2 = np.where(yhat, p2, 1 - p2)
    return float(((p2 > 0.5) != yhat).mean()), float((c - c2).mean())


# --- diagnostics -------------------------------------------------------------------------------


def donors(y: np.ndarray, same_class: bool, rng: np.random.Generator) -> np.ndarray:
    """For every image the index of another image of the same (or the opposite) class."""
    y = np.asarray(y)
    out = np.empty(len(y), dtype=int)
    for c in (0.0, 1.0):
        pool = np.flatnonzero((y == c) if same_class else (y != c))
        idx = np.flatnonzero(y == c)
        pick = rng.choice(pool, size=len(idx))
        clash = pick == idx  # never the image itself
        pick[clash] = pool[(np.searchsorted(pool, pick[clash]) + 1) % len(pool)]
        out[idx] = pick
    return out


def mask_probe(
    train_masks: np.ndarray, y_train: np.ndarray, test_masks: np.ndarray, y_test: np.ndarray
) -> float:
    """Accuracy of a logistic regression that sees only which patches were chosen, no pixels."""
    probe = LogisticRegression(max_iter=2000).fit(train_masks, y_train)
    return float(probe.score(test_masks, y_test))
