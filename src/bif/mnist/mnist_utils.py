"""
Test learning feature importance under DP and non-DP models
"""

__author__ = "anon_m"

# from switch_model_wrapper import SwitchWrapper, loss_function, MnistNet
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

# import matplotlib.pyplot as plt
# import torch.nn as nn
# from torch.nn.parameter import Parameter
# import sys
import torch as pt
import torch.nn as nn
import torch.nn.functional as nnf
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset

# from data.tab_dataloader import load_cervical, load_adult, load_credit
from torchvision import datasets, transforms

from bif.paths import DATA_DIR
from bif.utils.logger import get_logger

matplotlib.use("Agg")  # to plot without Xserver
import matplotlib.cm as cm
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import StepLR

logger = get_logger(__name__)


class BinarizedMnistDataset(Dataset):  # type: ignore[type-arg]  # base left unsubscripted to keep the diff annotation-only
    def __init__(
        self,
        train: bool,
        label_a: int = 3,
        label_b: int = 8,
        data_path: Path = DATA_DIR,
        download: bool = True,
        tgt_type: type[np.floating[Any]] = np.float32,
    ) -> None:
        super().__init__()
        self.train = train
        base_data = datasets.MNIST(data_path, train=train, download=download)

        ids_a, ids_b = base_data.targets == label_a, base_data.targets == label_b
        smp_a, smp_b = base_data.data[ids_a], base_data.data[ids_b]
        n_a, n_b = smp_a.shape[0], smp_b.shape[0]
        tgt_a, tgt_b = base_data.targets[ids_a], base_data.targets[ids_b]
        pert = np.random.permutation(n_a + n_b)
        tgt = np.concatenate([np.zeros(tgt_a.shape), np.ones(tgt_b.shape)])[pert]
        smp = np.concatenate([smp_a, smp_b])[pert]

        smp = np.reshape(smp, (-1, 784))
        self.tgt: np.ndarray = tgt.astype(tgt_type)
        self.smp: np.ndarray = smp.astype(np.float32) / 255

    def __len__(self) -> int:
        return self.tgt.shape[0]  # type: ignore[no-any-return]  # ndarray.shape entries are typed Any

    def __getitem__(self, idx: int) -> tuple[pt.Tensor, pt.Tensor]:
        return pt.tensor(self.smp[idx]), pt.tensor(self.tgt[idx])


def load_mnist_data(
    use_cuda: bool,
    batch_size: int,
    test_batch_size: int,
    data_path: Path = DATA_DIR,
) -> tuple[DataLoader[Any], DataLoader[Any]]:
    kwargs: dict[str, Any] = {"num_workers": 1, "pin_memory": True} if use_cuda else {}
    transform = transforms.Compose([transforms.ToTensor()])
    train_data = datasets.MNIST(data_path, train=True, download=True, transform=transform)
    train_loader = pt.utils.data.DataLoader(
        train_data, batch_size=batch_size, shuffle=True, **kwargs
    )
    test_data = datasets.MNIST(data_path, train=False, transform=transforms.Compose([transform]))
    test_loader = pt.utils.data.DataLoader(
        test_data, batch_size=test_batch_size, shuffle=True, **kwargs
    )
    return train_loader, test_loader


def load_two_label_mnist_data(
    use_cuda: bool,
    batch_size: int,
    test_batch_size: int,
    data_path: Path = DATA_DIR,
    label_a: int = 3,
    label_b: int = 8,
    tgt_type: type[np.floating[Any]] = np.float32,
) -> tuple[DataLoader[tuple[pt.Tensor, pt.Tensor]], DataLoader[tuple[pt.Tensor, pt.Tensor]]]:
    # select only samples of labels a and b, then binarize labels as a=0 and b=1

    kwargs: dict[str, Any] = {"num_workers": 1, "pin_memory": True} if use_cuda else {}

    train_data = BinarizedMnistDataset(
        train=True, label_a=label_a, label_b=label_b, data_path=data_path, tgt_type=tgt_type
    )
    test_data = BinarizedMnistDataset(
        train=False, label_a=label_a, label_b=label_b, data_path=data_path, tgt_type=tgt_type
    )

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, **kwargs)
    test_loader = DataLoader(test_data, batch_size=test_batch_size, shuffle=True, **kwargs)
    return train_loader, test_loader


def load_two_label_mnist_split(
    use_cuda: bool,
    batch_size: int,
    test_batch_size: int,
    seed: int,
    val_fraction: float = 0.2,
    data_path: Path = DATA_DIR,
    label_a: int = 3,
    label_b: int = 8,
) -> tuple[DataLoader[tuple[pt.Tensor, pt.Tensor]], DataLoader[tuple[pt.Tensor, pt.Tensor]]]:
    """Split the training part of `load_two_label_mnist_data` into train and validation.

    The training part is built as the paper builds it right after `set_seed(seed)`, and the
    validation indices come from their own generator seeded by `seed`, so the split depends on
    the seed alone and the global numpy and torch RNG leave this call as they entered it.
    """
    if not 0 < val_fraction < 1:
        raise ValueError(f"val_fraction must lie in (0, 1), got {val_fraction}")
    kwargs: dict[str, Any] = {"num_workers": 1, "pin_memory": True} if use_cuda else {}

    # BinarizedMnistDataset shuffles with the global numpy RNG: draw that from the seed, then put
    # the caller's state back so the paper's order of RNG use after this call is unchanged
    np_state = np.random.get_state()
    try:
        np.random.seed(seed)
        train_data = BinarizedMnistDataset(
            train=True, label_a=label_a, label_b=label_b, data_path=data_path
        )
    finally:
        np.random.set_state(np_state)

    n = len(train_data)
    n_val = round(val_fraction * n)
    perm = np.random.default_rng(seed).permutation(n)
    val_idx, train_idx = perm[:n_val].tolist(), perm[n_val:].tolist()

    train_loader = DataLoader(
        Subset(train_data, train_idx), batch_size=batch_size, shuffle=True, **kwargs
    )
    val_loader = DataLoader(
        Subset(train_data, val_idx), batch_size=test_batch_size, shuffle=True, **kwargs
    )
    logger.info("Validation split (seed %d): %d train, %d validation", seed, n - n_val, n_val)
    return train_loader, val_loader


def switch_select_data(
    selector: Callable[[pt.Tensor], pt.Tensor],
    loader: DataLoader[tuple[pt.Tensor, pt.Tensor]],
    device: pt.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_data: list[np.ndarray]
    y_data: list[np.ndarray]
    selection: list[np.ndarray]
    phis: list[np.ndarray]
    x_data, y_data, selection, phis = [], [], [], []
    with pt.no_grad():
        for x_tr, y_tr in loader:
            x_data.append(x_tr.numpy())
            y_data.append(y_tr.numpy())
            phi = nnf.softplus(selector(x_tr.to(device)))
            x_sel = phi / pt.sum(phi, dim=1)[:, None] * 16  # multiply by patch size
            phis.append(phi.cpu().numpy())
            selection.append(x_sel.cpu().numpy())
    return (
        np.concatenate(x_data),
        np.concatenate(y_data),
        np.concatenate(selection),
        np.concatenate(phis),
    )


def hard_select_data(
    data: np.ndarray, selection: np.ndarray, k: int = 1, baseline_val: float = 0
) -> np.ndarray:
    effective_k = 16 * k
    sorted_selection = np.sort(selection, axis=1)
    threshold_by_sample = sorted_selection[:, -effective_k]

    below_threshold = selection < threshold_by_sample[:, None]
    feats_selected = 784 - np.sum(below_threshold, axis=1)
    assert np.max(feats_selected) == float(effective_k)
    assert np.max(feats_selected) == np.min(feats_selected)
    data_to_select = np.copy(data)
    data_to_select[below_threshold] = baseline_val

    # make sure no sample has more nonzero entries than allowed in the selection
    assert np.max(np.sum(data_to_select != baseline_val, axis=1)) <= float(effective_k)
    return data_to_select


PATCH = 4  # side of a patch in pixels
GRID = 7  # patches per image side
PATCH_PIXELS = PATCH * PATCH


def patch_view(pixels: np.ndarray) -> np.ndarray:
    """n x 49 x 16 view of n x 784 pixels, patches row-major as the selectors duplicate them."""
    grid = pixels.reshape(-1, GRID, PATCH, GRID, PATCH).transpose(0, 1, 3, 2, 4)
    return grid.reshape(-1, GRID * GRID, PATCH_PIXELS)


def top_k_patch_mask(selection: np.ndarray, k: int) -> np.ndarray:
    """Boolean n x 49 mask of the k highest-scoring patches; ties go to the lower patch index.

    Where `hard_select_data` keeps no tie at the k-th patch this is exactly the set it keeps;
    where it would fail its assertion on a tie, this still keeps k patches, so a network that
    scores patches alike (e.g. a small convolution) can be evaluated at all.

    A patch scores the largest of its 16 values: they are copies of one score, but threaded
    softplus can leave them 1 ulp apart, and wherever `hard_select_data` passes, every kept
    patch lies wholly above every dropped one, so the max picks the same set.
    """
    selection = np.asarray(selection)
    if selection.ndim != 2 or selection.shape[1] != GRID * GRID * PATCH_PIXELS:
        raise ValueError(
            f"selection must be n x {GRID * GRID * PATCH_PIXELS}, got {selection.shape}"
        )
    scores = patch_view(selection).max(axis=2)
    order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    mask = np.zeros(scores.shape, dtype=bool)
    np.put_along_axis(mask, order, True, axis=1)
    return mask


def hard_select_patches(
    data: np.ndarray, selection: np.ndarray, k: int, baseline_val: float = 0
) -> np.ndarray:
    """`hard_select_data` with the patch tie-break of `top_k_patch_mask` instead of its assertion."""
    keep = top_k_patch_mask(selection, k)
    pixels = np.repeat(keep, PATCH_PIXELS, axis=1).reshape(-1, GRID, GRID, PATCH, PATCH)
    pixels = pixels.transpose(0, 1, 3, 2, 4).reshape(data.shape)
    data_to_select = np.copy(data)
    data_to_select[~pixels] = baseline_val
    return data_to_select


def make_select_loader(
    x_select: np.ndarray,
    y_select: np.ndarray,
    train: bool,
    batch_size: int,
    use_cuda: bool,
    data_path: Path = DATA_DIR,
) -> DataLoader[tuple[pt.Tensor, pt.Tensor]]:
    train_data = BinarizedMnistDataset(train=train, data_path=data_path)
    train_data.smp, train_data.tgt = x_select, y_select.astype(np.float32)
    kwargs: dict[str, Any] = {"num_workers": 1, "pin_memory": True} if use_cuda else {}
    data_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, **kwargs)
    return data_loader


def plot_switches(switch_mat: np.ndarray, n_rows: int, n_cols: int, save_path: str) -> None:
    # normalize to fit the plot
    switch_mat = switch_mat - np.min(switch_mat, axis=1)[:, None]
    switch_mat = switch_mat / np.max(switch_mat, axis=1)[:, None]
    logger.debug("switch_mat min: %s, max: %s", np.min(switch_mat), np.max(switch_mat))

    bs = switch_mat.shape[0]
    n_to_fill = n_rows * n_cols - bs
    mnist_mat = np.reshape(switch_mat, (bs, 28, 28))
    fill_mat = np.zeros((n_to_fill, 28, 28))
    mnist_mat = np.concatenate([mnist_mat, fill_mat])
    mnist_mat_as_list = [
        np.split(mnist_mat[n_rows * i : n_rows * (i + 1)], n_rows) for i in range(n_cols)
    ]
    mnist_mat_flat = np.concatenate(
        [np.concatenate(k, axis=1).squeeze() for k in mnist_mat_as_list], axis=1
    )

    plt.imsave(save_path + ".png", mnist_mat_flat, cmap=cm.gray, vmin=0.0, vmax=1.0)


def train_classifier(
    classifier: nn.Module,
    train_loader: DataLoader[tuple[pt.Tensor, pt.Tensor]],
    test_loader: DataLoader[tuple[pt.Tensor, pt.Tensor]],
    epochs: int,
    lr: float,
    device: pt.device,
    lr_decay: float | None = None,
) -> float:
    optimizer = optim.Adam(classifier.parameters(), lr=lr)

    scheduler = StepLR(optimizer, step_size=1, gamma=lr_decay) if lr_decay is not None else None
    accuracy: float = 0
    for epoch in range(epochs):  # loop over the dataset multiple times
        classifier.train()
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()

            loss = nnf.binary_cross_entropy_with_logits(classifier(x_batch), y_batch)
            # loss = loss_function(outputs, labels, phi_cand, alpha_0, n_features, n_data, annealing_rate, KL_reg)
            loss.backward()  # type: ignore[no-untyped-call]  # torch's Tensor.backward is untyped
            optimizer.step()

        if scheduler is not None:
            scheduler.step()
        accuracy = test_classifier_epoch(classifier, test_loader, device, epoch)
    return accuracy


def test_classifier_epoch(
    classifier: nn.Module,
    test_loader: DataLoader[tuple[pt.Tensor, pt.Tensor]],
    device: pt.device,
    epoch: int = -1,
) -> float:
    classifier.eval()
    test_loss: float = 0
    correct: float = 0
    with pt.no_grad():
        for x_batch, y_batch in test_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            pred = classifier(x_batch)
            test_loss = nnf.binary_cross_entropy_with_logits(pred, y_batch, reduction="sum").item()
            # test_loss = nnf.nll_loss(pred, y_batch, reduction='sum').item()  # sum up batch loss
            class_pred = pt.sigmoid(pred).round()  # get the index of the max log-probability
            correct += class_pred.eq(y_batch.view_as(class_pred)).sum().item()

    test_loss /= len(test_loader.dataset)  # type: ignore[arg-type]  # torch's Dataset stub has no __len__

    accuracy: float = correct / len(test_loader.dataset)  # type: ignore[arg-type]  # torch's Dataset stub has no __len__
    logger.info(
        f"Epoch {epoch} Test Loss: {test_loss:.4f}, Accuracy: {correct}/{len(test_loader.dataset)} ({100.0 * accuracy:.1f}%)"  # type: ignore[arg-type]  # torch's Dataset stub has no __len__
    )
    return accuracy
