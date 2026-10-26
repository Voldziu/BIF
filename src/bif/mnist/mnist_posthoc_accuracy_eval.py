"""
Test learning feature importance under DP and non-DP models
"""

__author__ = "anon_f"

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch as pt
import torch.nn as nn
import torch.nn.functional as nnf
from torch.utils.data import DataLoader

matplotlib.use("Agg")  # to plot without Xserver
import os

from bif.mnist.mnist_utils import BinarizedMnistDataset, test_classifier_epoch, train_classifier
from bif.paths import CHECKPOINTS_DIR, DATA_DIR
from bif.utils.logger import get_logger

logger = get_logger(__name__)


class BinarizedTestClassifier(nn.Module):
    def __init__(
        self, d_hid: int = 300, label_a: int | None = None, label_b: int | None = None
    ) -> None:
        super().__init__()
        self.model_dir = CHECKPOINTS_DIR / "bin_mnist_classifiers"

        self.fc1 = nn.Linear(784, d_hid)
        self.fc2 = nn.Linear(d_hid, d_hid)
        self.fc3 = nn.Linear(d_hid, 1)
        self.bn1 = nn.BatchNorm1d(d_hid)
        self.bn2 = nn.BatchNorm1d(d_hid)

        self.label_a = label_a
        self.label_b = label_b
        if label_a is not None and label_b is not None:
            self.load_stored_weights()

    def forward(self, x: pt.Tensor) -> pt.Tensor:
        x = pt.flatten(x, 1)
        x = self.fc1(x)
        x = self.bn1(x)
        x = nnf.relu(x)
        x = self.fc2(x)
        x = self.bn2(x)
        x = nnf.relu(x)
        x = self.fc3(x)
        x = x.flatten()
        return x  # assume BCE with logits as loss

    def load_stored_weights(self) -> None:
        assert self.label_a < self.label_b  # type: ignore[operator]  # labels are Optional; __init__ only calls this when both are set
        assert self.label_a != 0 or self.label_b != 6
        load_file = os.path.join(
            self.model_dir, f"bin_classifier_a{self.label_a}_b{self.label_b}.pt"
        )
        self.load_state_dict(pt.load(load_file, map_location="cpu"))


def train_test_classifier(
    label_a: int,
    label_b: int,
    epochs: int,
    lr: float,
    lr_decay: float,
    data_path: Path = DATA_DIR,
    batch_size: int = 64,
    test_batch_size: int = 1000,
    seed: int = 1,
) -> None:
    assert label_a < label_b  # prevent ordering mixups
    np.random.seed(seed)
    pt.manual_seed(seed)

    train_data = BinarizedMnistDataset(
        train=True, label_a=label_a, label_b=label_b, data_path=data_path, download=True
    )
    test_data = BinarizedMnistDataset(
        train=False, label_a=label_a, label_b=label_b, data_path=data_path, download=True
    )

    use_cuda = pt.cuda.is_available()
    device = pt.device("cuda" if use_cuda else "cpu")
    kwargs: dict[str, Any] = {"num_workers": 1, "pin_memory": True} if use_cuda else {}

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, **kwargs)
    test_loader = DataLoader(test_data, batch_size=test_batch_size, shuffle=True, **kwargs)

    classifier = BinarizedTestClassifier().to(device)
    train_classifier(classifier, train_loader, test_loader, epochs, lr, device, lr_decay)

    logger.info("training done - saving model")
    os.makedirs(classifier.model_dir, exist_ok=True)
    pt.save(
        classifier.state_dict(),
        os.path.join(classifier.model_dir, f"bin_classifier_a{label_a}_b{label_b}.pt"),
    )


def test_posthoc_acc(
    label_a: int,
    label_b: int,
    test_loader: DataLoader[tuple[pt.Tensor, pt.Tensor]],
    device: pt.device,
) -> float:
    classifier = BinarizedTestClassifier(label_a=label_a, label_b=label_b).to(device)
    accuracy = test_classifier_epoch(classifier, test_loader, device, epoch=-1)
    return accuracy


def main() -> None:
    # for l_b in range(1, 10):
    #   for l_a in range(l_b):
    #     if l_a == 0 and l_b == 6:
    #       logger.info('skipping 0,6 because batchnorm breaks due to train set size')
    #       continue
    #     logger.info('running a%s, b%s', l_a, l_b)
    #     train_test_classifier(label_a=l_a, label_b=l_b, epochs=30, lr=3e-4, lr_decay=0.9)
    train_test_classifier(label_a=3, label_b=8, epochs=30, lr=3e-4, lr_decay=0.9)


if __name__ == "__main__":
    main()
