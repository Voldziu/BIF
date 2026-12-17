"""One model g per (seed, split), shared by every candidate importance network (decision 4).

`train_shared_g` repeats the start of `do_featimp_exp` call for call (seed, data, g, the paper's
selector, training of g), so with the full training part g has the weights of the Tab. 4 run of
that seed. `run_candidate` trains one importance network on a copy of g after reseeding from the
seed alone, so its result does not depend on who trained g or on the candidates run before it.
"""

import copy
import time
from dataclasses import dataclass

import numpy as np
import torch as pt
import torch.nn as nn
from torch.utils.data import DataLoader

from bif.importance_network.leak import patch_leak
from bif.mnist import switch_mnist_featimp as featimp
from bif.mnist.importance_networks import build_network, cost
from bif.mnist.mnist_utils import (
    load_two_label_mnist_data,
    load_two_label_mnist_split,
    switch_select_data,
    train_classifier,
)
from bif.mnist.switch_model_wrapper import (
    BigBinarizedMnistNet,
    BigMnistPatchSelector,
    SwitchNetWrapper,
)
from bif.utils.logger import get_logger
from bif.utils.seed import set_seed

logger = get_logger(__name__)

KS = (1, 2, 3, 4, 5)
# candidates reseed with seed + offset: derived from the seed only, and apart from seeds 0..4 of g
CANDIDATE_SEED_OFFSET = 10_000
_DEVICE = pt.device("cpu")  # bif-reproduce runs the mnist cell with --no-cuda

Loader = DataLoader[tuple[pt.Tensor, pt.Tensor]]


@dataclass
class SharedG:
    """Trained g of one (seed, split) and the data its candidates train and are evaluated on."""

    seed: int
    validation: bool  # True: 80% train part, evaluation on the 20% validation part
    classifier: nn.Module  # never trained further: candidates get a deep copy
    train_loader: Loader
    eval_loader: Loader  # the validation part or the test set
    switch_epochs: int
    test_batch_size: int
    label_a: int
    label_b: int


@dataclass(frozen=True)
class CandidateResult:
    accuracies: dict[int, float]  # post-hoc accuracy per k on the evaluation part
    leak: dict[int, float]  # patch label leak per k (`bif.importance_network.leak`)
    train_seconds: float  # training of the importance network only
    epoch_losses: list[float]


def train_shared_g(
    seed: int,
    validation: bool,
    *,
    classifier_epochs: int = 10,
    switch_epochs: int = 10,
    batch_size: int = 64,
    test_batch_size: int = 1000,
) -> SharedG:
    """g in the order of `do_featimp_exp`: seed, data, g, paper selector (discarded), training."""
    paper = featimp.make_parser().parse_args([])
    set_seed(seed)
    if validation:
        train_loader, eval_loader = load_two_label_mnist_split(
            False, batch_size, test_batch_size, seed, label_a=paper.label_a, label_b=paper.label_b
        )
    else:
        train_loader, eval_loader = load_two_label_mnist_data(
            False, batch_size, test_batch_size, label_a=paper.label_a, label_b=paper.label_b
        )
    classifier = BigBinarizedMnistNet().to(_DEVICE)
    BigMnistPatchSelector()  # only for its draws from the RNG, as in Tab. 4
    train_classifier(
        classifier, train_loader, eval_loader, classifier_epochs, paper.classifier_lr, _DEVICE
    )
    logger.info("Shared g trained (seed %d, validation %s)", seed, validation)
    return SharedG(
        seed=seed,
        validation=validation,
        classifier=classifier,
        train_loader=train_loader,
        eval_loader=eval_loader,
        switch_epochs=switch_epochs,
        test_batch_size=test_batch_size,
        label_a=paper.label_a,
        label_b=paper.label_b,
    )


@dataclass
class TrainedCandidate:
    """A trained importance network and its patch scores on the evaluation part."""

    selector: nn.Module
    x: np.ndarray  # evaluation images, in the order the evaluation loader gave them
    y: np.ndarray
    selection: np.ndarray  # n x 784 scores, as `switch_select_data` returns them
    train_seconds: float
    epoch_losses: list[float]


def train_candidate(shared: SharedG, name: str, lr: float) -> TrainedCandidate:
    """Train candidate `name` on a copy of the shared g and score the evaluation part.

    `run_candidate` and the robust evaluation both start here, so they see the same network,
    the same order of evaluation images and the same patch scores.
    """
    cost(name)  # an unknown name fails here, before anything is trained
    classifier = copy.deepcopy(shared.classifier)
    set_seed(shared.seed + CANDIDATE_SEED_OFFSET)
    selector = build_network(name).to(_DEVICE)
    model = SwitchNetWrapper(selector, classifier).to(_DEVICE)

    start = time.perf_counter()
    epoch_losses = featimp.train_selector(
        model, shared.train_loader, shared.switch_epochs, lr, _DEVICE
    )
    train_seconds = time.perf_counter() - start

    x, y, selection, _phis = switch_select_data(selector, shared.eval_loader, _DEVICE)
    return TrainedCandidate(selector, x, y, selection, train_seconds, epoch_losses)


def candidate_posthoc(shared: SharedG, trained: TrainedCandidate) -> dict[int, float]:
    """Post-hoc accuracy per k on the evaluation part, patches chosen by `top_k_patch_mask`."""
    accs = featimp.posthoc_accuracies(
        trained.x,
        trained.y,
        trained.selection,
        list(KS),
        shared.label_a,
        shared.label_b,
        _DEVICE,
        False,
        shared.test_batch_size,
        tie_break=True,  # the same patches as `patch_leak`; equal to the paper's when nothing ties
    )
    return dict(zip(KS, accs, strict=True))


def run_candidate(shared: SharedG, name: str, lr: float) -> CandidateResult:
    """Train candidate `name` on a copy of the shared g; accuracy and leak for k = 1..5."""
    t = train_candidate(shared, name, lr)
    accs = candidate_posthoc(shared, t)
    leak = {k: patch_leak(t.selection, t.y, k) for k in KS}  # draws no random numbers
    logger.info("%s lr %s seed %d: accuracies %s", name, lr, shared.seed, list(accs.values()))
    return CandidateResult(
        accuracies=accs,
        leak=leak,
        train_seconds=t.train_seconds,
        epoch_losses=t.epoch_losses,
    )


def run_paper_row(seed: int) -> dict[int, float]:
    """The unchanged bif-mnist default path, called as `bif.reproduce.runner` calls the cell."""
    ar = featimp.make_parser().parse_args([])
    ar.no_cuda = True
    ar.seed = seed
    ar.select_k = ",".join(str(k) for k in KS)
    set_seed(seed)
    return dict(zip(KS, featimp.do_featimp_exp(ar), strict=True))
