"""Resource model of a group of runs for the scheduler of `runner.execute`.

With sampling, model g sees `batch * S` rows in a training step, each hidden layer `WIDTH`
wide, and the test of the switches draws `n_test * S` Dirichlet samples, so the peak RAM and
the work of a run follow from its hyperparameters. Units are binary: MB = 2**20 bytes,
GB = 2**30 bytes.
"""

import math
import os
import resource
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bif.reproduce.runner import RunSpec

MB = 2**20
GB = 2**30

# Maxima over the measured runs of every cell (task 1.2 of optimize-reproduce-runtime, the
# sampling cells again in tasks 4.5 and 4.7 after torch.no_grad and S without model g in the
# test; peak memory per phase on an M5 Pro, recorded in its design.md, Context), rounded up;
# MARGIN adds 20%.
BASE_GB = 0.75  # Python, torch and the data (credit: pandas reads the CSV)
K_TRAIN = 6.2  # activation-sized tensors alive at once, per training row
# Per test row in the same unit (WIDTH floats). The test computes only S, without model g:
# about 3.5 tensors of n_test * S * d floats for d features (adult, d = 14: 0.26; credit,
# d = 29, peaks in training). 3.4 with g's forward under torch.no_grad, 4.4 with the graph.
K_TEST = 0.3
MNIST_GB = 0.65  # an MNIST run
MNIST_COST = 3e6  # an MNIST run takes as long as about 3e6 rows of g (8 s)
MARGIN = 1.2  # headroom over the measured peak
WIDTH = 200  # neurons of the hidden layers of g
FLOAT_BYTES = 4
DEFAULT_BUDGET_FRACTION = 0.7  # of physical RAM

# rows of the train and test split of `bif.train_network.get_data`
N_TRAIN = {
    "xor": 8000,
    "orange_skin": 8000,
    "nonlinear_additive": 8000,
    "syn4": 8000,
    "syn5": 8000,
    "syn6": 8000,
    "adult_short": 26048,
    "credit": 2668,
}
N_TEST = {
    "xor": 2000,
    "orange_skin": 2000,
    "nonlinear_additive": 2000,
    "syn4": 2000,
    "syn5": 2000,
    "syn6": 2000,
    "adult_short": 6513,
    "credit": 667,
}


def _sizes(dataset: str) -> tuple[int, int]:
    if dataset not in N_TRAIN:
        raise KeyError(f"no split sizes for dataset {dataset!r}; add it to N_TRAIN and N_TEST")
    return N_TRAIN[dataset], N_TEST[dataset]


def samples(spec: "RunSpec") -> int:
    """S: Dirichlet samples per input row, 1 for a point estimate."""
    hp = spec.hparams
    return int(hp["num_Dir_samples"]) if int(hp["point_estimate"]) == 0 else 1


def run_gb(spec: "RunSpec") -> float:
    """Estimated peak RAM of the process of one run, in GB (with the margin)."""
    if spec.cell.table == "mnist":
        return MARGIN * MNIST_GB
    s = samples(spec)
    _, n_test = _sizes(spec.cell.dataset)
    rows = K_TRAIN * int(spec.hparams["batch"]) * s + K_TEST * n_test * s
    return MARGIN * (BASE_GB + rows * WIDTH * FLOAT_BYTES / GB)


def estimate_gb(group: list["RunSpec"]) -> float:
    """Estimated peak RAM of a group in GB: its runs go one after another in one process."""
    return max(run_gb(s) for s in group)


def run_cost(spec: "RunSpec") -> float:
    """Rows of g processed by one run: training steps of `batch * S` rows plus the test."""
    if spec.cell.table == "mnist":
        return MNIST_COST
    hp = spec.hparams
    batch, s = int(hp["batch"]), samples(spec)
    n_train, n_test = _sizes(spec.cell.dataset)
    return float(batch * s * int(hp["epochs"]) * math.ceil(n_train / batch) + n_test * s)


def group_cost(group: list["RunSpec"]) -> float:
    return sum(run_cost(s) for s in group)


def order_groups(groups: list[list["RunSpec"]]) -> list[list["RunSpec"]]:
    """Heaviest groups first (LPT), so the series does not end on a long group.

    Ties (e.g. grid configurations differing only in lr or alpha) are broken by the runs of
    the group, so the order does not depend on the order of `groups`.
    """
    return sorted(
        groups,
        key=lambda g: (-group_cost(g), sorted((s.cell.cell_id, s.seed, s.hp_hash) for s in g)),
    )


def physical_ram_gb() -> float:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / GB


def default_budget_gb() -> float:
    """Default memory budget of the groups in flight: a fraction of physical RAM, in GB."""
    return DEFAULT_BUDGET_FRACTION * physical_ram_gb()


def peak_rss_mb() -> float:
    """Peak resident set size of this process so far, in MB.

    `ru_maxrss` is in bytes on macOS and in KiB on Linux.
    """
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / MB if sys.platform == "darwin" else peak / 1024
