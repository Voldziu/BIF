"""The pretrained model g of each dataset: one fixed file, independent of directory order."""

import os
from pathlib import Path

from bif.paths import CHECKPOINTS_DIR

# dataset -> file name in data/checkpoints/
G_CHECKPOINTS: dict[str, str] = {
    "subtract": "subtract_nn_LR_model0_epochs_500_acc_0.99.npy",
    "xor": "xor_nn_LR_model0_epochs_500_acc_0.97.npy",
    # not ..._acc_1.00.npy: that one was trained on orange_skin_mean5 (see REFACTOR_PROBLEMS.md)
    "orange_skin": "orange_skin_nn_LR_model0_epochs_500_acc_0.96.npy",
    "nonlinear_additive": "nonlinear_additive_nn_LR_model0_epochs_500_acc_0.98.npy",
    "syn4": "syn4_nn_LR_model0_epochs_500_acc_0.65.npy",
    "syn5": "syn5_nn_LR_model0_epochs_500_acc_0.68.npy",
    "syn6": "syn6_nn_LR_model0_epochs_500_acc_0.74.npy",
    "adult_short": "adult_short_nn_LR_model0_epochs_2000_acc_0.84.npy",
    "credit": "credit_nn_LR_model0_epochs_2000_acc_0.97.npy",
    "intrusion": "intrusion_nn_LR_model0_epochs_250_acc_0.96.npy",
}

# The map before change fix-orange-skin-checkpoint. bif-reproduce records written before it
# have no g_checkpoint field; this tells which model g they were computed with. Never edit.
LEGACY_G_CHECKPOINTS: dict[str, str] = {
    **G_CHECKPOINTS,
    "orange_skin": "orange_skin_nn_LR_model0_epochs_500_acc_1.00.npy",
}


def g_checkpoint_path(dataset: str) -> Path:
    """Path of the model g assigned to `dataset` (KeyError when it has none)."""
    return CHECKPOINTS_DIR / G_CHECKPOINTS[dataset]


def resolve_g_checkpoint(dataset: str, must_contain: str = "") -> Path | None:
    """The assigned model g of `dataset`; otherwise the paper's search by file name.

    Datasets without an assigned file (e.g. "adult" in the comparison of methods, or a model
    the user trained) keep the old behaviour: the last file in directory order whose name
    contains `dataset` and `must_contain`. None when nothing matches.
    """
    if dataset in G_CHECKPOINTS:
        return g_checkpoint_path(dataset)
    found = None
    for name in os.listdir(CHECKPOINTS_DIR):
        if dataset in name and must_contain in name:
            found = CHECKPOINTS_DIR / name
    return found
