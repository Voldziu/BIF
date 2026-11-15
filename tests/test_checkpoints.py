import os
import re

import numpy as np
import pytest
import torch

import bif.checkpoints as ck
from bif.checkpoints import G_CHECKPOINTS, resolve_g_checkpoint
from bif.models.nn_3hidden import FC
from bif.paths import CHECKPOINTS_DIR
from bif.run import build_args, synthetic
from bif.train_network import get_data

SYNTHETIC_WITH_G = ["xor", "orange_skin", "nonlinear_additive", "syn4", "syn5", "syn6"]


@pytest.mark.parametrize("reverse", [False, True])
def test_choice_does_not_depend_on_directory_order(
    monkeypatch: pytest.MonkeyPatch, reverse: bool
) -> None:
    names = sorted(os.listdir(CHECKPOINTS_DIR), reverse=reverse)
    monkeypatch.setattr(ck.os, "listdir", lambda _: names)  # type: ignore[attr-defined]  # os is a module attribute of bif.checkpoints
    assert (
        resolve_g_checkpoint("orange_skin", "nn") == CHECKPOINTS_DIR / G_CHECKPOINTS["orange_skin"]
    )
    assert resolve_g_checkpoint("xor", "nn") == CHECKPOINTS_DIR / G_CHECKPOINTS["xor"]
    # a dataset without an assigned model g keeps the paper's search: last match in listdir order
    adult = resolve_g_checkpoint("adult")
    assert adult == CHECKPOINTS_DIR / [n for n in names if "adult" in n][-1]
    assert resolve_g_checkpoint("no_such_dataset") is None


@pytest.mark.parametrize("dataset", SYNTHETIC_WITH_G)
def test_model_g_matches_its_data(dataset: str) -> None:
    """The assigned model g reaches the accuracy in its file name on freshly generated data."""
    args = build_args({"dataset": dataset, "seed": 0})
    X, Xtst, _y, ytst, *_ = get_data(args, synthetic)
    name = G_CHECKPOINTS[dataset]
    model = FC(X.shape[1], 2)
    model.load_state_dict(np.load(CHECKPOINTS_DIR / name, allow_pickle=True)[()][0])
    model.eval()
    with torch.no_grad():
        acc = float((model(torch.Tensor(Xtst)).argmax(1).numpy() == ytst).mean())
    match = re.search(r"acc_(\d\.\d+)", name)
    assert match is not None
    assert acc == pytest.approx(float(match.group(1)), abs=0.05), f"{name}: accuracy {acc:.3f}"
