"""Importance-network candidates: interface, receptive field, registry and cost (design decisions 1-3)."""

import subprocess
import sys

import pytest
import torch

from bif.mnist.importance_networks import CANDIDATES, Cost, build_network, cost
from bif.mnist.switch_model_wrapper import BigMnistPatchSelector, MnistGlobalPatches

# literal table of design decision 2: name -> (parameters, multiply-adds)
TABLE = {
    "mlp-paper": (341_749, 339_900),
    "mlp-300": (250_249, 249_900),
    "mlp-100": (83_449, 83_300),
    "mlp-30": (25_069, 24_990),
    "mlp-10": (8_389, 8_330),
    "mlp-3": (2_551, 2_499),
    "cnn-wide": (4_481, 270_480),
    "cnn-wide-half": (1_153, 81_928),
    "cnn-neigh": (2_161, 157_584),
    "cnn-neigh-half": (569, 53_704),
    "cnn-local": (145, 6_664),
    "cnn-local-half": (73, 3_332),
    "global": (49, 0),
}


def test_registry_has_exactly_the_table_names_in_order() -> None:
    assert tuple(TABLE) == CANDIDATES


def test_unknown_name_lists_available_names() -> None:
    with pytest.raises(ValueError) as excinfo:
        build_network("no-such-net")
    for name in CANDIDATES:
        assert name in str(excinfo.value)
    with pytest.raises(ValueError, match="cnn-local"):
        cost("no-such-net")


def test_paper_names_build_the_existing_modules() -> None:
    assert type(build_network("mlp-paper")) is BigMnistPatchSelector
    assert type(build_network("global")) is MnistGlobalPatches


@pytest.mark.parametrize("name", CANDIDATES)
def test_output_is_49_patch_scores_repeated_4x4(name: str) -> None:
    torch.manual_seed(0)
    net = build_network(name).eval()
    out = net(torch.rand(3, 784))
    assert out.shape == (3, 784)
    patches = out.view(3, 7, 4, 7, 4)  # (batch, patch row, pixel row, patch col, pixel col)
    assert (patches == patches[:, :, :1, :, :1]).all()


def _patch_score_change(name: str) -> float:
    """Change of patch (0, 0)'s score when pixel (10, 10), outside that patch, changes."""
    torch.manual_seed(0)
    net = build_network(name).eval()  # eval: BatchNorm uses running stats, no batch mixing
    x = torch.rand(2, 784)
    x_changed = x.clone()
    x_changed[:, 10 * 28 + 10] += 1.0
    with torch.no_grad():
        return float((net(x)[:, 0] - net(x_changed)[:, 0]).abs().max())


def test_cnn_local_patch_score_ignores_pixels_outside_the_patch() -> None:
    assert _patch_score_change("cnn-local") == 0.0
    assert _patch_score_change("mlp-paper") > 0.0


@pytest.mark.parametrize("name", CANDIDATES)
def test_cost_matches_design_table(name: str) -> None:
    params, mult_adds = TABLE[name]
    assert cost(name) == Cost(params=params, mult_adds=mult_adds)
    net = build_network(name)
    assert sum(p.numel() for p in net.parameters() if p.requires_grad) == params


def test_cost_consumes_no_rng() -> None:
    torch.manual_seed(0)
    state = torch.get_rng_state()
    for name in CANDIDATES:
        cost(name)
    assert torch.equal(torch.get_rng_state(), state)


def test_import_consumes_no_rng() -> None:
    """In a fresh interpreter: a reload here would leave other tests holding stale classes."""
    script = (
        "import torch; torch.manual_seed(0); s = torch.get_rng_state(); "
        "import bif.mnist.importance_networks; "
        "assert torch.equal(torch.get_rng_state(), s)"
    )
    subprocess.run([sys.executable, "-c", script], check=True)
