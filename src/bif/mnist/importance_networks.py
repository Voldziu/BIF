"""
Importance-network candidates for the MNIST architecture experiment, chosen by name.

Every candidate maps a flat image (batch, 784) to 49 patch scores repeated 4x4 to (batch, 784),
the layout of BigMnistPatchSelector, so the rest of the switch pipeline stays the same. Each name
is also described by a layer spec, so its cost is computed analytically without building a model.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch as pt
import torch.nn as nn

from bif.mnist.switch_model_wrapper import BigMnistPatchSelector, MnistGlobalPatches

IMAGE_SIDE = 28
PATCH_SIDE = 4
N_PATCHES = (IMAGE_SIDE // PATCH_SIDE) ** 2


@dataclass(frozen=True)
class Cost:
    """Machine-independent cost: trainable parameters and multiply-adds per explanation."""

    params: int
    mult_adds: int


@dataclass(frozen=True)
class _Conv:
    c_in: int
    c_out: int
    kernel: int
    stride: int = 1
    padding: int = 0


@dataclass(frozen=True)
class _Linear:
    d_in: int
    d_out: int


@dataclass(frozen=True)
class _BatchNorm:
    d: int


@dataclass(frozen=True)
class _Free:
    """Free scores that ignore the input (the global variant)."""

    n: int


_Layer = _Conv | _Linear | _BatchNorm | _Free


def _conv_spec(width: int, neigh: bool, context: bool) -> tuple[_Layer, ...]:
    """3x3 neighbourhood layer (optional), 4x4 stride-4 patch layer, 3x3 patch context (optional), 1x1."""
    layers: list[_Layer] = []
    c = 1
    if neigh:
        layers.append(_Conv(c, width, 3, padding=1))
        c = width
    patch_width = 2 * width if neigh else width
    layers.append(_Conv(c, patch_width, PATCH_SIDE, stride=PATCH_SIDE))
    if context:
        layers.append(_Conv(patch_width, patch_width, 3, padding=1))
    layers.append(_Conv(patch_width, 1, 1))
    return tuple(layers)


def _mlp_spec(d_hid: int) -> tuple[_Layer, ...]:
    return (_Linear(IMAGE_SIDE**2, d_hid), _Linear(d_hid, N_PATCHES))


# layer specs in the order of the table in design decision 2; mlp-paper and global describe the
# existing modules (BigMnistPatchSelector, MnistGlobalPatches), which are built as they are
_SPECS: dict[str, tuple[_Layer, ...]] = {
    "mlp-paper": (
        _Linear(784, 300),
        _BatchNorm(300),
        _Linear(300, 300),
        _BatchNorm(300),
        _Linear(300, N_PATCHES),
    ),
    "mlp-300": _mlp_spec(300),
    "mlp-100": _mlp_spec(100),
    "mlp-30": _mlp_spec(30),
    "mlp-10": _mlp_spec(10),
    "mlp-3": _mlp_spec(3),
    "cnn-wide": _conv_spec(8, neigh=True, context=True),
    "cnn-wide-half": _conv_spec(4, neigh=True, context=True),
    "cnn-neigh": _conv_spec(8, neigh=True, context=False),
    "cnn-neigh-half": _conv_spec(4, neigh=True, context=False),
    "cnn-local": _conv_spec(8, neigh=False, context=False),
    "cnn-local-half": _conv_spec(4, neigh=False, context=False),
    "global": (_Free(N_PATCHES),),
}

CANDIDATES: tuple[str, ...] = tuple(_SPECS)


def _check_name(name: str) -> None:
    if name not in _SPECS:
        raise ValueError(f"unknown importance network {name!r}; available: {', '.join(CANDIDATES)}")


def _repeat_patches(scores: pt.Tensor) -> pt.Tensor:
    """(batch, 49) or (batch, 1, 7, 7) patch scores to (batch, 784), as in BigMnistPatchSelector."""
    side = IMAGE_SIDE // PATCH_SIDE
    x = scores.reshape(-1, side, side)
    x = pt.repeat_interleave(pt.repeat_interleave(x, PATCH_SIDE, dim=1), PATCH_SIDE, dim=2)
    return x.reshape(-1, IMAGE_SIDE**2)


def _stack(layers: list[nn.Module]) -> nn.Sequential:
    """ReLU between layers, none after the last and no BatchNorm (design decision 2)."""
    modules: list[nn.Module] = []
    for i, layer in enumerate(layers):
        if i:
            modules.append(nn.ReLU())
        modules.append(layer)
    return nn.Sequential(*modules)


class ConvPatchSelector(nn.Module):
    """Convolutional importance network whose receptive field is set by its layers."""

    def __init__(self, spec: tuple[_Layer, ...]) -> None:
        super().__init__()
        convs: list[nn.Module] = []
        for layer in spec:
            assert isinstance(layer, _Conv)
            convs.append(
                nn.Conv2d(layer.c_in, layer.c_out, layer.kernel, layer.stride, layer.padding)
            )
        self.net = _stack(convs)

    def forward(self, x: pt.Tensor) -> pt.Tensor:
        x = x.reshape(-1, 1, IMAGE_SIDE, IMAGE_SIDE)
        return _repeat_patches(self.net(x))


class NarrowMlpPatchSelector(nn.Module):
    """One-hidden-layer MLP without BatchNorm: the control for a merely oversized mlp-paper."""

    def __init__(self, spec: tuple[_Layer, ...]) -> None:
        super().__init__()
        linears: list[nn.Module] = []
        for layer in spec:
            assert isinstance(layer, _Linear)
            linears.append(nn.Linear(layer.d_in, layer.d_out))
        self.net = _stack(linears)

    def forward(self, x: pt.Tensor) -> pt.Tensor:
        return _repeat_patches(self.net(pt.flatten(x, 1)))


def _builder(name: str) -> Callable[[], nn.Module]:
    if name == "mlp-paper":
        return BigMnistPatchSelector
    if name == "global":
        return MnistGlobalPatches
    spec = _SPECS[name]
    if name.startswith("cnn-"):
        return lambda: ConvPatchSelector(spec)
    return lambda: NarrowMlpPatchSelector(spec)


def build_network(name: str) -> nn.Module:
    """Construct the candidate; this is the only step that consumes the global RNG."""
    _check_name(name)
    return _builder(name)()


def cost(name: str) -> Cost:
    """Analytic cost per design decision 3; biases count as parameters, not as multiply-adds."""
    _check_name(name)
    side = IMAGE_SIDE
    params = 0
    mult_adds = 0
    for layer in _SPECS[name]:
        if isinstance(layer, _Conv):
            side = (side + 2 * layer.padding - layer.kernel) // layer.stride + 1
            weights = layer.c_out * layer.c_in * layer.kernel**2
            params += weights + layer.c_out
            mult_adds += side * side * weights
        elif isinstance(layer, _Linear):
            params += layer.d_in * layer.d_out + layer.d_out
            mult_adds += layer.d_in * layer.d_out
        elif isinstance(layer, _BatchNorm):
            params += 2 * layer.d  # folded into the linear layer at inference: no multiply-adds
        else:
            params += layer.n
    return Cost(params=params, mult_adds=mult_adds)
