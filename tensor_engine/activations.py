"""The elementwise activations: one registry, read by the IR, the rules, the executor, the unit-scaling
constants and the frontend.

Each `Activation` says, for one activation name (what `Graph.act` records as ``fn``):

* ``scale``: its scale class, all the derivation reads (`rules.py`). "homogeneous" activations pass any
  input scale through (relu(c x) = c relu(x)); "bounded_input" ones only behave as intended (neither
  saturated nor linearised) at O(1) inputs, so the derivation requires their input to be O(1).
* ``torch``: the executed function (`torch_ops.act`), a callable or the dotted path of a torch function
  (resolved on use, so that this module, and the IR importing it, do not need torch).
* ``numpy``: the same function on numpy arrays, for the unit-scaling quadrature (`constants.act_rms`).
* ``modules`` / ``functions`` / ``methods``: what traces to it in torch code (`frontend`): module classes,
  functions (dotted paths) and tensor-method names.
"""
from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

SCALE_CLASSES = ("homogeneous", "bounded_input")


def _identity(x):
    return x


def _erf(x):
    return np.vectorize(math.erf)(x)


@dataclass(frozen=True)
class Activation:
    scale: str
    torch: Callable | str
    numpy: Callable
    modules: tuple[str, ...] = ()
    functions: tuple[str, ...] = ()
    methods: tuple[str, ...] = ()


ACTIVATIONS: dict[str, Activation] = {
    "identity": Activation("homogeneous", _identity, _identity, modules=("torch.nn.Identity",)),
    "relu": Activation("homogeneous", "torch.nn.functional.relu", lambda x: np.maximum(x, 0.0),
                       modules=("torch.nn.ReLU",), functions=("torch.nn.functional.relu", "torch.relu"),
                       methods=("relu",)),
    "tanh": Activation("bounded_input", "torch.tanh", np.tanh, modules=("torch.nn.Tanh",),
                       functions=("torch.tanh", "torch.nn.functional.tanh"), methods=("tanh",)),
    "gelu": Activation("bounded_input", "torch.nn.functional.gelu",
                       lambda x: 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0))),
                       modules=("torch.nn.GELU",), functions=("torch.nn.functional.gelu",)),
    "silu": Activation("bounded_input", "torch.nn.functional.silu", lambda x: x / (1.0 + np.exp(-x)),
                       modules=("torch.nn.SiLU",), functions=("torch.nn.functional.silu",)),
    "sigmoid": Activation("bounded_input", "torch.sigmoid", lambda x: 1.0 / (1.0 + np.exp(-x)),
                          modules=("torch.nn.Sigmoid",), functions=("torch.sigmoid", "torch.nn.functional.sigmoid"),
                          methods=("sigmoid",)),
}


def of_scale(scale: str) -> set[str]:
    """The activations of one scale class."""
    if scale not in SCALE_CLASSES:
        raise ValueError(f"unknown scale class {scale!r}; one of {SCALE_CLASSES}")
    return {name for name, a in ACTIVATIONS.items() if a.scale == scale}


def resolve(ref: Callable | str) -> Any:
    """A callable, or the object a dotted path names (e.g. "torch.nn.functional.relu")."""
    if not isinstance(ref, str):
        return ref
    module, _, attr = ref.rpartition(".")
    return getattr(importlib.import_module(module), attr)


def torch_functions() -> dict[str, Callable]:
    """Name -> executed torch function (needs torch)."""
    return {name: resolve(a.torch) for name, a in ACTIVATIONS.items()}


def numpy_functions() -> dict[str, Callable]:
    """Name -> numpy function (unit-scaling quadrature)."""
    return {name: a.numpy for name, a in ACTIVATIONS.items()}


def traced_modules() -> dict[type, str]:
    """torch module class -> activation name (needs torch)."""
    return {resolve(m): name for name, a in ACTIVATIONS.items() for m in a.modules}


def traced_functions() -> dict[Callable, str]:
    """torch function -> activation name (needs torch)."""
    return {resolve(f): name for name, a in ACTIVATIONS.items() for f in a.functions}


def traced_methods() -> dict[str, str]:
    """tensor-method name -> activation name."""
    return {m: name for name, a in ACTIVATIONS.items() for m in a.methods}
