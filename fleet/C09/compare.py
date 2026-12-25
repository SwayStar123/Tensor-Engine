"""Respell a module equivalently (same function, same parameter names and shapes) and compare the rendered tables.

    python fleet/C09/compare.py MODEL VARIANT [VARIANT ...]

Each variant is checked numerically equal to the shipped model on the example before its table is compared.
"""
import math
import sys
import warnings
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import MODELS, NODROP, OBJECTIVE  # noqa: E402

from tensor_engine import ADAM, derive_for, parameterize, trace  # noqa: E402

FIELDS = ("multiplier", "init_std", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")


class ManualLayerNorm(nn.Module):
    def __init__(self, ln):
        super().__init__()
        self.weight, self.bias, self.eps = ln.weight, ln.bias, ln.eps

    def forward(self, x):
        centred = x - x.mean(-1, keepdim=True)
        return centred / torch.sqrt(centred.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight + self.bias


class MatmulLinear(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.weight, self.bias = linear.weight, linear.bias

    def forward(self, x):
        y = x @ self.weight.t()
        return y if self.bias is None else y + self.bias


class EinsumLinear(MatmulLinear):
    def forward(self, x):
        y = torch.einsum("...i,oi->...o", x, self.weight)
        return y if self.bias is None else y + self.bias


class MatmulConv1D(nn.Module):
    """transformers' Conv1D (addmm with the weight stored transposed) as a matmul."""
    def __init__(self, conv):
        super().__init__()
        self.weight, self.bias = conv.weight, conv.bias

    def forward(self, x):
        return x @ self.weight + self.bias


class ErfGelu(nn.Module):
    def forward(self, x):
        return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


class SigmoidSilu(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class UnfoldPatch(nn.Module):
    """A stride = kernel Conv2d as unfold + linear on the same weight."""
    def __init__(self, conv):
        super().__init__()
        self.weight, self.bias, self.kernel = conv.weight, conv.bias, conv.kernel_size

    def forward(self, x):
        patches = F.unfold(x, self.kernel, stride=self.kernel)                    # B, C*k*k, P
        out = patches.transpose(1, 2) @ self.weight.flatten(1).t() + self.bias    # B, P, O
        side = x.shape[-1] // self.kernel[0]
        return out.transpose(1, 2).reshape(x.shape[0], -1, side, side)


def _swap(model, pick, make):
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if pick(child):
                setattr(parent, name, make(child))
    return model


def _is(*names):
    return lambda m: type(m).__name__ in names


def _eager(model):
    model.model.config._attn_implementation = "eager"
    return model


VARIANTS = {
    "eager": _eager,
    "manual_ln": lambda m: _swap(m, _is("LayerNorm"), ManualLayerNorm),
    "matmul_linear": lambda m: _swap(_swap(m, _is("Linear"), MatmulLinear), _is("Conv1D"), MatmulConv1D),
    "einsum_linear": lambda m: _swap(m, _is("Linear"), EinsumLinear),
    "erf_gelu": lambda m: _swap(m, _is("GELUActivation", "GELU"), lambda _: ErfGelu()),
    "sigmoid_silu": lambda m: _swap(m, _is("SiLU", "SiLUActivation"), lambda _: SigmoidSilu()),
    "unfold_patch": lambda m: _swap(m, _is("Conv2d"), UnfoldPatch),
}


def table(build, example, layouts, widths=(8, 16)):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        traced = trace(build, example, widths, layouts, objective=OBJECTIVE)
        derivation = derive_for(traced.graph, ADAM)
        return traced, derivation, parameterize(derivation, ADAM)


def same_function(build, respelt, example):
    torch.manual_seed(0)
    a = build(8)
    torch.manual_seed(0)
    b = respelt(8)
    torch.manual_seed(1)
    inputs = example(a)
    return (a(*inputs) - b(*inputs)).abs().max().item()


def compare(name, variant):
    build, example, layouts = MODELS[name]
    build = partial(build, **NODROP[name])
    respelt = lambda width: VARIANTS[variant](build(width))  # noqa: E731
    gap = same_function(build, respelt, example)
    assert gap < 1e-5, f"{variant} is not the same function: max |difference| {gap}"
    _, base_derivation, base = table(build, example, layouts)
    try:
        _, derivation, other = table(respelt, example, layouts)
    except Exception as error:
        return print(f"{name}/{variant}: respelling REFUSED ({type(error).__name__}): {str(error)[:300]}")
    differences = [(p, f, str(getattr(base[p], f)), str(getattr(other[p], f)))
                   for p in sorted(set(base) & set(other)) for f in FIELDS
                   if getattr(base[p], f) != getattr(other[p], f)]
    names = sorted(set(base) ^ set(other))
    factors = {str(k): str(v) for k, v in base_derivation.factors.items()} != {
        str(k): str(v) for k, v in derivation.factors.items()}
    print(f"{name}/{variant}: same function (gap {gap:.1e}); {len(differences)} coefficient differences over "
          f"{len(base)} parameters; unmatched names {names}; factors differ: {factors}")
    for row in differences:
        print("   %s.%s: shipped %s, respelt %s" % row)
    if factors:
        print("   shipped factors:", {str(k): str(v) for k, v in base_derivation.factors.items()})
        print("   respelt factors:", {str(k): str(v) for k, v in derivation.factors.items()})


if __name__ == "__main__":
    for variant in sys.argv[2:]:
        compare(sys.argv[1], variant)
