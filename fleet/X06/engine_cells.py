"""F200-X06: the engine's answers for AutoP cells with no comparison yet. `python fleet/X06/engine_cells.py`."""
import json
import sys
import traceback
from fractions import Fraction

import torch
from torch import nn

import tensor_engine as te
from tensor_engine import ADAM, MSE, SGD, derive_for, parameterize, trace
from tensor_engine.exponents import Mono
from tensor_engine.frontend import multiplier

D_IN, B = 8, 4
FIELDS = ("init_std", "lr", "eps", "multiplier")


def exponent(value, axis):
    if isinstance(value, Mono):
        return str(Fraction(value.get(axis)))
    if isinstance(value, (int, Fraction)) and value == 1:
        return "0"
    return f"{type(value).__name__}: {value}"


def table(traced, optimizer, axis, extra=()):
    derivation = derive_for(traced.graph, optimizer)
    rules = parameterize(derivation, optimizer)
    out = {}
    for name, rule in rules.items():
        for field in FIELDS:
            value = getattr(rule, field, None)
            if value is not None:
                out[f"{field}/{name}"] = exponent(value, axis)
    for factor in extra:
        out[f"factor/{factor}"] = exponent(derivation.factors[factor], axis)
    out["_issues"] = str(derivation.issues)
    out["_lazy"] = str(derivation.lazy())
    out["_assumes"] = sorted({s.name for rule in rules.values() for s in rule.assumes})
    return out


class LoRA(nn.Module):
    """Frozen W0, W1; trained A (r x n), B (n x r, zero) and the readout; alpha is the engine's to derive."""
    def __init__(self, rank, width=64):
        super().__init__()
        self.W0 = nn.Linear(D_IN, width, bias=False)
        self.W1 = nn.Linear(width, width, bias=False)
        self.A = nn.Linear(width, rank, bias=False)
        self.B = nn.Linear(rank, width, bias=False)
        self.wout = nn.Linear(width, 1, bias=False)
        nn.init.zeros_(self.B.weight)
        self.W0.requires_grad_(False)
        self.W1.requires_grad_(False)
        self.wout.requires_grad_(False)

    def forward(self, x):
        h = torch.relu(self.W0(x))
        h = torch.relu(self.W1(h) + multiplier(self.B(self.A(h)), "alpha"))
        return self.wout(h)


class MLP(nn.Module):
    def __init__(self, width, d_in=D_IN):
        super().__init__()
        self.W0 = nn.Linear(d_in, width, bias=False)
        self.W1 = nn.Linear(width, width, bias=False)
        self.w = nn.Linear(width, 1, bias=False)

    def forward(self, x):
        return self.w(torch.relu(self.W1(torch.relu(self.W0(x)))))


class InputDim(nn.Module):
    def __init__(self, d_in, width=64):
        super().__init__()
        self.net = MLP(width, d_in)
        self.d_in = d_in

    def forward(self, x):
        return self.net(x)


class WeightNormMLP(MLP):
    def __init__(self, width):
        super().__init__(width)
        self.W1 = nn.utils.parametrizations.weight_norm(self.W1)


def lora(optimizer):
    x = torch.randn(B, D_IN)
    traced = trace(LoRA, lambda m: (x,), None, layouts={"x": "BF"}, axes={"rank": (4, 8)}, objective=MSE)
    return table(traced, optimizer, "rank", extra=("alpha",))


def mlp_width(optimizer, model=MLP):
    x = torch.randn(B, D_IN)
    traced = trace(model, lambda m: (x,), (8, 16), layouts={"x": "BF"}, objective=MSE)
    return table(traced, optimizer, "width")


def input_dim(optimizer):
    traced = trace(InputDim, lambda m: (torch.randn(B, m.d_in),), None, layouts={"x": "BF"},
                   axes={"d_in": (8, 16)}, objective=MSE)
    return table(traced, optimizer, "d_in")


CELLS = {
    "lora_rank_adam": lambda: lora(ADAM),
    "lora_rank_sgd": lambda: lora(SGD),
    "lamb_width": lambda: mlp_width(te.LAMB),
    "lars_width": lambda: mlp_width(te.LARS),
    "normuon_width": lambda: mlp_width(te.NORMUON),
    "weightnorm_width_adam": lambda: mlp_width(ADAM, WeightNormMLP),
    "weightnorm_width_sgd": lambda: mlp_width(SGD, WeightNormMLP),
    "input_dim_adam": lambda: input_dim(ADAM),
    "input_dim_sgd": lambda: input_dim(SGD),
}

if __name__ == "__main__":
    out = {}
    for name in sys.argv[1:] or CELLS:
        try:
            out[name] = CELLS[name]()
        except Exception as error:   # report every refusal or failure as the cell's answer
            out[name] = {"refused": f"{type(error).__name__}: {error}", "trace": traceback.format_exc()[-600:]}
        print(name, json.dumps(out[name], indent=1), flush=True)
