"""A vanishing head's paths that cancel at init (the KL's 1 + u - e^u) size eps at their summed gradient, checked
against the executed init gradient of a trunk behind two small-init heads (blind wave 7, N1). Public API only."""
import math

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, derive_for, parameterize, trace

BASE, WIDTHS, SEEDS, BATCH, STD, BOUND = 32, (32, 64, 128, 256, 512, 1024), 4, 64, 0.02, 5.0
TOLERANCE = 0.25        # the repro's band; slopes' standard errors are <= 0.05
LOSSES = {"exp(u) - u": lambda u, m: torch.exp(u) - u,             # order 1: u's gradient ~ u
          "u - tanh(u)": lambda u, m: u - torch.tanh(u),           # order 2
          "1 + u - m ** 2 - exp(u)": lambda u, m: 1 + u - m ** 2 - torch.exp(u),    # through an add reading m
          "u * u.detach() + u ** 3": lambda u, m: u * u.detach() + u ** 3,     # pullback u + 3 u^2: order 1
          "exp(u)": lambda u, m: torch.exp(u),                     # controls: no cancellation
          "u ** 2": lambda u, m: u ** 2}


class Net(nn.Module):
    def __init__(self, width, loss):
        super().__init__()
        self.loss = loss
        self.trunk = nn.Linear(16, width)
        self.mu = nn.Linear(width, 4)
        self.lv = nn.Linear(width, 4)
        for layer in (self.trunk, self.mu, self.lv):
            nn.init.normal_(layer.weight, std=STD)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        h = torch.relu(self.trunk(x))
        u = BOUND * torch.tanh(self.lv(h) / BOUND)      # exp needs a bounded input
        return LOSSES[self.loss](u, self.mu(h)).sum(-1)


def traced(loss):
    return trace(lambda width: Net(width, loss), lambda model: (torch.randn(8, 16),), None, {"x": "BF"},
                 axes={"width": (BASE, 2 * BASE)})


def gradient_rms(loss, width, seed, init):
    torch.manual_seed(seed)
    model = Net(width, loss).double()
    with torch.no_grad():
        for name, p in model.named_parameters():
            p *= (width / BASE) ** float(init[name])
    model(torch.randn(BATCH, 16, dtype=torch.float64)).mean().backward()
    return {name: p.grad.pow(2).mean().sqrt().item() for name, p in model.named_parameters() if p.grad is not None}


def slope(points):
    xs, ys = zip(*((math.log(n), math.log(g)) for n, g in points))
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


@pytest.mark.parametrize("loss", LOSSES)
def test_eps_sits_at_the_executed_init_gradient(loss):
    rules = parameterize(derive_for(traced(loss).graph, ADAM), ADAM)
    init = {name: 0 if r.init_std is None else r.init_std.get("width") for name, r in rules.items()}
    runs = [(n, gradient_rms(loss, n, s, init)) for n in WIDTHS for s in range(SEEDS)]
    for name, r in rules.items():
        if name not in runs[0][1]:      # the head a loss does not read
            assert r.eps is None, (name, r.eps)
            continue
        measured = slope([(n, run[name]) for n, run in runs])
        assert abs(measured - float(r.eps.get("width"))) <= TOLERANCE, (name, r.eps, measured)


class PositionRead(nn.Module):
    """u - tanh(u) on every position of a small-init head, the loss reading position 0 only: the sweep reads u's
    unread positions apart, so its cone keeps the paths' max, an upper bound it states."""

    def __init__(self, width):
        super().__init__()
        self.trunk = nn.Linear(16, width)
        self.head = nn.Linear(width, 4)
        for layer in (self.trunk, self.head):
            nn.init.normal_(layer.weight, std=STD)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        u = self.head(torch.relu(self.trunk(x)))
        return (u - torch.tanh(u))[:, 0].sum(-1)


def test_a_cone_the_sweep_does_not_sum_keeps_a_stated_upper_bound():
    traced = trace(PositionRead, lambda model: (torch.randn(8, 5, 16),), None, {"x": "BTF"},
                   axes={"width": (BASE, 2 * BASE)})
    d = derive_for(traced.graph, ADAM)
    assert any(s.name == "uncancelled entrywise paths" and "head.bias" in s.statement for s in d.stated)
    rules = parameterize(d, ADAM)
    init = {name: 0 if r.init_std is None else r.init_std.get("width") for name, r in rules.items()}
    for name in ("trunk.weight", "head.weight"):
        points = []
        for width in WIDTHS:
            for seed in range(SEEDS):
                torch.manual_seed(seed)
                model = PositionRead(width).double()
                with torch.no_grad():
                    for p_name, p in model.named_parameters():
                        p *= (width / BASE) ** float(init[p_name])
                model(torch.randn(BATCH, 5, 16, dtype=torch.float64)).mean().backward()
                points.append((width, model.get_parameter(name).grad.pow(2).mean().sqrt().item()))
        measured = slope(points)        # a strict upper bound: above the measured gradient by more than the band
        assert measured < float(rules[name].eps.get("width")) - TOLERANCE, (name, rules[name].eps, measured)
