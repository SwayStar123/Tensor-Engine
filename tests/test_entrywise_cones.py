"""`entrywise_cones`: a vanishing head's paths that cancel at init (the KL's 1 + u - e^u) size eps at the summed
gradient, checked against the executed init gradient of a trunk behind two small-init heads (blind wave 7, N1)."""
import math

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, derive_for, entrywise_cones, parameterize, trace

BASE, WIDTHS, SEEDS, BATCH, STD, BOUND = 32, (32, 64, 128, 256, 512, 1024), 4, 64, 0.02, 5.0
TOLERANCE = 0.25        # the repro's band; slopes' standard errors are <= 0.05
LOSSES = {"exp(u) - u": lambda u, m: torch.exp(u) - u,             # order 1: u's gradient ~ u
          "u - tanh(u)": lambda u, m: u - torch.tanh(u),           # order 2
          "1 + u - m ** 2 - exp(u)": lambda u, m: 1 + u - m ** 2 - torch.exp(u),    # through an add reading m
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


@pytest.mark.parametrize("loss, orders", [("exp(u) - u", [1]), ("u - tanh(u)", [2]),
                                          ("1 + u - m ** 2 - exp(u)", [1, 1]), ("exp(u)", []), ("u ** 2", [1])])
def test_a_cone_reads_each_exits_order_where_two_paths_meet(loss, orders):
    """u ** 2 traces as u * u: two paths, order 1 (as the product's own rule reads); exp(u) is one path, no cone."""
    found = entrywise_cones.cones(traced(loss).graph)
    assert sorted(k for c in found.values() for k in c.orders.values()) == orders


def test_a_kink_at_zero_leaves_the_cone_unread():
    class Kinked(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.head = nn.Linear(16, width)

        def forward(self, x):
            u = self.head(x)
            return (torch.relu(u) - u).sum(-1)

    graph = trace(Kinked, lambda model: (torch.randn(8, 16),), None, {"x": "BF"}, axes={"width": (BASE, 2 * BASE)}).graph
    assert entrywise_cones.cones(graph) == {}
