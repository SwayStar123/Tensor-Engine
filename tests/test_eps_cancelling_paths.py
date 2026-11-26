"""A vanishing head's paths that cancel at init (the KL's 1 + u - e^u) size eps at their summed gradient, checked
against the executed init gradient of a trunk behind two small-init heads (blind wave 7, N1). Public API only."""
import math

import numpy as np
import pytest
import torch
from torch import nn

from tensor_engine import ADAM, derive_for, parameterize, trace
from tensor_engine.validate import SMALL_SIZES
from tests import bands

BASE, WIDTHS, SEEDS, BATCH, STD, BOUND = 32, (32, 64, 128, 256, 512, 1024), 32, 64, 0.02, 5.0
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


def tolerance(seed_slopes, tests: int) -> float:
    """The finite-size allowance plus the t band of the seeds' mean slope (`validate.Check.failure`'s gate)."""
    return SMALL_SIZES + bands.mean(seed_slopes, tests)


@pytest.mark.parametrize("loss", LOSSES)
def test_eps_sits_at_the_executed_init_gradient(loss):
    rules = parameterize(derive_for(traced(loss).graph, ADAM), ADAM)
    init = {name: 0 if r.init_std is None else r.init_std.get("width") for name, r in rules.items()}
    runs = [[(n, gradient_rms(loss, n, s, init)) for n in WIDTHS] for s in range(SEEDS)]
    read = [name for name in rules if name in runs[0][0][1]]
    for name, r in rules.items():
        if name not in read:      # the head a loss does not read
            assert r.eps is None, (name, r.eps)
            continue
        slopes = np.array([slope([(n, run[name]) for n, run in seed]) for seed in runs])
        assert abs(slopes.mean() - float(r.eps.get("width"))) <= tolerance(slopes, len(read)), (name, r.eps, slopes)


def engine_and_measured(build, shape, layout, names):
    """The derivation of ``build(width)`` and, per parameter of ``names``, its derived eps width exponent and its
    executed init gradient's width slope per seed (at the derived inits)."""
    traced = trace(build, lambda model: (torch.randn(8, *shape[1:]),), None, {"x": layout},
                   axes={"width": (BASE, 2 * BASE)})
    d = derive_for(traced.graph, ADAM)
    rules = parameterize(d, ADAM)
    init = {name: 0 if r.init_std is None else r.init_std.get("width") for name, r in rules.items()}
    points = {(name, seed): [] for name in names for seed in range(SEEDS)}
    for width in WIDTHS:
        for seed in range(SEEDS):
            torch.manual_seed(seed)
            model = build(width).double()
            with torch.no_grad():
                for name, p in model.named_parameters():
                    p *= (width / BASE) ** float(init[name])
            model(torch.randn(BATCH, *shape[1:], dtype=torch.float64)).mean().backward()
            for name in names:
                points[name, seed].append((width, model.get_parameter(name).grad.pow(2).mean().sqrt().item()))
    return d, {name: (float(rules[name].eps.get("width")), np.array([slope(points[name, s]) for s in range(SEEDS)]))
               for name in names}


class PositionRead(nn.Module):
    """A small-init head's u through ``f`` at every position, the loss reading position 0 only."""

    def __init__(self, width, f):
        super().__init__()
        self.f = f
        self.trunk = nn.Linear(16, width)
        self.head = nn.Linear(width, 4)
        for layer in (self.trunk, self.head):
            nn.init.normal_(layer.weight, std=STD)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        u = self.head(torch.relu(self.trunk(x)))
        return self.f(u)[:, 0].sum(-1)


def test_a_cone_the_sweep_does_not_sum_keeps_exactly_the_stated_path_max():
    """The sweep reads u's unread positions apart, so u - tanh(u)'s cone keeps its paths' max: the eps of the matched
    uncancelled u + tanh(u), which the executed gradient attains, an upper bound on the cancelled one."""
    names = ("trunk.weight", "head.weight")
    d, cancelled = engine_and_measured(lambda width: PositionRead(width, lambda u: u - torch.tanh(u)), (8, 5, 16),
                                       "BTF", names)
    _, control = engine_and_measured(lambda width: PositionRead(width, lambda u: u + torch.tanh(u)), (8, 5, 16),
                                     "BTF", names)
    assert any(s.name == "uncancelled entrywise paths" and "head.bias" in s.statement for s in d.stated)
    for name in names:
        (eps, measured), (control_eps, control_measured) = cancelled[name], control[name]
        assert eps == control_eps and abs(control_measured.mean() - control_eps) <= tolerance(
            control_measured, 2 * len(names)), (name, control[name])
        assert measured.mean() < eps - tolerance(measured, 2 * len(names)), (name, cancelled[name])


class Scaled(nn.Module):
    """u = n^-1/2 v of a head v, then ``f(u)``: a growing scale bounds v's cone."""

    def __init__(self, width, f):
        super().__init__()
        self.width, self.f = width, f
        self.head = nn.Linear(16, width)

    def forward(self, x):
        return self.f(self.width ** -0.5 * self.head(x)).sum(-1)


def test_a_scaled_tensors_cancelling_paths_take_their_order_downstream_of_the_scale():
    """u - tanh(u) with u = n^-1/2 v: its pullback tanh(u)^2 ~ u^2 = n^-1 below tanh(u)'s, executed and derived."""
    names = ("head.weight", "head.bias")
    _, cancelled = engine_and_measured(lambda width: Scaled(width, lambda u: u - torch.tanh(u)), (8, 16), "BF",
                                       names)
    _, control = engine_and_measured(lambda width: Scaled(width, torch.tanh), (8, 16), "BF", names)
    for name in names:
        assert cancelled[name][0] == control[name][0] - 1, (name, cancelled[name], control[name])
        for eps, measured in (cancelled[name], control[name]):
            assert abs(measured.mean() - eps) <= tolerance(measured, 2 * len(names)), (name, eps, measured)


class ExitFed(nn.Module):
    """z = tanh(u) for u = n^-1/2 v, the loss (u + sign z) + n^-1 z: z is read inside u's cone and outside it."""

    def __init__(self, width, sign):
        super().__init__()
        self.width, self.sign = width, sign
        self.head = nn.Linear(16, width)

    def forward(self, x):
        u = self.width ** -0.5 * self.head(x)
        z = torch.tanh(u)
        return (u + self.sign * z).sum(-1) + self.width ** -1.0 * z.sum(-1)


def test_a_cone_whose_exit_feeds_it_keeps_exactly_the_stated_path_max():
    """The cancelling u - z keeps the max over its paths: the matched uncancelled u + z's eps, which its executed
    gradient attains; the cancelled gradient is below it."""
    names = ("head.weight",)
    d, cancelled = engine_and_measured(lambda width: ExitFed(width, -1.0), (8, 16), "BF", names)
    _, control = engine_and_measured(lambda width: ExitFed(width, 1.0), (8, 16), "BF", names)
    assert any(s.name == "uncancelled entrywise paths" for s in d.stated)
    (eps, measured), (control_eps, control_measured) = cancelled["head.weight"], control["head.weight"]
    assert eps == control_eps and abs(control_measured.mean() - control_eps) <= tolerance(control_measured, 2), control
    assert measured.mean() < eps - tolerance(measured, 2), cancelled
