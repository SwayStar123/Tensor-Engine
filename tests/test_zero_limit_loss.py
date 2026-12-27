"""A zero-limit loss factor behind Adam (P452 T5 referee B2, Ex Z): a regression's seed vanishes at a target equal to
the init output's limit, so the gradient readings eps is sized at over-read it and the first step is damped. The
engine certifies no exact order there (`solve.EpsReading.upper`) and states `EPS_DAMPED_ONSET` and `UNIT_LOSS_GRADIENT`.

The graph: x (dense, width n) -> R (trained readout, init n^-1: f_R = n^-1/2 xi) -> a scalar gate alpha -> MSE. At
target 0 alpha's gradient is mean f^2 = n^-1 against its reading n^-1/2. Executed (the shipped path, beta1 = 0):
alpha's first update over lr, with eps(ratio 1) the median ratio-1 gradient of held-out seeds, shrinks along width,
the damping the statement names; the control (random targets, a Theta(1) factor) is calibrated not to."""
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize
from tensor_engine.assumptions import EPS_DAMPED_ONSET, UNIT_LOSS_GRADIENT
from tensor_engine.objectives import MSE
from tensor_engine.torch_model import GraphModel, Shape, _measuring_param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import _inputs, _ratios, at_measurement, mean_loss
from tests.cached import cache
from tests.slope_null import SMALL_SIZES, Mean

BASE = {"d": 64, "one": 1}
RATIOS = (1, 2, 4, 8, 16, 32, 64, 128)
BATCH, SEQ, SEEDS = 1, 4, 64        # B x T << n: the control's gradient is its sampling noise, n^-1/2 as read
READOUT_INIT = {"R": Mono.of(width=Fraction(-1))}
TARGET_SCALE = 10       # the control's targets exceed f_R (RMS ~1 at the base, falling n^-1/2) at every width


def zero_limit_loss() -> Graph:
    g = Graph()
    d, one = g.dim("d", width=1), g.dim("one")
    g.loss(g.gain(g.linear(g.input("x", d, "dense"), one, "R"), "alpha", (one,)), MSE)
    return g


@cache
def derived():
    return derive_for(at_measurement(zero_limit_loss(), BASE, {}, batch=BATCH, seq=SEQ), ADAM, init=READOUT_INIT)


def first_step(d, rules, ratio: int, seed: int, target: str, base_eps: float | None = None) -> float:
    """On held-out draws return alpha's first gradient RMS. With eps, measure its update over the group's lr."""
    torch.manual_seed(seed)
    shape = Shape(BASE, _ratios("width", ratio), {})
    model = GraphModel(d.graph, d, rules, shape)
    alpha = next(p for key, p in model.params.items() if key.rsplit("__", 1)[0] == "alpha")
    logits, _ = model(None, inputs=_inputs(d.graph, shape, BATCH, SEQ))
    targets = torch.zeros_like(logits[0]) if target == "zero" else TARGET_SCALE * torch.randn_like(logits[0])
    loss = mean_loss(d.graph, logits, targets, BATCH)
    if base_eps is None:
        gradient, = torch.autograd.grad(loss, alpha)
        return gradient.double().pow(2).mean().sqrt().item()
    opt = EngineOptimizer(_measuring_param_groups(model, 1e-3, base_eps, optimizer=ADAM, base_betas=(0.0, 0.99)))
    opt.zero_grad()
    loss.backward()
    before = alpha.detach().clone()
    lr = next(g["lr"] for g in opt.param_groups if any(p is alpha for p in g["params"]))
    opt.step()
    return (alpha.detach() - before).double().pow(2).mean().sqrt().item() / lr


def conforms(slope: Mean) -> bool:
    """The slope sits at the derived exponent 0 within the finite-size allowance and its band
    (`validate.Check.failure`)."""
    return abs(slope.narrow().value) <= SMALL_SIZES + slope.band


def update_slope(d, rules, target: str) -> Mean:
    """The width slope of alpha's first update over lr, over seeds, with eps(ratio 1) = the median ratio-1 gradient of
    held-out seeds."""
    base_eps = float(np.median([first_step(d, rules, 1, seed, target) for seed in range(SEEDS, 2 * SEEDS)]))
    x = np.log(RATIOS)
    return Mean.of([np.polyfit(x, np.log([first_step(d, rules, r, seed, target, base_eps) for r in RATIOS]), 1)[0]
                    for seed in range(SEEDS)])


def test_the_zero_limit_gate_states_its_damped_onset():
    """No exact order is certified for alpha (its seed is a reading), so `EPS_DAMPED_ONSET` is stated."""
    stated = derived().param_stated["alpha"]
    assert EPS_DAMPED_ONSET in stated and UNIT_LOSS_GRADIENT in stated


@pytest.mark.slow
def test_the_first_update_is_damped_only_where_the_seed_vanishes():
    """The control (chi_0 = Theta(1)) conforms; the zero-limit factor's first update shrinks beyond its band: the
    damping `EPS_DAMPED_ONSET` states is executed (measured -0.404, band 0.070, at 64 seeds)."""
    d = derived()
    rules = parameterize(d, ADAM)
    assert d.params["alpha"].mu == rules["alpha"].lr      # the update is mu: its width slope over lr is 0
    assert conforms(update_slope(d, rules, "random"))
    zero = update_slope(d, rules, "zero")
    assert zero.value < 0 and not conforms(zero), zero
