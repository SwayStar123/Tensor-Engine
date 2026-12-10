"""A zero-limit loss factor behind Adam (T5 referee B2, "Ex Z"): the engine's readings are upper bounds, so `size_eps` sizing
eps at the smallest of them lets a first step be damped, which `EPS_DAMPED_ONSET` ("damps no step") then misstates.

The graph: x (dense, width n) -> R (trained readout, init n^-1 as stated: f_R = n^-1/2 xi) -> a scalar gate alpha -> MSE
at target 0. The loss factor chi_0 = f_0 -> 0 but the engine seeds it at Theta(1) (`UNIT_LOSS_GRADIENT` is stated only for
a scaled loss dim), so it reads alpha's gradient at n^-1/2 and sizes eps there; the truth is g_alpha = mean f^2 = n^-1.
Executed (the shipped path, beta1 = 0): alpha's first update over lr, with eps at its largest admissible constant (the
ratio-1 gradient), shrinks along width where the derivation says it is mu. The control (random targets, chi_0 = Theta(1))
is calibrated not to."""
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize
from tensor_engine.objectives import MSE
from tensor_engine.torch_model import GraphModel, Shape, _measuring_param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import _inputs, _ratios, at_measurement, mean_loss
from tests.known_misses import listed
from tests.slope_null import SMALL_SIZES, Mean, expected_miss

BASE = {"d": 64, "one": 1}
RATIOS = (1, 2, 4, 8, 16, 32, 64, 128)
BATCH, SEQ, SEEDS = 1, 4, 64        # B x T << n: the control's gradient is its sampling noise, n^-1/2 as read
READOUT_INIT = {"R": Mono.of(width=Fraction(-1))}
MISSES = listed("zero-limit loss factor step 1")


def zero_limit_loss() -> Graph:
    g = Graph()
    d, one = g.dim("d", width=1), g.dim("one")
    g.loss(g.gain(g.linear(g.input("x", d, "dense"), one, "R"), "alpha", (one,)), MSE)
    return g


def derived():
    return derive_for(at_measurement(zero_limit_loss(), BASE, {}, batch=BATCH, seq=SEQ), ADAM, init=READOUT_INIT)


def first_step(d, rules, ratio: int, seed: int, target: str, base_eps: float) -> tuple[float, float]:
    """alpha's first gradient RMS and its update over its group's lr."""
    torch.manual_seed(seed)
    shape = Shape(BASE, _ratios("width", ratio), {})
    model = GraphModel(d.graph, d, rules, shape)
    opt = EngineOptimizer(_measuring_param_groups(model, 1e-3, base_eps, optimizer=ADAM, base_betas=(0.0, 0.99)))
    alpha = next(p for key, p in model.params.items() if key.rsplit("__", 1)[0] == "alpha")
    logits, _ = model(None, inputs=_inputs(d.graph, shape, BATCH, SEQ))
    targets = torch.zeros_like(logits[0]) if target == "zero" else torch.randn_like(logits[0])
    opt.zero_grad()
    mean_loss(d.graph, logits, targets, BATCH).backward()
    before, gradient = alpha.detach().clone(), alpha.grad.detach().double().pow(2).mean().sqrt().item()
    lr = next(g["lr"] for g in opt.param_groups if any(p is alpha for p in g["params"]))
    opt.step()
    return gradient, (alpha.detach() - before).double().pow(2).mean().sqrt().item() / lr


def conforms(slope: Mean) -> bool:
    """The slope sits at the derived exponent 0 within the finite-size allowance and its band (`validate.Check.failure`)."""
    return abs(slope.narrow().value) <= SMALL_SIZES + slope.band


def update_slope(d, rules, target: str) -> Mean:
    """The width slope of alpha's first update over lr, over seeds, with eps(ratio 1) = the median ratio-1 gradient."""
    base_eps = float(np.median([first_step(d, rules, 1, seed, target, 1e-30)[0] for seed in range(SEEDS)]))
    x = np.log(RATIOS)
    return Mean.of([np.polyfit(x, np.log([first_step(d, rules, r, seed, target, base_eps)[1] for r in RATIOS]), 1)[0]
                    for seed in range(SEEDS)])


def test_the_derivation_reads_alphas_gradient_at_the_clt_scale_and_states_no_damped_onset():
    d = derived()
    alpha = d.params["alpha"]
    assert alpha.grad == Mono.of() and alpha.mu == Mono.of()
    assert alpha.eps_gradient == Mono.of(width=Fraction(-1, 2))            # the init reading: chi_0 Theta(1), f_R n^-1/2
    stated = {s.name for s in d.param_stated["alpha"]}
    assert "eps below the trained gradient" in stated
    assert not {"eps-damped onset", "unit loss gradient per entry"} & stated


@pytest.mark.slow
def test_the_first_update_conforms_or_is_a_listed_miss():
    """The control (chi_0 = Theta(1)) conforms; the zero-limit loss factor's first update shrinks beyond its band, a
    listed miss xfailing strictly (it fails once the miss closes)."""
    d = derived()
    rules = parameterize(d, ADAM)
    assert Mono.of() == rules["alpha"].lr
    assert conforms(update_slope(d, rules, "random"))
    zero = update_slope(d, rules, "zero")
    if "alpha" in MISSES:
        pinned = MISSES["alpha"]
        assert abs(zero.value - pinned.value) <= zero.band + pinned.band, (zero, pinned)
        expected_miss([] if conforms(zero) else ["alpha"], "listed miss alpha: the first update is damped")
    assert conforms(zero), zero
