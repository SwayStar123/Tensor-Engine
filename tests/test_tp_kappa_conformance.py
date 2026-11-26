"""Kappa conformance and its planted learning-rate control at width ratio 16."""
from tensor_engine.objectives import CROSS_ENTROPY
import math
from dataclasses import replace

import pytest
import torch

from tensor_engine import ADAM, SGD, Graph, Mono, derive_for, parameterize
from tensor_engine.torch_model import GraphModel
from tensor_engine.tp import kappa
from tensor_engine.tp.kappa import FirstStep, Run, Unbounded, executed, first_steps
from tests import bands

from .tp_kappa_helpers import (CONSTANT_BASE, CONSTANT_PROBE, MLP_BASE, PROBE, REPLICAS, SIGN_PROBE,
                               _constant_layer_norm, _model, finite_kappa, limit, mlp, readout)


@pytest.mark.parametrize("optimizer", [ADAM], ids=["adam"])     # SGD refuses: the test below
def test_the_limit_kappa_bounds_the_executed_one_at_width_16(optimizer):
    """Positive control: the executed first step (`tp.kappa.executed`, held-out loss) at width ratio 16 lies within the
    limit's error estimate plus z of its own standard errors."""
    graph = mlp()
    for group in ("W_h", "W_out"):
        found = limit(graph, optimizer, MLP_BASE, group, REPLICAS)
        kappa, se = finite_kappa(graph, optimizer, MLP_BASE, 16.0, group, range(64))
        assert abs(kappa - found.kappa) - bands.z(2) * se <= found.error, (group, kappa, se, found)


def test_an_sgd_step_behind_the_final_norm_matches_the_executed_first_step():
    """A step linear in the gradient reads W_j in the readout's self-terms: its b_perp is the in-span part read off the
    run's rows (the step's targets sampled, not integrated, `kappa._stepped`). The executed kappa at width ratio 16 lies
    within the limit's error estimate plus z of its own standard errors."""
    found = limit(mlp(), SGD, MLP_BASE, "W_h", REPLICAS)
    kappa, se = finite_kappa(mlp(), SGD, MLP_BASE, 16.0, "W_h", range(64))
    assert abs(kappa - found.kappa) - bands.z() * se <= found.error, (kappa, se, found)


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=["sgd", "adam"])
def test_a_layer_norm_after_a_nonzero_mean_activation_matches_the_executed_first_step(optimizer):
    """sigmoid -> LayerNorm (eps 0.3) -> readout, whose closed-form first step over-states the readout's 2.7x (Adam) /
    7x (SGD): the limit's E[a] and kappa lie within their bounds of the executed ones at width ratio 16."""
    g = Graph()
    s = g.act(g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=1), "W_in"), "sigmoid", name="sg")
    g.loss(readout(g, g.norm(s, "ln", gain=False, kind="layer", eps=0.3), g.dim("out"), "W"), CROSS_ENTROPY)
    found = limit(g, optimizer, MLP_BASE, "W", REPLICAS)
    model = _model(g, optimizer, MLP_BASE, 16.0)
    run = executed(model, optimizer, "W", **PROBE, seeds=range(64))
    assert abs(run.a - found.a) <= bands.z(2) * math.hypot(run.a_se, found.a_se), (run, found)
    assert abs(run.kappa - found.kappa) - bands.z(2) * run.se <= found.error, (run, found)


def test_a_planted_lr_factor_scales_kappa_and_fails_the_conformance():
    """A constant factor 4 on W_h's lr rule (carried by an axis the graph does not scale) makes its step 4 times as
    long per unit constant: kappa x 4 (b ~ m^2, a ~ m); the executed model's kappa, under the true rules, is then far
    outside the planted limit's band."""
    graph = mlp()
    rules = parameterize(derive_for(graph, ADAM), ADAM)
    planted = {**rules, "W_h": replace(rules["W_h"], lr=rules["W_h"].lr + Mono.of(plant=1))}
    true = limit(graph, ADAM, MLP_BASE, "W_h", REPLICAS, probe=SIGN_PROBE)
    wrong = limit(graph, ADAM, MLP_BASE, "W_h", REPLICAS, rules=planted, ratios={"plant": 4.0}, probe=SIGN_PROBE)
    ratio = wrong.kappa / true.kappa
    assert abs(ratio - 4) <= bands.z(2) * ratio * math.hypot(wrong.se / wrong.kappa, true.se / true.kappa)
    kappa, se = finite_kappa(graph, ADAM, MLP_BASE, 16.0, "W_h", range(64), probe=SIGN_PROBE)
    assert abs(kappa - wrong.kappa) > bands.z(2) * math.hypot(se, wrong.se)


def test_a_layer_norm_of_a_constant_plus_a_live_input_matches_the_executed_first_step():
    """The exploit's control: with h added the statistic is Theta(1), and the executed kappa at width ratio 16 lies
    within the limit's bound plus z of its own standard errors."""
    graph = _constant_layer_norm(1)
    (found,) = first_steps(_model(graph, ADAM, CONSTANT_BASE), ADAM, **CONSTANT_PROBE, replicas=REPLICAS,
                           groups={"Z"}).values()
    assert isinstance(found, FirstStep), found
    run = executed(_model(graph, ADAM, CONSTANT_BASE, 16.0), ADAM, "Z", **CONSTANT_PROBE, seeds=range(64))
    assert abs(run.kappa - found.kappa) - bands.z(1) * run.se <= found.error, (run, found)


def _replica_rows(model, group: str, weight_decay: float) -> torch.Tensor:
    """Two replicas' rows of ``group`` stepping alone under decoupled decay ``weight_decay`` (bounded or not)."""
    found = first_steps(model, ADAM, **{**PROBE, "run": Run(eps=0.0, weight_decay=weight_decay)}, replicas=2, virtual=8,
                        groups={group})[group]
    return (found.estimate if isinstance(found, Unbounded) else found).replicas


def test_decoupled_weight_decay_is_null_on_the_readout_and_active_on_a_hidden_group():
    """AdamW's decoupled decay on the limit's line theta0 (1 - c lr wd) + c u: an unconstrained readout's own decay
    leaves every replica row unchanged (its init logits vanish in the limit, and with them theta0's share of the
    logits), a hidden group's moves them (W_h), and W_h's limit kappa under wd 0.5 still holds the executed one at
    width ratio 16 (the decay's size: the scale-invariant norm test below)."""
    free = _model(mlp(sphere=False), ADAM, MLP_BASE)     # a readout that decays (a sphere's radius replaces decay)
    assert torch.equal(_replica_rows(free, "W_out", 0.0), _replica_rows(free, "W_out", 5.0))
    model = _model(mlp(), ADAM, MLP_BASE)
    assert not torch.equal(_replica_rows(model, "W_h", 0.0), _replica_rows(model, "W_h", 0.5))
    run = Run(eps=0.0, weight_decay=0.5)
    found = first_steps(model, ADAM, **{**PROBE, "run": run}, replicas=REPLICAS, groups={"W_h"})["W_h"]
    assert isinstance(found, FirstStep), found
    done = executed(_model(mlp(), ADAM, MLP_BASE, 16.0), ADAM, "W_h", **{**PROBE, "run": run}, seeds=range(64))
    assert abs(done.kappa - found.kappa) - bands.z(1) * done.se <= found.error, (done, found)


def test_the_lines_decay_is_adamws_signed_shrink_of_the_init():
    """On W_in (an explicit parameter of the limit) the shipped line (`kappa._stepped`) at c is theta0 (1 - c lambda) +
    c u, lambda = `line_decay`'s; one executed AdamW step (`EngineOptimizer`, zero gradient) shrinks theta0 by the same
    1 - lr wd. Both to float64 rounding: 4 ulp of the largest entry."""
    from tensor_engine.torch_model import param_groups
    from tensor_engine.torch_optim import DEFAULT_BETAS, EngineOptimizer
    model, run, c = _model(mlp(), ADAM, MLP_BASE), Run(weight_decay=0.5), 0.3
    gen = torch.Generator().manual_seed(0)
    batches = [kappa.probe(model.graph, model.shape.base, PROBE["batch"], PROBE["seq_len"], PROBE["data"], gen)
               for _ in range(2)]
    line = kappa._stepped(model, "W_in", kappa._alone(model, "W_in"), ADAM, DEFAULT_BETAS, 8, 0, PROBE["data"],
                          *batches, run)
    lam, (key,) = line.decay["W_in"], [k for k in line.explicit if k.startswith("W_in")]
    line.forward(c)
    limit = line.limit
    value, init, moves = limit.params[key].value, limit.param_init[key], limit.moves[key]
    for e in value.terms:
        shrunk, moved = init.coef(e), moves.coef(e)
        expected = ((1 - c * lam) * shrunk if shrunk is not None else 0) + (c * moved if moved is not None else 0)
        tol = 4 * torch.finfo(torch.float64).eps * float(expected.abs().max())
        assert float((value.coef(e) - expected).abs().max()) <= tol, e
    net = GraphModel(model.graph, model.derivation, model.rules, model.shape, model.base_init).double()
    (group,) = [g for g in param_groups(net, 1.0, run.eps, optimizer=ADAM, base_weight_decay=run.weight_decay,
                                        base_betas=DEFAULT_BETAS) if g["name"].startswith("W_in")]
    (w,) = group["params"]
    before = w.detach().clone()
    w.grad = torch.zeros_like(w)
    EngineOptimizer([group]).step()
    assert abs(group["lr"] * group["weight_decay"] / lam - 1) <= 4 * torch.finfo(torch.float64).eps
    assert torch.allclose(w.detach(), before * (1 - lam), rtol=0, atol=4 * torch.finfo(torch.float64).eps *
                          float(before.abs().max()))


def _normed_lookup() -> Graph:
    """Token ids -> a bias-free embedding -> an eps-free RMSNorm (scale-invariant per row) -> tanh -> readout."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    e = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "embed_norm", gain=False, eps=0.0)
    g.loss(readout(g, g.act(e, "tanh", name="h"), g.dim("classes"), "unembed"), CROSS_ENTROPY)
    return g


def test_decoupled_decay_behind_a_scale_invariant_norm_bends_the_line_by_minus_two_lambda_a():
    """Behind an eps-free norm the decayed line is L_lambda(c) = L_0(c / (1 - c lambda)): a unchanged, b_lambda =
    b_0 - 2 lambda a, lambda = lr wd of the executed AdamW group (`param_groups`), Adam at eps 0. The limit measures
    the decay's own logit curvature (`kappa._replica`); on the same replicas its a and b hold that shift within their
    error estimates, and its kappa holds the executed one at width ratio 16 with decay on, every id in every seed's step
    batch (no zero-gradient row for the sign step; the held-out ids overlap them), while the undecayed curvature b_0 / a
    (the term dropped) is excluded. Past lambda = kappa_0 / 2 no quadratic optimum is left (b_lambda < 0): at
    lambda = 2 kappa_0 refused, saying so."""
    from tensor_engine.torch_model import param_groups
    from tensor_engine.torch_optim import DEFAULT_BETAS
    base, seeds = {"vocab": 4, "classes": 8, "d_model": 16}, range(64)
    sign, run = Run(eps=0.0), Run(eps=0.0, weight_decay=0.5)    # a pure sign step
    model = _model(_normed_lookup(), ADAM, base)
    net = GraphModel(model.graph, model.derivation, model.rules, model.shape, model.base_init)
    (group,) = [g for g in param_groups(net, 1.0, run.eps, optimizer=ADAM, base_weight_decay=run.weight_decay,
                                        base_betas=DEFAULT_BETAS) if g["name"].startswith("embed")]
    lam = group["lr"] * group["weight_decay"]
    plain, found = (first_steps(model, ADAM, **{**PROBE, "run": r}, replicas=REPLICAS, groups={"embed"})["embed"]
                    for r in (sign, run))
    assert isinstance(plain, FirstStep) and isinstance(found, FirstStep), (plain, found)
    assert abs(found.a - plain.a) <= found.a_error, (plain, found)
    assert abs(found.b - (plain.b - 2 * lam * plain.a)) <= found.b_error, (lam, plain, found)
    for seed in seeds:
        gen = torch.Generator().manual_seed(seed)
        step, held = (kappa.probe(model.graph, base, PROBE["batch"], PROBE["seq_len"], PROBE["data"], gen)[0]
                      for _ in range(2))
        assert torch.isin(torch.arange(base["vocab"]), step).all() and torch.isin(held, step).all(), seed
    done = executed(_model(_normed_lookup(), ADAM, base, 16.0), ADAM, "embed", **{**PROBE, "run": run}, seeds=seeds)
    assert abs(done.kappa - found.kappa) - bands.z(2) * done.se <= found.error, (done, found)
    assert abs(done.kappa - plain.kappa) - bands.z(2) * done.se > plain.error, (done, plain)
    past = Run(eps=0.0, weight_decay=2 * plain.kappa * run.weight_decay / lam)     # lambda = 2 kappa_0
    beyond = first_steps(model, ADAM, **{**PROBE, "run": past}, replicas=2, virtual=8, groups={"embed"})["embed"]
    assert beyond.reason.startswith("no quadratic optimum along its first step"), beyond
