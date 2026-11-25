"""Kappa conformance and its planted learning-rate control at width ratio 16."""
import math
from dataclasses import replace

import pytest

from tensor_engine import ADAM, SGD, Graph, Mono, derive_for, parameterize
from tensor_engine.tp.kappa import FirstStep, Run, executed, first_steps

from .tp_kappa_helpers import (CONSTANT_BASE, CONSTANT_PROBE, MLP_BASE, PROBE, REPLICAS, Z,
                               _constant_layer_norm, _model, finite_kappa, limit, mlp, readout)


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=["sgd", "adam"])
def test_the_limit_kappa_bounds_the_executed_one_at_width_16(optimizer):
    """Positive control: the executed first step (`tp.kappa.executed`, held-out loss) at width ratio 16 lies within the
    limit's error bound plus Z of its own standard errors."""
    graph = mlp()
    for group in ("W_h", "W_out"):
        found = limit(graph, optimizer, MLP_BASE, group, REPLICAS)
        kappa, se = finite_kappa(graph, optimizer, MLP_BASE, 16.0, group, range(64))
        assert abs(kappa - found.kappa) - Z * se <= found.error, (group, kappa, se, found)


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=["sgd", "adam"])
def test_a_layer_norm_after_a_nonzero_mean_activation_matches_the_executed_first_step(optimizer):
    """sigmoid -> LayerNorm (eps 0.3) -> readout, whose closed-form first step over-states the readout's 2.7x (Adam) /
    7x (SGD): the limit's E[a] and kappa lie within their bounds of the executed ones at width ratio 16."""
    g = Graph()
    s = g.act(g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=1), "W_in"), "sigmoid", name="sg")
    g.loss(readout(g, g.norm(s, "ln", gain=False, kind="layer", eps=0.3), g.dim("out"), "W"))
    found = limit(g, optimizer, MLP_BASE, "W", REPLICAS)
    model = _model(g, optimizer, MLP_BASE, 16.0)
    run = executed(model, optimizer, "W", **PROBE, seeds=range(64))
    assert abs(run.a - found.a) <= Z * math.hypot(run.a_se, found.a_se), (run, found)
    assert abs(run.kappa - found.kappa) - Z * run.se <= found.error, (run, found)


def test_a_planted_lr_factor_scales_kappa_and_fails_the_conformance():
    """A constant factor 4 on W_h's lr rule (carried by an axis the graph does not scale) makes its step 4 times as
    long per unit constant: kappa x 4 (b ~ m^2, a ~ m); the executed model's kappa, under the true rules, is then far
    outside the planted limit's band."""
    graph = mlp()
    rules = parameterize(derive_for(graph, SGD), SGD)
    planted = {**rules, "W_h": replace(rules["W_h"], lr=rules["W_h"].lr + Mono.of(plant=1))}
    true = limit(graph, SGD, MLP_BASE, "W_h", REPLICAS)
    wrong = limit(graph, SGD, MLP_BASE, "W_h", REPLICAS, rules=planted, ratios={"plant": 4.0})
    ratio = wrong.kappa / true.kappa
    assert abs(ratio - 4) <= Z * ratio * math.hypot(wrong.se / wrong.kappa, true.se / true.kappa)
    kappa, se = finite_kappa(graph, SGD, MLP_BASE, 16.0, "W_h", range(64))
    assert abs(kappa - wrong.kappa) > Z * math.hypot(se, wrong.se)


def test_a_layer_norm_of_a_constant_plus_a_live_input_matches_the_executed_first_step():
    """The exploit's control: with h added the statistic is Theta(1), and the executed kappa at width ratio 16 lies
    within the limit's bound plus Z of its own standard errors."""
    graph = _constant_layer_norm(1)
    (found,) = first_steps(_model(graph, ADAM, CONSTANT_BASE), ADAM, **CONSTANT_PROBE, replicas=REPLICAS,
                           groups={"Z"}).values()
    assert isinstance(found, FirstStep), found
    run = executed(_model(graph, ADAM, CONSTANT_BASE, 16.0), ADAM, "Z", **CONSTANT_PROBE, seeds=range(64))
    assert abs(run.kappa - found.kappa) - Z * run.se <= found.error, (run, found)


@pytest.mark.parametrize("group", ["W_h", "W_out"])
def test_decoupled_weight_decay_matches_the_executed_first_step(group):
    """AdamW's decoupled decay (wd 0.5 on an unconstrained readout MLP): the limit's line theta0 (1 - c lr wd) + c u
    gives the executed kappa at width ratio 16 within its bound plus Z of its standard errors; the limit run without
    the decay misses it (the test can fire)."""
    graph, run = mlp(sphere=False), Run(weight_decay=0.5)
    model = _model(graph, ADAM, MLP_BASE)
    found, without = (first_steps(model, ADAM, **{**PROBE, "run": r}, replicas=REPLICAS, groups={group})[group]
                      for r in (run, Run()))
    assert isinstance(found, FirstStep) and isinstance(without, FirstStep), (found, without)
    done = executed(_model(graph, ADAM, MLP_BASE, 16.0), ADAM, group, **{**PROBE, "run": run}, seeds=range(64))
    assert abs(done.kappa - found.kappa) - Z * done.se <= found.error, (done, found)
    assert abs(done.kappa - without.kappa) - Z * done.se > without.error, (done, without)
