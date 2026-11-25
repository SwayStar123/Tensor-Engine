"""Kappa conformance and its planted learning-rate control at width ratio 16."""
import math
from dataclasses import replace

import pytest
import torch

from tensor_engine import ADAM, SGD, Graph, Mono, derive_for, parameterize
from tensor_engine.tp.kappa import FirstStep, Run, Unbounded, executed, first_steps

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


def _replica_rows(model, group: str, weight_decay: float) -> torch.Tensor:
    """Two replicas' rows of ``group`` stepping alone under decoupled decay ``weight_decay`` (bounded or not)."""
    found = first_steps(model, ADAM, **{**PROBE, "run": Run(weight_decay=weight_decay)}, replicas=2, virtual=8,
                        groups={group})[group]
    return (found.estimate if isinstance(found, Unbounded) else found).replicas


def test_decoupled_weight_decay_on_the_line_matches_the_executed_first_step():
    """AdamW's decoupled decay on the limit's line theta0 (1 - c lr wd) + c u: an unconstrained readout's own decay
    leaves every replica row unchanged (its init logits vanish in the limit, and with them theta0's share of the
    logits), a hidden group's moves them (W_in at wd 5), and at wd 0.5 W_h's limit kappa holds the executed one at width
    ratio 16 within its bound plus Z of its standard errors. The decay's effect on W_h's kappa at wd 0.5 is inside that band: the band
    checks consistency, not the decay's size."""
    free = _model(mlp(sphere=False), ADAM, MLP_BASE)     # a readout that decays (a sphere's radius replaces decay)
    assert torch.equal(_replica_rows(free, "W_out", 0.0), _replica_rows(free, "W_out", 5.0))
    model = _model(mlp(), ADAM, MLP_BASE)
    assert not torch.equal(_replica_rows(model, "W_in", 0.0), _replica_rows(model, "W_in", 5.0))
    run = Run(weight_decay=0.5)
    found = first_steps(model, ADAM, **{**PROBE, "run": run}, replicas=REPLICAS, groups={"W_h"})["W_h"]
    assert isinstance(found, FirstStep), found
    done = executed(_model(mlp(), ADAM, MLP_BASE, 16.0), ADAM, "W_h", **{**PROBE, "run": run}, seeds=range(64))
    assert abs(done.kappa - found.kappa) - Z * done.se <= found.error, (done, found)
