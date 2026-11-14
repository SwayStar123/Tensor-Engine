"""`tp.kappa`: the first-step quadratic model in the width limit against the executed one at growing width
(`GraphModel` + `EngineOptimizer`), against the step constants' first-order gain, under a Jacobian-only rescale, and
its refusals; `architecture_part` on identical models."""
import math
from dataclasses import replace

import pytest

from tensor_engine import ADAM, SGD, Graph, Mono, architecture_part, derive_for, parameterize
from tensor_engine.param_geometry import param_geometry
from tensor_engine.sde import Undetermined
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.tp.kappa import FirstStep, executed, first_steps
from tensor_engine.validate import _ratios_of

from .tp_models import mlp_zero_readout

BATCH, SEQ = 2, 3
Z = 3.0         # every band: z standard errors (two-sided 0.27% under the null)
MLP_BASE = {"in": 8, "hidden": 16, "out": 8}


def mlp() -> Graph:
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh", name="h0")
    h = g.act(g.linear(h, n, "W_h"), "tanh", name="h1")
    g.loss(g.linear(h, d_out, "W_out"))
    return g


def _model(graph, optimizer, base, width=1.0, rules=None, ratios=None) -> GraphModel:
    derivation = derive_for(graph, optimizer)
    return GraphModel(graph, derivation, rules or parameterize(derivation, optimizer),
                      Shape(base, _ratios_of({"width": width, **(ratios or {})}), {}))


def finite_kappa(graph, optimizer, base, width: float, group: str, seeds, rules=None) -> tuple[float, float]:
    """`tp.kappa.executed`'s kappa and standard error at width ratio ``width``."""
    found = executed(_model(graph, optimizer, base, width, rules), optimizer, group, betas=DEFAULT_BETAS, batch=BATCH,
                     seq_len=SEQ, seeds=seeds)
    return found.kappa, found.se


def limit(graph, optimizer, base, group: str, replicas: int, rules=None, ratios=None) -> FirstStep:
    (found,) = first_steps(_model(graph, optimizer, base, rules=rules, ratios=ratios), optimizer, betas=DEFAULT_BETAS, batch=BATCH,
                           seq_len=SEQ, replicas=replicas, groups={group}).values()
    assert isinstance(found, FirstStep), found
    return found


def _zero_branch(factor: float | None) -> Graph:
    """A hidden layer read by a readout W and a zero-initialised readout Z, Z's output times a fixed ``factor``."""
    g = Graph()
    x, out = g.input("x", g.dim("in")), g.dim("out")
    h = g.act(g.linear(x, g.dim("hidden", width=1), "W_in"), "tanh")
    z = g.linear(h, out, "Z", zero_init=True)
    g.loss(g.add(g.linear(h, out, "W"), z if factor is None else g.scale(z, Mono.of(), base_factor=factor), "sum"))
    return g


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=["sgd", "adam"])
def test_a_jacobian_only_rescale_scales_kappa_by_its_power(optimizer):
    """A fixed factor s on a tensor zero at init changes no value at init and scales Z's Jacobian by s: Z's step moves
    the logits s^(1+d) times as far per unit constant (d its update's gradient degree), so kappa_Z scales by s^(1+d)
    and every other group's by 1; within the ratios' standard errors (independent replicas)."""
    base, s = {"in": 8, "hidden": 16, "out": 8}, 2.0
    target = _zero_branch(s)
    d = optimizer.noise_powers(target.params["Z"], param_geometry(target)["Z"])[0]
    part = architecture_part(_model(_zero_branch(None), optimizer, base), _model(target, optimizer, base), optimizer,
                             betas=DEFAULT_BETAS, batch=BATCH, seq_len=SEQ)
    for name, scale in (("Z", s), ("W", 1.0), ("W_in", 1.0)):
        (match,) = part.groups[name].matches
        assert abs(match.ratio - scale ** -(1 + d)) <= Z * match.ratio_se, name


def test_identical_models_give_ratio_one_for_every_group():
    """Two copies of one model on independent replicas: every ratio is 1 within its standard error."""
    part = architecture_part(_model(mlp(), ADAM, MLP_BASE), _model(mlp(), ADAM, MLP_BASE), ADAM, betas=DEFAULT_BETAS,
                             batch=BATCH, seq_len=SEQ)
    for name, group in part.groups.items():
        (match,) = group.matches
        assert abs(match.ratio - 1) <= Z * match.ratio_se, name


def test_the_first_order_gain_matches_the_step_constants_across_groups():
    """E[a] is exact to first order in the step constants (`StepConstants.function_space` gain, at width ratio 64 where
    its finite-width terms are small): the groups' ratios agree within their standard errors."""
    model = _model(mlp(), SGD, MLP_BASE)
    found = first_steps(model, SGD, betas=DEFAULT_BETAS, batch=BATCH, seq_len=SEQ, replicas=16)
    constants = step_constants(_model(mlp(), SGD, MLP_BASE, width=64.0), SGD, betas=DEFAULT_BETAS, batch=BATCH,
                               seq_len=SEQ)
    gain = {name: constants.function_space({name})["gain"] for name in found}
    for name in ("W_in", "W_h"):
        ratio = found[name].a / found["W_out"].a
        se = ratio * math.hypot(found[name].a_se / found[name].a, found["W_out"].a_se / found["W_out"].a)
        assert abs(ratio - gain[name] / gain["W_out"]) <= Z * se, name


def test_a_planted_lr_factor_scales_kappa_and_fails_the_conformance():
    """A constant factor 4 on W_h's lr rule (carried by an axis the graph does not scale) makes its step 4 times as
    long per unit constant: kappa x 4 (b ~ m^2, a ~ m); the executed model's kappa, under the true rules, is then far
    outside the planted limit's band."""
    graph = mlp()
    rules = parameterize(derive_for(graph, SGD), SGD)
    planted = {**rules, "W_h": replace(rules["W_h"], lr=rules["W_h"].lr + Mono.of(plant=1))}
    true = limit(graph, SGD, MLP_BASE, "W_h", 16)
    wrong = limit(graph, SGD, MLP_BASE, "W_h", 16, rules=planted, ratios={"plant": 4.0})
    ratio = wrong.kappa / true.kappa
    assert abs(ratio - 4) <= Z * ratio * math.hypot(wrong.se / wrong.kappa, true.se / true.kappa)
    kappa, se = finite_kappa(graph, SGD, MLP_BASE, 16.0, "W_h", range(64))
    assert abs(kappa - wrong.kappa) > Z * math.hypot(se, wrong.se)


def test_a_step_that_does_not_move_the_logits_at_leading_order_is_refused():
    """muP's zero-init readout: the hidden layers get no gradient at the first step, so their steps leave the logits."""
    found = first_steps(_model(mlp_zero_readout(), SGD, MLP_BASE), SGD, betas=DEFAULT_BETAS, batch=BATCH, seq_len=SEQ,
                        replicas=2)
    for name in ("W_in", "W_h1"):
        assert found[name] == Undetermined("its first step does not move the logits at leading order (a -> 0 in the "
                                           "limit)")
    assert isinstance(found["W_out"], FirstStep)


def test_a_normaliser_of_a_vanishing_input_is_refused():
    """An RMS norm after a zero-initialised map: its input is exactly zero at init, so the loss along the map's step
    is eps-dominated (b ~ 1 / eps), not quadratic at any step the logits resolve."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh")
    g.loss(g.linear(g.norm(g.linear(h, n, "Z", zero_init=True), "nz"), d_out, "W_out"))
    found = first_steps(_model(g, ADAM, MLP_BASE), ADAM, betas=DEFAULT_BETAS, batch=BATCH, seq_len=SEQ, groups={"Z"})
    assert found["Z"] == Undetermined("its first step moves a normaliser's input exactly zero at init (Z (layer 0)): "
                                      "the loss along it is eps-dominated (b ~ 1 / eps)")


def test_an_op_without_a_limit_rule_is_refused_with_the_op_named():
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    s = g.scan(g.linear(g.input("x", d_in), n, "W_in"), "prefix", "sum", 1)
    g.loss(g.linear(g.act(s, "tanh"), d_out, "W_out"))
    found = first_steps(_model(g, SGD, MLP_BASE), SGD, betas=DEFAULT_BETAS, batch=BATCH, seq_len=SEQ, replicas=2)
    assert found == dict.fromkeys(("W_in", "W_out"), Undetermined(
        "the limit does not run this model: op scan prefix has no limit rule"))
