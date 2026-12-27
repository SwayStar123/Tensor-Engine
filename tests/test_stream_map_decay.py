"""Decay on a mapped stream: the engine's rule for every group, rendered and executed."""
from fractions import Fraction
from functools import partial

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.calculus import DecayRadius
from tensor_engine.exponents import ONE
from tensor_engine.primitives.stream_map import conformance_graph
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import (DEFAULT_BETAS, SLOPE_ROUNDING, SMALL_SIZES, _classes, _inputs, _ratios,
                                    at_measurement, conformance, fired, mean_loss, off)
from tests.test_conformance import _shifted
from tests.test_stream_map import DEPTH, TRAINED

GAINS = partial(conformance_graph, bias=False)
RATIOS = (1, 2, 4, 8)


def test_an_in_stream_gain_decays_by_the_rule_every_group_does():
    """No radius of its own: lr * wd is every group's under "update", and its init's under "init"."""
    d = derive_for(TRAINED(), ADAM)
    for radius in DecayRadius:
        rules = parameterize(d, ADAM, decay_radius=radius)
        for name, r in d.params.items():
            assert rules[name].weight_decay == ADAM.weight_decay(r, rules[name].lr, radius.value), (name, radius)
    rules = parameterize(d, ADAM)
    assert {rules[name].lr + rules[name].weight_decay for name in rules} == {ONE}


def _displacements(rules, derivation, ratio: int) -> tuple[float, float]:
    """One AdamW step of the shipped optimizer on the in-stream gains, in float64 at eps 0 (the update lr sign(g)): the
    RMS of the update's part and of the decay's (the same step without decay taken away)."""
    graph, moved = derivation.graph, []
    shape = Shape(DEPTH["base"], _ratios("depth", ratio), DEPTH["base_depth"])
    for decay in (None, 1.0):
        torch.manual_seed(0)
        model = GraphModel(graph, derivation, rules, shape).double()
        before = {key: p.detach().clone() for key, p in model.params.items() if p.requires_grad}
        opt = EngineOptimizer(param_groups(model, 1e-3, 0.0, optimizer=ADAM, base_weight_decay=decay,
                                           base_betas=DEFAULT_BETAS))
        inputs = {name: x.double() if x.is_floating_point() else x
                  for name, x in _inputs(graph, shape, DEPTH["batch"], DEPTH["seq"]).items()}
        targets = torch.randint(0, _classes(graph, shape), (DEPTH["batch"], DEPTH["seq"]))
        logits, _ = model(None, inputs=inputs)
        mean_loss(graph, logits, targets, DEPTH["batch"]).backward()
        opt.step()
        moved.append(torch.cat([(model.params[key].detach() - x).flatten() for key, x in before.items()]))
    update, decayed = moved
    return float(update.pow(2).mean().sqrt()), float((decayed - update).pow(2).mean().sqrt())


def _slopes(rules, derivation) -> tuple[float, float]:
    found = np.log([_displacements(rules, derivation, ratio) for ratio in RATIOS])
    return tuple(float(np.polyfit(np.log(RATIOS), found[:, k], 1)[0]) for k in (0, 1))


def test_one_steps_executed_decay_and_update_of_an_in_stream_gain_scale_as_rendered():
    """Executed on 2-16 blocks: the update's displacement falls exactly as lr and the decay's as lr * wd of the gain (at
    "update" a depth factor above its update: findings 2026-11-23), also at a decay a depth factor off."""
    graph = GAINS()
    d = derive_for(graph, ADAM, init_independent_of=("depth",))
    rules = parameterize(d, ADAM)
    assert [name for name, p in graph.params.items() if p.trainable] == ["ln1", "ln2"]
    for shift in (0, 1, -1):
        edited = _shifted({(name, "weight_decay"): Fraction(shift) for name in ("ln1", "ln2")}, "depth")(dict(rules))
        lr, wd = (dict(getattr(edited["ln1"], quantity).powers).get("depth", 0) for quantity in ("lr", "weight_decay"))
        update, decay = _slopes(edited, d)
        assert abs(update - lr) <= SLOPE_ROUNDING
        assert abs(decay - (lr + wd)) <= SLOPE_ROUNDING


@pytest.fixture(scope="module")
def decayed_depth():
    """Derive once at `measure`'s counts. Both plants edit freshly rendered rules, after the solve."""
    graph = TRAINED()
    measured = at_measurement(graph, DEPTH["base"], DEPTH["base_depth"], batch=DEPTH["batch"], seq=DEPTH["seq"])
    d = derive_for(measured, ADAM, init_independent_of=("depth",))
    return partial(conformance, graph, ADAM, "depth", **DEPTH, base_weight_decay=100.0, derivation=d)


def test_executed_depth_slopes_hold_under_decay(decayed_depth):
    """Every group decays at base lr * wd = 1/10."""
    assert off(decayed_depth(), SMALL_SIZES) == []


@pytest.mark.parametrize("name, quantity", [("W_b1", "weight_decay"), ("W_b2", "lr")])
def test_a_branchs_step_or_decay_a_depth_factor_too_large_fires(name, quantity, decayed_depth):
    """At the branch's own output, whose checks hold in the unedited run."""
    checks = decayed_depth(edit_rules=_shifted({(name, quantity): Fraction(1)}, "depth"))
    assert [f for f in fired(checks, SMALL_SIZES) if f.startswith(f"delta   {name} ")]
