"""Decay on a mapped stream: the per-step rule (`parameterization._update_share`) rendered and executed."""
from fractions import Fraction
from functools import partial

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, Mono, derive_for, parameterize
from tensor_engine.exponents import ONE
from tensor_engine.primitives.stream_map import conformance_graph
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import (BASE_EPS, DEFAULT_BETAS, SMALL_SIZES, _classes, _inputs, _ratios, conformance,
                                    fired, mean_loss, off)
from tests.test_conformance import _shifted
from tests.test_stream_map import DEPTH, TRAINED

GAINS = partial(conformance_graph, bias=False)
RATIOS = (1, 2, 4, 8)


def test_decay_is_the_updates_share_of_what_a_weight_holds():
    """lr * wd of a weight with an init is its update's share of its use's output: 1 where the output is not lazy, the
    stream's depth for a gain on the stream, whose step is the stream's budget."""
    graph = TRAINED()
    d = derive_for(graph, ADAM)
    rules = parameterize(d, ADAM)
    assert d.lazy() == {}
    for name in ("W_a1", "W_b1", "W_out"):
        assert rules[name].lr + rules[name].weight_decay == ONE
    for name in ("ln1", "ln2"):
        assert rules[name].lr + rules[name].weight_decay == Mono.of(depth=-1)
        assert rules[name].weight_decay == ONE
    for name in ("b1", "b2"):       # zero-initialised: nothing held yet, the step's radius
        assert rules[name].lr + rules[name].weight_decay == ONE


def _displacements(rules, derivation, ratio: int) -> tuple[float, float]:
    """One AdamW step of the shipped optimizer on the in-stream gains: the RMS of the update's part and of the decay's
    (the same step without decay taken away)."""
    graph, moved = derivation.graph, []
    shape = Shape(DEPTH["base"], _ratios("depth", ratio), DEPTH["base_depth"])
    for decay in (None, 1.0):
        torch.manual_seed(0)
        model = GraphModel(graph, derivation, rules, shape)
        before = {key: p.detach().clone() for key, p in model.params.items() if p.requires_grad}
        opt = EngineOptimizer(param_groups(model, 1e-3, BASE_EPS, optimizer=ADAM, base_weight_decay=decay,
                                           base_betas=DEFAULT_BETAS))
        inputs = _inputs(graph, shape, DEPTH["batch"], DEPTH["seq"])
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


def test_one_steps_decay_of_an_in_stream_gain_is_the_size_of_its_update_at_every_depth():
    """Executed on 2-16 blocks: the two displacements keep one ratio over depth at the rendered decay, and part by a
    depth factor at a decay that much off."""
    graph = GAINS()
    d = derive_for(graph, ADAM, init_independent_of=("depth",))
    rules = parameterize(d, ADAM)
    assert [name for name, p in graph.params.items() if p.trainable] == ["ln1", "ln2"]
    update, decay = _slopes(rules, d)
    assert abs(decay - update) <= SMALL_SIZES
    for shift in (1, -1):
        edited = _shifted({(name, "weight_decay"): Fraction(shift) for name in ("ln1", "ln2")}, "depth")(dict(rules))
        update, decay = _slopes(edited, d)
        assert abs(decay - update - shift) <= SMALL_SIZES


@pytest.fixture(scope="module")
def decayed_depth_checks():
    """`tests.test_stream_map.depth_checks` with every group decaying too, at base lr * wd = 1/10."""
    return conformance(TRAINED(), ADAM, "depth", **DEPTH, base_weight_decay=100.0)


def test_executed_depth_slopes_hold_under_decay(decayed_depth_checks):
    assert off(decayed_depth_checks, SMALL_SIZES) == []


@pytest.mark.parametrize("name, quantity", [("W_b1", "weight_decay"), ("W_b2", "lr")])
def test_a_branchs_step_or_decay_a_depth_factor_too_large_fires(name, quantity):
    """At the branch's own output, whose checks hold in the unedited run (`decayed_depth_checks`)."""
    checks = conformance(TRAINED(), ADAM, "depth", **DEPTH, base_weight_decay=100.0,
                         edit_rules=_shifted({(name, quantity): Fraction(1)}, "depth"))
    assert [f for f in fired(checks, SMALL_SIZES) if f.startswith(f"delta   {name} ")]
