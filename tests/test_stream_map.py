"""stream_map: a stream continued at a map of it applied in every block (`tests/test_frontend_postnorm.py` traces one)."""
from dataclasses import replace
from fractions import Fraction
from functools import partial

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, Mono, derive_for, parameterize
from tensor_engine.activations import ACTIVATIONS
from tensor_engine.calculus import DecayRadius
from tensor_engine.graph import DENSE, Count, Graph, Reduction
from tensor_engine.linting import lint
from tensor_engine.primitives import PRIMITIVES, of
from tensor_engine.primitives.stream_map import RANGE, TRANSPORT, conformance_graph
from tensor_engine.roles import DERIVED, STATED, maps_stream, stream_maps
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import (BASE_EPS, DEFAULT_BETAS, SMALL_SIZES, _classes, _inputs, _ratios, conformance,
                                    expected_quantities, fired, mean_loss, measured, off)
from tests.test_conformance import _shifted

DEPTH = dict(PRIMITIVES["stream_map"].conformance_case().kwargs)


TRAINED = partial(conformance_graph, weights=True)


@pytest.fixture(scope="module")
def depth_checks():
    return conformance(TRAINED(), ADAM, "depth", **DEPTH)


def test_executed_depth_slopes_are_the_derived_ones(depth_checks):
    """`GraphModel` over 2-16 blocks with every parameter stepping: both branches and the stream after each map."""
    graph = TRAINED()
    assert measured(depth_checks) == expected_quantities(graph)
    assert {("delta", f"map{k}") for k in (1, 2)} <= {(c.quantity, c.name) for c in depth_checks if c.bound}
    assert off(depth_checks, SMALL_SIZES) == []


@pytest.fixture(scope="module")
def decayed_depth_checks():
    """`depth_checks` with every group decaying too, base lr * wd = 1/10: the decay is most of the step."""
    return conformance(TRAINED(), ADAM, "depth", **DEPTH, base_weight_decay=100.0)


def test_executed_depth_slopes_hold_under_decay(decayed_depth_checks):
    assert off(decayed_depth_checks, SMALL_SIZES) == []


@pytest.mark.parametrize("name, quantity", [("W_b1", "weight_decay"), ("W_b2", "lr")])
def test_a_branchs_step_or_decay_a_depth_factor_too_large_fires(name, quantity):
    """At the branch's own output, whose checks hold in the unedited run (`decayed_depth_checks`)."""
    checks = conformance(TRAINED(), ADAM, "depth", **DEPTH, base_weight_decay=100.0,
                         edit_rules=_shifted({(name, quantity): Fraction(1)}, "depth"))
    assert [f for f in fired(checks, SMALL_SIZES) if f.startswith(f"delta   {name} ")]


def test_a_branch_written_without_its_depth_factor_fires():
    checks = conformance(TRAINED(), ADAM, "depth", **DEPTH,
                         edit_rules=_shifted({("W_b2", "init_std"): Fraction(1)}, "depth"))
    assert [f for f in fired(checks, SMALL_SIZES) if f.startswith("forward W_b2 ")]


@pytest.mark.parametrize("gain", [True, False])
def test_in_stream_parameters_alone_move_the_stream_at_the_derived_rate(gain):
    """Stepping only the in-stream gains (biases), nothing else, the change of everything downstream is flat in depth
    at their derived lr, and leaves it either way at an lr a depth factor off."""
    build = partial(conformance_graph, gain=gain, bias=not gain)
    graph = build()
    stepped = [name for name in graph.params if graph.params[name].trainable]
    assert stepped == (["ln1", "ln2"] if gain else ["b1", "b2"])        # nothing upstream of the maps steps
    checks = conformance(build(), ADAM, "depth", **DEPTH)
    assert measured(checks) == expected_quantities(graph)
    assert off(checks, SMALL_SIZES) == []
    assert not [c for c in checks if c.quantity == "delta" and c.bound]         # two-sided: the depth sum is attained
    for shift in (Fraction(1), Fraction(-1)):       # a branch-internal parameter's lr; one a depth factor too small
        mutant = conformance(build(), ADAM, "depth", **DEPTH,
                             edit_rules=_shifted({(name, "lr"): shift for name in stepped}, "depth"))
        assert [f for f in fired(mutant, SMALL_SIZES) if f.startswith("delta   W_out ")], shift


def _stack(value):
    g = Graph()
    d = g.dim("d", width=1)
    h = g.stream(g.linear(g.input("x", g.dim("in"), encoding=DENSE), d, "W_e"), "stream", depth=Mono.of(depth=1))
    h = g.residual(h, g.linear(g.act(h, "relu", name="a"), d, "W"), "res", scale=Mono())
    return g, h, value(g, h, d)


REFUSED = {
    "not computed from the stream": lambda g, h, d: g.linear(g.input("y", g.dim("in2"), encoding=DENSE), d, "V"),
    "a new coordinate space": lambda g, h, d: g.linear(h, d, "V"),
    "a mask drawn in every block": lambda g, h, d: g.norm(g.dropout(h, 0.1, "drop"), "ln"),
    # a second input, multiplied or added in at every block: a mask on ones, a conditioning vector
    "a masked second input": lambda g, h, d: g.mul(h, g.dropout(g.offset(g.scale(
        h, Mono(), "zeros", base_factor=0.0), "ones", value=1.0), 0.1, "mask"), "masked"),
    "an added second input": lambda g, h, d: g.add(
        g.norm(h, "ln"), g.linear(g.input("y", g.dim("in2"), encoding=DENSE), d, "V"), "shifted"),
    "a fixed factor (2 h compounds as 2^L)": lambda g, h, d: g.scale(h, Mono(), "doubled", base_factor=2.0),
    "an activation that is no retraction": lambda g, h, d: g.act(h, "tanh", name="squashed"),
    "a bias not at zero": lambda g, h, d: g.bias(h, "shift", zero_init=False),
    "a factor falling with depth": lambda g, h, d: g.scale(h, Mono.of(depth=Fraction(-1, 2)), "shrunk"),
    "a cut gradient": lambda g, h, d: g.stop_gradient(g.norm(h, "ln"), "cut"),
    "a zero gain": lambda g, h, d: g.norm(h, "ln", gain=False, constant_gain=0.0),
}


@pytest.mark.parametrize("why", sorted(REFUSED))
def test_only_normalisers_and_retractions_of_the_stream_alone_map_it(why):
    g, h, other = _stack(REFUSED[why])
    assert maps_stream(g, other, h) is None
    with pytest.raises(ValueError, match="mapped in its own coordinates"):
        g.stream_map(h, other, "map")


ADMITTED = {
    "a norm at a uniform gain, then a bias": (lambda g, h, d: g.bias(g.norm(h, "ln", kind="layer"), "b"), DERIVED),
    "a norm at a fixed gain of 2": (lambda g, h, d: g.norm(h, "ln", gain=False, constant_gain=2.0), DERIVED),
    "a rectifier after a norm": (lambda g, h, d: g.act(g.norm(h, "ln"), "relu", name="rectified"), DERIVED),
    "a rectifier alone": (lambda g, h, d: g.act(h, "relu", name="rectified"), STATED),
    "the identity after a norm": (lambda g, h, d: g.act(g.norm(h, "ln"), "identity", name="same"), DERIVED),
}


def test_a_statistic_pooled_over_the_batch_pins_no_stream_vectors_scale():
    g, h, pooled = _stack(lambda g, h, d: g.norm(h, "bn", gain=False, over=Reduction((Count(Mono()), d), (0, 2))))
    assert maps_stream(g, pooled, h) == STATED


def test_the_stream_itself_is_the_empty_map():
    g, h, same = _stack(lambda g, h, d: h)
    assert maps_stream(g, same, h) == STATED


@pytest.mark.parametrize("what", sorted(ADMITTED))
def test_a_maps_transport_is_derived_with_a_uniform_normaliser_and_stated_without(what):
    """`TRANSPORT` is carried by every parameter upstream of the map and not by the head; `RANGE` only where no
    normaliser pins the stream's scale."""
    build, transport = ADMITTED[what]
    g, h, mapped = _stack(build)
    assert maps_stream(g, mapped, h) == transport
    g.loss(g.linear(g.stream_map(h, mapped, "map"), g.dim("out"), "W_out"))
    d = derive_for(g, ADAM)
    carrying = {name for name, stated in d.param_stated.items() if TRANSPORT in stated}
    assert carrying == set(g.params) - {"W_out"}
    assert (RANGE in d.stated) == (transport == STATED)
    assert {name for name, stated in d.param_stated.items() if RANGE in stated} == (carrying if transport == STATED
                                                                                   else set())


@pytest.mark.parametrize("fn", sorted(ACTIVATIONS))
def test_an_activations_declared_retraction_is_its_functions(fn):
    """`Activation.retraction` against the function: idempotent on a grid, with a derivative bound of at most 1."""
    activation = ACTIVATIONS[fn]
    x = np.linspace(-6.0, 6.0, 4001)
    with np.errstate(invalid="ignore"):
        y = activation.numpy(x)
        idempotent = bool(np.array_equal(activation.numpy(y), y, equal_nan=True)) and not np.isnan(y).any()
    assert activation.retraction == (idempotent and activation.lipschitz is not None and activation.lipschitz <= 1)


def test_a_maps_own_change_is_non_lazy_within_its_streams_depth():
    """`solve._own_budget`: one block's own change of a map's op may sit a depth factor below it, no further and on
    no other axis."""
    graph = TRAINED()
    d = derive_for(graph, ADAM)
    maps = {op.output.name: depth for op in graph.ops if (depth := stream_maps(graph).get(id(op))) is not None}
    assert maps == {name: Mono.of(depth=1) for name in ("ln1", "b1", "ln2", "b2")}
    assert d.lazy() == {}
    for name, depth in maps.items():
        assert d.own[name] + depth == d.forward[name]                   # at the budget
        for less in (Mono.of(depth=-1), Mono.of(width=-1)):
            assert name in replace(d, own={**d.own, name: d.own[name] + less}).lazy()
    (non_lazy,) = [s for s in d.stated if s.name == "non-lazy tensors"]
    assert all(name in non_lazy.statement for name in ("W_a1", "ln1", "ln2"))


def test_a_maps_gain_is_held_at_its_init_radius_by_decay():
    """`parameterize`: whatever radius is asked for the others, with a zero-initialised bias at the update's."""
    d = derive_for(TRAINED(), ADAM)
    for radius in DecayRadius:
        rules, held = parameterize(d, ADAM, decay_radius=radius), parameterize(d, ADAM, decay_radius=DecayRadius.INIT)
        updated = parameterize(d, ADAM, decay_radius=DecayRadius.UPDATE)
        for k in (1, 2):
            assert rules[f"ln{k}"].weight_decay == held[f"ln{k}"].weight_decay != updated["W_a1"].weight_decay
            assert rules[f"b{k}"].weight_decay == updated[f"b{k}"].weight_decay


GAINS = partial(conformance_graph, bias=False)
STEPS, DECAY_SEEDS = 800, 3     # past the slowest run's equilibration, 1 / (lr wd) = 128 steps at 16 blocks


def _gain_radius(rules, derivation, ratio: int, seed: int) -> float:
    """The in-stream gains' RMS after `STEPS` AdamW steps of the shipped optimizer at base lr * wd = 1/2."""
    torch.manual_seed(seed)
    graph = derivation.graph
    shape = Shape(DEPTH["base"], _ratios("depth", ratio), DEPTH["base_depth"])
    model = GraphModel(graph, derivation, rules, shape)
    opt = EngineOptimizer(param_groups(model, 0.02, BASE_EPS, optimizer=ADAM, base_weight_decay=25.0,
                                       base_betas=DEFAULT_BETAS))
    for _ in range(STEPS):
        inputs = _inputs(graph, shape, DEPTH["batch"], DEPTH["seq"])
        targets = torch.randint(0, _classes(graph, shape), (DEPTH["batch"], DEPTH["seq"]))
        opt.zero_grad()
        logits, _ = model(None, inputs=inputs)
        mean_loss(graph, logits, targets, DEPTH["batch"]).backward()
        opt.step()
    gains = [p.detach().flatten() for key, p in model.params.items() if graph.params[key.rsplit("__", 1)[0]].trainable]
    return float(torch.cat(gains).pow(2).mean().sqrt())


def _radius_slope(rules, derivation) -> float:
    ratios = (2, 4, 8)
    radii = [np.mean([_gain_radius(rules, derivation, ratio, seed) for seed in range(DECAY_SEEDS)]) for ratio in ratios]
    return float(np.polyfit(np.log(ratios), np.log(radii), 1)[0])


def test_the_derived_decay_holds_the_gains_radius_over_depth():
    """Long-run AdamW with only the in-stream gains stepping: their equilibrium radius (`WEIGHT_DECAY_EQUILIBRIUM`) is
    depth-flat at the derived decay, as their init is; at lr * wd constant in depth (the update radius, L^2 more
    decay) it falls with the step."""
    graph = GAINS()
    d = derive_for(graph, ADAM, init_independent_of=("depth",))
    rules = parameterize(d, ADAM)
    assert [name for name, p in graph.params.items() if p.trainable] == ["ln1", "ln2"]
    held = rules["ln1"].init_std.get("depth")
    assert abs(_radius_slope(rules, d) - held) <= SMALL_SIZES
    more = {name: replace(rule, weight_decay=rule.weight_decay + Mono.of(depth=2)) if name in ("ln1", "ln2") else rule
            for name, rule in rules.items()}
    assert (more["ln1"].lr + more["ln1"].weight_decay).get("depth") == 0        # the mutant: lr * wd free of depth
    assert _radius_slope(more, d) - held < -2 * SMALL_SIZES


def test_the_maps_own_changes_summed_over_depth_are_the_streams_change():
    """`Primitive.depth_share`, which lint reads for every stream update."""
    graph = TRAINED()
    d = derive_for(graph, ADAM)
    maps = [op for op in graph.ops if op.kind == "stream_map"]
    assert [op.output.name for op in maps] == ["map1", "map2"]
    for op in maps:
        share = of(op).depth_share(op, d)
        assert share.init is None
        assert share.change == share.each_change + op.attrs["depth"]        # one block's, summed aligned
        assert share.change.le(d.delta[op.output.name])                     # within the stream's change
    assert not [f for f in lint(graph, ADAM) if f.kind in ("fading", "unchecked")]


def test_a_map_without_parameters_has_no_share_to_lint():
    g, h, mapped = _stack(lambda g, h, d: g.act(h, "relu", name="mapped"))
    g.loss(g.linear(g.stream_map(h, mapped, "map"), g.dim("out"), "W_out"))
    assert not [f for f in lint(g, ADAM) if "'map'" in str(f) and f.kind in ("fading", "unchecked")]

