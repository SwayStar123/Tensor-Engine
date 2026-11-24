"""The concrete soundness oracle (`tensor_engine.soundness`) over every primitive: each fact a primitive declares about
an executed op holds on that op's own execution, every primitive and every checked fact is exercised, and each check
refutes a planted wrong declaration (its negative control)."""
from __future__ import annotations

import functools

import pytest
import torch

from tensor_engine import Graph, parameterize, soundness
from tensor_engine.calculus import ADAM
from tensor_engine.primitives import PRIMITIVES, conformance_cases
from tensor_engine.primitives.base import POSITION_WISE, POSITIVE, PositionMap, rescaled
from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
from tensor_engine.validate import _inputs, at_measurement, derive_for
from tests.derivation_grid import BASE_BUILDS, GRAPHS
from tests.first_step_mhc_cases import _gated_mix


def _eps_free():
    """The facts no grid or conformance graph declares: a lerp, a scalar offset, an eps-free norm (fixed radius), an
    L2 norm (unit norm)."""
    g = Graph()
    d = g.dim("d", width=1)
    a, b = (g.linear(g.input(n, d, encoding="dense"), d, f"W_{n}") for n in "xy")
    radial = g.norm(g.offset(g.lerp(a, b, "mixed", "w_mix", (d,)), "shifted", value=1.0), "radial", eps=0.0)
    g.loss(g.linear(g.norm(radial, "unit", gain=False, kind="l2"), g.dim("out"), "head"))
    return g


def _corpus():
    """(name, graph builder, base sizes, base depths, positions) of every graph the oracle executes."""
    for name, make in GRAPHS.items():
        if name in BASE_BUILDS and name != "hdit":         # hdit's AdaNorm offset reads a buffer the executor lacks
            yield name, make, *BASE_BUILDS[name], 8
    for kind, case in conformance_cases().items():
        kwargs = dict(case.kwargs)
        yield f"conformance {kind}", case.graph, kwargs["base"], kwargs.get("base_depth", {}), kwargs.get("seq", 8)
    yield "eps-free norms", _eps_free, {"d": 16, "out": 8}, {}, 8
    yield "sinkhorn eps 0", _gated_mix, {"vocab": 16, "d": 16, "n": 4}, {}, 8


@functools.cache
def sites() -> dict[str, list]:
    """Graph name -> its executed sites (float64, training mode, batch 2)."""
    found = {}
    for name, make, base, depth, seq in _corpus():
        d = derive_for(at_measurement(make(), base, depth, batch=2, seq=seq), ADAM)
        torch.manual_seed(0)
        model = GraphModel(d.graph, d, parameterize(d, ADAM), Shape(base, AxisRatios(), depth)).double()
        model.tape = []
        drawn = _inputs(d.graph, model.shape, 2, seq)
        inputs = {k: v.double() if v.is_floating_point() else v for k, v in drawn.items()}
        model(None, inputs=inputs)
        found[name] = soundness.sites(model, model.tape)
    return found


def _all_sites():
    return [site for group in sites().values() for site in group]


def test_every_declared_fact_holds_on_execution():
    refuted = [found for site in _all_sites() for found in soundness.check(site).values() if found]
    assert not refuted, "\n".join(r for found in refuted for r in found)


def test_every_primitive_and_every_fact_is_exercised():
    executed = {site.op.kind for site in _all_sites()}
    assert executed == set(PRIMITIVES), f"never executed: {sorted(set(PRIMITIVES) - executed)}"
    checked = {fact for site in _all_sites() for fact in soundness.check(site)}
    assert checked == set(soundness.CHECKS), f"never declared: {sorted(set(soundness.CHECKS) - checked)}"


def _plant(value):
    return lambda self, op, *args, **kwargs: value(op) if callable(value) else value


# (fact, kind, Primitive attribute, planted value: a constant or a function of the op): each a wrong declaration
PLANTED = [
    ("elementwise", "softmax", "elementwise", True),
    ("position_map", "attend", "position_map", _plant(POSITION_WISE)),
    ("position_map", "pool", "position_map", _plant(PositionMap(keeps=True))),
    ("position_map", "contract", "position_map", _plant(PositionMap(gathers=True))),
    ("local_along", "norm", "local_along", _plant(True)),
    ("copy_axes", "linear", "copy_axes", _plant((0,))),
    ("copy_flow", "softmax", "copy_flow", _plant(lambda op: frozenset(range(len(op.output.dims))))),
    ("linear_inputs", "act", "linear_inputs", _plant((0,))),
    ("bilinear_score", "residual", "bilinear_score", True),
    ("odd_slots", "act", "odd_slots", _plant((0,))),
    ("affine", "norm", "affine", True),
    ("rescaling", "act", "rescaling", _plant(lambda op: rescaled(op, {0: 2}))),
    ("exchangeable_inputs", "attend", "exchangeable_inputs", _plant((0, 1))),
    ("scalar_function", "norm", "scalar_function", _plant(())),
    ("noncancelling", "linear", "noncancelling", _plant(True)),
    ("entry_floor", "linear", "entry_floor", _plant(POSITIVE)),
    ("fixed_radius", "act", "fixed_radius", _plant(True)),
    ("unit_l2_over", "act", "unit_l2_over", _plant(lambda op: op.output.dims)),
    ("fixed_sums", "act", "fixed_sums", _plant(frozenset({0}))),
    ("order_preserving", "linear", "order_preserving", _plant(True)),
    ("value_preserving_inputs", "linear", "value_preserving_inputs", _plant((0,))),
    ("forward_zero", "act", "forward_zero", _plant(True)),
    ("backward_zero", "linear", "backward_zero",
     _plant(lambda op: ([True] * len(op.inputs), None if op.param is None else True))),
    ("noise_channel", "dropout", "noise_channel", _plant(None)),
    ("constant_param", "linear", "constant_param", True),
]


@pytest.mark.parametrize("fact, kind, attribute, value", PLANTED, ids=[f"{p[0]}-{p[1]}" for p in PLANTED])
def test_a_planted_wrong_declaration_is_refuted(monkeypatch, fact, kind, attribute, value):
    monkeypatch.setattr(type(PRIMITIVES[kind]), attribute, value)
    of_kind = [site for site in _all_sites() if site.op.kind == kind]
    assert of_kind
    assert any(soundness.check(site, (fact,)).get(fact) for site in of_kind), f"{fact} on {kind} not refuted"


def test_controls_cover_every_check():
    assert {fact for fact, *_ in PLANTED} == set(soundness.CHECKS)
