"""Backward scale certificates for Gaussian matrix products."""
from dataclasses import replace
from functools import cache
from unittest.mock import patch

import pytest

from tensor_engine import ADAM, Graph, assumptions, certificate, core, derive_for
from tensor_engine.graph import DENSE
from tensor_engine.objectives import MSE


@cache
def _projection(size=16):
    g = Graph()
    d = g.dim("hidden", width=1, base_size=64)
    x = g.linear(g.input("x", d, encoding=DENSE), d, "first")
    g.loss(g.linear(x, g.dim("features", width=1, base_size=size), "project", base_uses=1), MSE)
    _, (e,) = certificate.emit(lambda: derive_for(g, ADAM), ADAM)
    return e


def test_tall_backward_certifies_the_upstream_gradient():
    e = _projection()
    report, = certificate.check([e])
    key = "grad", "first"
    assert report.steps[key] == "certified", report.steps
    read, premises, _ = report.step_reads[key]
    assert "tall_backward_scale" in read and "linear_backward_random" not in read
    assert assumptions.RANDOM_BACKWARD_INDEPENDENCE.name not in premises
    assert {assumptions.GAUSSIAN_INIT_DRAWS.name, assumptions.PRODUCT_SCALE_COEFFICIENT.name} <= set(premises)
    with patch.object(core, "available", lambda: False):
        unavailable, = certificate.check([e])
        assert unavailable.steps[key] == certificate.UNAVAILABLE


def test_square_query_decision_still_needs_its_own_proof():
    report, = certificate.check([_projection(size=64)])
    assert report.step_blockers["grad", "first"][0] == "decided premise"
    assert assumptions.RANDOM_BACKWARD_INDEPENDENCE.name in report.steps["grad", "first"]


def test_a_width_gap_does_not_discharge_a_fixed_fan_ray():
    g = Graph()
    d = g.dim("hidden", width=1, base_size=64)
    x = g.linear(g.input("x", g.dim("source", copies=1), encoding=DENSE), d, "embed")
    x = g.linear(x, d, "first")
    g.loss(g.linear(x, g.dim("features", width=1, base_size=16), "project"), MSE)
    _, emitted = certificate.emit(lambda: derive_for(g, ADAM), ADAM)
    fixed, = [r for e, r in zip(emitted, certificate.check(emitted)) if "axis copies" in e.text.splitlines()]
    assert fixed.step_blockers["grad", "first"][0] == "decided premise"
    assert assumptions.RANDOM_BACKWARD_INDEPENDENCE.name in fixed.steps["grad", "first"]


@pytest.mark.parametrize("old,new", [
    ("foutFamily=width:1", "foutFamily=depth:-1,width:1"),    # impossible shrinking dimension
    ("foutBase=16", "foutBase=64"),                           # square
    ("foutFamily=width:1", "foutFamily=depth:1,width:1"),     # same ray, another axis closes the gap
])
def test_an_engine_decision_does_not_override_the_fan_guard(old, new):
    e = _projection()
    lines = [line.replace(old, new) if " out=project " in line else line for line in e.text.splitlines()]
    assert lines != e.text.splitlines()
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    report, = certificate.check([replace(e, text="\n".join(lines), bound_digest=bound)])
    assert report.step_blockers["grad", "first"][0] == "decided premise"
    assert assumptions.RANDOM_BACKWARD_INDEPENDENCE.name in report.steps["grad", "first"]
