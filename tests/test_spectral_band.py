"""Backward scale certificates for Gaussian matrix products."""
from dataclasses import replace
from functools import cache
from unittest.mock import patch

import pytest

from tensor_engine import ADAM, Graph, assumptions, certificate, core, derive_for
from tensor_engine.graph import DENSE
from tensor_engine.objectives import MSE


@cache
def _projection():
    g = Graph()
    d = g.dim("hidden", width=1, base_size=64)
    x = g.linear(g.input("x", d, encoding=DENSE), d, "first")
    g.loss(g.linear(x, g.dim("features", width=1, base_size=16), "project"), MSE)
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


@pytest.mark.parametrize("old,new", [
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
