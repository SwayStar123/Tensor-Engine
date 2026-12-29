"""Backward scale certificates for Gaussian matrix products."""
from dataclasses import replace
from functools import cache
from unittest.mock import patch

import pytest

from tensor_engine import (ADAM, Graph, Mono, assumptions, backward_scale, certificate, core, derive_for, parameterize,
                           provenance)
from tensor_engine.exponents import Var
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


def _wide_projection(**source_axes):
    g = Graph()
    s = g.dim("source", base_size=8, **source_axes)
    d = g.dim("hidden", width=1, base_size=64)
    x = g.linear(g.input("x", s, encoding=DENSE), d, "first")
    g.loss(g.linear(x, g.dim("features", base_size=128), "project"), MSE)
    return g


def test_a_wide_fixed_fan_ray_keeps_independence_on_the_rendered_rule():
    """128 × 64 on copies alone has a kernel even though 128 / (64n) tends to zero on width."""
    g = _wide_projection(copies=1)
    ds, es = certificate.emit(lambda: derive_for(g, ADAM), ADAM)
    laws = {assumptions.RANDOM_BACKWARD_INDEPENDENCE.name, assumptions.TRAINED_RANDOM_BACKWARD_INDEPENDENCE.name}
    assert laws <= {p.name for p in parameterize(ds, ADAM)["first"].assumes}
    assert not backward_scale.budgets(g, ds.assumptions)["project"].certified
    assert laws <= {v.name for v in ds.decided if v.outcome == assumptions.Decision.UNDECIDED}
    assert not any(v.name in laws and v.outcome == assumptions.Decision.DERIVED and
                   (not v.at or "project" in v.at) for v in ds.decided)
    reports = {next(l for l in e.text.splitlines() if l.startswith("axis ")): r
               for e, r in zip(es, certificate.check(es), strict=True)}
    assert {"axis copies", "axis width"} <= reports.keys()
    for r in reports.values():
        key = "grad", "first"
        assert r.steps[key] == "certified", r.steps
        read, premises, _ = r.step_reads[key]
        assert "linear_backward_random" in read and "tall_backward_scale" not in read
        assert laws <= set(premises)


def test_a_propagation_share_can_introduce_a_fixed_fan_ray_outside_the_graph():
    g = _wide_projection()
    share = assumptions.Propagation((("project", Mono.of(extra=-1)),))
    ds = derive_for(g, ADAM, assumptions.Assumptions(propagation=share))
    assert "extra" not in g.scaling_axes and "extra" in ds.solve_axes
    laws = {assumptions.RANDOM_BACKWARD_INDEPENDENCE.name, assumptions.TRAINED_RANDOM_BACKWARD_INDEPENDENCE.name}
    assert laws <= {p.name for p in parameterize(ds, ADAM)["first"].assumes}
    assert laws <= {v.name for v in ds.decided if v.outcome == assumptions.Decision.UNDECIDED}


def test_a_band_covers_every_axis_and_does_not_leak_between_solve_scopes():
    g = Graph()
    d = g.dim("hidden", width=1, copies=1, base_size=64)
    o = g.dim("features", width=1, copies=1, base_size=16)
    g.loss(g.linear(g.input("x", d, encoding=DENSE), o, "project", base_uses=1), MSE)
    a = assumptions.Assumptions(steps=1, weight_reads=())
    with provenance.memoized({}):
        assert backward_scale.budgets(g, a)["project"].certified
        # A new LP axis fixes both fans. Even an available query count cannot upgrade a partial band.
        assert not backward_scale.budgets(g, a, solve_axes=frozenset({"extra"}))["project"].certified


def test_a_width_gap_does_not_discharge_a_fixed_fan_ray():
    g = Graph()
    d = g.dim("hidden", width=1, base_size=64)
    x = g.linear(g.input("x", g.dim("source", copies=1), encoding=DENSE), d, "embed")
    x = g.linear(x, d, "first")
    g.loss(g.linear(x, g.dim("features", width=1, base_size=16), "project"), MSE)
    _, emitted = certificate.emit(lambda: derive_for(g, ADAM), ADAM)
    # Plant an unconditional engine decision on the fixed-fan solve. The checker itself must still refuse it.
    e, = [e for e in emitted if "axis copies" in e.text.splitlines()]
    claimed = certificate.decided_line(assumptions.RANDOM_BACKWARD_INDEPENDENCE.name, "plant", ("project",))
    fixed = _check_edit(e, [*e.text.splitlines(), claimed])
    assert fixed.step_blockers["grad", "first"][0] == "decided premise"
    assert assumptions.RANDOM_BACKWARD_INDEPENDENCE.name in fixed.steps["grad", "first"]


def _check_edit(e, lines):
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    report, = certificate.check([replace(e, text="\n".join(lines), bound_digest=bound)])
    return report


@pytest.mark.parametrize("side,why", [
    ("1;16~depth:-1,width:1", "shrinking"),       # impossible shrinking dimension
    ("1;64~width:1", "random backward independence"),      # square
    ("1;16~depth:1,width:1", "random backward independence"),  # another axis closes the gap
    ("2;16~width:1", "missing matrix fan dimensions"),      # omitted extent
    ("1;0~width:1", "random backward independence"),        # unknown base
])
def test_an_engine_decision_does_not_override_the_fan_guard(side, why):
    e = _projection()
    lines = [line.replace("fanRows=1;16~width:1 ", f"fanRows={side} ") if " out=project " in line else line
             for line in e.text.splitlines()]
    assert lines != e.text.splitlines()
    report = _check_edit(e, lines)
    assert why in report.steps["grad", "first"]


@pytest.mark.parametrize("premise", [assumptions.GAUSSIAN_INIT_DRAWS, assumptions.MATRIX_FAN_SIZES,
                                     assumptions.PRODUCT_SCALE_COEFFICIENT], ids=lambda p: p.name)
def test_a_band_without_its_own_premises_is_refused(premise):
    e = _projection()
    lines = [line for line in e.text.splitlines() if not line.startswith(f"stated {certificate.token(premise.name)}")]
    assert lines != e.text.splitlines()
    report = _check_edit(e, lines)
    assert f"tall_backward_scale rests on {premise.name}, not stated" in report.steps["grad", "first"]


def test_a_clamped_factor_cannot_hide_in_a_tall_product():
    """The actual fan-out is 4 n² after the second extent clamps, not 16 n."""
    g = Graph()
    d = g.dim("hidden", width=1, base_size=64)
    x = g.linear(g.input("x", d, encoding=DENSE), d, "first")
    out = (g.dim("up", width=2, base_size=4), g.dim("down", width=-1, base_size=4))
    g.loss(g.linear(x, out, "project", base_uses=1), MSE)
    derivation, emitted = certificate.emit(lambda: derive_for(g, ADAM), ADAM)
    report, = certificate.check(emitted)
    assert "shrinking" in report.steps["grad", "first"], report.steps
    assert assumptions.TRAINED_RANDOM_BACKWARD_INDEPENDENCE in derivation.param_stated["first"]
    assert "fanRows=2;4~width:2;4~width:-1 " in emitted[0].text


@cache
def _mixed():
    g = Graph()
    d = g.dim("hidden", width=1, base_size=64)
    x = g.linear(g.input("x", d, encoding=DENSE), d, "first")
    x = g.linear(x, d, "square")
    g.loss(g.linear(x, g.dim("o", width=1, base_size=16), "project", base_uses=1), MSE)
    _, (e,) = certificate.emit(lambda: derive_for(g, ADAM), ADAM)
    return e


@pytest.mark.parametrize("change", ["present", "removed", "decided"])
def test_a_training_sweep_needs_the_trained_premise_on_the_unbanded_edge(change):
    e = _mixed()
    trained = assumptions.TRAINED_RANDOM_BACKWARD_INDEPENDENCE.name
    lines = e.text.splitlines()
    stated = "stated " + certificate.token(trained)
    assert stated in lines
    if change == "removed":
        lines.remove(stated)
        assert any(l.startswith("assume ") and " gs=training " in l for l in lines)
        conflict = [l + " gs=init" if " out=square " in l else l for l in lines]
        with pytest.raises(core.CoreError, match="gs belongs to the solve"):
            _check_edit(e, conflict)
    if change == "decided":
        lines.append(certificate.decided_line(trained, "plant", ("square",)))
    report = _check_edit(e, lines)
    # Update attainment reads the square edge separately from the step coefficient replay.
    assert (trained in report.reads[Var("mu", "first")][1]) == (change == "present")
    key = "grad", "first"
    if change == "present":
        assert report.steps[key] == "certified"
        read, premises, _ = report.step_reads[key]
        assert {"linear_backward_random", "tall_backward_scale"} <= set(read)
        assert {trained, assumptions.RANDOM_BACKWARD_INDEPENDENCE.name} <= set(premises)
    else:
        assert any("first's own change reads its update as attained" in why for why in report.rejected.values())
        assert trained in report.steps[key] and "square" in report.steps[key]
        assert report.step_blockers[key][0] == ("unstated premise" if change == "removed" else "decided premise")


def test_a_tall_projection_needs_no_unrelated_square_to_state_the_draw_law():
    g = Graph()
    x = g.input("x", g.dim("source", width=1, base_size=128), encoding=DENSE)
    x = g.linear(x, g.dim("hidden", width=1, base_size=64), "first")
    g.loss(g.linear(x, g.dim("o", width=1, base_size=16), "project", base_uses=1), MSE)
    _, (e,) = certificate.emit(lambda: derive_for(g, ADAM), ADAM)
    report, = certificate.check([e])
    assert report.steps["grad", "first"] == "certified", report.steps


def test_transpose_swaps_base_sizes_even_when_both_powers_are_equal():
    g = Graph()
    d = g.dim("hidden", width=1, base_size=64)
    o = g.dim("features", width=1, base_size=16)
    x = g.linear(g.input("x", o, encoding=DENSE), d, "shared")
    x = g.linear(x, d, "first")
    g.loss(g.linear(x, o, "project", shared="shared", parameter_transpose=True), MSE)
    _, (e,) = certificate.emit(lambda: derive_for(g, ADAM), ADAM)
    line, = [l for l in e.text.splitlines() if " out=project " in l]
    assert "fanRows=1;64~width:1 fanCols=1;16~width:1" in line and " transpose=1 " in line
    report, = certificate.check([e])
    key = "grad", "first"
    assert report.steps[key] == "certified", report.steps
    assert "tall_backward_scale" in report.step_reads[key][0]
    edited = [l.replace(" transpose=1 ", " transpose=0 ") if l == line else l for l in e.text.splitlines()]
    assert assumptions.RANDOM_BACKWARD_INDEPENDENCE.name in _check_edit(e, edited).steps[key]
