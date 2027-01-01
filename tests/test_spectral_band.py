"""Backward scale certificates for Gaussian matrix products."""
from dataclasses import replace
from functools import cache
from unittest.mock import patch

import pytest

from tensor_engine import (ADAM, LAMB, Graph, Mono, Sphere, assumptions, backward_scale, certificate, core, derive_for,
                           parameterize, provenance)
from tensor_engine.exponents import Var
from tensor_engine.graph import DENSE
from tensor_engine.objectives import MSE


@cache
def _projection(size=16):
    g = Graph()
    d = g.dim("hidden", width=1, base_size=64)
    source = g.dim("source", width=1, base_size=128)
    x = g.linear(g.input("x", source, encoding=DENSE), d, "first")
    g.loss(g.linear(x, g.dim("features", width=1, base_size=size), "project", base_uses=1), MSE)
    _, (e,) = certificate.emit(lambda: derive_for(g, ADAM), ADAM)
    return e


def test_tall_backward_certifies_the_upstream_gradient():
    """Both uses are tall: no unrelated square use supplies the draw law."""
    e = _projection()
    report, = certificate.check([e], certificate.TRUSTED)
    key = "grad", "first"
    assert report.steps[key] == "certified", report.steps
    read, premises, _ = report.step_reads[key]
    assert "tall_backward_scale" in read and "linear_backward_random" not in read
    assert assumptions.RANDOM_BACKWARD_INDEPENDENCE.name not in premises
    assert {assumptions.GAUSSIAN_INIT_DRAWS.name, assumptions.PRODUCT_SCALE_COEFFICIENT.name} <= set(premises)
    with patch.object(core, "available", lambda: False):
        unavailable, = certificate.check([e], certificate.TRUSTED)
        assert unavailable.steps[key] == certificate.UNAVAILABLE


def test_square_query_decision_still_needs_its_own_proof():
    report, = certificate.check([_projection(size=64)], certificate.TRUSTED)
    assert report.step_blockers["grad", "first"][0] == "decided premise"
    assert assumptions.RANDOM_BACKWARD_INDEPENDENCE.name in report.steps["grad", "first"]


def _wide_projection(**source_axes):
    g = Graph()
    s = g.dim("source", base_size=8, **source_axes)
    d = g.dim("hidden", width=1, base_size=64)
    x = g.linear(g.input("x", s, encoding=DENSE), d, "first")
    g.loss(g.linear(x, g.dim("features", base_size=128), "project"), MSE)
    return g


@cache
def _wide_solves():
    return certificate.emit(lambda: derive_for(_wide_projection(copies=1), ADAM), ADAM)


def test_a_wide_fixed_fan_ray_keeps_independence_on_the_rendered_rule():
    """128 × 64 on copies alone has a kernel even though 128 / (64n) tends to zero on width."""
    ds, es = _wide_solves()
    g = ds.graph
    laws = {assumptions.RANDOM_BACKWARD_INDEPENDENCE.name, assumptions.TRAINED_RANDOM_BACKWARD_INDEPENDENCE.name}
    assert laws <= {p.name for p in parameterize(ds, ADAM)["first"].assumes}
    assert not backward_scale.budgets(g, ds.assumptions)["project"].certified
    assert laws <= {v.name for v in ds.decided if v.outcome == assumptions.Decision.UNDECIDED}
    assert not any(v.name in laws and v.outcome == assumptions.Decision.DERIVED and
                   (not v.at or "project" in v.at) for v in ds.decided)
    reports = {next(l for l in e.text.splitlines() if l.startswith("axis ")): r
               for e, r in zip(es, certificate.check(es, certificate.TRUSTED), strict=True)}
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
    # Reuse the clean control above: shrinking aspect on width, fixed fans on copies.
    _, emitted = _wide_solves()
    # Plant an unconditional engine decision on the fixed-fan solve. The checker itself must still refuse it.
    e, = [e for e in emitted if "axis copies" in e.text.splitlines()]
    claimed = certificate.decided_line(assumptions.RANDOM_BACKWARD_INDEPENDENCE.name, "plant", ("project",))
    fixed = _check_edit(e, [*e.text.splitlines(), claimed])
    assert fixed.step_blockers["grad", "first"][0] == "decided premise"
    assert assumptions.RANDOM_BACKWARD_INDEPENDENCE.name in fixed.steps["grad", "first"]


def _check_edit(e, lines):
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    report, = certificate.check([replace(e, text="\n".join(lines), bound_digest=bound)], certificate.TRUSTED)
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
    report, = certificate.check(emitted, certificate.TRUSTED)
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
        lines = [l for l in lines if l != stated and not l.startswith(stated + " ")]   # and each op's statement
        assert any(l.startswith("assume ") and " gs=training " in l for l in lines)
        conflict = [l + " gs=init" if " out=square " in l else l for l in lines]
        with pytest.raises(core.CoreError, match="gs: a field the core does not read"):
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
    report, = certificate.check([e], certificate.TRUSTED)
    key = "grad", "first"
    assert report.steps[key] == "certified", report.steps
    assert "tall_backward_scale" in report.step_reads[key][0]
    edited = [l.replace(" transpose=1 ", " transpose=0 ") if l == line else l for l in e.text.splitlines()]
    assert assumptions.RANDOM_BACKWARD_INDEPENDENCE.name in _check_edit(e, edited).steps[key]
    # `first` reads `shared`'s rows past a fresh map only while that map is an i.i.d. draw (`Traced.iid`; its single use
    # is `Split.freshMaps_spec`'s)
    first, = [l for l in e.text.splitlines() if " out=first " in l]
    assert " reused=0 " in first
    edited = [l.replace(" reused=0 ", " reused=1 ") if l == first else l for l in e.text.splitlines()]
    assert _check_edit(e, edited).steps[key] != "certified"


def test_a_map_named_by_two_ops_is_no_fresh_map_whatever_its_reuse_flag():
    """`Split.freshMaps` counts the map's op lines: `first` also applied to a second input is read past by no cut, so
    `project` reads `shared`'s rows (`cuts`' split bit), with the traced reuse flags cleared too."""
    g = Graph()
    d = g.dim("hidden", width=1, base_size=64)
    o = g.dim("features", width=1, base_size=16)
    h = g.linear(g.linear(g.input("x", o, encoding=DENSE), d, "shared"), d, "first")
    h = g.add(h, g.linear(g.input("y", d, encoding=DENSE), d, "side", shared="first"), "sum")
    g.loss(g.linear(h, o, "project", shared="shared", parameter_transpose=True), MSE)
    _, (e,) = certificate.emit(lambda: derive_for(g, ADAM), ADAM)
    cleared = [l.replace(" reused=1 ", " reused=0 ") if " pname=first " in l else l for l in e.text.splitlines()]
    assert cleared != e.text.splitlines()
    for text in (e.text, "\n".join(cleared)):
        assert "project 100" in core.ask("cuts\n" + text).splitlines()


@cache
def _tokens():
    """Square or expanding, past the query budget, with a nonlinear local tail."""
    g = Graph()
    d = g.dim("hidden", width=1, base_size=256)
    x = g.linear(g.input("x", d, encoding=DENSE), d, "first")
    x = g.linear(x, d, "middle", base_uses=8192)
    x = g.act(x, "silu", "smooth")
    g.loss(g.linear(x, g.dim("out", width=1, base_size=512), "project", base_uses=8192), MSE)
    derived, (e,) = certificate.emit(lambda: derive_for(g, ADAM), ADAM)
    assert {name for name, rs in derived.op_stated.items() if assumptions.TOKEN_PULLBACK in rs} == {"middle", "project"}
    return g, e


def test_token_band_keeps_the_trained_signal_law():
    g, e = _tokens()
    report, = certificate.check([e], certificate.TRUSTED)
    key = "grad", "first"
    assert report.steps[key] == "certified", report.steps[key]
    claims, rests, _ = report.step_reads[key]
    assert "per_token_step0_backward" in claims and "linear_backward_random" not in claims
    assert {assumptions.PRODUCT_SCALE_COEFFICIENT.name, assumptions.TRAINED_RANDOM_BACKWARD_INDEPENDENCE.name,
            assumptions.TOKEN_PULLBACK.name,
            assumptions.MATRIX_FAN_SIZES.name, assumptions.GAUSSIAN_INIT_DRAWS.name} <= set(rests)
    assert assumptions.RANDOM_BACKWARD_INDEPENDENCE.name not in rests
    init = assumptions.Assumptions(gradient_scale="init", weight_reads=())
    assert not backward_scale.budgets(g, init, solve_axes={"extra"})["middle"].certified
    with patch.object(core, "available", lambda: False):
        assert certificate.check([e], certificate.TRUSTED)[0].steps[key] == certificate.UNAVAILABLE
        assert not backward_scale.budgets(g, init)["middle"].certified


@pytest.mark.parametrize("out,old,new", [
    ("middle", " tokenCount=8192 ", " tokenCount=0 "),
    ("middle", " tokenCount=8192 ", " tokenCount=1" + "0" * 45 + " "),
    ("middle", " tokenPowers=1 ", " tokenPowers=width:30 "),
    ("middle", " tokenPowers=1 ", " tokenPowers=batch:1 "),     # off the ray, the count alone grows: `slopes`
    ("middle", " detached=0 ", " detached=1 "),
    ("middle", " reused=0 ", " reused=1 "),
    ("smooth", "%20p%20", "%20k%20"),
    ("project", " lossLaw=mse ", " lossLaw=callable "),
])
def test_an_unproved_token_band_keeps_the_independence_gate(out, old, new):
    _, e = _tokens()
    edited = [l.replace(old, new, 1) if f" out={out} " in l else l for l in e.text.splitlines()]
    assert edited != e.text.splitlines()
    report = _check_edit(e, edited)
    key = "grad", "first"
    assert report.step_blockers[key] == ("decided premise", True)
    assert report.steps[key].startswith(
        "uncertified: the backward row of middle to first: linear_backward_random rests on "
        "random backward independence, decided by the engine")


def test_an_off_ray_axis_leaves_the_token_band():
    """`Spectral.familyAxes` is the solve's ray: the band is substituted per solve and its bounds hold on every ray of
    the family, so an axis off this ray that the fans do not grow with (a dim of its own here) withdraws nothing."""
    _, e = _tokens()
    report = _check_edit(e, [*e.text.splitlines(), "dim extra extra:1"])
    assert report.steps["grad", "first"] == "certified"
    assert "per_token_step0_backward" in report.step_reads["grad", "first"][0]


def test_without_its_optimizer_witness_the_token_band_is_withdrawn():
    """`Optim.readsWeight`: without its optimizer witness, middle's step is not shown to read its weight only through
    its decay, so the band is withdrawn and the independence gate stays."""
    _, e = _tokens()
    lines = e.text.splitlines()
    edited = [l for l in lines if not l.startswith("xw middle ")]
    assert edited != lines
    assert _check_edit(e, edited).steps["grad", "first"].startswith(
        "uncertified: the backward row of middle to first: linear_backward_random rests on "
        "random backward independence, decided by the engine")


@pytest.mark.parametrize("optimizer", [Sphere(ADAM), LAMB], ids=["sphere", "lamb"])
def test_a_weight_reading_step_gets_no_token_band(optimizer):
    """`Optim.readsWeight` end to end: a retraction onto the sphere or a trust ratio reads the weight, and no step the
    core models binds either, so the band Adam earns here (`test_token_band_keeps_the_trained_signal_law`) is
    withdrawn: the random backward product keeps its own claim."""
    g, _ = _tokens()
    _, (e,) = certificate.emit(lambda: derive_for(g, optimizer), optimizer)
    report, = certificate.check([e], certificate.TRUSTED)
    key = "grad", "first"
    read = str(report.step_reads.get(key)) + report.steps[key]
    assert "per_token_step0_backward" not in read and "linear_backward_random" in read, read


def test_the_token_band_does_not_certify_the_training_read():
    _, e = _tokens()
    name = assumptions.TRAINED_RANDOM_BACKWARD_INDEPENDENCE.name
    lines = e.text.splitlines()
    assert any(l.startswith("assume ") and " gs=training " in l for l in lines)
    law = f"stated {certificate.token(name)}"
    missing = [l for l in lines if not l.startswith(law)]
    for changed in (missing, [*missing, law + " project"],
                    [*lines, certificate.decided_line(name, "plant", ("middle",))]):
        result = _check_edit(e, changed).steps["grad", "first"]
        assert name in result and "middle to first" in result, result
        conflict = [l + " gs=init" if " out=middle " in l or (changed is missing and " out=project " in l)
                    else l for l in changed]
        with pytest.raises(core.CoreError, match="gs: a field the core does not read"):
            _check_edit(e, conflict)


def test_token_band_requires_a_single_source_use():
    """Plant another read in the local suffix. No nominal role or axis changed."""
    _, e = _tokens()
    lines = [l.replace("pname=_", "pname=middle vmap=0 pview=0").replace("law=-", "law=gaussian").replace(
        "store=-", "store=normal") if " out=smooth " in l else l for l in e.text.splitlines()]
    result = _check_edit(e, lines).steps["grad", "first"]
    assert "middle to first" in result and assumptions.RANDOM_BACKWARD_INDEPENDENCE.name in result


def test_a_second_position_is_not_a_feature_inside_a_product_row():
    """Reducing R in [batch, position, R, feature] keeps the first two
    labels but lets the cotangent at one matrix product see other products."""
    g = Graph()
    d = g.dim("hidden", width=1, base_size=256)
    x = g.linear(g.input("x", d, encoding=DENSE), d, "first")
    x.layout = ("batch", Mono(), Mono(), d)
    s = g.linear(x, d, "source", base_uses=8192)
    s.layout = x.layout
    y = g.position_reduce(s, "reduce", axes=(2,), operation="sum")
    y.layout = ("batch", Mono(), d)
    g.loss(y, MSE)
    init = assumptions.Assumptions(gradient_scale="init", weight_reads=())
    assert not backward_scale.budgets(g, init)["source"].certified
    _, (e,) = certificate.emit(lambda: derive_for(g, ADAM), ADAM)
    # Even granting the external stochastic law and claiming the engine
    # discharged independence must not suffice without the local evidence.
    name = assumptions.RANDOM_BACKWARD_INDEPENDENCE.name
    lines = [*e.text.splitlines(), certificate.decided_line(name, "plant", ("source",)),
             "stated product%20scale%20coefficient", "stated step-zero%20token%20pullback source"]
    result = _check_edit(e, lines).steps["grad", "first"]
    assert "source to first" in result and name in result


@pytest.mark.parametrize("premise", [
    assumptions.TOKEN_PULLBACK, assumptions.GAUSSIAN_INIT_DRAWS,
    assumptions.MATRIX_FAN_SIZES, assumptions.PRODUCT_SCALE_COEFFICIENT,
], ids=lambda p: p.name)
def test_a_token_read_charges_its_external_laws(premise):
    _, e = _tokens()
    lines = [l for l in e.text.splitlines() if not l.startswith(f"stated {certificate.token(premise.name)}")]
    assert lines != e.text.splitlines()
    result = _check_edit(e, lines).steps["grad", "first"]
    assert f"per_token_step0_backward rests on {premise.name}, not stated" in result
