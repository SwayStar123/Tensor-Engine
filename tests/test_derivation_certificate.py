"""The derivation certificate boundary: capture, emission, verdicts and what-ifs against the engine."""
from __future__ import annotations

import re
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from urllib.parse import quote, unquote

import pytest

from tensor_engine import (ADAM, MUON, Graph, Mono, assumptions, certificate, claims, core, derive_for, measurable,
                           param_geometry, parameterize, provenance, rules, solve)
from tensor_engine.assumptions import (ATTAINED_GROWN_ACTION_ON_A_NEW_VECTOR, Assumptions, Decided, Decision, Structure,
                                      attained_divisors)
from tensor_engine.calculus import SGD, SHAMPOO
from tensor_engine.claims import rests
from tensor_engine.claims import solver_certificates as sc
from tensor_engine.exponents import Var
from tensor_engine.frontend import ParameterMap
from tensor_engine.primitives.position_reduce import INDEPENDENT_POSITIONS
from tensor_engine.graph import DENSE, ONE_HOT, POSITION_INDEX, Count, Reduction
from tensor_engine.objectives import CROSS_ENTROPY, MSE
from tensor_engine.model_zoo import models as M
from tests.cached import cache
from tests.derivation_grid import GRAPHS
from tests.lean_runner import requires_lean
from tests.plants import certificate as plants
from tools.derivation_certificate import ZOO

CREDIT = ("credit propagation_split", True)
ACCEPTED_CREDIT = frozenset({CREDIT[0]})  # what-if: the rows read propagation_split, credited only under its unstated canonical built part
needs_core = pytest.mark.skipif(not core.available(), reason="the verified core is not built (tools/build_core.py)")


@cache
def _grid(name: str, optimizer) -> certificate.Emitted:
    """A grid graph's one certificate, emitted once per process."""
    _, (emitted,) = certificate.emit(lambda: derive_for(GRAPHS[name](), optimizer))
    return emitted


@cache
def _emit_zoo(model: str) -> tuple:
    """A zoo model's derivation, the solves `certificate.emit` captured and their certificates, emitted once."""
    lexes, capture = [], sc.capture

    def spy(run, **keywords):
        lexes.extend(capture(run, **keywords))
        return lexes

    with mock.patch.object(sc, "capture", spy):
        derivation, emitted = certificate.emit(lambda: derive_for(getattr(M, model)(), ADAM))
    return derivation, lexes, emitted


@cache
def _attention_block(own_values: bool = False, over: bool = False) -> tuple:
    """attention_block's derivation and certificates (``own_values``: values of their own over a fixed sequence;
    ``over``: by `plants.over_claimed`)."""
    if not own_values and not over:
        derivation, _, emitted = _emit_zoo("attention_block")
        return derivation, emitted
    emit = plants.over_claimed if over else certificate.emit
    keywords = dict(own_values=True, seq=Mono()) if own_values else {}
    return emit(lambda: derive_for(M.attention_block(**keywords), ADAM))


@cache
def _emitted(optimizer=ADAM):
    derivation, (emitted,) = certificate.emit(lambda: derive_for(M.mlp(), optimizer))
    return derivation, emitted


@needs_core
def test_clean_certifies_the_derivations_exponents():
    derivation, emitted = _emitted()
    report, = certificate.check([emitted], accept=certificate.DECIDED)
    certified = [v for v, verdict in report.verdicts.items() if verdict == "certified"]
    assert certified, report.verdicts
    point = [line for line in emitted.text.split("\n") if line.startswith("point ")][0].split()[1:]
    for v in certified:
        assert getattr(derivation.scales[v.owner], v.kind).get("width") == Fraction(point[emitted.variables.index(v)])
    strict, = certificate.check([emitted])
    assert all(verdict == "certified" for verdict in strict.verdicts.values()), strict.verdicts


@cache
def _transformer_raw() -> list:
    """The transformer's certificate as emitted before `redual`."""
    with mock.patch.object(certificate, "redual", lambda emitted: emitted):
        return certificate.emit(lambda: derive_for(M.transformer(), ADAM), ADAM)[1]


@cache
def _transformer() -> certificate.Emitted:
    return certificate.redual(_transformer_raw())[0]


@needs_core
def test_a_transformer_certifies_strictly_with_a_norms_exact_minimum_and_a_trained_witness():
    """The norm's saturated change is an exact minimum `M` (no replay term holds it: the masked LP never reads it) and
    its scores read the softmax below the gain at init, witnessed by `W_q`'s attained update (`Cert.changeWitness`).
    Its second block's queries read a lookup-led average whose lookup reaches the sum's replayed scale (`ledFault`), so
    their gradient certifies."""
    e = _transformer()
    strict, = certificate.check([e])
    assert all(verdict == "certified" for verdict in strict.verdicts.values()), strict.verdicts
    assert strict.steps["grad", "W_q1"] == "certified"
    # Plant: `W_q`'s draw marked not sign-symmetric attains no witness, so the member premise it stood in for is needed.
    member = assumptions.nondegenerate_read("scores0", "probs0", 0, "input").name
    planted = replace(e, text="\n".join(line.replace(" draw=1 ", " draw=0 ") if " out=W_q0 " in line else line
                                        for line in e.text.splitlines()))
    assert planted.text != e.text
    refused = _members(planted, frozenset(), drop=(member,))
    assert not refused.reads and all(f"needs {member}," in w for w in refused.verdicts.values()), refused.verdicts

    # Plant: the scores' contraction marked zero (its term replaced by `zero=1`, as `_members` marks op 0; init
    # coherence, which the core decides from the term, accepted) has no exact init form and attains no change, so the
    # member premise it stood in for is needed: every verdict the member changes then names it.
    planted = replace(e, text="\n".join(re.sub(r"prog=\S+", "zero=1", line) if line.startswith("op 5 ") else line
                                        for line in e.text.splitlines()))
    kept, refused = (_members(planted, frozenset({"init coherence"}), drop=drop) for drop in ((), (member,)))
    changed = [v for v, w in refused.verdicts.items() if w != kept.verdicts[v]]
    assert not refused.reads and changed, refused.verdicts
    assert all(f"needs {member}," in refused.verdicts[v] for v in changed), refused.verdicts


@needs_core
@pytest.mark.parametrize("graph, premise", [("mlp2_relu", "tested-use noncancellation"),
                                            ("mlp2_relu", "declared P_eff")])
def test_a_rule_premise_binds_the_coefficients_it_reads(graph, premise):
    """A premise a rule states (`rulelang.Under`, `OnTestedInput`, Lean's `.under` / `.testedUse`) is the checker's
    to require: the coefficients its reading reaches are refused without it."""
    _, (e,) = certificate.emit(lambda: derive_for(GRAPHS[graph](), ADAM))
    assert set(_members(e, certificate.DECIDED).verdicts.values()) == {"certified"}
    refused = _members(e, certificate.DECIDED, drop=(premise,))
    assert any(f"rests on {premise}, not stated" in w for w in refused.verdicts.values()), refused.verdicts
    # Plant: stated for every parameter but one, that one's readings are refused
    token = premise.replace(" ", "%20")
    scoped = [line for line in e.text.splitlines() if line.startswith(f"stated {token} ")]
    assert scoped, "the premise is stated per parameter"
    planted = replace(e, text="\n".join(line for line in e.text.splitlines() if line != scoped[0]))
    refused = _members(planted, certificate.DECIDED)
    assert any(f"rests on {premise}, not stated" in w for w in refused.verdicts.values()), refused.verdicts


@needs_core
def test_nothing_reads_an_exact_minimum_and_a_relabelled_variable_certifies_nothing():
    """`free`: the core refuses a call field naming an `M` variable (call lines are outside the digest) and a listed row
    reading one; a capped variable relabelled `M` (digest recomputed) loses its bound and rows, so it certifies nothing."""
    e = _transformer()
    lines = e.text.split("\n")
    minimum = next(line.split()[1] for line in lines if line.startswith("var ") and line.split()[2] == "M")
    call = next(i for i, line in enumerate(lines) if line.startswith("call ") and " sigma=$" in line)
    lines[call] = re.sub(r" sigma=\$\d+", f" sigma=${minimum}", lines[call], count=1)
    forged, = certificate.check([replace(e, text="\n".join(lines))])
    assert "certified" not in forged.verdicts.values()
    assert any("reads an exact minimum" in v for v in forged.verdicts.values()), forged.verdicts
    lines = e.text.split("\n")
    var = next(i for i, line in enumerate(lines) if line.startswith("var ") and line.split()[2].startswith("Dshared"))
    lines[var] = lines[var].replace(" Dshared ", " M ", 1)
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    relabelled, = certificate.check([replace(e, text="\n".join(lines), bound_digest=bound)])
    assert "certified" not in relabelled.verdicts.values(), relabelled.verdicts


@needs_core
def test_an_op_line_cannot_set_the_gradient_scale():
    """An op's fields precede the assumptions, so its `gs` would hold the other-scale replay at the first reading."""
    _, _, (e,) = _emit_zoo("transformer")
    forged = "\n".join(line + " gs=training" if line.startswith("op 0 ") else line for line in e.text.split("\n"))
    bound = certificate.digest([line for line in forged.split("\n") if line.startswith(certificate.BOUND)])
    assert forged != e.text
    with pytest.raises(core.CoreError, match="gs belongs to the solve, not an op"):
        certificate.check([replace(e, text=forged, bound_digest=bound)])


@needs_core
def test_the_loss_input_scale_is_bounded_over_the_whole_feasible_set_by_its_chain_of_draws():
    """`ub`: the loss input's init scale, a sum of the draws' exponents along its chain, is at most its value at x* at
    every point of the feasible set, certified at the derivation's own exponents with no non-laziness premise (the
    first layer's non-laziness row is covered)."""
    derivation, emitted = _emitted()
    (line,) = [line for line in emitted.text.split("\n") if line.startswith("ub ")]
    chain = [emitted.variables[i] for i in certificate.entries(line.split()[1])]
    assert {(v.kind, v.owner) for v in chain} == {("sigma", w) for w in ("W_in", "W_h1", "W_out")}
    (bound,) = certificate.check([emitted])[0].bounds
    assert bound.verdict == "certified"
    assert bound.value == sum(getattr(derivation.scales[v.owner], v.kind).get("width") for v in chain)
    assert "non-lazy tensor at W_in" not in bound.premises


@needs_core
def test_a_loss_input_with_a_drawn_bias_has_no_bound():
    """Its init scale is not the chain of its draws': no `ub` line, so a read of one has nothing to rest on."""
    emitted = _grid("mlp2_unitbias", SGD)
    assert "\nub " not in emitted.text
    report, = certificate.check([emitted])
    assert report.bounds == ()


def test_pretraining_and_lowered_stream_changes_are_not_given(monkeypatch):
    from tests.test_pretrained_pins import stack

    # Keep the stream objectives even when op order alone would give the same rules.
    monkeypatch.setattr(solve, "_same_scales", lambda a, b: False)
    monkeypatch.setattr(certificate, "redual", lambda emitted: emitted)     # only pin / given lines are read
    _, emitted = certificate.emit(lambda: derive_for(stack(pin=True), ADAM))
    depth = next(e for e in emitted if "axis depth" in e.text.splitlines())
    pins = {depth.variables[int(line.split()[1])] for line in depth.text.splitlines() if line.startswith("pin ")}
    assert {Var("sigma", "embed"), Var("alpha", "res"), Var("Sprop", "stream")} <= pins
    assert not any(line.startswith("given ") for line in depth.text.splitlines())


def test_independent_and_mapped_inits_are_given_at_zero():
    graph = M.mlp()
    graph.ops[0].attrs["parameter_map"] = ParameterMap(1.0, 1.0, lambda v: v + 1, value_changing=True)
    index = {Var("sigma", "W_in"): 0, Var("sigma", "W_h1"): 1}
    d = SimpleNamespace(graph=graph, derived_with=(("depth",), {}))
    assert certificate._given(d, "width", index) == ["given 0 0"]
    assert certificate._given(d, "depth", index) == ["given 0 0", "given 1 0"]


def test_free_multiplier_is_given_only_off_axis():
    d = SimpleNamespace(graph=M.attention_block(), derived_with=((), {}))
    index = {Var("alpha", "scores"): 0}
    assert certificate._given(d, "seq", index) == ["given 0 0"]
    assert certificate._given(d, "width", index) == []


def _given_inits(optimizer=ADAM):
    graph = Graph()
    n = graph.dim("n", width=1, depth=1)
    x = graph.linear(graph.input("tokens", graph.dim("vocab", width=1)), n, "embed")
    h = graph.linear(x, n, "hidden")
    graph.loss(graph.linear(h, graph.dim("out"), "head"))
    initial = {name: p.sigma for name, p in derive_for(graph, optimizer).params.items()}
    return initial, certificate.emit(lambda: derive_for(graph, optimizer, init=initial))[1]


@needs_core
@pytest.mark.parametrize("optimizer, pinned", [(SGD, {"embed": (), "hidden": ("embed",), "head": ("hidden",)}),
                                               (ADAM, dict.fromkeys(("embed", "hidden", "head"), ()))],
                         ids=["sgd", "adam"])
def test_ray_step_pins_follow_the_update_action(optimizer, pinned):
    """SGD's aligned update action reads its layer's input (`UPDATE_INPUT_ALIGNMENT`), so each ray step holds its
    input's init, justified as their product; Adam's proofs read its attained grown action
    (`ATTAINED_GROWN_ACTION_ON_A_NEW_VECTOR`), no input scale, and hold none."""
    initial, emitted = _given_inits(optimizer)
    depth, width, ray = certificate.check(emitted, certificate.DECIDED)
    inputs = {Var("sigma", name): "given" for name in initial}
    assert depth.justified == width.justified == inputs
    assert ray.justified == dict.fromkeys(inputs, "product")
    assert set(ray.verdicts.values()) == {"certified"} and set(ray.reads) == {Var("mu", name) for name in initial}
    assert ray.pins == {Var("mu", name): tuple(Var("sigma", p) for p in held) for name, held in pinned.items()}
    for report in (depth, width):  # a step resting on a given init echoes it with its value; a product is derived
        assert report.given == {step: tuple((p, initial[p.owner].get("width")) for p in held) for step, held in ray.pins.items()}
    assert set(ray.given.values()) == {()}
    aligned = optimizer is SGD
    for step, (_, premises) in ray.reads.items():
        assert (assumptions.UPDATE_INPUT_ALIGNMENT.name in premises) == aligned, premises
        assert (ATTAINED_GROWN_ACTION_ON_A_NEW_VECTOR.name in premises) != aligned, premises


def _edited(emitted, edit) -> certificate.Emitted:
    lines = edit(emitted.text.split("\n"))
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    return certificate.Emitted("\n".join(lines), emitted.variables, bound, emitted.solution)


def _given_at(value: int):
    """The `given` pin of variable 13 and the point's entry there set to ``value`` (a hole in a row, off zero)."""
    def edit(lines):
        point = lambda line: "point " + " ".join(str(value) if i == 13 else q for i, q in enumerate(line.split()[1:]))
        return [f"given 13 {value}" if line == "given 13 0" else point(line) if line.startswith("point ") else line
                for line in lines]
    return edit


@needs_core
@pytest.mark.parametrize("value, justified", [(0, True), (5, False)])
def test_a_given_pin_is_justified_only_at_a_point_meeting_the_rows(value, justified):
    """`Cert.justify`: the given point must be feasible; moved off its rows, the pin and everything resting on it is refused."""
    _, (_, width, _) = _given_inits()
    report, = certificate.check([_edited(width, _given_at(value))], certificate.DECIDED)
    assert (Var("sigma", "embed") in report.justified) == justified, report.verdicts
    assert (not any(v.startswith("uncertified") for v in report.verdicts.values())) == justified, report.verdicts


@needs_core
@pytest.mark.parametrize("extra, why", [("pin 13", "13 is pinned more than once"), ("pin 10", "10 is also a step's target")])
def test_a_pin_listed_twice_or_also_a_step_target_is_refused(extra, why):
    """`Cert.pinFault`, read from the core's own report (the report parser rejects a doubled verdict)."""
    _, (_, width, _) = _given_inits()
    reply = core.ask("cert\n" + _edited(width, lambda lines: lines + [extra]).text)
    assert f"pin {why.split()[0]} uncertified: {quote('pinned: ' + why, safe='')}" in reply.split("\n"), reply
@needs_core
def test_the_report_echoes_the_premises_and_what_each_certified_exponent_read():
    derivation, emitted = _emitted()
    report, = certificate.check([emitted], accept=certificate.DECIDED)
    stated = {s.name for s in derivation.stated} | {s.name for ss in derivation.param_stated.values() for s in ss}
    assert set(report.stated) == stated
    assert report.assume.startswith("ua=") and " aas=" in report.assume
    assert report.accepted == certificate.DECIDED
    assert report.reads.keys() == report.fragment.keys() == {v for v, verdict in report.verdicts.items()
                                                              if verdict == "certified"}
    for claims, premises in report.reads.values():
        assert claims and set(premises) <= stated


@needs_core
def test_a_step_reading_an_attained_change_reports_the_premises_that_attain_it():
    """The decay-gate mlp's steps read its gate's attained change (row 46, and the recipe rows rebuilt for every step):
    each rests on `plants.GATE` (the reading row's premise, no claim's) and says so."""
    report, = certificate.check([plants._gate_emitted()])
    assert all(verdict == "certified" for verdict in report.verdicts.values()), report.verdicts
    assert all(plants.GATE in premises for _, premises in report.reads.values()), report.reads
    assert all(premise != plants.GATE for _, premise in rests.pairs())


def test_an_ops_own_premise_is_stated_for_that_op_only():
    """E2: a premise an op's hooks state is emitted per stating op, never for the whole derivation, unless it is a
    premise on the whole model (`Stated.whole`), emitted for the whole derivation only; one only a parameter's set
    holds is emitted for that parameter's uses."""
    derivation, emitted = _emitted()
    lines = [line.split()[1:] for line in emitted.text.split("\n") if line.startswith("stated ")]
    scoped = {}
    for name, *out in lines:
        scoped.setdefault(name, set()).update(out or [None])
    facts = measurable.analyse(derivation.graph)
    own = {}
    for op in derivation.graph.ops:
        for s in measurable.stated(op, facts, derivation.assumptions):
            outs = {None} if s.whole else {certificate.token(op.output.name)}
            own.setdefault(certificate.token(s.name), set()).update(outs)
    assert own
    law = certificate.token(assumptions.GAUSSIAN_INIT_DRAWS.name)
    assert scoped.get(law) == ({None} if core.available() else None)
    for name, outs in own.items():
        assert scoped[name] == outs, name
    global_names = {certificate.token(s.name) for s in derivation.stated}
    for param, held in derivation.param_stated.items():
        uses = {certificate.token(op.output.name) for op in derivation.graph.ops
                if op.param is not None and op.param.name == param}
        for s in held:
            if (name := certificate.token(s.name)) not in global_names and name not in own:
                assert uses <= scoped[name] and None not in scoped[name], name


def test_a_premise_refuted_at_its_op_is_not_stated_there():
    """`Derivation.refuted_premises`: an op's own premise refuted at that op gets no `stated` line for it; its other
    stating ops keep theirs."""
    derivation, _ = _emitted()
    line = f"stated {certificate.token(plants.FORWARD)} W_h1"
    assert line in certificate._premise_lines(derivation)
    lines = certificate._premise_lines(replace(derivation, refuted_premises=frozenset({("W_h1", plants.FORWARD)})))
    assert line not in lines and f"stated {certificate.token(plants.FORWARD)} W_out" in lines


def test_only_an_undecided_record_leaves_its_stated_premise_undecided():
    """`Decision.UNDECIDED` (the engine could not decide: the premise stays stated) emits no decided line; a failed
    record (refuted) emits one, which the core reads over the statement."""
    d = SimpleNamespace(decided=(Decided("p", Decision.UNDECIDED, "no certificate"), Decided("q", Decision.FAILED, "x"),
                                 Decided("r", Decision.DERIVED, "y")), lazy=lambda: ())
    assert [name for name, *_ in certificate._decisions(d, {})] == ["q", "r"]


@needs_core
def test_a_decision_withdraws_its_premises_statement_only_at_the_ops_it_names():
    """A `decided` line naming ops (`Decided.at`) withdraws the statement of `change terms not anticorrelated`, which
    mlp's ops past its first layer read (`Cert.premised`; `h1` for `b_h1`'s absent change, `Divisor.droppedChange`), at
    those ops alone: off them the verdicts are the clean ones; on one of them none certifies; naming no op or every op,
    they are those of the premise left unstated."""
    _, e = _emitted()
    statement = "stated " + certificate.token(_NONCANCELLING)

    def report(lines: list[str]):
        bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
        checked, = certificate.check([replace(e, text="\n".join(lines), bound_digest=bound)], certificate.DECIDED)
        return checked.verdicts

    def decided(at: tuple[str, ...]):
        items = (Decided(_NONCANCELLING, Decision.DERIVED, "`y`", at=at),)
        return report(e.text.split("\n") + [certificate.decided_line(*item) for item in
                                            certificate._decisions(SimpleNamespace(decided=items, lazy=lambda: ()), {})])

    clean = report(e.text.split("\n"))
    unstated = report([line for line in e.text.split("\n") if line != statement])
    assert statement in e.text.split("\n") and clean != unstated
    assert decided(("h0",)) == decided(("W_in", "b_in", "h0")) == clean
    assert decided(()) == decided(tuple(o.output.name for o in _emitted()[0].graph.ops)) == unstated
    for at in (("W_h1",), ("h0", "W_out")):
        verdicts = decided(at)
        assert verdicts.keys() == clean.keys() and "certified" not in verdicts.values(), at


@cache
def _lookup_steps():
    return certificate.emit(lambda: derive_for(M.lookup_mlp(), ADAM), ADAM)


@needs_core
def test_gradient_only_step_certifies_when_the_read_fan_is_smaller_than_storage():
    """A fixed number of columns read from a growing table: Adam moves each by lr and damps at its own gradient."""
    d, (e,) = _lookup_steps()
    r = d.params["embed"]
    assert r.geometry.read_fan_in == Mono() and r.param.fan_in == Mono.of(width=1)
    report, = certificate.check([e])
    with mock.patch.object(core, "available", lambda: False):
        absent, = certificate.check([e])
    rule = parameterize(d, ADAM)["embed"]
    for coefficient, value in (("lr", rule.lr), ("eps", rule.eps), ("wd", rule.weight_decay)):
        key = coefficient, "embed"
        assert e.steps[key] == value.get("width")
        assert absent.steps[key] == certificate.UNAVAILABLE
        assert report.steps[key] == "certified", report.steps[key]


def test_an_engine_decision_names_the_ops_it_discharged_and_none_stating_its_premise():
    """lookup_mlp's forward independence, discharged per use (`measurable.decided`): its `decided` line names exactly
    those uses, none of which keeps a `stated` line of it."""
    derivation, (e,) = _lookup_steps()
    facts = measurable.analyse(derivation.graph)
    lines = e.text.split("\n")
    scoped = [line.split() for line in lines if line.startswith("decided ") and len(line.split()) == 4]
    assert scoped
    for _, name, _, ops in scoped:
        premise = certificate.untoken(name)
        at = {certificate.untoken(op) for op in ops.split(",")}
        assert at == {op.output.name for op in derivation.graph.ops
                      if any(item.name == premise for item in measurable.decided(op, facts, derivation.assumptions))}
        assert not any(f"stated {name} {certificate.token(op)}" in lines for op in at), premise


@needs_core
def test_accepting_a_blockers_family_moves_it_on_and_no_what_if_accepts_a_refutation():
    """`cert-whatif`: accepting the family of an exponent's strict blocker gives it another blocker or
    certifies it; the core refuses a what-if naming a refuted row's family (`Cert.refusedFamilies`). Mlp with a row its
    step weighs left unjustified (`plants._unemitted`)."""
    emitted = plants._unemitted()
    strict, = certificate.check([emitted])
    assert strict.blockers
    for v, (family, open_) in strict.blockers.items():
        if open_:
            moved, = certificate.check([emitted], frozenset({family}))
            assert moved.verdicts[v] == "certified" or moved.blockers[v][0] != family, (v, family)
    with pytest.raises(core.CoreError, match="no what-if accepts family 'recipe row'"):
        certificate.check([emitted], frozenset({"recipe row"}))


@needs_core
def test_a_strict_step_reading_no_decided_fact_certifies():
    """`plants._strict_clean`: `mu[b_h1]`'s step weighing only its change bound's rule term and recipe bound reads no
    decided fact; with the recipe's rows rebuilt from facts the core decides, it certifies."""
    report = plants._strict_clean()
    assert not report.accepted
    assert report.verdicts[_emitted()[1].variables[plants._index(plants.CLEAN)]] == "certified"


def test_rows_of_the_derivation_left_out_move_an_exponent():
    """Without `plants.missing()` the rest's lex maximum puts `sigma[W_out]` at -1/2; the derivation's is -1."""
    derivation, _ = _emitted()
    emitted = plants._without_rows(plants.missing())
    v = next(v for v in emitted.variables if str(v) == "sigma[W_out]")
    assert getattr(derivation.scales[v.owner], v.kind).get("width") == -1
    assert emitted.solution[emitted.variables.index(v)] == Fraction(-1, 2)


@needs_core
def test_a_certificate_missing_rows_of_the_derivation_is_not_certified():
    """`plants.missing()` left out under the same bound lines, the premises the rest of its rows rest on stated
    (what-if): the core rebuilds the recipe's rows, so none is certified and `sigma[W_out]` names the row x* violates;
    with every row `plants.CLEAN` is certified."""
    missing, complete = plants._missing(plants.missing()), plants._missing(set())
    assert "certified" not in missing.verdicts.values()
    w_out = next(v for v in missing.verdicts if str(v) == "sigma[W_out]")
    assert missing.verdicts[w_out].startswith("uncertified: x* violates a row the recipe imposes (a term of call ")
    assert complete.verdicts[next(v for v in complete.verdicts if str(v) == plants.CLEAN)] == "certified"


def test_emission_leaves_the_exponents_unchanged():
    assert _emit_zoo("transformer")[0].scales == derive_for(M.transformer(), ADAM).scales


@needs_core
def test_the_emitted_norm_rows_replay():
    """The solver's frozen norm rows have ordinary rule and bound justifications in the certificate; they replay but for
    the lower ones resting on a norm passthrough its table leaves unattained or does not classify (open)."""
    lex = sc.capture(lambda: derive_for(M.attention_block(), ADAM))[0]
    frozen = {i for i, (_, why) in enumerate(lex.rows) if isinstance(why, solve.Frozen)}
    emitted = plants._attention()
    whys = [line.split()[1] for line in emitted.text.splitlines() if line.startswith("why ")]
    assert {whys[i] for i in frozen} == {"rule", "bound"}
    rejected = certificate.check([emitted])[0].rejected
    assert frozen - set(rejected) and all(
        re.fullmatch(r"call \d+: passthrough \S+'s reading is not shown attained", rejected[i])
        for i in frozen & set(rejected))


def _members(e, accept, *, zero=False, drop=(), add=(), failed=()):
    """Bind the example's other forward premises so only the chosen member varies."""
    from tensor_engine.rulecheck_fields import token

    dropped = {token(n) for n in drop}      # stated for the whole derivation or for one op
    lines = [re.sub(r"prog=\S+", "zero=1", line) if zero and line.startswith("op 0 ") else line
             for line in e.text.splitlines()
             if not line.startswith("decided ") and not (line.startswith("stated ") and line.split()[1] in dropped)]
    for name in (*add, "random forward independence", "unbuilt change independence", "vanishing Z-dot"):
        line = f"stated {token(name)}"
        if line not in lines:
            lines.append(line)
    lines += [f"decided {token(n)} failed" for n in failed]
    return plants._checked(lines, accept, rebound=True, of=lambda: e)


@needs_core
def test_a_regime_needs_its_own_premise_only_without_an_attained_forward_witness():
    graph = Graph()
    d, w = graph.dim("d"), graph.dim("w", width=1)
    a = graph.linear(graph.input("x", d), w, "a")
    t = graph.softmax(a, "n", keys=Mono(), queries=Mono())
    graph.loss(graph.linear(t, d, "b"))
    _, (e,) = certificate.emit(lambda: derive_for(graph, ADAM, Assumptions(desiderata=("nondegenerate",))))
    member = assumptions.nondegenerate_read("a", "n", 0, "input").name
    accept = frozenset({"init coherence"})
    known = _members(e, accept, drop=(member,))
    assert known.reads and all(member not in ps for _, ps in known.reads.values())
    # Neither a divisor premise nor another role witnesses this read.
    other = (attained_divisors("a").name, assumptions.nondegenerate_read("a", "n", 0, "other").name)
    missing = _members(e, accept, zero=True, drop=(member,), add=other)
    assert not missing.reads and any(f"needs {member}," in w for w in missing.verdicts.values())
    stated = _members(e, accept, zero=True, add=(*other, member))
    assert stated.reads and all(member in ps and other[1] not in ps for _, ps in stated.reads.values())
    assert not _members(e, accept, zero=True, add=(*other, member), failed=(member,)).reads


@needs_core
@pytest.mark.parametrize("crop", [True, False])
def test_exact_inputs_need_their_direct_route_or_sum_premises(crop):
    g = Graph()
    d, w = g.dim("d", base_size=4), g.dim("w", width=1)
    a = g.linear(g.input("x", d, encoding="dense"), w, "a")
    z = g.spatial_transform(a, "z", ("pad", (-1, 0), 0)) if crop else g.position_reduce(a, "z", keepdim=True)
    g.loss(g.linear(g.softmax(z, "n", keys=Mono(), queries=Mono()), d, "b"))
    _, (e,) = certificate.emit(lambda: derive_for(g, ADAM, Assumptions(desiderata=("nondegenerate",))))
    member = assumptions.nondegenerate_read("z", "n", 0, "input").name
    accept = certificate.DECIDED
    missing = _members(e, accept, drop=(member, INDEPENDENT_POSITIONS.name))
    assert not missing.reads and any(f"needs {member}," in w for w in missing.verdicts.values())
    report = _members(e, accept, add=(member,))
    required = {member} if crop else {INDEPENDENT_POSITIONS.name, "unbuilt change independence"}
    assert report.reads and all(required <= set(ps) and (member in ps) == crop for _, ps in report.reads.values())
    if crop:
        # the engine states n's member (its change's roles are unattained): unstated, the crop leaves the norm none
        lazy = _members(plants._norm(True), accept, drop=(assumptions.non_lazy_tensor("n").name,))
        assert not lazy.reads and any("needs non-lazy tensor at n," in w for w in lazy.verdicts.values())


@needs_core
def test_an_entirely_dropped_non_lazy_change_needs_a_permit():
    """The lower replay of SiLU drops the sole change, not the total-change obligation."""
    from tensor_engine.rulecheck_fields import token

    g = Graph()
    n = g.dim("n", width=1)
    x = g.linear(g.input("x", g.dim("in")), n, "map")
    a = g.add(g.scale(x, Mono.of(depth=-1), "scaled"), g.input("y", n, encoding="dense"), "add")
    g.loss(g.linear(g.act(a, "silu", "act"), g.dim("out"), "out"))
    d, es = certificate.emit(lambda: derive_for(g, ADAM, Assumptions(desiderata=("non_lazy",))))
    member, target = assumptions.non_lazy_tensor("act").name, Var("mu", "map")
    assert d.desiderata_at({"width": 1})[member] == "open"
    assert d.desiderata_at({"depth": 1})[member] == "failed"
    i, = (k for k, e in enumerate(es) if "axis width" in e.text.splitlines())
    line = f"stated {token(member)} on {token('width:1')}"
    assert all(line in e.text.splitlines() for e in es)
    changed = [certificate.rebound(e, e.text.replace(line, f"stated {token(member)} on -").splitlines()) for e in es]
    licensed, withheld = (certificate.check(chain)[i] for chain in (es, changed))
    assert licensed.verdicts[target] == "certified" and "act" not in licensed.covered
    assert (member in licensed.reads[target][1], target not in withheld.values) == (True, True)
    assert member in withheld.verdicts[target]


@needs_core
def test_an_inherited_only_norm_needs_its_non_lazy_member():
    _, es = certificate.emit(lambda: derive_for(M.prenorm_mlp_stack(), ADAM, Assumptions(desiderata=("non_lazy",))))
    member = assumptions.non_lazy_tensor("ln").name
    accept = certificate.DECIDED | {"decided premise"}
    # The residual claims' premises, stated so that only the member varies.
    residual = tuple(sorted({p for c, p in rests.pairs() if c in ("residual_forward", "residual_depth_bound")}))
    assert member not in residual
    known = _members(es[0], accept, add=residual)
    assert known.reads and all(member in ps for _, ps in known.reads.values())
    # The same projection protocol applies to a non-lazy member: a disjoint
    # refutation preserves the need to report it; an applicable one is not waivable.
    axis = next(line.split()[1] for line in es[0].text.splitlines() if line.startswith("axis "))
    here, other = certificate.token(axis + ":1"), certificate.token("|" + axis + ":1")
    key = certificate.token(member)

    def scoped(permit, failure):
        text = es[0].text.replace(f"stated {key}\n", f"stated {key} on {permit}\n")
        lines = [*text.splitlines(), *(f"stated {certificate.token(p)}" for p in residual),
                 f"decided {key} {certificate.token('failed:' + failure)}"]
        return plants._checked(lines, accept, rebound=True, of=lambda: es[0])

    on = scoped(here, other)
    assert on.reads and all(member in ps for _, ps in on.reads.values())
    off = scoped(other, here)
    assert not off.reads and any(f"{member} failed" in w for w in off.verdicts.values())
    missing = _members(es[0], accept, drop=(member,), add=residual)
    assert not missing.reads and any("inherited change only" in w and member in w for w in missing.verdicts.values())


@needs_core
def test_a_covered_ops_non_lazy_row_needs_no_member_premise():
    """W_in (x is an input of exact scale 1) is covered: a listed non-lazy row is justified, none is refused for its
    member, and no read carries it, whether or not the derivation states it (the uncovered `ln` above needs it)."""
    _, e = _emitted()
    member = assumptions.non_lazy_tensor("W_in").name
    for drop in ((), (member,)):
        report = _members(e, certificate.DECIDED, drop=drop)
        assert set(report.verdicts.values()) == {"certified"}
        whys = [line for line in e.text.splitlines() if line.startswith("why ")]
        listed = [i for i, why in enumerate(whys) if why == "why desideratum non_lazy"]
        assert set(listed) - set(report.rejected) and not any(member in why for why in report.rejected.values())
        assert not any(member in premises for _, premises in report.reads.values())


@needs_core
@pytest.mark.parametrize("kind", ["sink", "delta"])
def test_regime_witnesses_distinguish_operands_with_the_same_name(kind):
    g = Graph()
    d, w = g.dim("d"), g.dim("w", width=1)
    if kind == "sink":
        a = g.act(g.input("inp", w), "identity", "a")
        y = g.sink_softmax(a, "p", sink="a", keys=Mono(), queries=Mono())
    else:
        a = g.linear(g.input("x", d), w, "a")
        y = g.delta_rule(g.input("q", w), a, g.input("v", w), a, None, "o", memory=Mono())
    g.loss(g.bias(g.linear(y, d, "b"), "out"), MSE)
    derivation, (e,) = certificate.emit(lambda: derive_for(g, ADAM, Assumptions(desiderata=("nondegenerate",))))
    r, s = derivation.reads
    assert r.tensor == s.tensor and r.input_index != s.input_index
    names = {assumptions.nondegenerate_read(t.tensor, t.op, t.input_index, t.what).name for t in (r, s)}
    if kind == "sink":
        assert r.parameter != s.parameter and names <= {item.name for item in derivation.stated}
    else:
        assert r.gain != s.gain and r.what != s.what
    # Hold both forward witnesses unavailable and vary the bound premises one at a time.
    accept = certificate.DECIDED | {"decided premise"}
    add = (*names, attained_divisors("a").name)
    report = _members(e, accept, zero=True, add=add)
    # a delta rule's first step is uncertified without its witness, and no later one certifies past it
    assert bool(report.reads) == (kind == "sink") and all(names <= set(ps) for _, ps in report.reads.values())
    assert not any(f"needs {name}," in w for name in names for w in report.verdicts.values())
    for missing in names:
        report = _members(e, accept, zero=True, drop=names, add=set(add) - {missing})
        assert not report.reads and any(f"needs {missing}," in w for w in report.verdicts.values())


@needs_core
def test_a_failed_non_lazy_member_cannot_pass_as_a_constant():
    """Only a key bias moves the logits; softmax absorbs the entire shift."""
    from tensor_engine.rulecheck_fields import token

    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    a = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    q = g.linear(a, (heads, head_dim), "W_q")
    k = g.bias(g.linear(a, (heads, head_dim), "W_k"), "b_k", zero_init=False)
    g.freeze("embed", "W_k", "W_q")
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    o = g.reshape(g.attend(g.softmax(scores, "probs"), k, "attn"), (d,), "merge")
    g.loss(g.linear(o, vocab, "unembed"), CROSS_ENTROPY)
    d, (e,) = certificate.emit(lambda: derive_for(g, ADAM, Assumptions(desiderata=("non_lazy",))))
    member = assumptions.non_lazy_tensor("probs").name
    line = f"decided {token(member)} failed"
    assert d.delta["probs"] is None and line in e.text.splitlines()
    accept = certificate.DECIDED | {"decided premise"}
    report, = certificate.check([e], accept)
    assert not report.reads and any(f"{member} failed" in w for w in report.verdicts.values())

    def scoped(scope):
        lines = e.text.replace(line, line + token(":" + scope)).splitlines()
        return plants._checked(lines, accept, rebound=True, of=lambda: e)

    # A separator in an axis name must not transfer its failure to width.
    other = token("|width:1")
    assert not any(f"{member} failed" in w for w in scoped(other).verdicts.values())
    here = scoped(other + "|" + token("width:1"))
    assert any(f"{member} failed" in w for w in here.verdicts.values())
    for scope in (other + "|", "%XX", token("bad")):
        with pytest.raises(core.CoreError, match="invalid member"):
            scoped(scope)


@needs_core
@pytest.mark.parametrize("fn, premise", [("bounded_decay", "attained gate gradient"),
                                        ("exp", "bounded input range at gate")])
def test_an_attained_update_reports_the_selected_gradient_path(fn, premise):
    """An unattained update's attained change is no fact (`Holds`, `Demand.fact`): its rows are refused, and a
    coefficient is uncertified when its bound weighs one (mu[a] behind the bounded gate, unlike mu[b_post] in
    `test_feedback_bias_reports_only_the_routed_output_cotangent`)."""
    from tensor_engine.rulecheck_fields import token

    g = Graph()
    d, w = g.dim("d"), g.dim("w", width=1)
    a = g.linear(g.linear(g.input("x", d), w, "embed"), w, "a")
    gate = g.act(g.act(a, "tanh", "cap") if fn == "exp" else a, fn, "gate")
    g.loss(g.bias(g.linear(gate, d, "b"), "out"), MSE)
    _, (e,) = certificate.emit(lambda: derive_for(g, ADAM, Assumptions(desiderata=())))
    # Select exp's bounded branch, never assume update attainment or its claim premises.
    accept = frozenset({"nonpositive input", "subgaussian input"}) if fn == "exp" else frozenset()
    report, = certificate.check([e], accept)
    assert report.reads and all(premise in ps for _, ps in report.reads.values())
    lines = [line for line in e.text.splitlines() if line.split()[:2] != ["stated", token(premise)]]
    refused = plants._checked(lines, accept, rebound=True, of=lambda: e)
    # without it the update's rows bind x* only: the coefficients below the gate still certify, on no read of the
    # premise; a row resting on the update is refused, and so is every coefficient weighing one
    reads = {str(v): ps for v, ps in refused.reads.items()}
    verdicts = {str(v): w for v, w in refused.verdicts.items()}
    assert {"sigma[embed]", "mu[embed]"} <= reads.keys() and "mu[b]" not in reads
    assert all(premise not in ps for _, ps in reads.values())
    assert any("no attained gradient path" in w for w in refused.rejected.values())
    if fn == "bounded_decay":
        assert "mu[a]" not in reads and "no attained gradient path" in verdicts["mu[a]"]


@needs_core
@pytest.mark.parametrize("entries", [None, 2], ids=["growing", "two fixed entries"])
def test_a_norms_backward_passes_a_gradient_on_room_and_its_stated_share(entries):
    """The updates below an rms norm are attained where its statistic's group has room (it grows, or has two declared
    entries: `Core/NormGroup.lean`) and the engine's stated `bounded radial share` holds; with the share unstated, no
    path passes the norm."""
    from tensor_engine.rulecheck_fields import token

    g = Graph()
    d, w = g.dim("d"), g.dim("w", width=1)
    a = g.linear(g.linear(g.input("x", d), w, "embed"), w, "a")
    c = g.linear(g.act(a, "bounded_decay", "gate"), w if entries is None else g.dim("h", base_size=entries), "c")
    g.loss(g.bias(g.linear(g.norm(c, "ln"), d, "b"), "out"), MSE)
    _, (e,) = certificate.emit(lambda: derive_for(g, ADAM, Assumptions(desiderata=())))

    def blocked(report):
        return sum("no attained gradient path" in why for why in report.rejected.values())
    report, = certificate.check([e])
    lines = [line for line in e.text.splitlines() if line.split()[:2] != ["stated", token("bounded radial share")]]
    assert blocked(report) == 0
    assert blocked(plants._checked(lines, frozenset(), rebound=True, of=lambda: e)) > 0


def _unreached(e, report) -> set[str]:
    """The parameters whose update the core refuses as attained for want of a gradient path."""
    lines = e.text.splitlines()
    calls, ops = ([line for line in lines if line.startswith(kind)] for kind in ("call ", "op "))
    refused = (re.match(r"call (\d+) reads its update", why) for why in report.rejected.values()
               if "no attained gradient path" in why)
    return {re.search(r"pname=(\S+)", ops[int(calls[int(m[1])].split()[1])])[1] for m in refused}


def _attention():
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    a = g.linear(g.input("tokens", vocab), d, "embed")
    q, k, v = (g.linear(a, (heads, head_dim), name) for name in ("W_q", "W_k", "W_v"))
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    g.loss(g.linear(g.reshape(g.attend(g.softmax(scores, "probs"), v, "attn"), (d,), "merge"), vocab, "unembed"),
           CROSS_ENTROPY)
    return g


@needs_core
def test_the_scores_updates_pass_the_softmax_only_where_its_spread_is_stated():
    """W_q and W_k reach the loss through the softmax's backward, attained under `spread attention beyond the sample`
    (trained attention need not stay spread) and the attend / contract backward rows' own premises
    (`ALIGNED_MEAN_READINGS`), with no position premise: `INDEPENDENT_POSITIONS` is position_reduce's
    (`Stated.kinds`), which no op here states. Without any one of the three no path passes (planted); W_v, which
    bypasses the softmax, keeps its path, and loses it without its own values-gradient independence."""
    from tensor_engine.rulecheck_fields import token

    _, (e,) = certificate.emit(lambda: derive_for(_attention(), ADAM, Assumptions(desiderata=())))
    assert INDEPENDENT_POSITIONS.name not in e.text

    def unreached(premise):
        lines = [line for line in e.text.splitlines() if line.split()[:2] != ["stated", token(premise.name)]]
        return _unreached(e, plants._checked(lines, frozenset(), rebound=True, of=lambda: e))

    assert _unreached(e, plants._checked(e.text.splitlines(), frozenset(), rebound=True, of=lambda: e)) == set()
    for premise in (assumptions.SPREAD_ATTENTION_BEYOND_SAMPLE, assumptions.CONTRACT_GRADIENT_INDEPENDENCE,
                    assumptions.COEFFICIENT_GRADIENT_INDEPENDENCE):
        assert unreached(premise) == {"W_q", "W_k"}
    assert unreached(assumptions.VALUES_GRADIENT_INDEPENDENCE) == {"W_v"}


@needs_core
def test_a_position_reduction_rests_on_the_position_premise_only_at_its_own_kind():
    """`equicorrelated_sum` is an identity: a position_reduce row reading it is refused without
    `INDEPENDENT_POSITIONS` (`Stated.kinds`), while the attend / contract rows reading it are not
    (`test_the_scores_updates_pass_the_softmax_only_where_its_spread_is_stated`)."""
    g = Graph()
    d, w = g.dim("d", base_size=4), g.dim("w", width=1)
    z = g.position_reduce(g.linear(g.input("x", d, encoding="dense"), w, "a"), "z", keepdim=True)
    g.loss(g.linear(g.softmax(z, "n", keys=Mono(), queries=Mono()), d, "b"))
    _, (e,) = certificate.emit(lambda: derive_for(g, ADAM, Assumptions(desiderata=("nondegenerate",))))
    accept = certificate.DECIDED
    refused = f"equicorrelated_sum rests on {INDEPENDENT_POSITIONS.name}, not stated"
    member = assumptions.nondegenerate_read("z", "n", 0, "input").name

    def reasons(drop):
        return _members(e, accept, drop=drop, add=(member,)).rejected.values()

    assert not any(refused in why for why in reasons(()))
    assert any(refused in why for why in reasons((INDEPENDENT_POSITIONS.name,)))


@needs_core
def test_a_regroup_passes_a_gradient_where_its_term_reads_each_entry_once():
    """The core shows `injective selection` at a regroup (the op line's `mv`: its term's position maps are digits), so the
    update below it is attained; a term applying a pick table, or one the core does not read, is not shown it."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    merged = g.reshape(g.linear(g.linear(g.input("tokens", vocab), d, "embed"), (heads, head_dim), "W_v"), (d,), "merge")
    g.loss(g.linear(merged, vocab, "unembed"), CROSS_ENTROPY)
    _, (e,) = certificate.emit(lambda: derive_for(g, ADAM, Assumptions(desiderata=())))
    lines = e.text.splitlines()
    assert "mv=radix" in next(line for line in lines if "kind=reshape" in line).split()
    assert _unreached(e, certificate.check([e])[0]) == set()
    for moves in ("table", "radix;table", "?"):
        planted = [line.replace("mv=radix", f"mv={moves}") if "kind=reshape" in line else line for line in lines]
        assert _unreached(e, plants._checked(planted, frozenset(), rebound=True, of=lambda: e)) == {"W_v"}, moves


@needs_core
@pytest.mark.parametrize("index, moves", [(slice(0, 2), "range;radix"), ((0, 1, 1), "table;radix")])
def test_a_position_selection_reports_its_position_maps(index, moves):
    """A slice or integer pick is a `range` move, a pick list (repeating or not) a `table` move the core does not read."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("din", width=1), encoding="dense"), d, "W")
    g.loss(g.linear(g.slice(h, (d,), "pick", position_index=(1, index)), g.dim("y"), "head"), CROSS_ENTROPY)
    _, (e,) = certificate.emit(lambda: derive_for(g, ADAM, Assumptions(desiderata=())))
    reshape, = (line.split() for line in e.text.splitlines() if "kind=reshape" in line)
    assert f"mv={moves}" in reshape


@pytest.mark.parametrize("mode, kind", [("zeros", "crop"), ("reflect", "pad"), ("replicate", "pad"),
                                        ("circular", "pad")])
def test_a_padding_that_rereads_entries_is_not_a_crop(mode, kind):
    """Only a zero-filled shift reads each input entry at most once; the other padding modes read a border entry again."""
    from tensor_engine.defn import structure, term

    position = term.position()
    assert structure._position_move(term.Aff(position, position, None, 1, 1, mode=mode)) == kind


@needs_core
@pytest.mark.parametrize("route", ["pad", "sum", "prod", "mean"])
def test_a_direct_gradient_needs_a_passthrough_witness(route):
    """Padding can drop the entire gradient. Of the two scan variants only a prefix sum preserves its scale."""
    g = Graph()
    d, w = g.dim("d"), g.dim("w", width=1)
    a = g.linear(g.linear(g.input("x", d), w, "embed"), w, "a")
    if route == "pad":
        p = g.spatial_transform(a, "p", ("pad", (0, 0, 1, 0), 0))
    elif route == "mean":
        p = g.position_reduce(a, "p", keepdim=True)
    else:
        p = g.scan(a, "p", route, 1)
    g.loss(g.bias(g.linear(p, d, "b"), "out"), MSE)
    emit = plants.over_claimed if route == "mean" else certificate.emit
    _, (e,) = emit(lambda: derive_for(g, ADAM, Assumptions(desiderata=())))
    # The mean's forward rule reads init coherence. No case assumes an attained update.
    accept = frozenset({"init coherence"}) if route == "mean" else frozenset()
    report, = certificate.check([e], accept)
    step = report.verdicts[Var("mu", "a")]
    if route in ("pad", "prod"):
        assert not report.reads and "passthrough dx0's reading is not shown attained" in step
    elif route == "mean":
        # the mean's only change role (`dx0+factor+gain` of `equicorrelated_sum`) is unattained: an attained change
        # read through it (planted: the engine drops it) is refused
        assert step.endswith("equicorrelated_sum's reading is not shown attained")
        # clean: the engine itself drops that role
        real, = certificate.check(certificate.emit(lambda: derive_for(g, ADAM, Assumptions(desiderata=())))[1], accept)
        assert "not shown attained" not in real.verdicts[Var("mu", "a")]
    else:
        assert step == "certified"


def test_the_cores_divisor_premise_is_the_engines():
    premise = attained_divisors("x")
    assert premise.name == f"{premise.family} at x"
    assert ("divisor", premise.family) in rests.by_reading()


def test_the_cores_noise_channels_are_the_engines():
    """`Core/CertData.lean`'s `noiseChannels` (calls it does not rebuild) are `rules.NOISE_CHANNELS`."""
    source = (Path(__file__).parents[1] / "formal/TensorEngine/Core/CertData.lean").read_text(encoding="utf-8")
    listed = re.search(r"def noiseChannels : List String := \[(.*?)\]", source).group(1)
    assert re.findall(r'"([^"]+)"', listed) == [str(c) for c in rules.NOISE_CHANNELS]


def test_the_cores_forward_independence_premises_are_the_engines():
    source = (Path(__file__).parents[1] / "formal/TensorEngine/Core/CertData.lean").read_text(encoding="utf-8")
    listed = re.search(r"def independentPremises : List String := \[(.*?)\]", source).group(1)
    assert set(re.findall(r'"([^"]+)"', listed)) == {
        assumptions.RANDOM_FORWARD_INDEPENDENCE.name, assumptions.VANISHING_Z_DOT.name}


def test_the_cores_product_premise_is_the_engines():
    source = (Path(__file__).parents[1] / "formal/TensorEngine/Core/CertData.lean").read_text(encoding="utf-8")
    listed = re.search(r'def productPremise : String := "([^"]+)"', source).group(1)
    assert listed == assumptions.CONTRACT_FORWARD_PRODUCT_LAW.name


def test_the_cores_averaged_reading_and_fixed_group_premise_are_the_engines():
    """`averagedReading` (`Core/Linear.lean`) and `fixedGroupPremise` (`Core/NormGroup.lean`) name the engine's claim and
    premise."""
    core_dir = Path(__file__).parents[1] / "formal/TensorEngine/Core"
    linear = (core_dir / "Linear.lean").read_text(encoding="utf-8")
    group = (core_dir / "NormGroup.lean").read_text(encoding="utf-8")
    assert re.search(r'def averagedReading : String := "([^"]+)"', linear).group(1) == claims.COHERENT_SUM.name
    assert (re.search(r'def fixedGroupPremise : String := "([^"]+)"', group).group(1)
            == assumptions.FIXED_NORM_GROUP_ENTRIES.name)


def test_the_cores_position_premise_is_the_engines():
    source = (Path(__file__).parents[1] / "formal/TensorEngine/Core/CertData.lean").read_text(encoding="utf-8")
    listed = re.search(r'def positionPremise : String := "([^"]+)"', source).group(1)
    assert listed == INDEPENDENT_POSITIONS.name


def _product_law_refused(lines) -> bool:
    """The product law is refused at its use: the core does not show it (`Core/CertData.lean`'s `unstated`)."""
    law = assumptions.CONTRACT_FORWARD_PRODUCT_LAW.name
    report = plants._checked(lines, certificate.DECIDED, rebound=True, of=plants._attention)
    return any(law in why and "not shown by the core at this use" in why for why in report.rejected.values())


def _with_fields(lines, out, **fields):
    """``lines`` with op ``out``'s fields set."""
    def edit(line):
        for key, value in fields.items():
            line = re.sub(rf" {key}=\S+", f" {key}={value}", line, count=1)
        return line
    return [edit(line) if line.startswith("op ") and f" out={out} " in line else line for line in lines]


@needs_core
@pytest.mark.parametrize("fault", [lambda line: line.replace(" draw=1 ", " draw=0 ") if " out=W_k " in line else line],
                         ids=["no draw"])
def test_the_core_decides_the_contraction_product_law_from_the_graph(fault):
    """`Product.decide`: attention_block's scores contract two maps of one norm's output by distinct draws, so its read
    certifies past `CONTRACT_FORWARD_PRODUCT_LAW`; W_k not a sign-symmetric draw puts the
    refusal back, though the certificate still lists the premise decided."""
    lines = plants._attention().text.split("\n")
    assert not _product_law_refused(lines)
    faulty = [fault(line) if line.startswith("op ") else line for line in lines]
    assert faulty != lines and _product_law_refused(faulty)


@needs_core
def test_a_known_value_side_parameter_is_no_draw_to_be_independent_of():
    """`Product.Op.unknown` (`unk`): a side op whose parameter value is known at init (zero, constant) is skipped, so
    the product law is shown without a draw; the same op with an unknown non-draw value is refused."""
    lines = plants._attention().text.split("\n")
    known = _with_fields(lines, "W_k", draw=0, unk=0)
    assert known != lines and not _product_law_refused(known)
    assert _product_law_refused(_with_fields(lines, "W_k", draw=0, unk=1))
def test_the_cores_limit_route_names_are_the_engines():
    source = (Path(__file__).parents[1] / "formal/TensorEngine/Core/CertData.lean").read_text(encoding="utf-8")
    names = {key: re.search(rf'def {key} : String := "([^"]+)"', source).group(1)
             for key in ("limitPremise", "bwdPremise")}
    assert names == {"limitPremise": assumptions.GAUSSIAN_INIT_DRAWS.name,
                     "bwdPremise": assumptions.RANDOM_BACKWARD_INDEPENDENCE.name}
    # the premises on the whole model: the engine emits them unscoped, the core reads them only so
    whole = re.search(r"def wholePremises : List String := \[([^\]]*)\]", source).group(1).split(", ")
    assert {names[k] for k in whole} == {s.name for s in vars(assumptions).values()
                                         if isinstance(s, assumptions.Stated) and s.whole}


def _verdict(report, name: str) -> str:
    return {str(v): verdict for v, verdict in report.verdicts.items()}[name]


def _unstated(e, premises: set[str], op: str | None):
    """``e`` checked with ``premises`` no longer stated for ``op`` (None: for the whole derivation)."""
    dropped = {f"stated {quote(p, safe='')}" + (f" {op}" if op else "") for p in premises}
    lines = [line for line in e.text.split("\n") if line not in dropped]
    assert len(lines) == len(e.text.split("\n")) - len(premises)
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    return certificate.check([certificate.Emitted("\n".join(lines), e.variables, bound, e.solution)])[0]


FORWARD_PREMISES = {assumptions.RANDOM_FORWARD_INDEPENDENCE.name, assumptions.VANISHING_Z_DOT.name}


def _input_chain(*, encoding=DENSE, extent=2, preprocess=False, seq=Mono(), before=None, after=None):
    g = Graph(seq=seq)
    n = g.dim("n", width=1)
    x = g.input("source", g.dim("id", base_size=extent), encoding=encoding)
    if preprocess:
        x = g.act(g.bias(g.linear(x, g.dim("hidden"), "U"), "b0"), "tanh")
    if before is not None:
        factor, base = before
        x = g.act(g.scale(x, factor, name="S", base_factor=base), "relu", name="nonlin")
    z = g.linear(x, n, "Z")
    if after is not None:
        z = g.scale(z, Mono(), name="S", base_factor=after)
    h = g.linear(g.bias(z, "b"), n, "H")
    g.loss(g.linear(h, g.dim("out", base_size=2), "R"), CROSS_ENTROPY)
    return g


@needs_core
@pytest.mark.parametrize("encoding,extent,preprocess", [(ONE_HOT, 7, False), (DENSE, None, False), (ONE_HOT, None, True)])
def test_a_fixed_input_projects_to_a_column_before_the_first_square_row(encoding, extent, preprocess):
    """Traced lookup, dense data and a pinned fixed network (including a zero bias) feed the same square row."""
    g = _input_chain(encoding=encoding, extent=extent, preprocess=preprocess)
    init = {"U": Mono()} if preprocess else {}
    d, (e,) = certificate.emit(lambda: derive_for(g, ADAM, init=init))
    report, = certificate.check([e])
    assert d.scales["H"].sigma.get("width") == Fraction(-1, 2)
    assert report.limit["forward"] == (("H",), None, "")
    backward, bound, why = report.limit["backward"]
    assert not backward and bound is None and "lift across the LP's feasible set is unproved" in why
    assert report.limit["gradient"] == (("Z", "b", "H"), None, "")
    if preprocess or encoding == DENSE:
        assert "compiles false: the trained tape needs a selected input column, not a conditioned feature" in (
            core.ask("witness\n" + e.text).splitlines())
    target = Var("sigma", "H")
    assert report.verdicts[target] == "certified"
    assert assumptions.GAUSSIAN_INIT_DRAWS.name in report.reads[target][1]
    with mock.patch.object(core, "available", lambda: False):
        _, (unavailable,) = certificate.emit(lambda: derive_for(g, ADAM, init=init))
        off, = certificate.check([unavailable])
    assert not off.limit and off.verdicts[target] == certificate.UNAVAILABLE


@needs_core
@pytest.mark.parametrize("free", ["U", "S"])
def test_the_cut_requires_a_given_pin_not_just_a_zero_at_the_optimum(free):
    g = _input_chain(preprocess=True) if free == "U" else _input_chain(before=(None, 1.))
    d, (e,) = certificate.emit(lambda: derive_for(g, ADAM))
    exponent = d.scales["U"].sigma if free == "U" else d.factors["S"]
    assert exponent.get("width") == 0
    report, = certificate.check([e])
    _limit_refusal(report, f"{free}: a fixed feature needs given zero pins")
    assert all(assumptions.GAUSSIAN_INIT_DRAWS.name not in premises for _, premises in report.reads.values())


@needs_core
@pytest.mark.parametrize("project", [False, True])
def test_the_input_boundary_rejects_an_implicit_position_growing_with_width(project):
    g = _input_chain(seq=Mono.of(seq=1) if project else Mono.of(width=1), preprocess=project)
    if project:
        g = g.along({"width": Fraction(1), "seq": Fraction(1)})
    _, (e,) = certificate.emit(lambda: derive_for(g, ADAM, init={"U": Mono()} if project else {}))
    assert ("axis t" if project else "axis width") in e.text.splitlines()
    report, = certificate.check([e])
    _limit_refusal(report, "sequence grows")


@needs_core
def test_cutting_a_feature_does_not_hide_a_forward_reference():
    _, (e,) = certificate.emit(lambda: derive_for(_input_chain(preprocess=True), ADAM, init={"U": Mono()}))
    changed = e.text.replace(" in=source ", " in=Z ")
    assert changed != e.text
    assert "compiles false: U: reads a later op" in core.ask("witness\n" + changed).splitlines()


@needs_core
def test_cutting_a_feature_does_not_hide_a_shared_draw():
    g = Graph()
    n, fixed = g.dim("n", width=1), g.dim("d", base_size=3)
    x = g.bias(g.input("source", fixed, encoding=DENSE), "earlier", param_name="b0", zero_init=False)
    h = g.linear(g.bias(g.linear(x, n, "Z"), "b"), n, "H")
    g.loss(g.bias(g.linear(h, fixed, "R"), "later", param_name="b0", zero_init=False), CROSS_ENTROPY)
    _, (e,) = certificate.emit(lambda: derive_for(g, ADAM, init={"b0": Mono()}))
    report, = certificate.check([e])
    _limit_refusal(report, "a parameter read by two ops")


@needs_core
@requires_lean
def test_the_compiled_input_column_and_square_instruction_match_torch_execution():
    """Compare real certificate execution at a non-unit input norm; guard both sides of the cut."""
    import torch

    from tensor_engine import parameterize
    from tensor_engine.torch_model import GraphModel, Shape
    from tests.lean_runner import check, decode, failure, floats, run_lean_file

    raw = torch.tensor([[[2., 3., -1.]]], dtype=torch.float64)
    shape = Shape({"id": raw.shape[-1], "n": 4, "out": 2}, {"width": 1.0}, {})

    def execute(**kw):
        g = _input_chain(extent=raw.shape[-1], **kw)
        d, (e,) = certificate.emit(lambda: derive_for(g, ADAM))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(151)
            m = GraphModel(g, d, parameterize(d, ADAM), shape).double()
            _, vals = m(None, inputs={"source": raw}, record=True)
        return e, m, vals

    e, m, vals = execute(before=(Mono(), 1.))
    report, = certificate.check([e])
    assert report.limit["forward"] == (("H",), None, "")
    z = m.params[m.key("Z", 0)] * m.multiplier("Z")
    w = m.params[m.key("H", 0)] * m.multiplier("H")
    # Supply the effective Z table and undo the tape's 1/√n scaling for the square draw.
    n, d = z.shape
    bits = ["H", str(d), str(n), *floats(raw), *floats(z), *floats(n**0.5 * w), "source"]
    proc = run_lean_file("../tools/netsor_inputs.lean", " ".join(bits) + "\n" + e.text)
    assert proc.returncode == 0 and not proc.stdout.startswith("error:"), failure(proc)
    check([decode(proc.stdout)], [torch.cat([vals[name][0].flatten() for name in ("nonlin", "Z", "H")])],
          "conditioned input and forward row")
    neg, _, switched = execute(before=(Mono(), -1.))
    zero, _, killed = execute(after=0.)
    assert e.bound_digest != neg.bound_digest
    assert not torch.equal(vals["Z"][0], switched["Z"][0])
    assert torch.count_nonzero(killed["H"][0]) == 0
    for bad in (neg, zero):
        refused, = certificate.check([bad])
        _limit_refusal(refused, "S: the program requires a unit factor base")


def test_the_limit_route_replaces_the_forward_premises_at_the_init_forward_row_of_a_square_relu_layer():
    """The SGD witness also checks training of hidden and readout biases. Fails without the core."""
    assert core.available(), "the SGD bias witness requires the verified core"
    law = assumptions.GAUSSIAN_INIT_DRAWS.name
    _, e = _emitted(SGD)
    report, = certificate.check([e])
    assert report.limit["forward"] == (("W_h1", "b_h1"), None, "")
    # the init deciders read the zero-init biases as 0 (`Prog.atInit`) and accept the program
    reply = core.ask("witness\n" + e.text).split("\n")
    assert {"compiles true", "gaussFwd true", "unshared true", "kinkFree true"} <= set(reply), reply
    assert all(line.endswith(" true") for line in reply if line), reply
    assert not set(report.limit["forward"][0]) & set(report.indep)
    reads = {str(v): set(premises) for v, (_, premises) in report.reads.items()}
    assert law in reads["sigma[W_h1]"] and FORWARD_PREMISES <= reads["mu[W_out]"]
    assert _verdict(report, "sigma[W_h1]") == "certified"
    # W_h1's init forward row needs its Gaussian init draws, not its forward premises (at the row: the emitted step of
    # sigma[W_h1] may read another row)
    without = _unstated(e, FORWARD_PREMISES, "W_h1")
    assert _verdict(without, "sigma[W_h1]") == _verdict(without, "mu[W_h1]") == "certified"
    f = str(e.variables.index(Var("F", "W_h1")))
    rows = {i for i, why in enumerate(plants._of(e.text.split("\n"), "why ")) if why.split()[1:3] == ["rule", f]}
    lawless = _unstated(e, {law}, None).rejected
    why = f"linear_init_forward rests on {law}, not stated"
    refused = {i for i in rows if lawless.get(i, "").endswith(why)}
    assert refused and not refused & without.rejected.keys()
    report, = certificate.check([_grid("mlp2_unitbias", SGD)])
    assert report.limit["forward"] == ((), None, "b_out: a drawn readout bias")
    assert assumptions.GAUSSIAN_INIT_DRAWS.name not in report.stated


def _moment_net(kernels=(), *, frozen=False, repeat=False, scale=0, count=3, positions=False,
                variable=False, seq=Mono(), mix_axis=None):
    from tensor_engine.defn import term as t

    g = Graph(positions=Mono.of(seq=1) if positions else Mono(), seq=seq)
    d = g.dim("d", width=1)
    k = g.dim("k", base_size=count, **({"experts": 1} if variable else {}))
    x = g.linear(g.input("x", g.dim("alphabet")), d, "start")
    h = g.linear(x if frozen else g.bias(x, "shift"), d, "square")
    if mix_axis is not None:
        from tensor_engine.graph import Count, Reduction

        extent = Count(g.batch, "batch") if mix_axis == 0 else Count(Mono(), 2)
        over = Reduction.of(g, (extent, d), "mix", ((mix_axis, 2), 3))
        h = g.norm(h, "mix", gain=False, over=over)
    u = g.linear(h, k, "gate", scale=Mono.of(width=scale))
    if len(kernels) == 1:
        u = g.act(u, *kernels)
    elif kernels:
        z = t.Input((t.B, t.P, *t.features(u.dims)), 0)
        for kernel in kernels:
            z = t.co(kernel, z)
        u = g.define(t.Defn(z), (u,), "curve")
    v = g.linear(u, d, "return")
    if repeat:
        v = g.add(v, g.linear(u, d, "other"))
    g.loss(g.linear(g.add(h, v), g.dim("classes"), "end"), CROSS_ENTROPY)
    if frozen:
        g.freeze("start", "square", "gate")
    return g


def _check_unavailable(e):
    with mock.patch.object(core, "available", lambda: False):
        unavailable, = certificate.check([e])
    assert not unavailable.limit and not unavailable.reads
    for target in ("sigma[square]", "mu[return]"):
        assert _verdict(unavailable, target) == certificate.UNAVAILABLE


def test_finite_feedback_without_the_core_never_marks_or_certifies():
    from tensor_engine import CoreUnavailableWarning

    with mock.patch.object(core, "_LIB", None), pytest.warns(CoreUnavailableWarning):
        _, (e,) = certificate.emit(lambda: derive_for(_moment_net(("sigmoid",)), ADAM))
        unavailable, = certificate.check([e])
    assert not unavailable.limit and _verdict(unavailable, "sigma[square]") == certificate.UNAVAILABLE


@needs_core
@pytest.mark.parametrize("kernels,kwargs", [
    ((), {}),
    (("tanh", "silu"), {"repeat": True}),
    (("silu", "tanh"), {"scale": -1}),
    (("tanh", "tanh"), {}),
    (("sigmoid",), {"count": 1}),
])
def test_internal_moments_preserve_the_square_layer_mark(kernels, kwargs):
    """The finite gate is not a positive pivot. The earlier square layer still is."""
    d, (e,) = certificate.emit(lambda: derive_for(_moment_net(kernels, **kwargs), ADAM))
    _check_unavailable(e)
    scale = kwargs.get("scale", 0)
    assert d.scales["gate"].sigma.get("width") + scale == -1
    assert d.scales["square"].sigma.get("width") == Fraction(-1, 2)
    report, = certificate.check([e])
    assert report.limit["forward"] == (("square",), None, "")
    assert report.limit["backward"][0] == report.limit["gradient"][0] == ()
    # The square mark does not establish a nondegenerate input to the gate's activation.
    verdict = _verdict(report, "sigma[square]")
    if kernels:
        assert verdict.startswith("uncertified:") and "nondegenerate read of gate" in verdict
    else:
        assert verdict == "certified"


@needs_core
def test_commuting_either_projection_or_the_finite_factor_preserves_certificate_replay():
    """Commute actual term operands before serialization; keep the two labels of each matrix in storage order."""
    from tensor_engine.primitives import of

    g = _moment_net()
    _, (e,) = certificate.emit(lambda: derive_for(g, ADAM))
    emitted = [e]
    for name, outer in (("gate", False), ("return", False), ("gate", True)):
        op = g.tensors[name].producer
        definition = of(op).defn(op)
        product = definition.out
        contraction, factor = product.args
        args = (factor, contraction) if outer else (replace(contraction, args=contraction.args[::-1]), factor)
        alternative = replace(definition, out=replace(product, args=args))
        with mock.patch.object(certificate, "term_for", return_value=alternative):
            fields = certificate.valued_fields(op, g)
        lines = e.text.split("\n")
        i, = (i for i, line in enumerate(lines) if line.startswith("op ") and f" out={name} " in line)
        words = lines[i].split()
        lines[i] = " ".join(f"{key}={fields[key]}" if (key := word.partition("=")[0]) in fields else word for word in words)
        assert lines[i] not in e.text
        emitted.append(certificate.rebound(e, lines))
    base, *others = certificate.check(emitted)
    assert base.limit["forward"][0] == ("square",) and _verdict(base, "sigma[square]") == "certified"
    for other in others:
        assert (other.verdicts, other.limit, other.reads) == (base.verdicts, base.limit, base.reads)


@needs_core
def test_internal_moments_require_one_width_and_no_growing_position_count():
    """The finite fan-out may grow on a different solve, but not on this one."""
    def solve(g, opt):
        _, emitted = certificate.emit(lambda: derive_for(g, opt))
        return {next(line for line in e.text.splitlines() if line.startswith("axis ")): r.limit["forward"]
                for e, r in zip(emitted, certificate.check(emitted), strict=True)}

    positions = solve(_moment_net(positions=True), ADAM)
    variable = solve(_moment_net(variable=True), SGD)
    assert positions["axis width"] == variable["axis width"] == (("square",), None, "")
    assert "positions" in positions["axis ray seq:1,width:1"][2] and not positions["axis ray seq:1,width:1"][0]
    assert not variable["axis ray experts:1,width:1"][0]


@needs_core
def test_internal_moments_reject_a_projected_growing_sequence():
    g = _moment_net(seq=Mono.of(seq=1))

    def projected(weights):
        _, (e,) = certificate.emit(lambda: derive_for(g.along(weights, axis="width"), ADAM))
        assert "axis width" in e.text.splitlines()
        return certificate.check([e])[0]

    control = projected({"width": 1})
    assert control.limit["forward"] == (("square",), None, "")
    assert _verdict(control, "sigma[square]") == "certified"
    _limit_refusal(projected({"width": 1, "seq": 1}), "sequence grows")


@needs_core
@pytest.mark.parametrize("axis,label", [(1, "position"), (0, "batch")])
def test_internal_moments_reject_a_norm_mixing_fixed_coordinates(axis, label):
    _, (e,) = certificate.emit(lambda: derive_for(_moment_net(mix_axis=axis), ADAM))
    report, = certificate.check([e])
    _limit_refusal(report, f"mix: a sum over {label}")


@needs_core
@pytest.mark.parametrize("lengths", [(1, 2), (2, 1), (2, 2)])
def test_retained_positions_cannot_broadcast_a_finite_return_cotangent(lengths):
    """Same labels and growth, but unequal physical lengths require summing the seed over positions."""
    g = Graph()
    d, v = g.dim("d", width=1), g.dim("alphabet")

    def embed(name, length):
        x = g.input(name, v)
        g.counts.position_extents[name, 1] = (length, Mono())
        x.layout = ("batch", ("input", name, 1), v)
        return g.linear(x, d, "start" + name)

    h = g.linear(g.bias(embed("x", lengths[0]), "shift"), d, "square")
    y = embed("y", lengths[1])
    u = g.linear(h, g.dim("k", base_size=3), "gate")
    a = g.add(h, g.linear(u, d, "return"), "resid")
    g.loss(g.linear(g.add(a, y, "mix"), g.dim("classes"), "end"), CROSS_ENTROPY)
    _, (e,) = certificate.emit(lambda: derive_for(g, ADAM))
    report, = certificate.check([e])
    if lengths == (2, 2):
        assert report.limit["forward"] == (("square",), None, "")
        assert _verdict(report, "sigma[square]") == "certified"
    else:
        _limit_refusal(report, "mix: unequal or unknown physical batch/position domains")


@needs_core
def test_internal_moments_do_not_certify_fluctuations_or_kinks():
    d, (e,) = certificate.emit(lambda: derive_for(_moment_net(("tanh",), frozen=True), ADAM))
    assert d.scales["gate"].sigma.get("width") == Fraction(-1, 2)
    report, = certificate.check([e])
    assert not report.limit["forward"][0] and "fluctuation" in report.limit["forward"][2]
    _, (e,) = certificate.emit(lambda: derive_for(_moment_net(("relu",)), ADAM))
    report, = certificate.check([e])
    assert report.limit["forward"] == ((), None, "a relu VJP's argument may have an atom at zero")


def _limit_refusal(report, reason):
    for direction in ("forward", "backward", "gradient"):
        marked, bound, why = report.limit[direction]
        assert not marked and bound is None and reason in why, report.limit


@needs_core
def test_width_limit_checks_the_executor_dimension_after_projection():
    from copy import copy
    from tensor_engine.torch_model import Shape

    g = Graph()
    d = g.dim("hidden", width=1)
    x = g.input("x", copy(g.dim("in", vocab=1)))
    for i in range(2):
        x = g.act(g.bias(g.linear(x, d, f"W{i}"), f"b{i}"), "relu")
    g.loss(g.linear(x, g.dim("out"), "head"), CROSS_ENTROPY)
    g = g.along({"width": 1, "vocab": 1})
    source, = g.tensors["x"].dims
    assert Shape({"in": 3}, {"t": 4}, {}).dim_size(g, source) == 12
    assert source.size.at({"t": 4}) == 0
    _, emitted = certificate.emit(lambda: derive_for(g, ADAM))
    report, = certificate.check(emitted)
    _limit_refusal(report, "W0")


def _scaled_by(original, copies):
    """`original` with W_in's definition multiplied by the `copies` term."""
    from tensor_engine.defn import term
    from tensor_engine.defn.run import interpret

    def scaled(op):
        d = original(op)
        if op.output.name != "W_in":
            return d
        out = term.co("mul", d.out, copies)
        return replace(d, out=out, executes_as=lambda xs, w, ctx: interpret(term.Defn(out), op, xs, w, ctx))
    return scaled


@needs_core
def test_width_limit_does_not_replace_an_explicit_extent_with_a_count(monkeypatch):
    from tensor_engine import primitives
    from tensor_engine.defn import term
    from tensor_engine.defn.run import interpret

    g = M.mlp()
    first = g.tensors["W_in"].producer
    rule = primitives.of(first)
    original = rule.defn
    b = term.Label("extra", term.BATCH, count=Mono(), extent=("add", g.dims["hidden"], 1))
    copies = term.red("sum", (b,), term.Const((b,), 1))
    for n in (4, 8):
        ctx = SimpleNamespace(dtype=None, size=lambda _: n)
        assert interpret(term.Defn(copies), first, [], None, ctx).item() == n + 1

    scaled = _scaled_by(original, copies)

    monkeypatch.setitem(vars(rule), "defn", scaled)
    _, emitted = certificate.emit(lambda: derive_for(g, ADAM))
    report, = certificate.check(emitted)
    _limit_refusal(report, "extra")


@needs_core
@pytest.mark.parametrize("packing", ["copied", "physical", "mismatch", "unknown", "unit"])
def test_width_limit_checks_the_physical_extent_of_a_packed_sum(packing):
    from copy import copy
    import torch
    from tensor_engine import parameterize, primitives
    from tensor_engine.defn import term
    from tensor_engine.torch_model import GraphModel, Shape

    g = M.mlp()
    c = copy(g.dim("copies", vocab=1))
    g = g.along({"width": 1, "vocab": 1})
    a = term.Label("slots", term.BATCH, count=Mono())
    u = term.Label("one", term.BATCH, dim=g.dims["copies"], count=Mono(), extent=1)
    b = term.Label("extra", term.BATCH, count=Mono(), extent=c, packed=(a, u))
    if packing != "copied":
        # Identical logical digits; only the physical extent changes.
        digits = (replace(a, extent=1), replace(u, dim=None))
        extent = {"physical": c, "mismatch": 2, "unknown": "infer", "unit": 1}[packing]
        b = replace(b, extent=extent, packed=digits)
    copies = term.red("sum", (b,), term.Const((b,), 1))
    rule = primitives.of(g.tensors["W_in"].producer)
    original = rule.defn

    scaled = _scaled_by(original, copies)

    with mock.patch.object(rule, "defn", scaled):
        d, emitted = certificate.emit(lambda: derive_for(g, ADAM))
    report, = certificate.check(emitted)
    if packing == "copied":
        assert d.scales["W_in"].sigma.get("t") == 0
        # The copies multiply W_in's output only: the hidden layer's init is the unscaled graph's.
        reference = derive_for(g, ADAM).scales["W_h1"].sigma
        assert d.scales["W_h1"].sigma == reference and reference.get("t") is not None
        base = {"in": 3, "hidden": 4, "copies": 4, "out": 2}
        tokens = torch.zeros((1, 1), dtype=torch.long)
        rules = parameterize(d, ADAM)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(0)
            for ratio in (1, 2):
                model = GraphModel(g, d, rules, Shape(base, {"t": ratio}, {})).double()
                _, control = model(tokens, record=True)
                with mock.patch.object(rule, "defn", scaled):
                    _, actual = model(tokens, record=True)
                n = 4 * ratio
                for name in ("W_in", "W_h1", "b_h1"):
                    assert control[name][0].count_nonzero()
                    assert torch.equal(actual[name][0], n * control[name][0])
    if packing == "unit":
        # The packing passes; the single-example body still excludes the batch sum.
        _limit_refusal(report, "W_in: a width program cannot reduce over positions or examples")
    else:
        _limit_refusal(report, "extra")


@needs_core
def test_width_limit_rejects_an_independent_growing_replay_size():
    _, e = _emitted()
    changed = _with_fields(e.text.splitlines(), "W_h1", rows="width:1")
    report, = certificate.check([certificate.rebound(e, changed)])
    _limit_refusal(report, "rows")


@needs_core
@pytest.mark.parametrize("scale", [Mono.of(width=1), Mono.from_dict({"width": 1, "z:1,width:0,a": 1}),
                                  Mono((("width", Fraction(1)), ("width", Fraction(0)))), None],
                         ids=["opposite-rates", "axis-separators", "duplicate-power", "missing"])
def test_width_limit_requires_the_traced_position_count(scale):
    g = M.mlp()
    if scale is None:
        x = g.tensors["x"]
        x.layout = ("batch", ("input", "tokens", 1), *x.dims)
    else:
        g.counts.position_extents[("tokens", 1)] = (4, scale)
        if scale == Mono.of(width=1):
            # Two independent extents are not fixed just because their product is.
            g.counts.position_extents[("tokens", 2)] = (4, -scale)
    _, emitted = certificate.emit(lambda: derive_for(g, ADAM))
    report, = certificate.check(emitted)
    _limit_refusal(report, "position x[1]" if scale is None else "tokens[1]")
    assert ("unknown" if scale is None else "grows") in report.limit["forward"][2]


@needs_core
@pytest.mark.parametrize("other", ["seq", "batch"])
def test_width_limit_checks_counts_after_renaming_a_mixed_ray(other):
    g = M.mlp()
    g.counts.seq = Mono.of(seq=1)
    _, (e,) = certificate.emit(lambda: derive_for(g.along({"width": 1, other: 1}), ADAM))
    assert "axis t" in e.text.splitlines()
    report, = certificate.check([e])
    _limit_refusal(report, "sequence" if other == "seq" else "batch")


@needs_core
def test_width_limit_needs_the_actual_loop_count_even_on_a_joint_solve():
    g = Graph()
    d = g.dim("d", width=1)
    h = g.stream(g.linear(g.input("tokens", g.dim("in")), d, "embed"), "stack", depth=Mono.of(layers=1))
    h = g.residual(h, g.linear(g.act(h, "relu", name="a"), d, "W"), "block", scale=None)
    g.loss(g.linear(h, g.dim("out"), "head"), CROSS_ENTROPY)
    _, emitted = certificate.emit(lambda: derive_for(g, ADAM))
    reports = {next(l for l in e.text.splitlines() if l.startswith("axis ")): r
               for e, r in zip(emitted, certificate.check(emitted), strict=True)}
    for axis in ("axis layers", "axis ray layers:1,width:1"):
        _limit_refusal(reports[axis], "stack")
        assert reports[axis].limit != reports["axis width"].limit
    assert "a free factor" in reports["axis width"].limit["forward"][2]


@needs_core
def test_width_limit_needs_a_size_for_each_label_including_positions():
    _, e = _emitted()
    plain, = certificate.check([e])
    assert plain.limit["forward"][0] == ("W_h1", "b_h1")
    assert _verdict(plain, "sigma[W_h1]") == "certified"
    lines = e.text.splitlines()
    # Leave the feature sizes in place but remove the position label's count.
    lines = [re.sub(r"( vd=[^;]+;)[^;]+;", r"\1_;", line) if " out=W_h1 " in line else line for line in lines]
    unknown, = certificate.check([certificate.rebound(e, lines)])
    _limit_refusal(unknown, "W_h1: position")
    assert "unknown" in unknown.limit["forward"][2]
    assert _verdict(unknown, "sigma[W_h1]") == "certified"
    assert assumptions.GAUSSIAN_INIT_DRAWS.name not in unknown.reads[Var("sigma", "W_h1")][1]


@cache
def _stream_solves(positions=None):
    from tensor_engine.graph import Count, Reduction

    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("hidden", width=1)
    tokens = g.input("tokens", vocab)
    width = Mono.of(width=1)
    if positions == "layout":
        g.counts.position_extents[("tokens", 1)] = (4, width)
        tokens.layout = ("batch", ("input", "tokens", 1), vocab)
    x = g.linear(tokens, d, "embed")
    h = g.stream(x, "state", depth=Mono.of(depth=1))
    a = g.linear(h, d, "A", positions=width if positions == "use" else None)
    if positions == "layout":
        over = Reduction.of(g, (d, Count(width, ("input", "tokens", 1))), "rms", executed=((2, 1), 3))
        a = g.norm(a, "rms", gain=False, over=over)
    b = g.linear(g.bias(x, "z", zero_init=True), d, "B")
    y = g.residual(h, g.add(a, g.bias(b, "shift", zero_init=True), "sum"), "res", scale=Mono.of(depth=-1))
    logits = g.linear(y, vocab, "head")
    g.loss(g.bias(logits, "offset", zero_init=True), CROSS_ENTROPY)
    g.tie_depth("A")
    derivation, emitted = certificate.emit(lambda: derive_for(g, ADAM))
    return derivation, {next(l for l in e.text.splitlines() if l.startswith("axis ")): e for e in emitted}


@needs_core
def test_the_stream_limit_keeps_the_layer_local_slice_but_not_the_carried_sum():
    """The zero-start input bias makes B itself need the limit route. The tied A reads the changing carry."""
    derivation, solves = _stream_solves()
    reports = dict(zip(solves, certificate.check(list(solves.values())), strict=True))
    width = reports["axis width"]
    assert derivation.scales["B"].sigma.get("width") == Fraction(-1, 2)
    assert derivation.forward["shift"] == derivation.forward["B"]
    assert width.limit["forward"] == (("B", "shift"), None, "no exact gauge across the stream carry")
    assert not {"A", "B", "shift"} & set(width.indep)
    assert width.limit["gradient"] == ((), None, "no unrolled cotangent sum and rule-form tie for stream gradients")
    for axis in ("axis depth", "axis ray depth:1,width:1"):
        _limit_refusal(reports[axis], "state loop grows")


@needs_core
@pytest.mark.parametrize("positions", ["layout", "use"])
def test_stream_limit_refuses_positions_growing_with_width(positions):
    """Both the actual reduction domain and per-use counts matter, not just the graph defaults."""
    _, solves = _stream_solves(positions)
    report, = certificate.check([solves["axis width"]])
    _limit_refusal(report, "position tokens[1]" if positions == "layout" else "A: positions")


@needs_core
def test_stream_limit_checks_the_bound_schedule():
    _, solves = _stream_solves()
    e = solves["axis width"]
    lines = e.text.splitlines()
    stream = next(l for l in lines if l.startswith("stream "))

    def refusal(changed):
        report, = certificate.check([certificate.rebound(e, changed)])
        names, _, why = report.limit["forward"]
        assert not names
        return why

    def change_stream(new):
        return refusal([new if l == stream else l for l in lines])

    assert "overlapping" in refusal(lines + [stream])
    assert "incomplete" in change_stream(stream.replace("sum;res", "missing;res"))
    assert "loss inside" in refusal([l.replace("loss=0", "loss=1") if " out=sum " in l
                                     else l.replace("loss=1", "loss=0") for l in lines])
    assert "terminal carry" in change_stream(stream.replace("sum;res", "res;sum"))
    # Missing sum makes res[0] read the final layer's A through sum; swapping B and its reader reverses an edge.
    assert "block order" in change_stream(stream.replace("sum;res", "res"))
    assert "block order" in change_stream(stream.replace("B;shift;sum", "shift;B;sum"))
    assert "state loop: unknown size" in change_stream(stream.rsplit(" ", 1)[0])
    # A Fold's input port cannot be changed from the carried state to the unrelated summand.
    line = next(l for l in lines if " out=res " in l)
    vt = next(f[3:] for f in line.split() if f.startswith("vt="))
    ts = unquote(vt).split()
    i = ts.index("fold")
    ts[i + 3 + int(ts[i + 1])] = "1"
    bad = line.replace("vt=" + vt, "vt=" + quote(" ".join(ts), safe=""))
    assert "Fold port" in refusal([bad if l == line else l for l in lines])


@needs_core
def test_the_stream_cannot_repeat_a_fixed_width_readout():
    """Put the readout inside the block with a zero bias outside it.
    Keep the final update live on the wire to reach the row-domain check."""
    _, solves = _stream_solves()
    e = solves["axis width"]
    lines = e.text.splitlines()
    ops = [i for i, line in enumerate(lines) if line.startswith("op ")]
    head = next(i for i in ops if " out=head " in lines[i])
    end = next(i for i in ops if " out=res " in lines[i])
    lines[end] = re.sub(r"prog=\S+", "prog=- sends=1;1 live=1 zero=0", lines[end])
    lines.insert(end, lines.pop(head).replace("in=res ", "in=shift "))
    for j, i in enumerate(ops):
        lines[i] = f"op {j} " + lines[i].split(" ", 2)[2]
    lines = [l.replace("sum;res", "sum;head;res") if l.startswith("stream ") else l for l in lines]
    report, = certificate.check([certificate.rebound(e, lines)])
    assert report.limit["forward"] == ((), None, "a stream requires width rows throughout the block")


@cache
def _feedback_case(kind, gain):
    g = Graph()
    n = g.dim("hidden", width=1, base_size=6)
    x = g.linear(g.input("x", g.dim("in")), n, "W_in")
    # Behind a zero-start bias the separate freshness check doesn't discharge W_h's premises.
    h = g.norm(g.linear(g.bias(x, "b"), n, "W_h"), "ln", kind=kind, gain=gain)
    h = g.linear(h, g.dim("ff", width=1, base_size=6), "W_post")
    g.loss(g.linear(h, g.dim("out"), "W_out"), CROSS_ENTROPY)
    d, (e,) = certificate.emit(lambda: derive_for(g, ADAM))
    report, = certificate.check([e])
    return d, e, report


@cache
def _fresh_squares():
    g = Graph()
    n = g.dim("hidden", width=1)
    x = g.bias(g.linear(g.input("x", g.dim("in")), n, "U"), "zero")
    a = g.linear(g.act(x, "tanh"), n, "after_tanh")
    b = g.linear(g.bias(a, "shift", zero_init=False), n, "after_sum")
    c = g.linear(g.act(b, "silu"), n, "after_silu")
    g.loss(g.linear(c, g.dim("out"), "V"), CROSS_ENTROPY)
    d, (e,) = certificate.emit(lambda: derive_for(g, ADAM))
    report, = certificate.check([e])
    with mock.patch.object(core, "available", lambda: False):
        unavailable, = certificate.check([e])
    return d, e, report, unavailable


@needs_core
@pytest.mark.parametrize("name", ["after_tanh", "after_sum", "after_silu"])
def test_a_fresh_square_reads_its_actual_nonhomogeneous_input(name):
    d, e, report, unavailable = _fresh_squares()
    assert d.scales[name].sigma.get("width") == -0.5
    assert name in report.limit["forward"][0]
    key = Var("sigma", name)
    assert report.verdicts[key] == _unstated(e, FORWARD_PREMISES, name).verdicts[key] == "certified"
    assert assumptions.GAUSSIAN_INIT_DRAWS.name in report.reads[key][1]
    assert not unavailable.limit and unavailable.verdicts[key] == certificate.UNAVAILABLE


@needs_core
def test_a_fresh_square_still_needs_a_positive_pivot():
    g = Graph()
    n = g.dim("hidden", width=1)
    x = g.bias(g.linear(g.input("x", g.dim("in")), n, "U"), "zero")
    # The second gate has no affine leading coordinate for the pivot test.
    y = g.act(g.act(x, "tanh"), "tanh")
    g.loss(g.linear(g.linear(y, n, "B"), g.dim("out"), "V"), CROSS_ENTROPY)
    _, (e,) = certificate.emit(lambda: derive_for(g, ADAM))
    report, = certificate.check([e])
    names, _, reason = report.limit["forward"]
    assert not names and "no positive forward pivot certificate" in reason


@needs_core
@pytest.mark.parametrize("kind,gain", [("rms", True), ("rms", False), ("layer", True), ("layer", False)])
def test_a_positive_floor_preserves_the_forward_matrix_law_but_not_the_backward_gauge(kind, gain):
    d, e, report = _feedback_case(kind, gain)
    for name in ("W_h", "W_post"):
        assert d.scales[name].sigma.get("width") == -0.5
    why = "no input-gauge invariance certificate for a map with a fixed positive floor"
    assert report.limit == {
        "forward": (("W_h", "W_post"), None, ""),
        "backward": ((), None, why),
        "gradient": (("W_post",), None, ""),
    }
    without = _unstated(e, FORWARD_PREMISES, "W_post")
    assert without.verdicts[Var("sigma", "W_post")] == "certified"
    for target in (Var("sigma", "W_h"), Var("sigma", "W_post"), Var("mu", "W_post")):
        assert report.verdicts[target] == "certified"
        assert assumptions.GAUSSIAN_INIT_DRAWS.name in report.reads[target][1]


@needs_core
def test_a_norms_gain_compiles_as_a_constant_or_a_draw_and_each_refusal_names_one_condition():
    """Both a nonzero constant and a Gaussian column preserve positive support; undrawn has no single value. A
    readout's fan-in and fan-out disagreements each name their size."""
    _, e, report = _feedback_case("rms", True)

    with mock.patch.object(core, "available", lambda: False):
        unavailable, = certificate.check([e])
    assert not unavailable.limit and not unavailable.reads
    for target in ("sigma[W_h]", "sigma[W_post]", "mu[W_post]"):
        assert _verdict(unavailable, target) == certificate.UNAVAILABLE
    gain, = (line for line in e.text.splitlines() if line.startswith("op ") and " law=const " in line)

    def limit(law):
        lines = [line.replace(" law=const ", f" law={law} ", 1) if line == gain else line
                 for line in e.text.split("\n")]
        return certificate.check([certificate.rebound(e, lines)])[0].limit

    constant = report.limit
    assert limit("gaussian") == constant
    refused = limit("undrawn")["forward"]
    assert refused[:2] == ((), None) and refused[2].endswith("'s init law undrawn is outside the program")
    lines = e.text.split("\n")
    readout = max(i for i, line in enumerate(lines) if line.startswith("op "))
    width = re.search(r" pin=(\S+)", lines[readout])[1]

    def forward(old, new):
        changed = [re.sub(old, new, line) if i == readout else line for i, line in enumerate(lines)]
        return certificate.check([certificate.rebound(e, changed)])[0].limit["forward"][2]

    assert forward(r" pin=\S+", " pin=1") == "W_out: fan-in grows at rate 0, expected 1"
    assert forward(r" pout=\S+", f" pout={width}") == "W_out: fan-out grows at rate 1, expected 0"


@needs_core
@pytest.mark.parametrize("kind", ["rms", "layer"])
def test_feedback_bias_reports_only_the_routed_output_cotangent(kind):
    """Without backward independence only the stated whole-model draw law shows the bias update attained. Without it
    the update's attained change is no fact (`Holds`, `Demand.fact`) but x* still meets it, so `certified_maximal`
    holds with or without it: mu[b_post], whose bound weighs none of its rows, certifies and only loses coverage."""
    g = Graph()
    n = g.dim("hidden", width=1)
    h = g.norm(g.linear(g.input("x", g.dim("in")), n, "W_in"), "ln", kind=kind)
    g.loss(g.linear(g.bias(h, "b_post", zero_init=True), g.dim("out"), "W_out"), CROSS_ENTROPY)
    _, (e,) = certificate.emit(lambda: derive_for(g, ADAM))
    law = assumptions.GAUSSIAN_INIT_DRAWS.name
    target = Var("mu", "b_post")
    report, = certificate.check([e])
    absent = ((), None, f"{law} not stated for the whole derivation")
    assert report.limit["gradient"] == absent
    assert law not in report.stated and all(law not in ps for _, ps in report.reads.values())

    fallback = "stated " + quote(assumptions.RANDOM_BACKWARD_INDEPENDENCE.name, safe="")
    lines = [line for line in e.text.split("\n") if not line.startswith(fallback)]
    token = quote(law, safe="")
    stated = certificate.rebound(e, lines + ["stated " + token])
    routed, = certificate.check([stated])
    assert not routed.limit["forward"][0] and routed.limit["gradient"] == (("b_post",), None, "")
    assert routed.verdicts[target] == "certified" and law in routed.reads[target][1]
    assert "b_post" in routed.covered
    dropped = _unstated(stated, {law}, None)
    assert dropped.limit["gradient"] == absent

    decided, = certificate.check([certificate.rebound(e, lines + ["stated " + token, f"decided {token} failed"])])
    assert decided.limit["gradient"] == ((), None, f"{law} listed as decided")
    for refused in (dropped, decided):
        assert "b_post" not in refused.covered
        assert any("no attained gradient path" in why for why in refused.rejected.values())
        assert refused.verdicts[target] == "certified"
        assert all(law not in ps for _, ps in refused.reads.values())


@needs_core
@pytest.mark.parametrize("relus", [0, 1, 2])
def test_feedback_at_the_readout_and_a_relu_at_an_atom(relus):
    """Direct feedback and its first ReLU are in class. A second ReLU sees an atom at zero."""
    g = Graph()
    n = g.dim("hidden", width=1)
    h = g.linear(g.linear(g.input("x", g.dim("in")), n, "W_in"), n, "W_h")
    y = g.norm(h, "scale")
    for i in range(relus):
        y = g.act(y, "relu", f"gate{i}")
    g.loss(g.linear(y, g.dim("out"), "W_out"), CROSS_ENTROPY)
    _, (e,) = certificate.emit(lambda: derive_for(g, ADAM))
    report, = certificate.check([e])
    if relus == 2:
        assert report.limit["forward"] == ((), None, "a relu VJP's argument may have an atom at zero")
    else:
        why = "no input-gauge invariance certificate for a map with a fixed positive floor"
        assert report.limit["forward"] == ((), None, "no op's init forward row is read through the master theorem")
        assert report.limit["backward"] == ((), None, why)
        reason = "no op with a matrix or vector parameter has a certified direct-seed cotangent"
        assert report.limit["gradient"] == ((), None, reason)


@needs_core
@pytest.mark.parametrize("fixed_first", [True, False])
def test_a_projection_reads_one_whole_feature_row_in_both_passes(fixed_first):
    """The two sides need not name the same dimension. A fixed digit may be on either side of the growing one."""
    g = Graph()
    d = g.dim("source", width=1, base_size=6)
    w = g.dim("target", width=1, base_size=2)
    f = g.dim("digit", base_size=3)
    shape = (f, w) if fixed_first else (w, f)
    x = g.bias(g.linear(g.input("x", g.dim("in")), d, "start"), "shift")
    y = g.linear(x, shape, "projection")
    g.loss(g.linear(g.act(y, "relu", "gate"), g.dim("out"), "read"), CROSS_ENTROPY)
    derv, (e,) = certificate.emit(lambda: derive_for(g, ADAM))
    report, = certificate.check([e])
    assert derv.scales["projection"].sigma.get("width") == Fraction(-1, 2)
    assert report.limit["forward"] == (("projection",), None, "")
    assert report.limit["gradient"] == (("start", "shift", "projection"), None, "")
    assert report.limit["backward"][:2] == ((), None)
    assert "lift across the LP's feasible set is unproved" in report.limit["backward"][2]
    target = Var("sigma", "projection")
    assert report.verdicts[target] == "certified"
    assert assumptions.GAUSSIAN_INIT_DRAWS.name in report.reads[target][1]
    with mock.patch.object(core, "available", lambda: False):
        unavailable, = certificate.check([e])
    assert not unavailable.limit and _verdict(unavailable, "sigma[projection]") == certificate.UNAVAILABLE
    if fixed_first:
        # Keep the unit batch/position axes: digit 0 must not be used as an absent readout coordinate.
        from tensor_engine.defn import reads, term
        features = term.features(shape)
        port = term.Input(term.laid_out(y, features), 0)
        wire, labels = reads.valued(g.tensors["gate"].producer, term.Defn(term.co("relu", port)), axes=features)
        vd = ";".join(certificate._size_source(g, certificate._label_size(g, lab)) for lab in labels)
        lines = _with_fields(e.text.splitlines(), "gate", vt=certificate.token(wire), vd=vd)
        assert labels[0].dim == f and lines != e.text.splitlines()
        leading, = certificate.check([certificate.rebound(e, lines)])
        assert leading.limit == report.limit
        assert leading.verdicts[target] == "certified"


@needs_core
@pytest.mark.parametrize("packed", [True, False], ids=["unit-digit", "square"])
@pytest.mark.parametrize("gain", [0.0, 1.0])
def test_projection_after_a_constant_gain_needs_a_nonzero_start(packed, gain):
    """The Gaussian substitution must not give W(0·x) a positive mean square, even at the row alone."""
    g = Graph()
    s = g.dim("source", width=1, base_size=6)
    f = g.dim("digit", base_size=1)
    g.init_laws["mult"] = "const"
    g.init_constants["mult"] = gain
    x = g.bias(g.linear(g.input("x", g.dim("in")), s, "start"), "shift")
    x = g.gain(x, "mult", dims=(s,))
    y = g.linear(x, (f, s) if packed else s, "projection")
    z = g.norm(y, "norm", gain=False)
    g.loss(g.linear(z, g.dim("out"), "read"), CROSS_ENTROPY)
    d, (e,) = certificate.emit(lambda: derive_for(g, ADAM))
    r, = certificate.check([e])
    law = assumptions.GAUSSIAN_INIT_DRAWS
    fwd = {assumptions.RANDOM_FORWARD_INDEPENDENCE.name, assumptions.VANISHING_Z_DOT.name}
    target = str(e.variables.index(Var("F", "projection")))
    row, = (i for i, why in enumerate(plants._of(e.text.splitlines(), "why ")) if why.split()[1:3] == ["rule", target])
    without_bound = _unstated(e, {assumptions.MULTIPLIER_SCALE_BOUNDS.name}, "mult")
    without_fwd = _unstated(e, fwd, "projection")
    assert row not in r.rejected and row not in without_bound.rejected
    if gain == 0:
        refusal = ((), None, "mult: a constant start needs a known nonzero value")
        assert r.limit["forward"] == without_bound.limit["forward"] == refusal
        assert law in d.stated and law.name in r.stated  # the matrix fans, not the rejected program
        assert core.ask("netsor-draws\n" + e.text) == "0"
        assert all(law.name not in premises for _, premises in r.reads.values())
        assert "linear_init_forward rests on random forward independence" in without_fwd.rejected[row]
    else:
        assert r.limit["forward"] == without_bound.limit["forward"] == (("projection",), None, "")
        assert law in d.stated and law.name in r.stated
        assert row not in without_fwd.rejected
        lawless = _unstated(e, {law.name}, None)
        assert lawless.rejected[row].endswith(f"linear_init_forward rests on {law.name}, not stated")


def _rejected_program(g, why, *, draw_stated):
    d, (e,) = certificate.emit(lambda: derive_for(g, ADAM))
    r, = certificate.check([e])
    law = assumptions.GAUSSIAN_INIT_DRAWS
    # A fully sized matrix states the same draw law for the backward bands independently of compilation.
    assert core.ask("netsor-draws\n" + e.text) == "0"
    assert (law in d.stated) is draw_stated
    assert (law in d.stated) == (law.name in r.stated) == (assumptions.MATRIX_FAN_SIZES in d.stated)
    assert set(r.limit) == {"forward", "backward", "gradient"}
    for rows, bound, reason in r.limit.values():
        assert not rows and bound is None and why in reason, r.limit
    assert all(law.name not in premises for _, premises in r.reads.values())
    return e


def _digit_projection(source, target, digit, *, seq=Mono(), share=False, partial=False, across=False):
    g = Graph(seq=seq)
    a = g.dim("a", width=1, base_size=source)
    b = g.dim("b", width=1, base_size=target)
    k = g.dim("k", base_size=digit)
    x = g.bias(g.linear(g.input("x", g.dim("in")), a, "start"), "shift")
    y = g.linear(x, (k, b), "projection")
    if share:
        y = g.linear(y, (k, g.dim("c", width=1, base_size=3)), "other")
    if partial:
        y = g.norm(y, "partial", over=(b,), gain=False)
    if across:
        over = Reduction.of(g, (Count(g.counts.seq), k, b), "rms", ((1, 2, 3), 4))
        y = g.norm(y, "rms", over=over, gain=False)
    g.loss(g.linear(g.act(y, "relu"), g.dim("out"), "read"), CROSS_ENTROPY)
    return g


@needs_core
@pytest.mark.parametrize("target,share", [(4, False), (2, True)])
def test_undeclared_digit_does_not_hide_inconsistent_products(target, share):
    """6 = 4k has no integral solution; 6 = 2k = 3k has no simultaneous solution."""
    _rejected_program(_digit_projection(6, target, None, share=share), "undeclared fixed digit", draw_stated=False)


@needs_core
@pytest.mark.parametrize("kind", ["rms", "layer"])
def test_the_core_compiles_past_a_norm_but_not_to_an_undeclared_different_width(kind):
    """Equal exponents alone would allow an execution with ff = 4d."""
    g = Graph()
    d = g.dim("d", width=1)
    x = g.norm(g.linear(g.input("x", g.dim("in")), d, "start"), "norm", kind=kind)
    y = g.linear(x, g.dim("ff", width=1), "W_post")
    g.loss(g.linear(y, g.dim("out"), "read"), CROSS_ENTROPY)
    _rejected_program(g, "undeclared width", draw_stated=False)


@needs_core
def test_a_partial_reduction_observes_the_fixed_digit():
    _rejected_program(_digit_projection(6, 2, 3, partial=True), "separately observed fixed digits", draw_stated=True)


@needs_core
@pytest.mark.parametrize("across", [False, True])
def test_a_renamed_mixed_ray_cannot_pack_the_projection(across):
    g = _digit_projection(6, 2, 3, seq=Mono.of(seq=1), across=across)
    e = _rejected_program(g.along({"width": 1, "seq": 1}), "sequence", draw_stated=True)
    assert "axis t" in e.text.splitlines()
    if across:
        assert " over=t:2 " in e.text


@needs_core
def test_two_packed_fans_and_several_fixed_digits_share_the_full_width():
    g = Graph()
    a = g.dim("a", width=1, base_size=12)
    b = g.dim("b", width=1, base_size=2)
    c = g.dim("c", width=1, base_size=4)
    f = g.dim("f", base_size=2)
    h = g.dim("h", base_size=3)
    x = g.bias(g.linear(g.input("x", g.dim("in")), a, "start"), "shift")
    y = g.linear(x, (h, b, f), "projection")
    v = g.linear(y, (c, h), "other")
    g.loss(g.linear(g.act(v, "relu"), g.dim("out"), "read"), CROSS_ENTROPY)
    d, (e,) = certificate.emit(lambda: derive_for(g, ADAM))
    r, = certificate.check([e])
    assert r.limit["forward"] == (("projection", "other"), None, "")
    assert r.limit["gradient"] == (("start", "shift", "projection", "other"), None, "")
    assert d.scales["other"].sigma.get("width") == Fraction(-1, 2)
    assert r.verdicts[Var("sigma", "other")] == "certified"
    assert assumptions.GAUSSIAN_INIT_DRAWS.name in r.stated


@needs_core
@pytest.mark.parametrize("reuse,reason", [
    (True, "does not divide"),
    (False, "unequal total widths need a rectangular program"),
])
def test_the_square_tape_requires_consistent_dimensions_and_equal_total_widths(reuse, reason):
    g = Graph()
    d = g.dim("d", width=1, base_size=None if reuse else 4)
    w = d if reuse else g.dim("w", width=1, base_size=3)
    f = g.dim("factor", base_size=2)
    x = g.linear(g.input("x", g.dim("in")), d, "start")
    y = g.linear(x, (f, w), "wide")
    g.loss(g.linear(y, g.dim("out"), "read"), CROSS_ENTROPY)
    _rejected_program(g, reason, draw_stated=not reuse)


@needs_core
@pytest.mark.parametrize("name, gradient", [("mlp2_relu", ("W_in", "b_in", "W_h1", "b_h1")),
                                            ("mlp3_tanh_nobias", ("W_in", "W_h1", "W_h2"))])
def test_a_gaussian_gate_chain_needs_no_backward_independence_or_homogeneous_logit_gain(name, gradient):
    """An init mark replaces the gradient premise, not the backward row's feasible-set lift."""
    _, (e,) = certificate.emit(lambda: derive_for(GRAPHS[name](), ADAM))
    report, = certificate.check([e])
    assert report.limit["gradient"] == (gradient, None, "")
    assert report.limit["backward"][:2] == ((), None)
    assert "lift across the LP's feasible set is unproved" in report.limit["backward"][2]
    backward = assumptions.RANDOM_BACKWARD_INDEPENDENCE.name
    assert all(backward not in premises for _, premises in report.reads.values())
    with mock.patch.object(core, "available", lambda: False):
        unavailable, = certificate.check([e])
    assert not unavailable.limit and not unavailable.reads
    for param in gradient:
        target = Var("mu", param)
        assert unavailable.verdicts[target] == certificate.UNAVAILABLE
        assert report.verdicts[target] == "certified"
        assert assumptions.GAUSSIAN_INIT_DRAWS.name in report.reads[target][1]


@needs_core
@pytest.mark.parametrize("suffix", [True, False])
def test_a_residual_join_stops_the_rule_tie_but_preserves_the_suffix(suffix):
    """The join passes a scaled seed to both inputs, not just W_h.
    A bias after the join reads only the readout rule."""
    g = Graph()
    n = g.dim("hidden", width=1)
    x = g.linear(g.input("x", g.dim("in")), n, "W_in")
    joined = g.add(x, g.linear(x, n, "W_h"), "join")
    y = g.bias(joined, "shift") if suffix else joined
    g.loss(g.linear(y, g.dim("out"), "W_out"), CROSS_ENTROPY)
    d, (e,) = certificate.emit(lambda: derive_for(g, ADAM))
    report, = certificate.check([e])
    point = next(line.split()[1:] for line in e.text.splitlines() if line.startswith("point "))
    assert d.scales["W_h"].mu.get("width") == Fraction(point[e.variables.index(Var("mu", "W_h"))])
    if not suffix:
        assert assumptions.RANDOM_BACKWARD_INDEPENDENCE.name in report.reads[Var("mu", "W_h")][1]
        assert report.limit["gradient"] == ((), None, "no eligible init output cotangent is tied to its rules' form")
        return
    assert report.limit["gradient"] == (("shift",), None, "")
    target = Var("mu", "shift")
    assert d.scales["shift"].mu.get("width") == Fraction(point[e.variables.index(target)])
    assert report.verdicts[target] == "certified"
    assert assumptions.GAUSSIAN_INIT_DRAWS.name in report.reads[target][1]
    assert assumptions.RANDOM_BACKWARD_INDEPENDENCE.name not in report.reads[target][1]
    # Keep the readout's valued contraction, but give its rule no scale increment.
    mismatch = _with_fields(e.text.splitlines(), "W_out", kind="bias")
    refused, = certificate.check([certificate.rebound(e, mismatch)])
    assert refused.limit["gradient"] == ((), None, "no eligible init output cotangent is tied to its rules' form")
    with mock.patch.object(core, "available", lambda: False):
        unavailable, = certificate.check([e])
    assert not unavailable.limit and unavailable.verdicts[target] == certificate.UNAVAILABLE


@needs_core
def test_the_core_refuses_a_loss_law_without_a_proved_gradient_and_keeps_the_forward_premises():
    report = plants._callable_loss(False)
    assert report.limit["forward"][0] == ()
    assert "loss law callable" in report.limit["forward"][2]
    assert any(assumptions.RANDOM_FORWARD_INDEPENDENCE.name in premises for _, premises in report.reads.values())


def _lookup(encoding, ids):
    """A lookup over a `table` of ``ids`` ids read by width-many uses per example, under two relu layers, with Adam."""
    g = Graph()
    table, out, d = g.dim("table", **ids), g.dim("out"), g.dim("d_model", width=1)
    h = g.linear(g.input("ids", table, encoding=encoding), d, "table", uses=Mono.of(width=1))
    h = g.linear(g.act(h, "relu", name="a"), d, "hid")
    g.loss(g.linear(g.act(h, "relu", name="b"), out, "head"), CROSS_ENTROPY)
    return certificate.emit(lambda: derive_for(g, ADAM), ADAM)[1][0]


@needs_core
def test_a_lookups_read_share_is_the_cores_from_its_counts_and_law():
    """`Cert.lookupShare`: position ids fixed in number but read by growing uses are not distinct, so the core decides
    no share (some id holds Theta(1) of them, not the engine's 1 / uses) and the gradient is refused; growing one-hot
    ids whose share falls rest on the uniform id law, reported among the gradient's premises; the same counts read as
    distinct position ids (each of the uses its own position) rest on no law."""
    fixed = _lookup(POSITION_INDEX, {})
    report, = certificate.check([fixed])
    assert report.step_blockers["grad", "table"] == ("read_share", True)
    growing = _lookup(ONE_HOT, {"width": 1})
    report, = certificate.check([growing])
    law = assumptions.UNIFORM_GROWTH.name
    assert report.steps["grad", "table"] == "certified" and law in report.step_reads["grad", "table"][1]
    op = next(line for line in growing.text.split("\n") if " lookup_ids=width:1 " in line)
    distinct = op.replace(" enc=one_hot ", " enc=position_index ").replace(" positions=1 ", " positions=width:1 ")
    assert distinct != op
    lines = [distinct if line == op else line for line in growing.text.split("\n")]
    report = plants._checked(lines, frozenset(), rebound=True, of=lambda: growing)
    assert report.steps["grad", "table"] == "certified" and law not in report.step_reads["grad", "table"][1]


@needs_core
def test_the_core_decides_lookup_input_whatever_the_op_line_says():
    """An op line's `selects` (the engine's `is_lookup_input`) is not read: lookup_mlp's what-if is the same with every
    op line claiming the opposite."""
    _, (e,) = _lookup_steps()
    flip = {"selects=1": "selects=0", "selects=0": "selects=1"}
    lines = [re.sub(r"selects=[01]", lambda m: flip[m.group(0)], line) if line.startswith("op ") else line
             for line in e.text.split("\n")]
    assert lines != e.text.split("\n")
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    flipped, = certificate.check([replace(e, text="\n".join(lines), bound_digest=bound)], certificate.DECIDED)
    report, = certificate.check([e], accept=certificate.DECIDED)
    assert flipped.verdicts == report.verdicts and flipped.rejected == report.rejected
    assert flipped.steps == report.steps
    assert any(verdict == "certified" for verdict in report.verdicts.values())


_NONCANCELLING = "change terms not anticorrelated"
_UNREAD = r"call \d+: \S+'s reading is not shown attained"


def _unread(report):
    return {m for why in report.rejected.values() for m in re.findall(_UNREAD, why)}


@needs_core
def test_a_lower_change_replay_keeps_its_attained_terms_only_on_the_noncancellation_premise():
    """A dense layer's update acts on a changed input: the grown part's roles have no attained row, so its lower
    replay keeps the own update's term alone, resting on `change terms not anticorrelated`. Unstated, the replay is
    refused for every step."""
    _, e = _emitted()
    stated, = certificate.check([e], certificate.DECIDED)
    assert not _unread(stated) and all(verdict == "certified" for verdict in stated.verdicts.values())
    assert _NONCANCELLING in e.text.replace("%20", " ")
    lines = [line for line in e.text.split("\n") if line != "stated " + _NONCANCELLING.replace(" ", "%20")]
    assert len(lines) < len(e.text.split("\n"))
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    unstated, = certificate.check([replace(e, text="\n".join(lines), bound_digest=bound)], certificate.DECIDED)
    assert any("sign_update_coherence's reading is not shown attained" in why for why in unstated.rejected.values())
    assert not any(verdict == "certified" for verdict in unstated.verdicts.values())


@needs_core
def test_a_bias_change_read_in_a_lower_row_is_credited_on_the_noncancellation_premise():
    """A bias's change (`add_bound`) read in a lower-bound row is credited by the claim's lower credit on
    `change terms not anticorrelated`; with the premise unstated, the lower condition of its credit, the read is refused
    and fewer rows are justified."""
    _, (e,) = certificate.emit(lambda: derive_for(M.mlp(zero_bias=False), ADAM))
    stated, = certificate.check([e], certificate.DECIDED)
    assert any("add_bound" in claims for claims, _ in stated.reads.values())
    assert not any("add_bound" in why for why in stated.rejected.values()), _rejections(stated)
    lines = [line for line in e.text.split("\n") if line != "stated " + _NONCANCELLING.replace(" ", "%20")]
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    unstated, = certificate.check([replace(e, text="\n".join(lines), bound_digest=bound)], certificate.DECIDED)
    assert any(f"the lower condition {_NONCANCELLING} is not stated" in why for why in unstated.rejected.values())
    assert unstated.rows[0] < stated.rows[0]


@needs_core
def test_attends_forward_rows_rest_on_its_stated_value_independence():
    """`attend_mean_plus_noise`'s identity needs the values a common part plus pairwise-uncorrelated noise: attend
    states `value independence`, which credits its forward rows; unstated at attend, they are refused."""
    _, (e,) = _attention_block(own_values=True)
    premise = assumptions.VALUE_INDEPENDENCE.name
    stated, = certificate.check([e], certificate.DECIDED)
    assert not any("attend_mean_plus_noise" in why for why in stated.rejected.values()), _rejections(stated)
    without = _unstated(e, {premise}, "attn")
    assert any(f"attend_mean_plus_noise rests on {premise}, not stated" in why for why in without.rejected.values())


def _gated() -> Graph:
    """Two maps of one normed input multiplied, one gated by silu: the factors share their input."""
    g = Graph()
    d, ff = g.dim("d_model", width=1), g.dim("d_ff", width=1)
    x = g.norm(g.linear(g.input("x", g.dim("d_in")), d, "W_in"), "ln", gain=False)
    u = g.mul(g.act(g.linear(x, ff, "W1"), "silu", name="gate"), g.linear(x, ff, "W3"), "glu")
    g.loss(g.linear(u, g.dim("d_out"), "W2"), MSE)
    return g


@cache
def _gated_emitted() -> certificate.Emitted:
    return certificate.emit(lambda: derive_for(_gated(), ADAM))[1][0]


@needs_core
def test_a_shared_input_product_reads_the_monomial_law_and_rebuilds_its_attained_change_without_the_gate():
    """The engine reads the factors' monomial law on its stated premises; the core gives `mul_forward`'s independence
    way to them (`Generated.momentAlternatives`), and rebuilds the product's attained change with the gate's change,
    which has no attained part (no `A` variable), read absent (`recipeCall`). Everything certifies; with
    `monomial scales` unstated at the product its forward row is refused, the monomial exponent's call first."""
    e = _gated_emitted()
    report, = certificate.check([e])
    names = {line.split(" ", 3)[3] for line in e.text.split("\n") if line.startswith("var ") and " A" in line}
    assert "glu" in names and "gate" not in names, names
    assert report.verdicts and set(report.verdicts.values()) == {"certified"}, report.verdicts
    assert not any("mul_forward" in why for why in report.rejected.values()), _rejections(report)
    without = _unstated(e, {assumptions.MONOMIAL_SCALES.name}, "glu")
    assert any(f"monomial_exponent rests on {assumptions.MONOMIAL_SCALES.name}, not stated" in why
               for why in without.rejected.values())
    assert without.rows[0] < report.rows[0]


@needs_core
def test_a_lower_replay_shows_its_upper_claims_attained_only_on_its_lower_conditions():
    """The product's attained change bounds its recipe's demand only where `mul_delta`'s lower conditions are stated at
    the product (`Core/Cert.lean`'s `lowerUnmet` gates `upperOn`, as the witness): with `product change moments`
    withdrawn there, the surviving `a db` role does not witness the demand."""
    without = _unstated(_gated_emitted(), {assumptions.PRODUCT_CHANGE_MOMENTS.name}, "glu")
    assert any(f"the lower condition {assumptions.PRODUCT_CHANGE_MOMENTS.name} is not stated" in why
               for why in without.rejected.values()), _rejections(without)
    assert not any(verdict == "certified" for verdict in without.verdicts.values())


@needs_core
def test_an_attained_change_rereads_no_role_without_an_attained_row():
    """An identity mlp's hidden changes are attained, so Adam's next layers act on attained changes: the engine's
    attained re-run drops the grown part's and the init weight's action on them (roles no attained row covers, as the
    core's lower replay does), so every row it emits has a replayed term, and keeps their own updates' action."""
    d, (e,) = certificate.emit(lambda: derive_for(M.mlp(act="identity"), ADAM))
    report, = certificate.check([e], certificate.DECIDED)
    assert not plants._w_h1_unreplayed(report, lambda: e, ("W_h1", "W_out")), report.rejected
    assert set(report.verdicts.values()) == {"certified"}
    # the own updates' actions stay attained
    outputs = [op.output.name for op in d.graph.ops if op.param is not None and op.param.name in ("W_h1", "W_out")]
    assert len(outputs) == 2 and all(d.attained_delta[t] is not None for t in outputs), d.attained_delta


@needs_core
@pytest.mark.parametrize("encoding", [ONE_HOT, DENSE])
def test_a_sign_update_on_an_unchanged_or_a_changed_input_is_attained(encoding):
    """The own update dW x is attained under the stated conditional Gaussian coherence (one-hot or dense input), so the
    first layer's desideratum is covered; the next layer's input changes, and its replay keeps the own update alone."""
    g = Graph()
    d, n = g.dim("in"), g.dim("hidden", width=1)
    g.loss(g.linear(g.act(g.linear(g.input("x", d, encoding=encoding), n, "W"), "relu"), g.dim("out"), "V"), MSE)
    _, (e,) = certificate.emit(lambda: derive_for(g, ADAM))
    report, = certificate.check([e], certificate.DECIDED)
    assert "W" in report.covered, report.rejected
    assert not _unread(report) and all(verdict == "certified" for verdict in report.verdicts.values())
    updates = [ps for claims, ps in report.reads.values() if "sign_update_coherence" in claims]
    assert updates and all({"conditionally Gaussian update coherence", _NONCANCELLING} <= set(ps) for ps in updates)


@needs_core
def test_the_core_decides_update_structure_whatever_st_says():
    """Every parameter has an `xf` line, and the `st` entries are not read: mlp's strict check is the same with every
    entry flipped between sign and aligned."""
    _, e = _emitted()
    lines = e.text.split("\n")
    assert {line.split()[1] for line in lines if line.startswith("xf ")} == set(M.mlp().params)
    flip = {"sign": "aligned", "aligned": "sign"}

    def st(m):
        return re.sub(r"(?<=>)(sign|aligned)\b", lambda h: flip[h.group(0)], m.group(0))
    flipped_lines = [re.sub(r" st=\S+", st, line) if line.startswith("assume ") else line for line in lines]
    assert flipped_lines != lines
    bound = certificate.digest([line for line in flipped_lines if line.startswith(certificate.BOUND)])
    flipped, = certificate.check([replace(e, text="\n".join(flipped_lines), bound_digest=bound)])
    report, = certificate.check([e])
    assert flipped.verdicts == report.verdicts and flipped.rejected == report.rejected
    assert not any("update structure" in why for why in [*report.rejected.values(), *report.verdicts.values()])


@needs_core
@pytest.mark.parametrize("optimizer", [MUON, SHAMPOO], ids=["muon", "shampoo"])
def test_a_flat_steps_rank_premises_reach_the_stated_lines(optimizer):
    """The core's flat rank is the declared cap (`RankSpec`), whose reading rests on its transform's counted-rank
    premises: on mlp each flat parameter states its own (Shampoo's full_rank_gradient; polar Muon, rank-free, none),
    the certificate carries them as `stated` lines, and W_h1's rows replay. The checker does not tie them to the
    rows: they are echoed, not checked."""
    graph = M.mlp()
    geometry = param_geometry.param_geometry(graph)
    derivation, (emitted,) = certificate.emit(lambda: derive_for(graph, optimizer))
    report, = certificate.check([emitted], accept=certificate.DECIDED)
    reached = set()
    for name, p in graph.params.items():
        if optimizer.structure_for(p, geometry[name]) == Structure.FLAT:
            premises = {s.name for s in optimizer.transform_for(p, geometry[name]).assumes if s.counted_rank}
            assert premises <= {s.name for s in derivation.param_stated[name]} & set(report.stated), name
            reached |= premises
    assert bool(reached) == (optimizer is SHAMPOO), reached
    assert not plants._w_h1_unreplayed(report, lambda: emitted)


def _unbuilt_unstated(e, accept=frozenset()):
    """``e`` checked with `UNBUILT_CHANGE_INDEPENDENCE` not stated."""
    name = certificate.token(assumptions.UNBUILT_CHANGE_INDEPENDENCE.name)
    lines = [line for line in e.text.splitlines() if line.split()[:2] != ["stated", name]]
    return plants._checked(lines, accept, rebound=True, of=lambda: e)


def _forward_row(e, name):
    i = next(i for i, v in enumerate(e.variables) if str(v) == f"F[{name}]")
    return next(r for r, why in enumerate(plants._of(e.text.splitlines(), "why ")) if why.startswith(f"why rule {i} "))


@needs_core
def test_empty_and_dash_names_preserve_edges_and_singleton_reports():
    g = Graph()
    x, d = g.dim("x"), g.dim("d", width=1)
    h = g.linear(g.input("", x), d, "-")
    g.loss(g.linear(h, x, "again", shared="-", scale=None))
    _, (e,) = certificate.emit(lambda: derive_for(g, ADAM))
    report = _unbuilt_unstated(e)
    assert report.indep == ("-",)
    assert assumptions.UNBUILT_CHANGE_INDEPENDENCE.name in report.rejected[_forward_row(e, "-")]


@needs_core
def test_depth_tied_draw_feeds_its_own_input_through_the_stream():
    g = Graph()
    vocab, k, d = g.dim("vocab"), g.dim("k"), g.dim("d", width=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=Mono.of(depth=1))
    a = g.linear(h, k, "W")
    y = g.linear(a, d, "W_up", shared="W", scale=None)
    h = g.residual(h, y, "res", scale=Mono.of(depth=-1))
    g.loss(g.linear(h, vocab, "head"))
    g.tie_depth("W")
    _, (e,) = certificate.emit(lambda: derive_for(g, ADAM))
    report = _unbuilt_unstated(e, frozenset({"split reads"}))
    assert set(report.indep) == {"embed", "head"}
    assert "reads init coherence" in report.rejected[_forward_row(e, "W")]
    # Accept the coherence read to reach each use's premises: W_up reads the forward premises on their statement for
    # it (decided at head only), head on the core's independence; left unstated for W_up, its row rests on them.
    accept = frozenset({"split reads", "init coherence"})
    rows = _unbuilt_unstated(e, accept).rejected
    premises = (assumptions.RANDOM_FORWARD_INDEPENDENCE.name, assumptions.VANISHING_Z_DOT.name)
    for use in ("W_up", "head"):
        row = rows[_forward_row(e, use)]
        assert assumptions.UNBUILT_CHANGE_INDEPENDENCE.name in row and not any(p in row for p in premises), use
    dropped = {f"stated {certificate.token(p)} W_up" for p in premises}
    assert dropped <= set(e.text.splitlines())
    lines = [line for line in e.text.splitlines() if line not in dropped]
    row = plants._checked(lines, accept, rebound=True, of=lambda: e).rejected[_forward_row(e, "W_up")]
    assert any(p in row for p in premises)


@needs_core
@pytest.mark.parametrize("model", ZOO)
def test_the_cores_coverage_and_forward_independence_are_within_the_engines(model):
    """Compare each solve's decided ops and non-lazy coverage with the engine's under the same init."""
    derivation, lexes, emitted = _emit_zoo(model)
    facts = measurable.analyse(derivation.graph, provenance.zero_set(derivation))
    independent = {op.output.name for op in derivation.graph.ops
                   if op.param is not None and measurable.independent_where_read(facts, op)}
    assert len(lexes) == len(emitted)
    for lex, report in zip(lexes, certificate.check(emitted, certificate.DECIDED)):
        engine = {d.why.removesuffix("'s own change is not below its init scale") for d in lex.desiderata
                  if d.family == "non_lazy"}
        assert set(report.indep) == independent
        core_ = set(report.covered)
        assert core_ <= engine, core_ - engine
        if model == "mlp":
            # The core covers W_in, a lookup of the declared one-hot input, the relu outputs' attained change, and the
            # biases (their grown parts and gradient sums attained given the stated premises). W_h1's and W_out's
            # rows compare their attained terms alone (their changes read propagation_split, `Build.attained_compared`):
            # the core rebuilds an op's rows from all its own-change terms only, so it leaves them uncovered.
            assert core_ == {"W_in", "b_in", "b_h1", "b_out", "h0", "h1"}
            assert engine - core_ == {"W_h1", "W_out"} == set(derivation.attained_compared)


@cache
def _tanh():
    return certificate.emit(lambda: derive_for(M.mlp(act="tanh", biases=False), ADAM))[1][0]


@cache
def _stack_chain() -> list:
    return certificate.emit(lambda: derive_for(M.prenorm_mlp_stack(), ADAM))[1]


def _stack():
    return _stack_chain()[0]


def _rejections(report) -> set[str]:
    return {verdict for verdict in report.verdicts.values() if verdict != "certified"}


@needs_core
def test_listing_the_cores_proposals_leaves_the_certified_reads_of_a_transformer_unchanged():
    """`_redual` bounds each target over the solve's own accepted rows first: the rows `relaxed` appends move no
    certified coefficient's claims, premises or fragment."""
    raw = _transformer_raw()
    with mock.patch.object(certificate, "relaxed", lambda emitted: emitted):
        base = certificate.check(certificate.redual(raw))
    for old, new in zip(base, certificate.check(certificate.redual(raw))):
        for v, verdict in old.verdicts.items():
            if verdict == "certified":
                assert new.verdicts[v] == verdict and new.reads.get(v) == old.reads.get(v), v
                assert new.fragment.get(v) == old.fragment.get(v), v


@cache
def _heads_split_emitted(rotated=True):
    """Split heads, optionally rotate q/k, regroup and share v. Withhold
    the lookup declaration: only the actual column action can supply it."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("model", base_size=64, width=1)
    nh, f = g.dim("heads", base_size=4, width=1), g.dim("feature", base_size=16)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    if rotated:
        h = g.add(g.linear(h, d, "write"), h, "carry")
    x = g.norm(h, "norm")
    q, k = (g.reshape(g.linear(x, d, f"W_{c}"), (nh, f), f"{c}_heads") for c in "qk")
    if rotated:
        q, k = (g.rope(t, name, over=f) for t, name in [(q, "left"), (k, "right")])
    flat = g.linear(x, g.dim("small", base_size=32, width=1), "W_v")
    heads = g.reshape(flat, (g.dim("kv", base_size=2, width=1), f), "unflatten")
    v = g.expand(heads, (nh, f), "replicate", new=())
    scores = g.contract(q, k, over=f, name="scores")
    o = g.reshape(g.attend(g.softmax(scores, "probs"), v, "avg"), (d,), "merge")
    g.loss(g.linear(g.add(h, g.linear(o, d, "W_o"), "res"), vocab, "unembed"), CROSS_ENTROPY)
    e, = certificate.emit(lambda: derive_for(g, ADAM), ADAM)[1]
    lines = [line.replace(" ov=L ", " ov=_ ") if " out=embed " in line else line for line in e.text.splitlines()]
    assert lines != e.text.splitlines()
    return certificate.rebound(e, lines)


@cache
def _frozen_heads():
    """Test the gradient at the same initialization without solving for updates.
    Block parity does not settle the independent attained-change rows."""
    e = _heads_split_emitted()
    keep = {i: v for i, v in enumerate(e.variables) if v.kind in ("F", "sigma")}
    slots = {i: k for k, i in enumerate(keep)}
    values = next(line for line in e.text.splitlines() if line.startswith("point ")).split()[1:]
    pins = {slots[i]: e.solution[i] for i, v in keep.items() if v.kind == "sigma"}
    lines = []
    for line in e.text.splitlines():
        if line.startswith("op "):
            lines.append(line.replace(" tr=1 ", " tr=0 "))
        elif line.startswith(("axis ", "assume ", "xf ", "stated ", "decided ", "coef grad W_q ")):
            lines.append(line)
        elif line.startswith("call ") and line.split()[2] == "forward":
            xs = line.split(" xs=")[1].split()[0]
            if any(e.variables[int(i)].kind != "F" for i in re.findall(r"\$(\d+)", xs)):
                continue
            frozen = re.sub(r" (mu|grown)=\S+", r" \1=_", line)
            lines.append(re.sub(r"\$(\d+)", lambda m: f"${slots[int(m[1])]}", frozen))
    for k, v in enumerate(keep.values()):
        lines.append(f"var {k} {v.kind} {v.owner}")
        if k in pins:
            lines.extend([f"given {k} {pins[k]}", f"pin {k}"])
        else:
            lines.extend([f"row 0 {k}:1", f"why bound {k}"])
    lines.append("point " + " ".join(values[i] for i in keep))
    steps = {("grad", "W_q"): e.steps["grad", "W_q"]}
    return certificate.rebound(certificate.Emitted("", list(keep.values()), "", pins, steps), lines)


def _head_gradient(e):
    return certificate.check([e])[0].steps["grad", "W_q"]


_NON_LAZY = "stated " + quote("non-lazy tensor at ", safe="")     # a stated non-lazy member's line


def _embeddings(same: bool) -> Graph:
    """Token and position embeddings added (or one embedding added to itself), normed and read out."""
    g = Graph(seq=Mono.of(seq=1))
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    a = g.linear(g.input("tokens", vocab), d, "wte")
    b = a if same else g.linear(g.input("positions", g.dim("ctx"), encoding=POSITION_INDEX), d, "wpe")
    g.loss(g.linear(g.norm(g.add(a, b, "embed"), "ln"), vocab, "head"), CROSS_ENTROPY)
    return g


def _two_embeddings(second: str) -> Graph:
    """Two normed embedding sums added and normed again: wte + wpe each, the second pair's addends independent
    lookups (``"two"``) or one lookup added to itself (``"same"``)."""
    g = Graph(seq=Mono.of(seq=1))
    vocab, d, ctx = g.dim("vocab"), g.dim("d_model", width=1), g.dim("ctx")

    def embedding(tag, same):
        a = g.linear(g.input("tokens" + tag, vocab), d, "wte" + tag)
        b = a if same else g.linear(g.input("positions" + tag, ctx, encoding=POSITION_INDEX), d, "wpe" + tag)
        return g.norm(g.add(a, b, "embed" + tag), "ln" + tag, gain=False)

    total = g.add(embedding("1", False), embedding("2", second == "same"), "total")
    g.loss(g.linear(g.norm(total, "ln_total", gain=False), vocab, "head"), CROSS_ENTROPY)
    return g


def _attend_calls(text):
    """The `call k` labels of the calls of ops reading a second operand (attend's scores)."""
    lines = text.split("\n")
    ops = {line.split()[1] for line in plants._of(lines, "op ") if "reads=-" not in line}
    return {f"call {k}" for k, line in enumerate(plants._of(lines, "call ")) if line.split()[1] in ops}


def _summed_attention(growing: bool = False, dense_values: bool = False, growing_head_dim: bool = False,
                      residual: bool = False) -> Graph:
    """One pre-norm attention block over the normed sum of a token and a position lookup; ``growing``: over a growing
    number of positions; ``growing_head_dim``: its head size growing; ``dense_values``: its values a map of a normed dense
    input of their own; ``residual``: the sum first joined by a map of its norm."""
    g = Graph(seq=Mono.of(seq=1)) if growing else Graph()
    vocab, ctx, d = g.dim("vocab"), g.dim("ctx", **({"seq": 1} if growing else {})), g.dim("d_model", width=1)
    heads, head_dim = (g.dim("heads", **({} if growing_head_dim else {"width": 1})),
                       g.dim("head_dim", **({"width": 1} if growing_head_dim else {})))
    h = g.add(g.linear(g.input("tokens", vocab), d, "wte"),
              g.linear(g.input("positions", ctx, encoding=POSITION_INDEX), d, "wpe"), "embed")
    if residual:
        h = g.add(h, g.linear(g.norm(h, "ln0"), d, "W_m"), "res0")
    a = g.norm(h, "ln")
    own = g.norm(g.linear(g.input("feat", vocab, encoding="dense"), d, "W_f"), "ln_v") if dense_values else a
    q, k = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qk")
    v = g.linear(own, (heads, head_dim), "W_v")
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    o = g.reshape(g.attend(g.softmax(scores, "probs"), v, "attn"), (d,), "merge")
    g.loss(g.linear(g.norm(g.add(h, g.linear(o, d, "W_o"), "res"), "ln_f"), vocab, "head"), CROSS_ENTROPY)
    return g


@cache
def _summed_emitted(growing: bool = False, dense_values: bool = False, growing_head_dim: bool = False,
                    residual: bool = False, over: bool = False) -> list:
    emit = plants.over_claimed if over else certificate.emit
    return emit(lambda: derive_for(_summed_attention(growing, dense_values, growing_head_dim, residual), ADAM))[1]


def _attend_rejections(edit=None, **variant) -> str:
    """The rejections at attend's calls of the summed attention ``variant``'s certificate (its lines edited by
    ``edit``), joined."""
    emitted = _summed_emitted(**variant)[0]
    lines = emitted.text.split("\n")
    lines = lines if edit is None else [edit(line) for line in lines]
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    report, = certificate.check([certificate.Emitted("\n".join(lines), emitted.variables, bound, emitted.solution)])
    attend = {line.split()[1] for line in plants._of(lines, "op ") if " kind=attend " in line}
    calls = {f"call {k}" for k, line in enumerate(plants._of(lines, "call ")) if line.split()[1] in attend}
    return "\n".join(why for why in report.rejected.values() if why.split(":")[0] in calls)


def _context(assumptions: Assumptions, channel: str):
    return SimpleNamespace(assumptions=assumptions, channel=channel, deviation_axis=None, tied=False, feeds=[],
                           deviation=lambda t, axis: None)


def _zero_bias_residual() -> Graph:
    """An embedding plus a zero-init bias of a linear of it, normed: the sum equals the embedding at init."""
    g = Graph(seq=Mono.of(seq=1))
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    x = g.linear(g.input("tokens", vocab), d, "wte")
    delta = g.bias(g.linear(g.norm(x, "ln", gain=False), d, "w"), "b", zero_init=True)
    g.loss(g.linear(g.norm(g.add(x, delta, "res"), "ln_res", gain=False), vocab, "head"), CROSS_ENTROPY)
    return g


@cache
def _zero_bias_emitted() -> certificate.Emitted:
    return certificate.emit(lambda: derive_for(_zero_bias_residual(), ADAM))[1][0]


def _zero_bias_cert(fault: str | None, drop: tuple[str, ...] = ()) -> certificate.Emitted:
    """The zero-bias residual's certificate without lines starting with ``drop``; ``fault`` plants a field of the bias op
    (`law=gaussian`: drawn, not zero; `mapped=1`: read through a value map; `kind=linear`: no `add_forward` rule), after which the bias is no x + 0."""
    e = _zero_bias_emitted()
    lines = [line for line in e.text.split("\n") if not line.startswith(drop)]
    assert any(" law=zero " in line for line in lines if line.startswith("op ") and " kind=bias " in line)
    if fault is not None:
        key, value = fault.split("=")
        lines = [re.sub(rf" {key}=\S+", f" {fault}", line, count=1) if line.startswith("op ") and " kind=bias " in line
                 else line for line in lines]
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    return certificate.Emitted("\n".join(lines), e.variables, bound, e.solution)


@needs_core
def test_a_lookup_led_average_short_of_its_replayed_scale_refuses_the_steps_reading_it():
    """`ledFault`: the transformer's second attention average is lookup-led (its values a norm of the embedding plus
    the first block's maps). With the embedding's init scale and the normed sum's `F` lowered at x*, `F` still passes
    `ledTied`, but the lookup falls short of the sum's replayed scale, so a gradient reading it (W_q1's) is refused.
    The planted x* also violates recipe rows, so the test pins the rejection family `ledFault` gives (clean case: the
    transformer test above certifies W_q1's gradient)."""
    e = _transformer()
    lines = e.text.split("\n")
    at = next(i for i, line in enumerate(lines) if line.startswith("point "))
    point = lines[at].split()[1:]
    for v, by in (("sigma", "embed"), -1 / 2), (("F", "res_mlp0"), -5):
        i = next(i for i, var in enumerate(e.variables) if (var.kind, var.owner) == v)
        point[i] = str(Fraction(point[i]) + Fraction(by))
    lines[at] = " ".join(["point", *point])
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    report, = certificate.check([replace(e, text="\n".join(lines), bound_digest=bound)])
    assert report.step_blockers["grad", "W_q1"] == ("lookup share", True), report.steps["grad", "W_q1"]
