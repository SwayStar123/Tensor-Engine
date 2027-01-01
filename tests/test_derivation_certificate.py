"""The derivation certificate boundary: capture, emission, verdicts and what-ifs against the engine."""
from __future__ import annotations

import base64
import math
import re
import struct
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from urllib.parse import quote, unquote

import pytest

from tensor_engine import (ADAM, MUON, Graph, Mono, assumptions, certificate, claims, core, derive_for, measurable,
                           param_geometry, parameterize, primitives, provenance, rulecheck_fields, rules, solve,
                           term_witness)
from tensor_engine.assumptions import (ATTAINED_GROWN_ACTION_ON_A_NEW_VECTOR, Assumptions, Decided, Decision, Structure,
                                      attained_divisors)
from tensor_engine.calculus import SGD, SHAMPOO, Chain, Identity, MemoryClass
from tensor_engine.claims import rests
from tensor_engine.claims import solver_certificates as sc
from tensor_engine.exponents import Var
from tensor_engine.frontend import ParameterMap
from tensor_engine.defn import reads, scalar, term
from tensor_engine.defn.canonical import rebuild
from tensor_engine.defn.memo import term_for
from tensor_engine.primitives.position_reduce import INDEPENDENT_POSITIONS
from tensor_engine.primitives.rope import rotary
from tensor_engine.graph import DENSE, ONE_HOT, POSITION_INDEX
from tensor_engine.objectives import CROSS_ENTROPY, MSE
from tensor_engine.model_zoo import models as M
from tests.derivation_grid import GRAPHS
from tests.plants import certificate as plants
from tests.tp_primitive_cases import pairwise_scores
from tools.derivation_certificate import ZOO, checked

CREDIT = ("credit propagation_split", True)
ACCEPTED_CREDIT = frozenset({CREDIT[0]})  # what-if: the rows read propagation_split, credited only under its unstated canonical built part
needs_core = pytest.mark.skipif(not core.available(), reason="the verified core is not built (tools/build_core.py)")
PLAIN_SGD = Chain(Identity(memory_class=MemoryClass.FIXED, form=None), "sgd")     # momentum-free: `plain`


@cache
def _emitted():
    derivation, (emitted,) = certificate.emit(lambda: derive_for(M.mlp(), ADAM))
    return derivation, emitted


@needs_core
def test_clean_certifies_the_derivations_exponents():
    derivation, emitted = _emitted()
    report, = certificate.check([emitted], accept=certificate.DECIDED | certificate.TRUSTED)
    certified = [v for v, verdict in report.verdicts.items() if verdict == "certified"]
    assert certified, report.verdicts
    point = [line for line in emitted.text.split("\n") if line.startswith("point ")][0].split()[1:]
    for v in certified:
        assert getattr(derivation.scales[v.owner], v.kind).get("width") == Fraction(point[emitted.variables.index(v)])
    sent, = certificate.check([emitted], certificate.TRUSTED)
    assert all(verdict == "certified" for verdict in sent.verdicts.values()), sent.verdicts


@needs_core
def test_the_witness_reads_as_the_strict_check_does():
    """`witness` reads the certificate as the strict check does (`Core/Trust.lean`): a no-safe trusted value the check
    blocks every coefficient on leaves `accepted` false, naming it."""
    _, emitted = _emitted()
    lines = [line.replace(" budget=1 ", " budget=width:-1 ", 1) if " out=W_in " in line else line
             for line in emitted.text.split("\n")]
    reply = core.ask("witness\n" + "\n".join(lines)).split("\n")
    assert reply[0].startswith("accepted false: W_in: budget=width:-1 is a Python analysis"), reply


@needs_core
def test_the_hint_requests_feed_no_verdict():
    """The overlap, moment, product and pass requests read the wire as sent: their replies only choose the premises
    the engine states, and the check decides each discharge on its own reading (`Cert.discharged`). An engine told
    the core shows orthogonal addends at every bias leaves the premise unstated, and certifies nothing more."""
    biases = {"b_in", "b_h1", "b_out"}
    with mock.patch.object(core, "moment_facts", lambda lines: dict.fromkeys(biases, "orthogonal addends")):
        _, (told,) = certificate.emit(lambda: derive_for(M.mlp(), ADAM))
    assert not any(line.startswith("stated orthogonal%20addends") for line in told.text.split("\n"))
    sent, = certificate.check([told], certificate.TRUSTED)
    clean, = certificate.check([_emitted()[1]], certificate.TRUSTED)
    certified = {v for v, verdict in sent.verdicts.items() if verdict == "certified"}
    assert certified <= {v for v, verdict in clean.verdicts.items() if verdict == "certified"}


@needs_core
def test_the_strict_check_names_the_trusted_keys_a_verdict_rests_on_and_accepting_them_restores_it():
    """`Core/Trust.lean`: mlp's exponents certify only with Python's analyses read as sent (`TRUSTED`); the strict check
    names a `trusted <key>` family at each (its first substituted key), and accepting the families it names, in turn
    (`tools/cert_whatif.py`'s stacks), restores those verdicts."""
    _, emitted = _emitted()
    accept, rounds = frozenset(), 0
    while named := {f for f, _ in certificate.check([emitted], accept)[0].blockers.values()} - accept:
        assert all(f.startswith("trusted ") for f in named), named
        accept, rounds = accept | named, rounds + 1
    walked, = certificate.check([emitted], accept)
    sent, = certificate.check([emitted], certificate.TRUSTED)
    assert rounds and walked.verdicts == sent.verdicts


@cache
def _transformer_raw() -> list:
    """The transformer's certificate as emitted before `redual`."""
    with mock.patch.object(certificate, "redual", lambda emitted: emitted):
        return certificate.emit(lambda: derive_for(M.transformer(), ADAM), ADAM)[1]


@cache
def _transformer() -> certificate.Emitted:
    return certificate.redual(_transformer_raw())[0]


@needs_core
def test_a_transformer_certifies_with_a_norms_exact_minimum_and_a_trained_witness():
    """With Python's analyses read as sent (`TRUSTED`): the norm's saturated change is an exact minimum `M` (no replay
    term holds it: the masked LP never reads it) and its scores read the softmax below the gain at init, witnessed by
    `W_q`'s attained update (`Cert.changeWitness`). Its second block's queries read a lookup-led average whose lookup
    reaches the sum's replayed scale (`ledFault`), so their gradient certifies."""
    e = _transformer()
    sent, = certificate.check([e], certificate.TRUSTED)
    assert all(verdict == "certified" for verdict in sent.verdicts.values()), sent.verdicts
    assert sent.steps["grad", "W_q1"] == "certified"
    # Plant: `W_q`'s draw marked not sign-symmetric attains no witness, so the member premise it stood in for is needed.
    member = assumptions.nondegenerate_read("scores0", "probs0", 0, "input").name
    planted = replace(e, text="\n".join(plants.undrawn(line)
                                        if " out=W_q0 " in line else line
                                        for line in e.text.splitlines()))
    assert planted.text != e.text
    refused = _members(planted, certificate.TRUSTED, drop=(member,))
    assert not refused.reads and all(f"needs {member}," in w for w in refused.verdicts.values()), refused.verdicts


@needs_core
def test_nothing_reads_an_exact_minimum_and_a_relabelled_variable_certifies_nothing():
    """`free`: the core refuses a call field naming an `M` variable (call lines are outside the digest) and a listed row
    reading one; a capped variable relabelled `M` (digest recomputed) loses its bound and rows, so it certifies nothing."""
    e = _transformer()
    lines = e.text.split("\n")
    minimum = next(line.split()[1] for line in lines if line.startswith("var ") and line.split()[2] == "M")
    call = next(i for i, line in enumerate(lines) if line.startswith("call ") and " sigma=$" in line)
    lines[call] = re.sub(r" sigma=\$\d+", f" sigma=${minimum}", lines[call], count=1)
    forged, = certificate.check([replace(e, text="\n".join(lines))], certificate.TRUSTED)
    assert "certified" not in forged.verdicts.values()
    assert any("reads an exact minimum" in v for v in forged.verdicts.values()), forged.verdicts
    lines = e.text.split("\n")
    var = next(i for i, line in enumerate(lines) if line.startswith("var ") and line.split()[2].startswith("Dshared"))
    lines[var] = lines[var].replace(" Dshared ", " M ", 1)
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    relabelled, = certificate.check([replace(e, text="\n".join(lines), bound_digest=bound)], certificate.TRUSTED)
    assert "certified" not in relabelled.verdicts.values(), relabelled.verdicts


@needs_core
def test_the_loss_input_scale_is_bounded_over_the_whole_feasible_set_by_its_chain_of_draws():
    """`ub`: the loss input's init scale, a sum of the draws' exponents along its chain, is at most its value at x* at
    every point of the feasible set, certified at the derivation's own exponents with no non-laziness premise (the
    first layer's non-laziness row is covered)."""
    derivation, emitted = _emitted()
    (line,) = [line for line in emitted.text.split("\n") if line.startswith("ub ")]
    chain = [emitted.variables[i] for i in certificate.entries(line.split()[1])]
    assert {(v.kind, v.owner) for v in chain} == {("sigma", w) for w in ("W_in", "W_h1", "W_out")}
    (bound,) = certificate.check([emitted], certificate.TRUSTED)[0].bounds
    assert bound.verdict == "certified"
    assert bound.value == sum(getattr(derivation.scales[v.owner], v.kind).get("width") for v in chain)
    assert "non-lazy tensor at W_in" not in bound.premises


@needs_core
def test_a_loss_input_with_a_drawn_bias_has_no_bound():
    """Its init scale is not the chain of its draws': no `ub` line, so a read of one has nothing to rest on."""
    _, (emitted,) = certificate.emit(lambda: derive_for(GRAPHS["mlp2_unitbias"](), SGD))
    assert "\nub " not in emitted.text
    report, = certificate.check([emitted])
    assert report.bounds == ()


def test_pretraining_and_lowered_stream_changes_are_not_given(monkeypatch):
    from tests.test_pretrained_pins import stack

    # Keep the stream objectives even when op order alone would give the same rules.
    monkeypatch.setattr(solve, "_same_scales", lambda a, b: False)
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
    depth, width, ray = certificate.check(emitted, certificate.DECIDED | certificate.TRUSTED)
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
    report, = certificate.check([_edited(width, _given_at(value))], certificate.DECIDED | certificate.TRUSTED)
    assert (Var("sigma", "embed") in report.justified) == justified, report.verdicts
    assert (not any(v.startswith("uncertified") for v in report.verdicts.values())) == justified, report.verdicts


@needs_core
@pytest.mark.parametrize("extra, why", [("pin 13", "13 is pinned more than once"), ("pin 10", "10 is also a step's target")])
def test_a_pin_listed_twice_or_also_a_step_target_is_refused(extra, why):
    """`Cert.pinFault`, read from the core's own report (the report parser rejects a doubled verdict)."""
    _, (_, width, _) = _given_inits()
    reply = core.ask("cert-whatif trusted\n" + _edited(width, lambda lines: lines + [extra]).text)
    assert f"pin {why.split()[0]} uncertified: {quote('pinned: ' + why, safe='')}" in reply.split("\n"), reply
@needs_core
def test_the_report_echoes_the_premises_and_what_each_certified_exponent_read():
    derivation, emitted = _emitted()
    report, = certificate.check([emitted], accept=certificate.DECIDED | certificate.TRUSTED)
    stated = {s.name for s in derivation.stated} | {s.name for ss in derivation.param_stated.values() for s in ss}
    declared = {s for s in report.stated if re.match(r"declared \w+=", s)}      # `Core/Trust.lean`'s declared values
    assert set(report.stated) - declared == stated and "declared loss=1 at b_out" in declared
    assert report.assume.startswith("ua=") and " aas=" in report.assume
    assert report.accepted == certificate.DECIDED | certificate.TRUSTED
    assert report.reads.keys() == report.fragment.keys() == {v for v, verdict in report.verdicts.items()
                                                              if verdict == "certified"}
    for claims, premises in report.reads.values():
        assert claims and set(premises) <= stated


@needs_core
def test_a_step_reading_an_attained_change_reports_the_premises_that_attain_it():
    """The decay-gate mlp's steps read its gate's attained change (row 46, and the recipe rows rebuilt for every step):
    each rests on `plants.GATE` (the reading row's premise, no claim's) and says so."""
    report, = certificate.check([plants._gate_emitted()], certificate.TRUSTED)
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
    assert own and {None} in own.values()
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
    assert [name for name, *_ in certificate._decisions(d, [])] == ["q", "r"]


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
        checked, = certificate.check([replace(e, text="\n".join(lines), bound_digest=bound)],
                                     certificate.DECIDED | certificate.TRUSTED)
        return checked.verdicts

    def decided(at: tuple[str, ...]):
        items = (Decided(_NONCANCELLING, Decision.DERIVED, "`y`", at=at),)
        return report(e.text.split("\n") + [certificate.decided_line(*item) for item in
                                            certificate._decisions(SimpleNamespace(decided=items, lazy=lambda: ()), [])])

    clean = report(e.text.split("\n"))
    unstated = report([line for line in e.text.split("\n") if line.split(" ")[:2] != statement.split(" ")])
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
    report, = certificate.check([e], certificate.TRUSTED)
    with mock.patch.object(core, "available", lambda: False):
        absent, = certificate.check([e], certificate.TRUSTED)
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
def test_a_step_reading_no_decided_fact_certifies():
    """`plants._strict_clean`: `mu[b_h1]`'s step weighing only its change bound's rule term and recipe bound reads no
    decided fact; with the recipe's rows rebuilt from facts the core decides, it certifies (Python's analyses read as
    sent, `TRUSTED`: nothing else accepted)."""
    report = plants._strict_clean()
    assert report.accepted == certificate.TRUSTED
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


@pytest.mark.parametrize("model", ["mlp", "transformer", "gpt"])
def test_emission_leaves_the_exponents_unchanged(model):
    graph = getattr(M, model)()
    derivation, _ = certificate.emit(lambda: derive_for(graph, ADAM))
    assert derivation.scales == derive_for(graph, ADAM).scales


@needs_core
def test_the_emitted_norm_rows_replay():
    """The solver's frozen norm rows have ordinary rule and bound justifications in the certificate; they replay but for
    the lower ones resting on a norm passthrough its table leaves unattained or does not classify (docs/todo.md, R0)."""
    lex = sc.capture(lambda: derive_for(M.attention_block(), ADAM))[0]
    frozen = {i for i, (_, why) in enumerate(lex.rows) if isinstance(why, solve.Frozen)}
    emitted = plants._attention()
    whys = [line.split()[1] for line in emitted.text.splitlines() if line.startswith("why ")]
    assert {whys[i] for i in frozen} == {"rule", "bound"}
    rejected = certificate.check([emitted], certificate.TRUSTED)[0].rejected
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
def test_an_inherited_only_norm_needs_its_non_lazy_member():
    _, es = certificate.emit(lambda: derive_for(M.prenorm_mlp_stack(), ADAM, Assumptions(desiderata=("non_lazy",))))
    member = assumptions.non_lazy_tensor("ln").name
    accept = certificate.DECIDED | {"decided premise"}
    # The residual claims' premises, stated so that only the member varies.
    residual = tuple(sorted({p for c, p in rests.pairs() if c in ("residual_forward", "residual_depth_bound")}))
    assert member not in residual
    known = _members(es[0], accept, add=residual)
    assert known.reads and all(member in ps for _, ps in known.reads.values())
    missing = _members(es[0], accept, drop=(member,), add=residual)
    assert not missing.reads and any("inherited change only" in w and member in w for w in missing.verdicts.values())


@needs_core
def test_a_covered_ops_non_lazy_row_needs_no_member_premise():
    """W_in (x is an input of exact scale 1) is covered: a listed non-lazy row is justified, none is refused for its
    member, and no read carries it, whether or not the derivation states it (the uncovered `ln` above needs it)."""
    _, (e,) = certificate.emit(lambda: derive_for(GRAPHS["mlp2_relu"](), ADAM))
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
    report, = certificate.check([e], accept | certificate.TRUSTED)
    assert not report.reads and any(f"{member} failed" in w for w in report.verdicts.values())

    def scoped(scope):
        lines = e.text.replace(line, line + token(":" + scope)).splitlines()
        return plants._checked(lines, accept, rebound=True, of=lambda: e)

    # A separator in an axis name must not transfer its failure to width.
    other = token("|width:1")
    assert not any(f"{member} failed" in w for w in scoped(other).verdicts.values())
    for scope in (other + "|" + token("width:1"), other + "|", "%XX", token("bad")):
        assert any(f"{member} failed" in w for w in scoped(scope).verdicts.values())


@needs_core
@pytest.mark.parametrize("fn, premise", [("bounded_decay", "attained gate gradient"),
                                        ("exp", "bounded input range at gate")])
def test_an_attained_update_reports_the_selected_gradient_path(fn, premise):
    from tensor_engine.rulecheck_fields import token

    g = Graph()
    d, w = g.dim("d"), g.dim("w", width=1)
    a = g.linear(g.linear(g.input("x", d), w, "embed"), w, "a")
    gate = g.act(g.act(a, "tanh", "cap") if fn == "exp" else a, fn, "gate")
    g.loss(g.bias(g.linear(gate, d, "b"), "out"), MSE)
    _, (e,) = certificate.emit(lambda: derive_for(g, ADAM, Assumptions(desiderata=())))
    # Select exp's bounded branch, never assume update attainment or its claim premises.
    accept = frozenset({"nonpositive input", "subgaussian input"}) if fn == "exp" else frozenset()
    report, = certificate.check([e], accept | certificate.TRUSTED)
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
    report, = certificate.check([e], certificate.TRUSTED)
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
    (trained attention need not stay spread, P49) and the attend / contract backward rows' own premises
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
    """The core shows `injective selection` at a regroup off its bound term (`Selection.once`: its moves are digits), so
    the update below it is attained; without the term it is not shown, and a sent `mv` is refused (the core decides
    it)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    merged = g.reshape(g.linear(g.linear(g.input("tokens", vocab), d, "embed"), (heads, head_dim), "W_v"), (d,), "merge")
    g.loss(g.linear(merged, vocab, "unembed"), CROSS_ENTROPY)
    _, (e,) = certificate.emit(lambda: derive_for(g, ADAM, Assumptions(desiderata=())))
    assert _unreached(e, certificate.check([e], certificate.TRUSTED)[0]) == set()
    termless = [re.sub(r" vt=\S+", "", line) if "kind=reshape" in line else line for line in e.text.splitlines()]
    assert _unreached(e, plants._checked(termless, frozenset(), rebound=True, of=lambda: e)) == {"W_v"}
    sent = [line + " mv=radix" if "kind=reshape" in line else line for line in e.text.splitlines()]
    with pytest.raises(core.CoreError, match="a sent mv field"):
        plants._checked(sent, frozenset(), rebound=True, of=lambda: e)


@needs_core
@pytest.mark.parametrize("index, shown", [(slice(0, 2), True), ((0, 1), False)])
def test_a_slice_is_shown_injective_off_its_term_and_a_pick_list_is_not(index, shown):
    """`Selection.once` on the emitted term: a slice's backward scatter rests on no `injective selection` left to the
    engine; a pick list's does, even with distinct entries."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("din", width=1), encoding="dense"), d, "W")
    g.loss(g.linear(g.slice(h, (d,), "pick", position_index=(1, index)), g.dim("y"), "head"), CROSS_ENTROPY)
    _, (e,) = certificate.emit(lambda: derive_for(g, ADAM, Assumptions(desiderata=())), ADAM)
    why = certificate.check([e], certificate.TRUSTED)[0].steps[("grad", "W")]
    assert ("injective selection" not in why) == shown, why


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
    report, = certificate.check([e], accept | certificate.TRUSTED)
    step = report.verdicts[Var("mu", "a")]
    if route in ("pad", "prod"):
        assert not report.reads and "passthrough dx0's reading is not shown attained" in step
    elif route == "mean":
        # the mean's only change role (`dx0+factor+gain` of `equicorrelated_sum`) is unattained: an attained change
        # read through it (planted: the engine drops it) is refused
        assert step.endswith("equicorrelated_sum's reading is not shown attained")
        # clean: the engine itself drops that role
        real, = certificate.check(certificate.emit(lambda: derive_for(g, ADAM, Assumptions(desiderata=())))[1],
                                  accept | certificate.TRUSTED)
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
@pytest.mark.parametrize("fault", [lambda line: plants.undrawn(line) if " out=W_k " in line else line],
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
    known = _with_fields(lines, "W_k", store="const", law="const")
    assert known != lines and not _product_law_refused(known)
    assert _product_law_refused(_with_fields(lines, "W_k", store="orthogonal", law="undrawn"))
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
    return certificate.check([certificate.Emitted("\n".join(lines), e.variables, bound, e.solution)],
                             certificate.TRUSTED)[0]


@needs_core
def test_the_limit_route_replaces_the_forward_premises_at_the_init_forward_row_of_a_square_relu_layer():
    forward = {assumptions.RANDOM_FORWARD_INDEPENDENCE.name, assumptions.VANISHING_Z_DOT.name}
    law = assumptions.GAUSSIAN_INIT_DRAWS.name
    e, = plants._classes(certificate.emit(lambda: derive_for(GRAPHS["mlp2_relu"](), SGD))[1])
    report, = certificate.check([e], certificate.TRUSTED)
    assert report.limit["forward"] == (("W_h1", "b_h1"), None, "")
    # the init deciders read the zero-init biases as 0 (`Prog.atInit`) and accept the program
    reply = core.ask("witness-whatif trusted\n" + e.text).split("\n")
    assert {"gaussFwd true", "unshared true", "kinkFree true"} <= set(reply), reply
    assert not set(report.limit["forward"][0]) & set(report.indep)
    reads = {str(v): set(premises) for v, (_, premises) in report.reads.items()}
    assert law in reads["sigma[W_h1]"] and forward <= reads["mu[W_out]"]
    assert _verdict(report, "sigma[W_h1]") == "certified"
    # W_h1's init forward row needs its Gaussian init draws, not its forward premises (at the row: the emitted step of
    # sigma[W_h1] may read another row)
    without = _unstated(e, forward, "W_h1")
    assert _verdict(without, "sigma[W_h1]") == _verdict(without, "mu[W_h1]") == "certified"
    f = str(e.variables.index(Var("F", "W_h1")))
    rows = {i for i, why in enumerate(plants._of(e.text.split("\n"), "why ")) if why.split()[1:3] == ["rule", f]}
    lawless = _unstated(e, {law}, None).rejected
    why = f"linear_init_forward rests on {law}, not stated"
    refused = {i for i in rows if lawless.get(i, "").endswith(why)}
    assert refused and not refused & without.rejected.keys()
    e, = plants._classes(certificate.emit(lambda: derive_for(GRAPHS["mlp2_unitbias"](), SGD))[1])
    report, = certificate.check([e], certificate.TRUSTED)
    assert report.limit["forward"] == ((), None, "b_out: a drawn readout bias")


def _norm_net(after_norm=None, kind="rms", gain=True):
    g = Graph()
    n = g.dim("hidden", width=1)
    h = g.norm(g.linear(g.linear(g.input("x", g.dim("in")), n, "W_in"), n, "W_h"), "ln", kind=kind, gain=gain)
    if after_norm:
        h = g.linear(h, g.dim("ff", width=1), after_norm)
    g.loss(g.linear(h, g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


@needs_core
@pytest.mark.parametrize("kind,gain", [("rms", True), ("rms", False), ("layer", True), ("layer", False)])
def test_the_core_compiles_a_norm_and_states_its_limit_class_undecided(kind, gain):
    """`compile` derives a norm's rows from its valued term; the limit routes then stop at the class check."""
    e, = plants._classes(certificate.emit(lambda: derive_for(_norm_net(kind=kind, gain=gain), ADAM))[1])
    report, = certificate.check([e], certificate.TRUSTED)
    undecided = ((), None, "a norm's limit class is not yet decided")
    assert report.limit == {"forward": undecided, "backward": undecided, "gradient": undecided}


@needs_core
def test_a_norms_gain_compiles_as_a_constant_or_a_draw_and_otherwise_refuses():
    """The gain row follows the certificate's `law`: `const` (ones) and `gaussian` compile, `undrawn` (kept) is no one value."""
    e, = plants._classes(certificate.emit(lambda: derive_for(_norm_net(), ADAM))[1])

    def limit(law):
        store = {"const": "const", "gaussian": "normal", "undrawn": "orthogonal"}[law]
        lines = [line.replace(" law=const ", f" law={law} ", 1).replace(" store=const ", f" store={store} ", 1)
                 if line.startswith("op 2 ") else line
                 for line in e.text.split("\n")]
        bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
        return certificate.check([replace(e, text="\n".join(lines), bound_digest=bound)],
                                 certificate.TRUSTED)[0].limit["forward"][2]

    undecided = "a norm's limit class is not yet decided"
    assert (limit("const"), limit("gaussian")) == (undecided, undecided)
    assert limit("undrawn").endswith("'s init law undrawn is outside the program")


@needs_core
@pytest.mark.parametrize("kind", ["rms", "layer"])
def test_the_core_compiles_past_a_norm(kind):
    """The first refusal of a graph with a norm is a later op's (a non-square layer), not the norm."""
    e, = plants._classes(certificate.emit(lambda: derive_for(_norm_net("W_up", kind=kind), ADAM))[1])
    report, = certificate.check([e], certificate.TRUSTED)
    refused = ((), None, "W_up: W_up is not square")
    assert report.limit == {"forward": refused, "backward": refused, "gradient": refused}


@cache
def _adam_report(name: str) -> certificate.Report:
    return certificate.check(plants._classes(certificate.emit(lambda: derive_for(GRAPHS[name](), ADAM))[1]),
                             certificate.TRUSTED)[0]


@needs_core
def test_the_core_refuses_any_backward_row_until_its_lift_is_proved():
    """No op's init backward call is read through the master theorem (`bwdRefusal`): the strict check reads no route,
    its route's bound certified only reading W_in's optimizer line as sent (`xf`, `Core/Trust.lean`), and a what-if
    reading Python's analyses as sent takes none."""
    emitted = plants._classes(certificate.emit(lambda: derive_for(GRAPHS["mlp2_relu"](), ADAM))[1])
    strict, = certificate.check(emitted)
    assert strict.limit["backward"] == ((), None, "the route's bound ub 0 is uncertified: certified only reading xf at "
                                                  "W_in as sent, a Python analysis (Core/Trust.lean)")
    sent = certificate.check(emitted, certificate.TRUSTED)[0].limit["backward"]
    assert sent[:2] == ((), None) and "is certified only in a what-if check" in sent[2]


@needs_core
@pytest.mark.parametrize("name, gradient", [("mlp2_relu", ("W_in", "b_in", "W_h1", "b_h1")), ("mlp3_tanh_nobias", ())])
def test_the_gradient_route_reads_a_relu_chains_output_gradients_without_random_backward_independence(name, gradient):
    """The gradient route (`limitOps .gradient`, its row tie `Prog.gradTie`) marks the parameters of a relu chain, not
    a tanh one's: the update-attainment decision reads the marked output gradients as attained under the Gaussian init
    draws (`gradNode_route_sound`), so the relu chain's reads drop random backward independence, the tanh's keep it."""
    backward = assumptions.RANDOM_BACKWARD_INDEPENDENCE.name
    report = _adam_report(name)
    assert report.limit["gradient"][0] == gradient
    assert (report.limit["gradient"][2] == "") == bool(gradient)
    assert any(backward in premises for _, premises in report.reads.values()) != bool(gradient)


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
    report, = certificate.check([fixed], certificate.TRUSTED)
    assert report.step_blockers["grad", "table"] == ("read_share", True)
    growing = _lookup(ONE_HOT, {"width": 1})
    report, = certificate.check([growing], certificate.TRUSTED)
    law = assumptions.UNIFORM_GROWTH.name
    assert report.steps["grad", "table"] == "certified" and law in report.step_reads["grad", "table"][1]
    op = next(line for line in growing.text.split("\n") if " lookup_ids=width:1 " in line)
    distinct = op.replace(" enc=one_hot ", " enc=position_index ").replace(" positions=1 ", " positions=width:1 ")
    assert distinct != op
    lines = [distinct if line == op else line for line in growing.text.split("\n")]
    report = plants._checked(lines, frozenset(), rebound=True, of=lambda: growing)
    assert report.steps["grad", "table"] == "certified" and law not in report.step_reads["grad", "table"][1]


@needs_core
def test_an_op_line_cannot_send_lookup_input():
    """`Lookup.selects` is the core's, from the bound graph (`Core/Trust.lean`'s derived keys): an op line sending the
    engine's `is_lookup_input` (`selects`) is refused."""
    _, (e,) = _lookup_steps()
    lines = [line + " selects=0" if line.startswith("op ") else line for line in e.text.split("\n")]
    with pytest.raises(core.CoreError, match="a sent selects field"):
        certificate.check([certificate.rebound(e, lines)], certificate.DECIDED | certificate.TRUSTED)


@needs_core
@pytest.mark.parametrize("old,new,refusal", [
    (" vmap=0 ", " vmap=0 mapped=0 ", "a sent mapped field"),
    (" vmap=0 ", " vmap=0 weightRead=0 ", "a sent weightRead field"),
    (" vmap=0 ", " vmap=0 familyAxes=width ", "a sent familyAxes field"),
    (" vmap=0 ", " vmap=1 ", "a value map on a use without a parameter view"),
    (" vmap=0 ", " ", "a parameter use without its vmap and pview")])
def test_the_core_derives_maps_weight_reads_and_token_families(old, new, refusal):
    """`Core/Trust.lean`'s derived `mapped` (its uses' `vmap`), `weightRead` (`Optim.readsWeight`) and `familyAxes`
    (`Spectral.familyAxes`): a parameter use sending one is refused, as is a value map on a use with no parameter view
    and a parameter use not saying whether it is mapped (absent, it would read as unmapped)."""
    e = plants._emitted()
    lines = [line.replace(old, new) if line.startswith("op ") and " out=W_in " in line else line
             for line in e.text.split("\n")]
    assert lines != e.text.split("\n")
    with pytest.raises(core.CoreError, match=refusal):
        certificate.check([certificate.rebound(e, lines)], certificate.DECIDED | certificate.TRUSTED)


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
    stated, = certificate.check([e], certificate.DECIDED | certificate.TRUSTED)
    assert not _unread(stated) and all(verdict == "certified" for verdict in stated.verdicts.values())
    assert _NONCANCELLING in e.text.replace("%20", " ")
    gone = ["stated", _NONCANCELLING.replace(" ", "%20")]
    lines = [line for line in e.text.split("\n") if line.split(" ")[:2] != gone]
    assert len(lines) < len(e.text.split("\n"))
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    unstated, = certificate.check([replace(e, text="\n".join(lines), bound_digest=bound)],
                                  certificate.DECIDED | certificate.TRUSTED)
    assert any("sign_update_coherence's reading is not shown attained" in why for why in unstated.rejected.values())
    assert not any(verdict == "certified" for verdict in unstated.verdicts.values())


@needs_core
def test_a_bias_change_read_in_a_lower_row_is_credited_on_the_noncancellation_premise():
    """A bias's change (`add_bound`) read in a lower-bound row is credited by the claim's lower credit on
    `change terms not anticorrelated`; with the premise unstated, the lower condition of its credit, the read is refused
    and fewer rows are justified."""
    _, (e,) = certificate.emit(lambda: derive_for(M.mlp(zero_bias=False), ADAM))
    stated, = certificate.check([e], certificate.DECIDED | certificate.TRUSTED)
    assert any("add_bound" in claims for claims, _ in stated.reads.values())
    assert not any("add_bound" in why for why in stated.rejected.values()), _rejections(stated)
    gone = ["stated", _NONCANCELLING.replace(" ", "%20")]
    lines = [line for line in e.text.split("\n") if line.split(" ")[:2] != gone]
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    unstated, = certificate.check([replace(e, text="\n".join(lines), bound_digest=bound)],
                                  certificate.DECIDED | certificate.TRUSTED)
    assert any(f"the lower condition {_NONCANCELLING} is not stated" in why for why in unstated.rejected.values())
    assert unstated.rows[0] < stated.rows[0]


@cache
def _attention_case(own, planted):
    """The same clean and over-claimed captures feed the control and refusal tests."""
    emit = plants.over_claimed if planted else certificate.emit
    graph = M.attention_block(own_values=True, seq=Mono()) if own else M.attention_block()
    return emit(lambda: derive_for(graph, ADAM))[1]


@needs_core
def test_attends_forward_rows_rest_on_its_stated_value_independence():
    """`attend_mean_plus_noise`'s identity needs the values a common part plus pairwise-uncorrelated noise: attend
    states `value independence`, which credits its forward rows; unstated at attend, they are refused."""
    e, = _attention_case(True, False)
    premise = assumptions.VALUE_INDEPENDENCE.name
    stated, = certificate.check([e], certificate.DECIDED | certificate.TRUSTED)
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
    `monomial scales` unstated at the product its forward row is refused."""
    e = _gated_emitted()
    report, = certificate.check([e], certificate.TRUSTED)
    names = {line.split(" ", 3)[3] for line in e.text.split("\n") if line.startswith("var ") and " A" in line}
    assert "glu" in names and "gate" not in names, names
    assert report.verdicts and set(report.verdicts.values()) == {"certified"}, report.verdicts
    assert not any("mul_forward" in why for why in report.rejected.values()), _rejections(report)
    without = _unstated(e, {assumptions.MONOMIAL_SCALES.name}, "glu")
    assert any(f"mul_forward rests on {assumptions.INDEPENDENT_FACTORS.name}, not stated" in why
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
    report, = certificate.check([e], certificate.DECIDED | certificate.TRUSTED)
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
    report, = certificate.check([e], certificate.DECIDED | certificate.TRUSTED)
    assert "W" in report.covered, report.rejected
    assert not _unread(report) and all(verdict == "certified" for verdict in report.verdicts.values())
    updates = [ps for claims, ps in report.reads.values() if "sign_update_coherence" in claims]
    assert updates and all({"conditionally Gaussian update coherence", _NONCANCELLING} <= set(ps) for ps in updates)


@needs_core
def test_the_core_decides_update_structure_whatever_st_says():
    """Every parameter has an `xf` line, and the `st` entries are not read: mlp's check is the same with every entry
    flipped between sign and aligned."""
    _, e = _emitted()
    lines = e.text.split("\n")
    assert {line.split()[1] for line in lines if line.startswith("xf ")} == set(M.mlp().params)
    flip = {"sign": "aligned", "aligned": "sign"}

    def st(m):
        return re.sub(r"(?<=>)(sign|aligned)\b", lambda h: flip[h.group(0)], m.group(0))
    flipped_lines = [re.sub(r" st=\S+", st, line) if line.startswith("assume ") else line for line in lines]
    assert flipped_lines != lines
    bound = certificate.digest([line for line in flipped_lines if line.startswith(certificate.BOUND)])
    flipped, = certificate.check([replace(e, text="\n".join(flipped_lines), bound_digest=bound)], certificate.TRUSTED)
    report, = certificate.check([e], certificate.TRUSTED)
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
    graph = getattr(M, model)()
    lexes = sc.capture(lambda: derive_for(graph, ADAM), returned_only=True)
    derivation, emitted = certificate.emit(lambda: derive_for(graph, ADAM))
    facts = measurable.analyse(derivation.graph, provenance.zero_set(derivation))
    independent = {op.output.name for op in derivation.graph.ops
                   if op.param is not None and measurable.independent_where_read(facts, op)}
    assert len(lexes) == len(emitted)
    for lex, report in zip(lexes, certificate.check(emitted, certificate.DECIDED | certificate.TRUSTED)):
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
def test_an_untied_stacks_residual_claims_need_no_depth_premise_and_a_tied_one_stays_refused():
    """`Cert.flipShows`: the core's mean-zero writes show the residual claims' depth premises at an untied update; read
    depth tied, the update is refused."""
    e = _stack()
    (untied,) = certificate.check([e], certificate.TRUSTED)
    assert set(untied.verdicts.values()) == {"certified"}, untied.verdicts
    (tied,) = certificate.check([_edited(e, lambda lines: [line.replace(" dt=- ", " dt=res ") for line in lines])],
                                certificate.TRUSTED)
    refused = [verdict for verdict in tied.verdicts.values() if "reads depth tying (Assumptions.depth_tied)" in verdict]
    assert len(refused) == len(tied.verdicts), tied.verdicts


@needs_core
def test_the_nondegenerate_reads_are_rebuilt_at_exact_scales():
    """A split producer loses tanh's witness. A norm's scale-free read of a stream is not enforced."""
    e = _tanh()
    member = assumptions.nondegenerate_read("W_h1", "h1", 0, "input").name
    known = _members(e, certificate.DECIDED, drop=(member,))
    assert known.reads and all("unbuilt change independence" in ps for _, ps in known.reads.values())
    producer = next(line for line in e.text.splitlines() if line.startswith("op ") and " pname=W_h1 " in line)
    # A stated member cannot rescue a missed exact row.
    smaller = replace(e, text=e.text.replace(producer, producer.replace(" factor=1 ", " factor=width:-1 ")))
    missed = _members(smaller, certificate.DECIDED, add=(member,))
    assert any("violates a row the recipe imposes (the nondegenerate read of W_h1 at h1)" in v
               for v in _rejections(missed))
    # a producer whose sum is declared coherent at init reads split (`Split.decide`)
    split = replace(e, text=re.sub(r"^(assume .*?) ic=\S+", r"\1 ic=W_h1>hidden~width:1", e.text, flags=re.M))
    missing = _members(split, certificate.DECIDED, drop=(member,))
    assert not missing.reads and any(f"needs {member}," in v for v in _rejections(missing))
    assert not any("nondegenerate" in v for v in _rejections(plants._checked(_stack().text.split("\n"), of=_stack)))


@needs_core
@pytest.mark.parametrize("fault", [
    lambda line: re.sub(r" el=\S+", " el=stream", line) if line.startswith("assume ") else line,
    lambda line: line.replace(" depth=depth:1 ", " depth=depth:1/2 ") if " out=res " in line else line],
    ids=["earliest layer", "not its stream's depth"])
def test_a_stream_updates_depth_read_is_the_cores_only_at_its_streams_declared_depth(fault):
    """`DepthRead.decide`: the stack's residual reads its stream's declared depth, so no coefficient is blocked on its
    `depth` read (with `depth tying`, which reads first, accepted); its stream read at the earliest layer (`el`,
    emitted from `Assumptions.earliest`), or a depth other than the stream start's, puts it back."""
    assert " el=stream|res" in " " + certificate._assume(Assumptions(earliest=("stream", "res")), None)
    def blocked(lines):
        report = plants._checked(lines, frozenset({"depth tying"}), rebound=True, of=_stack)
        return {family for family, _ in (*report.blockers.values(), *report.step_blockers.values())}
    lines = _stack().text.split("\n")
    assert "depth" not in blocked(lines)
    faulty = [fault(line) for line in lines]
    assert faulty != lines and "depth" in blocked(faulty)


@needs_core
def test_a_rejected_exact_minimum_row_gives_way_to_the_recipe_operand_the_core_justifies():
    """`Cert.relaxedRows`: the stack's final norm bounds its change by an exact minimum, a row no justification may
    read; the emitter lists the cap-relaxed recipe operand the core proposes in its place, so with the stack's depth
    premises stated every exponent certifies. That row forged back to the minimum's leaves `sigma[W_out]` refused."""
    premises = ("per-layer buffers differ", "writes mean zero over depth", "depth-tied blocks")
    chain = [e.text.split("\n") + [f"stated {certificate.token(p)}" for p in premises] for e in _stack_chain()]
    check = lambda texts: certificate.check([certificate.rebound(e, t) for e, t in zip(_stack_chain(), texts)],
                                            certificate.TRUSTED)
    assert all(v == "certified" for report in check(chain) for v in report.verdicts.values())
    lines = chain[1]
    rows, whys = plants._of(lines, "row "), plants._of(lines, "why ")
    minimum = {int(line.split()[1]) for line in plants._of(lines, "var ") if line.split()[2] == "M"}
    read = next(i for i, row in enumerate(rows) if minimum & set(certificate.entries(row.split()[2]))
                and whys[i] == whys[-1])
    forged = [rows[read] if line == rows[-1] else line for line in lines]
    sigma = next(v for v in _stack_chain()[1].variables if str(v) == "sigma[W_out]")
    assert "reads an exact minimum" in check([chain[0], forged, chain[2]])[1].verdicts[sigma]


def test_listed_rows_go_after_the_solves_own_and_move_its_split_alternatives_past_them():
    """`_listed`: a proposed row follows the listed rows, its justification theirs; a proof's or bound's alternative
    row (an index past the listed rows) moves past it, a listed row's index stays."""
    text = "\n".join(["row 0 0:1", "row 0 1:1", "point 0 0", "proof 0 S 0 2 L 0:1,2:1 L 1:1,2:1", "ub 1:1 E 2:1,1:1",
                      "why bound 0", "why bound 1"])
    e = certificate._listed(certificate.Emitted(text, [], "", {}), [["0", "0:1,1:-1", "rule 0 -"]])
    assert e.text.split("\n") == ["row 0 0:1", "row 0 1:1", "row 0 0:1,1:-1", "point 0 0",
                                  "proof 0 S 0 2 L 0:1,3:1 L 1:1,3:1", "ub 1:1 E 1:1,3:1", "why bound 0", "why bound 1",
                                  "why rule 0 -"]
    assert e.appended == 1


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


@needs_core
def test_accepting_coverage_does_not_waive_a_nondegenerate_inputs_replay_error():
    """Only rebuild nondegenerate rows. The producer's forward call sets an op field, a model error even there."""
    lines = [re.sub(r" ds=\S+", " ds=nondegenerate", line) if line.startswith("assume ") else line
             for line in _tanh().text.split("\n")]
    producer = next(line.split()[1] for line in lines if line.startswith("op ") and " pname=W_h1 " in line)
    call = next(i for i, line in enumerate(lines) if line.startswith(f"call {producer} forward "))
    lines[call] += " kind=linear"
    report = plants._checked(lines, certificate.DECIDED | {"desideratum coverage"}, rebound=True, of=_tanh)
    assert any("nondegenerate" in v and "sets kind" in v and report.blockers[k] == ("other", False)
               for k, v in report.verdicts.items())


@cache
def _heads_split_emitted(rotated=True):
    """Split heads, optionally rotate q/k, regroup and share v."""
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
    return certificate.emit(lambda: derive_for(g, ADAM), ADAM)[1][0]


@needs_core
def test_split_rotated_scores_read_clt_by_slices():
    """`Slices`: W_q's row slices pass the head split (a regroup) and rope (pairs), so the scores' head_dim sum is
    a sum of orthogonal pairs, read CLT (the carries are the core's, `Core/SliceParity.lean`)."""
    report, = certificate.check([_heads_split_emitted()], certificate.TRUSTED)
    assert not any("contract reads init coherence" in v for v in report.rejected.values())


@cache
def _frozen_heads(rotated=False):
    """Test the gradient at the same initialization without solving for updates.
    Block parity does not settle the independent attained-change rows."""
    e = _heads_split_emitted(rotated)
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
    return certificate.check([e], certificate.TRUSTED)[0].steps["grad", "W_q"]


@needs_core
@pytest.mark.parametrize("frozen", [False, True])
def test_two_sided_forward_scales(frozen):
    e = _frozen_heads() if frozen else _heads_split_emitted(False)
    report, = certificate.check([e], certificate.TRUSTED)
    assert report.steps["grad", "W_q"] == "certified", report.steps
    if frozen:
        assert "contraction forward moments" in report.step_reads["grad", "W_q"][1]
    with mock.patch.object(core, "available", lambda: False):
        assert _head_gradient(e) == certificate.UNAVAILABLE


@needs_core
def test_optional_bound_cannot_change_a_frozen_point():
    """The tight first cap needs no update. Its optional LP proof still needs the full change recipe."""
    e = _frozen_heads()
    u = replace(e, text=e.text + "\nub 0:1 L 0:1")
    clean, extra = certificate.check([e, u], certificate.TRUSTED)
    assert clean.rows == extra.rows and not clean.rejected
    assert clean.steps["grad", "W_q"] == extra.steps["grad", "W_q"] == "certified"
    assert clean.justified[Var("sigma", "W_k")] == extra.justified[Var("sigma", "W_k")] == "given"
    assert not clean.bounds
    bound, = extra.bounds
    assert bound.verdict.startswith("uncertified:") and "Dshared" in bound.verdict
    with mock.patch.object(core, "available", lambda: False):
        absent, = certificate.check([u], certificate.TRUSTED)
    assert absent.steps["grad", "W_q"] == absent.verdicts[Var("sigma", "W_k")] == certificate.UNAVAILABLE


@needs_core
@pytest.mark.parametrize("shift", [1, -1])
def test_frozen_keys_cannot_bypass_the_softmax_regime(shift):
    """Only F caps are listed. Growing logits violate stability; shrinking logits, with the member premise
    withheld, violate the nondegenerate read the recipe imposes."""
    e = _frozen_heads()
    k = e.variables.index(Var("sigma", "W_k"))
    q = e.solution[k] + shift
    grad = e.steps["grad", "W_q"] + shift
    lines = [line for line in e.text.splitlines() if not line.startswith("stated nondegenerate%20read")]
    for i, line in enumerate(lines):
        if line.startswith("point "):
            point = line.split()
            point[k + 1] = str(q)
            lines[i] = " ".join(point)
        elif line.startswith(f"given {k} "):
            lines[i] = f"given {k} {q}"
        elif line.startswith("coef grad W_q "):
            lines[i] = f"coef grad W_q {grad}"
    bad = replace(certificate.rebound(e, lines), solution=e.solution | {k: q}, steps={("grad", "W_q"): grad})
    report, = certificate.check([bad], certificate.TRUSTED)
    assert report.rows[0] == report.rows[1] > 0
    assert report.step_blockers["grad", "W_q"][0] == report.blockers[Var("sigma", "W_k")][0] == "recipe row"
    if shift < 0:
        assert "the nondegenerate read of scores" in report.steps["grad", "W_q"]


@needs_core
def test_rope_rows_are_visible_by_their_leaves_signs():
    """The core shows a row finite (`hidden`, which rows carries read) through rope's program, which divides by its
    pair extent: finite because the extent leaf is positive, a sign `TermBind.ofProgram` holds to its expression
    (`ixSign`). An unsigned extent leaf leaves the row possibly non-finite; a coordinate leaf claimed positive is not
    bound."""
    e = _heads_split_emitted(True)
    rope = next(i for i, line in enumerate(l for l in e.text.splitlines() if l.startswith("op ")) if " kind=rope" in line)

    def edited(old, new):
        lines = [line.replace(quote(old), quote(new)) if line.startswith("op ") and " kind=rope" in line else line
                 for line in e.text.splitlines()]
        assert lines != e.text.splitlines()
        return term_witness.bindings("\n".join(lines))

    clean = term_witness.bindings(e.text)
    assert set(clean["row"].values()) == {"ok"} and clean["prog"][rope] == "ok"
    assert "non-finite" in next(iter(edited("leaf 1 0 1 0 1", "leaf 0 0 0 0 1")["row"].values()))
    assert "sign its expression does not give" in edited("leaf 1 0 0 0 1", "leaf 1 0 1 0 1")["prog"][rope]


@needs_core
def test_rows_not_shown_finite_carry_nothing():
    """A softmax's rows carry (`Overlap.carries`) only where the core shows its row finite (`hidden`): with rope's extent
    leaf unsigned, the rotated heads' attend is no longer decided past its overlap."""
    e = _heads_split_emitted(True)
    unsigned = [line.replace(quote("leaf 1 0 1 0 1"), quote("leaf 0 0 0 0 1")) if line.startswith("op ") else line
                for line in e.text.splitlines()]

    def across(emitted):
        report, = certificate.check([emitted], certificate.TRUSTED)
        return [v for v in [*report.steps.values(), *report.verdicts.values()] if "reads across overlap" in v]
    assert not across(e) and across(certificate.rebound(e, unsigned))


@needs_core
def test_product_law_after_a_shared_use_cannot_be_substituted_by_a_statement():
    """Make the query path read the key draw too. The query draw still provides
    pair flips. Even stating the product law cannot restore the extra witness."""
    e = _frozen_heads(True)
    lines = e.text.splitlines()
    i = next(i for i, line in enumerate(lines) if " out=left " in line)
    slot = e.variables.index(Var("sigma", "W_k"))
    lines[i] = lines[i].replace("pname=_", "pname=W_k vmap=0 pview=0 groups=0").replace("store=-", "store=normal").replace(
        "law=-", "law=gaussian")
    lines = [line.replace(" p=0 ", f" p=1 sigma=${slot}:1 mu=_ grown=_ ") if line.startswith(f"call {i} forward ")
             else line for line in lines]
    assert "contraction forward product law, decided by the engine" in _head_gradient(certificate.rebound(e, lines))
    premise = quote("contraction forward product law")
    lines = [f"stated {premise} scores" if line.startswith(f"decided {premise} ") else line for line in lines]
    assert "divisor rests on attained divisors at scores," in _head_gradient(certificate.rebound(e, lines))


@needs_core
def test_missing_post_transform_moments():
    e = _frozen_heads()
    lines = [line for line in e.text.splitlines() if line != "stated contraction%20forward%20moments scores"]
    assert lines != e.text.splitlines()
    assert "contraction forward moments, not stated" in _head_gradient(certificate.rebound(e, lines))


@needs_core
@pytest.mark.parametrize("out,old,new", [
    ("replicate", "%20p%20", "%20k%20"),
    ("unflatten", "%20p%20", "%20k%20"),
    ("W_v", " reused=0 ", " reused=1 "),
    ("embed", " vmap=0 ", " vmap=1 "),
    ("embed", " ball=0 ", " ball=1 "),
    ("embed", " pview=0 ", " pview=1 "),
])
def test_unwitnessed_average(out, old, new):
    e = _heads_split_emitted(False)
    viewed = (lambda line: line.replace(" pview=0 ", " pview=1 ", 1)) if old == " vmap=0 " else (lambda line: line)
    lines = [viewed(line.replace(old, new, 1)) if f" out={out} " in line else line for line in e.text.splitlines()]
    assert lines != e.text.splitlines()
    assert "divisor rests on attained divisors at avg," in _head_gradient(certificate.rebound(e, lines))


@needs_core
def test_omitted_feature_is_not_a_total_view():
    """The copy before the radix omits the last source label, then it reappears
    at the output. Position still matches but Term.Valued.pull can pad."""
    e = _frozen_heads()
    lines = [line.replace(quote("move 5 0 1 2 4 3"), quote("move 4 0 1 2 4"))
             if " out=replicate " in line else line for line in e.text.splitlines()]
    assert lines != e.text.splitlines()
    assert "divisor rests on attained divisors at avg," in _head_gradient(certificate.rebound(e, lines))


@needs_core
@pytest.mark.parametrize("out", ["W_q", "W_v"])
def test_an_undrawn_projection_fails_before_the_dot_or_average(out):
    e = _frozen_heads()
    lines = [plants.undrawn(line) if f" out={out} " in line else line
             for line in e.text.splitlines()]
    assert lines != e.text.splitlines()
    assert "rests on random forward independence, decided by the engine" in _head_gradient(certificate.rebound(e, lines))


@needs_core
@pytest.mark.parametrize("old,new,success", [
    ("2 0 1 leaf 0", "2 1 0 leaf 0", True),
    ("mul 2 2 3", "mul 2 3 2", True),
    ("mul 2 2 3", "div 2 2 3", False),
    ("leaf 2 3 2", "leaf 2 2 3", False),
])
def test_one_hot_requires_a_column_in_storage_order(old, new, success):
    """The input encoding and scalar-program fields alone cannot grant the lookup."""
    e = _heads_split_emitted(False)
    lines = e.text.splitlines()
    i = next(i for i, line in enumerate(lines) if " out=embed " in line)
    head, vt = lines[i].split(" vt=")
    assert quote(old) in vt
    lines[i] = head + " vt=" + vt.replace(quote(old), quote(new), 1)
    result = _head_gradient(certificate.rebound(e, lines))
    if success:
        assert result == "certified"
    else:
        assert "divisor rests on attained divisors at avg," in result


@needs_core
@pytest.mark.parametrize("order,ok", [("1,0", True), ("0,1", True), ("0,0", False), ("0,2", False), ("0", False)])
def test_column_storage_order(order, ok):
    e = _heads_split_emitted(False)
    lines = [re.sub(r" pview=0( rawOrder=\S+)? ", f" pview=1 rawOrder={order} ", line) if " out=embed " in line
             else line for line in e.text.splitlines()]
    assert lines != e.text.splitlines()
    result = _head_gradient(certificate.rebound(e, lines))
    if ok:
        assert result == "certified"
    else:
        assert "divisor rests on attained divisors at avg," in result


@needs_core
@pytest.mark.parametrize("functional", [True, False])
def test_traced_storage_order_is_the_executed_view_not_nominal_axes(functional):
    from tests.test_embedding_max_norm import _trace
    from tensor_engine.graph import StorageOrder

    traced, model = _trace(functional)
    op = next(op for op in traced.graph.ops if op.attrs.get("parameter_map") is not None)
    view = op.attrs["parameter_map"]
    weight = model.embed.weight
    assert view.apply(weight).equal(weight.T)
    assert certificate._storage_fields(op)["rawOrder"] == "1,0"
    # Same nominal axes but an arbitrary action must not inherit the permutation.
    op.attrs["parameter_map"] = replace(view, apply=lambda w: w.T[:1].expand_as(w.T))
    assert certificate._storage_fields(op)["rawOrder"] == "-"

    class Overridden(StorageOrder):
        def __call__(self, value):
            return value.T[:1].expand_as(value.T)

    op.attrs["parameter_map"] = replace(view, apply=Overridden((1, 0)))
    assert certificate._storage_fields(op)["rawOrder"] == "-"


_NON_LAZY = "stated " + quote("non-lazy tensor at ", safe="")     # a stated non-lazy member's line


def _embeddings(same: bool) -> Graph:
    """Token and position embeddings added (or one embedding added to itself), normed and read out."""
    g = Graph(seq=Mono.of(seq=1))
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    a = g.linear(g.input("tokens", vocab), d, "wte")
    b = a if same else g.linear(g.input("positions", g.dim("ctx"), encoding=POSITION_INDEX), d, "wpe")
    g.loss(g.linear(g.norm(g.add(a, b, "embed"), "ln"), vocab, "head"), CROSS_ENTROPY)
    return g


@needs_core
@pytest.mark.parametrize("same, certified", [
    (False, True),
    (True, False),                                              # x + x: its addends flip together
])
def test_a_sum_of_uncorrelated_addends_has_an_exact_scale(same, certified):
    """`Cert.exactOf`: wte + wpe, each flipping alone under its own draw, has its terms' largest as exact scale, so
    the norm reading it is shown non-lazy; a sum whose addends may cancel has none. The norm's non-lazy member, which
    the engine states (its change's roles are unattained), is left out: the core decides."""
    emitted = certificate.emit(lambda: derive_for(_embeddings(same), ADAM))[1]
    e = emitted[0]
    lines = [line for line in e.text.split("\n") if not line.startswith(_NON_LAZY)]
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    emitted = [certificate.Emitted("\n".join(lines), e.variables, bound, e.solution), *emitted[1:]]
    verdicts = [v for r in checked(emitted, ACCEPTED_CREDIT | certificate.TRUSTED) for v in r.verdicts.values()]
    refused = [v for v in verdicts if "covers ln through" in v and "without exact divisor inputs" in v]
    assert verdicts and (all(v == "certified" for v in verdicts) if certified else refused == verdicts), verdicts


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


@needs_core
@pytest.mark.parametrize("second, certified", [
    ("two", True),
    ("same", False),            # x + x has no joint fact: its addends share a draw
])
def test_a_sum_of_independent_lookups_is_sliced_by_their_joint_flip(second, certified):
    """`Slices.jointFacts`: flipping wte's and wpe's column together negates the embedding's (the core's joint carry,
    `Valued.jointAt`), the norm carries it, so the two normed embeddings are uncorrelated addends with an exact scale
    (`Cert.uncorrelatedSum`) and the last norm is shown non-lazy; with a shared draw the sum has no exact scale. The
    norms' non-lazy members, which the engine states (their changes' roles are unattained), are left out: the core
    decides."""
    emitted = certificate.emit(lambda: derive_for(_two_embeddings(second), ADAM))[1]
    e = emitted[0]
    lines = [line for line in e.text.split("\n") if not line.startswith(_NON_LAZY)]
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    emitted = [certificate.Emitted("\n".join(lines), e.variables, bound, e.solution), *emitted[1:]]
    verdicts = [v for r in checked(emitted, ACCEPTED_CREDIT | certificate.TRUSTED) for v in r.verdicts.values()]
    refused = [v for v in verdicts if "without exact divisor inputs" in v]
    assert verdicts and (all(v == "certified" for v in verdicts) if certified else refused == verdicts), verdicts


@needs_core
def test_a_coherent_average_rests_on_its_stated_premise():
    """`Cert.averagePremised`: attention_block's attend average, read coherent by the engine, is no decided read while
    `coherent averages` is stated, and is one without it."""
    lines = plants._attention().text.split("\n")
    def refused(lines, rebound):
        report = plants._checked(lines, frozenset(), rebound=rebound, of=plants._attention)
        return any("attend reads init coherence" in v for v in _rejections(report))
    assert not refused(lines, False)
    assert refused([line for line in lines if line != "stated coherent%20averages"], True)


def _attend_calls(text):
    """The `call k` labels of the calls of ops reading an operand past their inputs (attend's scores)."""
    lines = text.split("\n")
    ops = {line.split()[1] for line in plants._of(lines, "op ") if " kind=attend " in line}
    return {f"call {k}" for k, line in enumerate(plants._of(lines, "call ")) if line.split()[1] in ops}


@needs_core
def test_a_choice_between_agreeing_branches_reads_nothing():
    """`branchesAgree`: an attend over a fixed number of positions with values of their own (no score-value overlap)
    gives the same terms read coherent or not, so its init coherence is no read, though its replay is reached (its
    attained change planted: the engine drops it, softmax's change being unattained). Attention_block's count grows
    with its positions, its branches disagree, and the decided read is charged. Not `transformer()`: its attend has a
    core-decided overlap, so its arms differ."""
    emitted = _attention_case(True, True)
    reports = certificate.check(emitted, certificate.TRUSTED)
    whys = [why for r in reports for why in [*r.verdicts.values(), *r.rejected.values()]]
    calls = _attend_calls(emitted[0].text)
    rejected = [why for r in reports for why in r.rejected.values()]
    assert calls and not any(why.split(":")[0] in calls for why in rejected)      # none at attend's own calls
    # its lowered change's `mul_delta` read rests on `product change moments` stated for attend, the lower condition of
    # its credit: stated only at the scores op (also stating it), the change bounds no demand
    moments = assumptions.PRODUCT_CHANGE_MOMENTS.name
    without = _unstated(emitted[0], {moments}, "attn")
    assert without.rows[0] == reports[0].rows[0] - 1                                  # the one product read at attn
    assert any(f"the lower condition {moments} is not stated" in why for why in without.rejected.values())
    assert not any("mul_delta: " in why for why in rejected)
    assert not any("attend reads init coherence" in why for why in whys)
    lines = [line for line in plants._attention().text.split("\n") if line != "stated coherent%20averages"]
    report = plants._checked(lines, frozenset(), rebound=True, of=plants._attention)
    assert any("attend reads init coherence" in v for v in _rejections(report))


@needs_core
@pytest.mark.parametrize("own", [False, True])
def test_the_planted_attention_over_claims_are_the_engines_no_more(own):
    """Clean case of `plants.over_claimed` on the attention graphs the tests above plant it on: the engine's own
    certificate reads no change role the core leaves unattained, the planted one does."""
    def unattained(planted):
        return {why for r in certificate.check(_attention_case(own, planted), certificate.TRUSTED)
                for why in r.rejected.values() if "not shown attained" in why}
    assert not unattained(False) and unattained(True)


@needs_core
def test_an_attends_overlap_is_decided_by_the_core_from_its_carries_and_draws():
    """`Overlap.decide`: attention_block's attend reads its overlap from the graph (P36's shape: rows of a contraction
    of two maps of one norm's output, values a third, distinct fresh draws), so no replay of it is refused as decided
    across overlap (two maps renamed to one parameter are refused); a lookup zero at init (`Node.zero`, `derive`'s init
    override) leaves the Gram undecided."""
    lines = plants._attention().text.split("\n")

    def refused(edited):
        report = plants._checked(edited, frozenset(), rebound=True, of=plants._attention)
        return any("attend reads across overlap" in v for v in _rejections(report))

    def edit(pattern, old, new):
        return [line.replace(old, new) if line.startswith("op ") and pattern in line else line for line in lines]

    assert not refused(lines)
    with pytest.raises(core.CoreError, match="is no exponent of the graph"):  # a renamed parameter leaves its variables (`Cert.varFault`)
        refused(edit(" pname=W_k ", " pname=W_k ", " pname=W_q "))
    from tests.models_coverage import self_masked_attention
    decided = lambda g, zero: core.overlaps("\n".join(certificate.overlap_lines(g, zero)))  # noqa: E731
    attention, masked = M.attention_block(), self_masked_attention("blocks", False, grown=False)
    assert decided(attention, frozenset())["attn"][0] == Mono() and "attn" not in decided(attention, {"embed"})
    assert decided(masked, frozenset())["scores"][0] == Mono() and "scores" not in decided(masked, {"W_in"})


@needs_core
def test_the_carries_read_the_factor_padding_and_epsilon_the_lines_send():
    """`Overlap.carries`' traced facts: gpt's first attend is decided past its embedding sum, norm and lookup (clean);
    the sum sent with a factor of its own, the lookup's table with a padding row (`pad`), or its first norm's
    stabilizer a buffer beside no program epsilon each undecide it, where a buffer beside one (`eps`) keeps it."""
    lines = certificate.overlap_lines(M.gpt(), frozenset())
    names = {re.search(r" out=(\S+)", line)[1]: i for i, line in enumerate(lines) if line.startswith("op ")}

    def decided(*edits):
        edited = list(lines)
        for name, old, new in edits:
            assert old in edited[names[name]], old
            edited[names[name]] = edited[names[name]].replace(old, new)
        return core.overlaps("\n".join(edited)).get("attn0", (None, None))[0] is not None

    q = re.search(r"const (\S+ \S+) 0", unquote(lines[names["ln1_0"]]))[1]
    eps, lit = quote(f"const {q} 0", safe=""), quote(f"c {q}", safe="")
    assert decided()
    assert not decided(("embed", " factor=_ ", " factor=1 "))
    assert not decided(("wte", " pad=0 ", " pad=1 "))
    assert decided(("ln1_0", lit, "b"), ("ln1_0", eps, quote("eps 0", safe="")))
    assert not decided(("ln1_0", lit, "b"))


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
def _summed(residual=False):
    return certificate.emit(lambda: derive_for(_summed_attention(residual=residual), ADAM))[1][0]


@needs_core
def test_a_normed_sum_of_lookups_has_the_colliding_lookups_overlap_where_the_checker_finds_their_scales_tied():
    """`Overlap.gram`'s sum branch: the sum of a colliding and a never-colliding lookup reads the colliding one's
    value (that of attention_block's lone lookup); an addend that is no accepted lookup leaves it undecided; the checker
    refuses the read where x* gives the two tables different init scales (`Cert.untied`)."""
    emitted, graph = _summed(), _summed_attention()
    decided = lambda lines: core.overlaps("\n".join(lines))  # noqa: E731
    overlap = certificate.overlap_lines(graph, frozenset())
    assert decided(overlap)["attn"] == decided(certificate.overlap_lines(M.attention_block(), frozenset()))["attn"] \
        == (Mono(), Mono())
    plain = [line.replace(" enc=position_index ", " enc=_ ") if " pname=wpe" in line else line for line in overlap]
    assert decided(plain)["attn"] == (None, None)
    lines = emitted.text.split("\n")

    def refused(edited):
        bound = certificate.digest([line for line in edited if line.startswith(certificate.BOUND)])
        report, = certificate.check([certificate.Emitted("\n".join(edited), emitted.variables, bound, emitted.solution)])
        return any("summed lookups' init scales" in why for why in report.rejected.values())

    assert not refused(lines)
    with pytest.raises(core.CoreError, match="is no exponent of the graph"):  # a renamed parameter leaves its variables (`Cert.varFault`)
        refused([line.replace(" pname=wpe", " pname=W_o") for line in lines])


def _attend_rejections(graph=None, edit=None, emit=certificate.emit) -> str:
    """The rejections at attend's calls of ``graph``'s certificate (emitted by ``emit``, its lines edited by ``edit``),
    joined."""
    emitted = _summed() if graph is None else emit(lambda: derive_for(graph, ADAM))[1][0]
    lines = emitted.text.split("\n")
    lines = lines if edit is None else [edit(line) for line in lines]
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    report, = certificate.check([certificate.Emitted("\n".join(lines), emitted.variables, bound, emitted.solution)],
                                certificate.TRUSTED)
    attend = {line.split()[1] for line in plants._of(lines, "op ") if " kind=attend " in line}
    calls = {f"call {k}" for k, line in enumerate(plants._of(lines, "call ")) if line.split()[1] in attend}
    return "\n".join(why for why in report.rejected.values() if why.split(":")[0] in calls)


@needs_core
def test_an_average_of_softmax_rows_over_width_free_keys_is_decided_by_the_core():
    """`Overlap.averageAt`: gpt's attend (values a map of the normed lookups' sum) reads neither init coherence nor the
    position premise (`Cert.discharged`, all three counts width-free). A values map renamed to the keys'
    parameter is refused (`Cert.varFault`), and values of a dense input (a lookup-free input has the upper side only,
    `Cert.coreUpperOnly`) a CLT reading over blocks that no witness rests on (its attained change, planted, is
    replayed). Growing keys or value coordinates leave neither: the position premise is position_reduce's
    (`Stated.kinds`), not attend's; that the decision reads the keys alone is `averageAt_sound`'s."""
    premise = "position-reduction initialization"
    exact = _attend_rejections()
    assert "init coherence" not in exact and premise not in exact and "over blocks" not in exact
    with pytest.raises(core.CoreError, match="is no exponent of the graph"):  # a renamed parameter leaves its variables (`Cert.varFault`)
        _attend_rejections(edit=lambda line: line.replace(" pname=W_v ", " pname=W_k "))
    keys = _attend_rejections(_summed_attention(growing=True))
    assert premise not in keys
    coordinates = _attend_rejections(_summed_attention(growing_head_dim=True))
    assert premise not in coordinates and "init coherence" not in coordinates
    upper = _attend_rejections(_summed_attention(dense_values=True), emit=plants.over_claimed)
    assert "over blocks" in upper and "init coherence" not in upper and premise not in upper


@needs_core
@pytest.mark.parametrize("dense_values", [False, True])
def test_an_average_decided_from_both_sides_has_its_values_exact_scale(dense_values):
    """`Cert.exactOf`: a lookup-built average (both sides) passes its values' exact scale on, so the norm of the
    residual sum it joins is shown non-lazy; one over a dense input (above only) has none. The norms' non-lazy
    members, which the engine states (their changes' roles are unattained), are left out: the core decides."""
    emitted = certificate.emit(lambda: derive_for(_summed_attention(dense_values=True), ADAM))[1] if dense_values else [_summed()]
    e = emitted[0]
    lines = [line for line in e.text.split("\n") if not line.startswith(_NON_LAZY)]
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    emitted = [certificate.Emitted("\n".join(lines), e.variables, bound, e.solution), *emitted[1:]]
    verdicts = [v for r in checked(emitted, ACCEPTED_CREDIT | certificate.TRUSTED) for v in r.verdicts.values()]
    refused = [v for v in verdicts if "covers ln_f through" in v and "without exact divisor inputs" in v]
    assert bool(refused) == dense_values, verdicts


@needs_core
@pytest.mark.parametrize("fault", [None, "undeclared", "untied"])
def test_an_average_over_a_normed_sum_of_lookups_and_fresh_maps_has_its_values_exact_scale(fault):
    """`Overlap.ledBy`, `Cert.ledTied`: values a map of the norm of the lookups' sum joined by a map of a fresh draw
    have the lookups' share of a lookup Gram, so the average passes its values' exact scale on and `ln_f` is shown
    non-lazy. Not where that addend's carry is undeclared (no map: its cross terms with the lookups may not vanish), nor
    where x* puts both tables' init scales below the stream's (the lookups' share is not Theta(1)). The engine's
    stated non-lazy members are left out."""
    e = _summed(residual=True)
    lines = [line.replace(" reused=0 ", " reused=1 ") if fault == "undeclared" and " out=W_m " in line else line
             for line in e.text.split("\n") if not line.startswith(_NON_LAZY)]
    if fault == "untied":
        var = {tuple(line.split()[2:]): int(line.split()[1]) for line in lines if line.startswith("var ")}
        k = next(i for i, line in enumerate(lines) if line.startswith("point "))
        point = [Fraction(x) for x in lines[k].split()[1:]]
        for t in ("wte", "wpe"):
            point[var["sigma", t]] -= Fraction(1, 2)
        lines[k] = " ".join(["point", *map(str, point)])
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    report, = checked([certificate.Emitted("\n".join(lines), e.variables, bound, e.solution)],
                      ACCEPTED_CREDIT | certificate.TRUSTED)
    refused = [v for v in report.verdicts.values() if "covers ln_f through" in v and "without exact divisor" in v]
    assert report.verdicts and bool(refused) == (fault is not None), report.verdicts


@needs_core
def test_attends_prune_over_unknowns_replays():
    """`pruneKept`: no replay of attend's prune over its values' unknowns, at its forward or exact scales, is refused
    for comparing an unknown."""
    report, = certificate.check([plants._attention()], accept=certificate.DECIDED)
    unknown = [v for v in _rejections(report) if "compares an unknown" in v or "prune over effects" in v]
    assert not unknown


@needs_core
def test_attends_lowered_change_keeps_its_second_order_term_on_noncancellation():
    """With its member premises dropped and the downstream norm's supplied, attend's lower change replay drops the two
    first-order terms of `mul_delta` the table leaves unattained and keeps `dx0 dx1`, resting on the stated
    noncancellation and `product change moments`, which credit its lower `mul_delta` read. Without the moments, its
    credit's lower condition, it bounds no demand; likewise with noncancellation unstated. Attend's attained change is
    planted (the engine drops it: softmax's change is unattained)."""
    e = _attention_case(False, True)[0]
    product = "contraction forward product law"
    noncancelling = assumptions.NONCANCELLING_CHANGE_TERMS.name
    drop = (assumptions.non_lazy_tensor("attn").name,
            assumptions.nondegenerate_read("scores", "probs", 0, "input").name)
    # Supply the downstream norm's independent obligations so a refusal at attend cannot be hidden.
    add = (product, assumptions.non_lazy_tensor("ln_f").name, attained_divisors("attn").name)
    accept = certificate.DECIDED
    unattained = r"call \d+: mul_delta's reading is not shown attained"
    report = _members(e, accept, drop=drop, add=add)
    assert noncancelling in report.stated and set(drop).isdisjoint(report.stated)
    assert not report.reads and not any(re.search(unattained, why) for why in report.rejected.values()), \
        _rejections(report)
    calls = _attend_calls(e.text)
    assert calls and not any(why.split(":")[0] in calls for why in report.rejected.values()), _rejections(report)
    assert not any("mul_delta: " in why for why in report.rejected.values()), _rejections(report)
    moments = assumptions.PRODUCT_CHANGE_MOMENTS.name
    without = _members(e, accept, drop=(*drop, moments), add=add)
    assert any(f"the lower condition {moments} is not stated" in why for why in without.rejected.values()), \
        _rejections(without)
    unstated = _members(e, accept, drop=(*drop, noncancelling), add=add)
    assert noncancelling not in unstated.stated
    assert any(f"the lower condition {noncancelling} is not stated" in why for why in unstated.rejected.values()), \
        _rejections(unstated)
    assert not any("prune" in v for v in _rejections(report))


def _context(assumptions: Assumptions, channel: str):
    return SimpleNamespace(assumptions=assumptions, channel=channel, deviation_axis=None, tied=False, feeds=[],
                           deviation=lambda t, axis: None)


def test_a_call_is_snapshot_as_it_ran():
    """A noise call (`solve._noise_terms`) swaps the context's assumptions and channel for its call only: the record
    keeps those it ran under, and two calls differing only in their context are two calls."""
    op = M.mlp().ops[0]
    base = Assumptions()
    noisy = rules.noise_assumptions(base, rules.Channel.NOISE)
    ctx = _context(noisy, "noise")
    call = certificate._record(op, "delta", [], [], None, ctx)
    ctx.assumptions, ctx.channel = base, "shared"
    assert (call.assumptions, call.channel) == (noisy, "noise")
    assert call != certificate._record(op, "delta", [], [], None, ctx)
    assert replace(call, assumptions=base, channel="shared") == certificate._record(op, "delta", [], [], None, ctx)


def test_without_the_core_nothing_is_certified():
    emitted = certificate.Emitted("axis width\nstep 0 0:1\npin 1", ["x", "y", "z"], "g",
                                  {0: Fraction(0), 1: Fraction(0)}, {("eps", "W_q"): Fraction(-1)})
    with mock.patch.object(core, "available", lambda: False):
        report, = certificate.check([emitted])
    assert report.verdicts == {"x": certificate.UNAVAILABLE, "y": certificate.UNAVAILABLE}
    assert report.steps == {("eps", "W_q"): certificate.UNAVAILABLE}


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
    (`law=gaussian`: drawn, not zero; `vmap=1`: read through a value map, on a viewed use; `kind=linear`: no
    `add_forward` rule), after which the bias is no x + 0."""
    e = _zero_bias_emitted()
    lines = [line for line in e.text.split("\n") if not line.startswith(drop)]
    assert any(" law=zero " in line for line in lines if line.startswith("op ") and " kind=bias " in line)
    if fault is not None:
        key, value = fault.split("=")
        def planted(line: str) -> str:     # a drawn law's stored law is a draw; a value map's use a view
            line = re.sub(rf" {key}=\S+", f" {fault}", line, count=1)
            line = re.sub(r" pview=\S+", " pview=1", line, count=1) if key == "vmap" else line
            return re.sub(r" store=\S+", " store=normal", line, count=1) if key == "law" else line
        lines = [planted(line) if line.startswith("op ") and " kind=bias " in line else line for line in lines]
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    return certificate.Emitted("\n".join(lines), e.variables, bound, e.solution)


@needs_core
def test_an_engine_zero_law_is_read_at_the_stored_law():
    """`Trust.ops`: a zero law off a zero store is the engine's (`onset.zero_init_params`), read in the strict check at
    its stored law (a draw here, which numbers no init exponent): what rests on the zero is uncertified `trusted law`,
    certified with that family accepted. A drawn law on a zero store is refused."""
    e = _zero_bias_emitted()

    def bias(edit):
        return certificate.rebound(e, [edit(line) if line.startswith("op ") and " kind=bias " in line else line
                                       for line in e.text.split("\n")])
    derived = bias(lambda line: re.sub(r" store=\S+", " store=normal", line, count=1))
    assert derived.text != e.text
    accept = plants._trusting([derived], "trusted law")
    strict, = certificate.check([derived], accept)
    assert "trusted law" in {f for f, _ in strict.blockers.values()}, strict.verdicts
    read, = certificate.check([derived], accept | {"trusted law"})
    assert "trusted law" not in {f for f, _ in read.blockers.values()} and "certified" in read.verdicts.values()
    with pytest.raises(core.CoreError, match="not its stored law"):
        certificate.check([bias(lambda line: line.replace(" law=zero ", " law=gaussian "))])


@needs_core
@pytest.mark.parametrize("fault", [None, "law=gaussian", "vmap=1", "kind=linear"])
def test_an_added_zero_init_parameter_passes_its_input_exact_scale(fault):
    """`GOp.passes`: x + 0 has x's exact scale at init, so the norm of the sum is no longer refused for want of exact
    inputs; with the bias declared drawn or value-mapped the core decides no pass and the sum has no exact scale. The
    norms' non-lazy members, which the engine states (their changes' roles are unattained), are left out: the core decides."""
    verdicts = [v for r in checked([_zero_bias_cert(fault, (_NON_LAZY,))],
                                   ACCEPTED_CREDIT | certificate.TRUSTED) for v in r.verdicts.values()]
    refused = [v for v in verdicts if "covers ln_res through" in v and "without exact divisor inputs" in v]
    if fault == "kind=linear":      # the rules refuse the relabelled op as well: no pass, so no coefficient behind it certifies
        assert verdicts and any(v != "certified" for v in verdicts), verdicts
        return
    if fault == "law=gaussian":     # declared drawn with no init exponent numbered: refused before any row
        assert verdicts and all("sigma[b] is no variable" in v for v in verdicts), verdicts
        return
    assert verdicts and (not refused if fault is None else refused == verdicts), verdicts


@needs_core
@pytest.mark.parametrize("fault", [None, "law=gaussian", "vmap=1", "kind=linear"])
def test_a_divisor_is_read_attained_where_the_core_decides_its_scale(fault):
    """`Cert.exactScale`: x + 0's forward replay does not show its scale attained, but the core decides its exact scale
    (its input's, `GOp.passes`) and its terms peak there at x*, so the norm reading the sum as a divisor needs no stated
    premise. With the bias value-mapped it has no exact scale, but the sum's scale is still its embedding term's: the
    bias's term, read at its bound (`upperOf`), stays below it, so no divisor premise is read either (the engine's own
    reading, `solve._unattained_divisors`)."""
    premise = attained_divisors("b").name
    emitted = _zero_bias_cert(fault)
    assert certificate.token(premise) not in emitted.text
    verdicts = list(certificate.check([emitted], certificate.TRUSTED)[0].verdicts.values())
    unstated = [v for v in verdicts if f"rests on {premise}, not stated" in v]
    if fault == "kind=linear":
        assert verdicts and any(v != "certified" for v in verdicts), verdicts
        return
    if fault == "law=gaussian":     # declared drawn with no init exponent numbered: refused before any row
        assert verdicts and all("sigma[b] is no variable" in v for v in verdicts), verdicts
        return
    assert verdicts and not unstated, verdicts


@needs_core
def test_the_bias_free_mlp_under_sgd_is_fully_certified_and_each_updated_op_states_its_alignment():
    """Every coefficient is certified (Python's analyses read as sent), `mu[W_in]` included, whose tested input has a
    width-free fan-in (the stated `UPDATE_INPUT_ALIGNMENT`, not decided: the certificate carries no sample
    configuration). Without it stated at one op, that op's coefficient is not."""
    emitted, = plants._classes(certificate.emit(lambda: derive_for(GRAPHS["mlp3_tanh_nobias"](), SGD))[1])
    report, = certificate.check([emitted], certificate.TRUSTED)
    assert report.accepted == certificate.TRUSTED
    assert all(verdict == "certified" for verdict in report.verdicts.values()), report.verdicts
    alignment = certificate.token(assumptions.UPDATE_INPUT_ALIGNMENT.name)
    for op in ("W_in", "W_h1"):
        lines = [line for line in emitted.text.split("\n") if line != f"stated {alignment} {op}"]
        bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
        stripped, = certificate.check([replace(emitted, text="\n".join(lines), bound_digest=bound)],
                                      certificate.TRUSTED)
        assert f"mu[{op}]" in {str(v) for v, verdict in stripped.verdicts.items() if verdict != "certified"}


@pytest.mark.parametrize(("graph", "relu"), [(lambda: GRAPHS["mlp3_tanh_nobias"](), False),
                                             (lambda: M.mlp(2, biases=False), True)], ids=["tanh3", "relu2"])
def test_end_to_ends_hypotheses_are_met_by_the_bias_free_mlp_under_sgd(graph, relu):
    """Non-vacuity of `EndToEnd.end_to_end` (row W of `docs/research/end_to_end.md`): the core's witness deciders, sound
    by `EndToEnd.witness_sound`, accept every conjunct of `Accepted ∧ Scope` on a shipped certificate. The relu MLP's
    certificate carries relu ops on the gradient path, which the compiler writes as the relu VJPs `kinkFree` and
    `kinkFresh` inspect. Emitted with its optimizer: the witness binds each plain descriptor (`Optim.unboundXf`). Read
    as sent (`witness-whatif trusted`: a what-if, which accepts nothing); the strict reading (`Core/Trust.lean`)
    certifies every coefficient, so it accepts. Fails, not skips, without the core."""
    emitted, = plants._classes(certificate.emit(lambda: derive_for(graph(), PLAIN_SGD), PLAIN_SGD)[1])
    assert relu == any(" kind=act fn=relu " in line for line in emitted.text.split("\n") if line.startswith("op "))
    names = ("ray", "depth", "given", "targets", "live", "plain", "compiles", "gaussFwd", "bwdOk", "fwdFresh",
             "gateFresh", "unshared", "kinkFree", "kinkFresh")
    conjuncts = [f"{name} true" for name in names]
    strict = core.ask("witness\n" + emitted.text)
    assert strict.split("\n") == ["accepted true", *conjuncts], strict
    reply = core.ask("witness-whatif trusted\n" + emitted.text)
    assert reply.split("\n") == ["accepted false: a coefficient is not strictly certified", *conjuncts], reply


@needs_core
def test_an_input_read_through_storage_labels_leaves_its_axes_unplaced():
    """`scalar._labelling` places no axis of an input its term reads through storage labels (a permuting reshape),
    rather than failing to order them; the core parses the op line."""
    g = Graph()
    d, n = g.dim("width", width=1), g.dim("n")
    y = g.reshape(g.input("x", (d, n), encoding=DENSE), (n, d), "perm")
    y.producer.attrs.update(order=(0, 2, 1))
    assert core.passes("\n".join(certificate.overlap_lines(g, frozenset()))) == {}


def test_the_training_check_trains_the_readout_bias():
    """`trainCheck` takes zero-init hidden biases (`b_in`, `b_h1`) and the readout bias (`Prog.rbias`, a program
    parameter by the term's structure): mlp2_relu SGD's witness, read as sent, holds but for `accepted` (a what-if).
    Emitted without its optimizer, no descriptor is bound to the run, so neither `plain` nor `trainCheck` holds. Fails,
    not skips, without the core."""
    emitted, = plants._classes(certificate.emit(lambda: derive_for(GRAPHS["mlp2_relu"](), PLAIN_SGD), PLAIN_SGD)[1])
    reply = core.ask("witness-whatif trusted\n" + emitted.text).split("\n")
    assert "compiles true" in reply, reply
    assert all(line.endswith(" true") for line in reply[1:] if line), reply
    unbound, = plants._classes(certificate.emit(lambda: derive_for(GRAPHS["mlp2_relu"](), PLAIN_SGD))[1])
    reply = core.ask("witness-whatif trusted\n" + unbound.text).split("\n")
    assert "plain false: a parameter is not bound plain SGD" in reply, reply
    assert any(line.startswith("compiles false: ") and "its optimizer is not bound" in line for line in reply), reply


@pytest.mark.parametrize("out, edit, why", [
    # a scalar bias broadcast over the logits: under cross-entropy it never moves, one bias per logit would
    ("b_out", lambda line: line.replace("leaf%201%202%20co", "leaf%200%20co"), "b_out: an op after the readout"),
    ("b_out", lambda line: line.replace(" factor=_ ", " factor=1 "), "b_out: a readout bias with a factor"),
    ("W_out", lambda line: line.replace(" loss=0 ", " loss=1 "), "several loss inputs"),
])
def test_compile_refuses_a_readout_bias_it_cannot_train(out, edit, why):
    """`compile` trains a readout bias only with one entry per logit, no factor, and the loss reading the bias alone
    (`lossLaw`: one loss input, so never two biases)."""
    emitted, = plants._classes(certificate.emit(lambda: derive_for(GRAPHS["mlp2_relu"](), SGD))[1])
    lines = [edit(line) if line.startswith("op ") and f" out={out} " in line else line
             for line in emitted.text.split("\n")]
    assert lines != emitted.text.split("\n")
    reply = core.ask("witness-whatif trusted\n" + "\n".join(lines)).split("\n")
    assert f"compiles false: {why}" in reply, reply


@cache
def _stepped(optimizer=ADAM):
    derivation, (emitted,) = certificate.emit(lambda: derive_for(M.mlp(), optimizer), optimizer)
    return derivation, emitted


@cache
def _stepped_report() -> certificate.Report:
    """mlp's Adam certificate, checked with Python's analyses read as sent."""
    return certificate.check([_stepped()[1]], certificate.TRUSTED)[0]


@needs_core
def test_step_coefficients_certify_at_the_rendered_rules_or_name_their_first_rejection():
    """Adam's lr and weight decay rest on the step claims alone; its eps on the gradient the backward rows rebuild; a
    lookup's gradient on the read share the core decides from its bound counts (`Cert.readShare`), which with its
    shared ids' share falling rests on the uniform id law: unstated, the engine's share is read and refused."""
    derivation, emitted = _stepped()
    report = _stepped_report()
    rendered = parameterize(derivation, ADAM)
    for kind, field in zip(certificate.STEP_KINDS[1:], ("lr", "eps", "weight_decay")):
        assert report.steps[kind, "W_h1"] == "certified"
        assert emitted.steps[kind, "W_h1"] == getattr(rendered["W_h1"], field).get("width")
    assert report.step_reads["lr", "W_h1"][0] == ("adam_step_bound",)
    assert set(report.step_reads["wd", "W_h1"][0]) == {"weight_decay_equilibrium", "adam_step_bound"}
    assert {"decay step stationarity", "decay equilibrium"} <= set(report.step_reads["wd", "W_h1"][1])
    assert "adam_damping" in report.step_reads["eps", "W_h1"][0]
    assert report.steps["grad", "W_h1"] == "certified"
    assert report.steps["grad", "W_in"] == "certified"
    assert report.steps["lr", "W_in"] == "certified"
    counts = " lookup_ids=1 lookup_uses=1"
    lines = [line.replace(counts, " lookup_ids=width:1 lookup_uses=width:1") for line in emitted.text.split("\n")]
    assert sum(counts in line for line in emitted.text.split("\n")) == 1
    falling = plants._checked(lines, frozenset(), rebound=True, of=lambda: emitted)
    assert falling.step_blockers["grad", "W_in"] == ("read_share", True)


@needs_core
def test_bias_pullback_adds_no_power_on_a_renamed_axis():
    """The readout bias passes the unit seed unchanged; the readout input is also unit."""
    _, e = _stepped()
    key = "grad", "W_out"
    assert e.steps[key] == 0
    renamed = certificate.rebound(e, e.text.replace("width", "#g").splitlines())
    forged = replace(renamed, steps=e.steps | {key: Fraction(1)},
                     text=renamed.text.replace("coef grad W_out 0", "coef grad W_out 1"))
    clean, bad = certificate.check([renamed, forged], certificate.TRUSTED)
    assert clean.steps[key] == "certified"
    assert bad.step_blockers[key] == ("step value", False)


@needs_core
def test_a_counted_gradient_rests_on_its_terms_moments_at_every_count():
    """Two terms of a counted gradient sum can cancel whatever the count (a norm gain broadcast over
    two rows), so a broadcast parameter's gradient rests on `sum term moments` at every count
    (`Core/Attained.lean`'s `termMomentRests`): it reports it, and with it unstated its gradient is refused."""
    _, emitted = _stepped()
    premise = assumptions.SUM_TERM_MOMENTS.name
    report = _stepped_report()
    assert report.steps["grad", "b_h1"] == "certified"
    assert premise in report.step_reads["grad", "b_h1"][1]
    scoped = f"stated {certificate.token(premise)}"
    lines = [line for line in emitted.text.splitlines() if line != f"{scoped} b_h1"]
    assert f"{scoped} W_out" in lines and f"s{scoped} b_h1" in lines
    none = [line for line in lines if not line.startswith(scoped + " ")]
    without, absent = certificate.check([certificate.rebound(emitted, ls) for ls in (lines, none)], certificate.TRUSTED)
    for refused in (without, absent):
        assert refused.step_blockers["grad", "b_h1"][0] == "unstated premise"
        assert premise in refused.steps["grad", "b_h1"]
    assert report.verdicts[Var("mu", "b_h1")] == "certified"
    assert "no attained gradient path" in without.verdicts[Var("mu", "b_h1")]


@needs_core
def test_plant_a_misstated_step_coefficient_is_uncertified():
    """A misstated lr is refused by its rows; W_h1's witness no longer reproduces the executed run at it
    (`Optim.bindingOf`), so its decay is not certified either; another parameter's is."""
    _, emitted = _stepped()
    stated = f"coef lr W_h1 {emitted.steps['lr', 'W_h1']}"
    assert stated in emitted.text.split("\n")
    report, = certificate.check([replace(emitted, text=emitted.text.replace(stated, "coef lr W_h1 5"))],
                                certificate.TRUSTED)
    assert report.steps["lr", "W_h1"].startswith("uncertified: its rows give")
    assert report.step_blockers["lr", "W_h1"] == ("step value", False)
    assert report.step_blockers["wd", "W_h1"] == ("optimizer witness", True)
    assert report.steps["wd", "W_out"] == "certified"


@needs_core
def test_plant_a_step_reading_other_than_the_transforms_is_refused():
    """`readingOf`: an `sx` line whose entry claim reads the gradient at another power than the `xf` descriptor's."""
    _, emitted = _stepped()
    lines = [line.replace(" adam_step_bound ", " sgd_momentum ") if line.startswith("sx W_h1 ") else line
             for line in emitted.text.split("\n")]
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    report, = certificate.check([replace(emitted, text="\n".join(lines), bound_digest=bound)], certificate.TRUSTED)
    assert bound != emitted.bound_digest
    assert report.step_blockers["lr", "W_h1"] == ("step reading", False)


@needs_core
def test_exponent_verdicts_do_not_read_the_step_lines():
    """A rendered rule's premises are stated for its step coefficients only (`sstated`): the exponents' verdicts and
    reads are those of the certificate without an optimizer."""
    _, emitted = _stepped()
    _, (plain,) = certificate.emit(lambda: derive_for(GRAPHS["mlp2_relu"](), ADAM))
    assert any(line.startswith("sstated ") for line in emitted.text.split("\n"))
    assert [line for line in emitted.text.split("\n") if line.startswith("stated ")] == [
        line for line in plain.text.split("\n") if line.startswith("stated ")]
    stepped, bare = _stepped_report(), *certificate.check([plain], certificate.TRUSTED)
    assert (stepped.verdicts, stepped.reads) == (bare.verdicts, bare.reads)


@needs_core
def test_a_gradient_scaled_step_is_certified_only_through_its_backward_rows():
    """SGD's lr reads the stored gradient: where a backward row is not shown attained it is uncertified there."""
    _, emitted = _stepped(SGD)
    report, = certificate.check([emitted], certificate.TRUSTED)
    assert report.steps["lr", "W_out"] == "certified" and "sgd_momentum" in report.step_reads["lr", "W_out"][0]
    assert report.step_blockers["lr", "W_h1"] == ("unattained", True)
    assert report.step_blockers["eps", "W_h1"] == ("unstated coefficient", True)


@cache
def _attention_steps():
    return plants._classes(certificate.emit(lambda: derive_for(M.attention_block(), ADAM), ADAM)[1])


@cache
def _attention_reports():
    return certificate.check(_attention_steps(), certificate.TRUSTED)


@needs_core
def test_a_fixed_id_space_attains_the_average_even_over_growing_keys():
    """The sequence solve has growing positions but only a fixed table's worth of distinct values."""
    i = next(i for i, e in enumerate(_attention_steps()) if "axis seq" in e.text.splitlines())
    report = _attention_reports()[i]
    assert report.steps["grad", "W_q"] == "certified", report.steps["grad", "W_q"]
    with mock.patch.object(core, "available", lambda: False):
        absent = certificate.check(_attention_steps(), certificate.TRUSTED)[i]
    assert absent.steps["grad", "W_q"] == certificate.UNAVAILABLE


@needs_core
@pytest.mark.parametrize("fault", ["support", "axis"])
def test_a_growing_average_needs_fixed_ids_on_the_key_axis(fault):
    """Neither an unchanged collision field nor an unchanged map role suffices."""
    e = next(e for e in _attention_steps() if "axis seq" in e.text.splitlines())
    lines = e.text.splitlines()
    if fault == "support":
        lines = _with_fields(lines, "embed", insizes="seq:1")
    else:
        # Keep the feature layout, but remove the position label from the value map.
        lines = [line.replace("%20p%20", "%20k%20", 1) if " out=W_v " in line else line for line in lines]
    assert lines != e.text.splitlines()
    report, = certificate.check([certificate.rebound(e, lines)], certificate.TRUSTED)
    assert "divisor rests on attained divisors at attn, not stated" in report.steps["grad", "W_q"], report.steps


@needs_core
def test_an_average_read_coherent_is_credited_by_its_claim():
    """`claims.COHERENT_SUM`: attention_block's attend average, read coherent on `coherent averages`, credits the rows
    reading it, so its second solve certifies W_o's exponents and step."""
    report = _attention_reports()[1]
    for name in ("sigma[W_o]", "mu[W_o]"):
        assert _verdict(report, name) == "certified"
        claims_read, premises = {str(v): r for v, r in report.reads.items()}[name][:2]
        assert claims.COHERENT_SUM.name in claims_read and assumptions.COHERENT_AVERAGE.name in premises
    assert report.steps["lr", "W_o"] == report.steps["wd", "W_o"] == "certified"


@needs_core
@pytest.mark.parametrize("gain", ["ln", "ln_f"])
def test_a_norm_gains_gradient_reads_no_claim_of_a_branch_it_does_not_take(gain):
    """`Expr.specialize`: an rms norm's gain gradient drops its coherent term (mean-free) and a decided choice between
    agreeing branches, noting only the claims of the branches they take, so no l2 output claim's unattained role is
    charged."""
    assert _attention_reports()[1].step_blockers.get(("grad", gain), ("certified",))[0] != "unattained"


@needs_core
def test_no_step_coefficient_reads_an_exact_minimum():
    """`stepLines_minima`: the steps are re-derived with x*'s exact minima cleared, so attention_block's gradients
    through its norm, whose saturated change is an unsettled minimum, certify without reading it."""
    report = _attention_reports()[1]
    minima = [v for v in _attention_steps()[1].variables if v.kind == "M"]
    assert any(report.verdicts.get(v) != "certified" and v not in report.justified for v in minima)
    assert report.steps["grad", "W_q"] == report.steps["eps", "W_o"] == "certified"
    assert not {v for reads in report.step_reads.values() for v in reads[2]} & set(minima)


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
    report, = certificate.check([replace(e, text="\n".join(lines), bound_digest=bound)], certificate.TRUSTED)
    assert report.step_blockers["grad", "W_q1"] == ("lookup share", True), report.steps["grad", "W_q1"]


@needs_core
def test_a_step_reading_an_unsettled_variable_is_refused():
    """`coefVerdict`: mlp's W_h1 gradient reads the variable the solve's last lex step settles; with that step's dual
    cut short the variable is unsettled and the gradient is refused on reading it."""
    _, emitted = _stepped()
    lines = emitted.text.split("\n")
    last = [line for line in lines if line.startswith("step ")][-1]
    target = int(last.split()[1])
    report = _stepped_report()
    assert target in [emitted.variables.index(v) for v in report.step_reads["grad", "W_h1"][2]]
    planted, = certificate.check([replace(emitted, text="\n".join(f"step {target} 0:1" if line == last else line
                                                                  for line in lines))], certificate.TRUSTED)
    assert planted.steps["grad", "W_h1"].startswith(f"uncertified: reads variable {target}: "), planted.steps


def _sized_eps(edit) -> tuple[str, tuple]:
    """attention_block's width-solve eps of W_q, which the engine sizes at its init gradient (`size_eps`), each line
    edited by ``edit``: its verdict and first blocker."""
    e = _attention_steps()[1]
    report, = certificate.check([certificate.rebound(e, [edit(line) for line in e.text.split("\n")])],
                                certificate.TRUSTED)
    return report.steps["eps", "W_q"], report.step_blockers.get(("eps", "W_q"))


@needs_core
def test_an_eps_sized_at_another_reading_is_rebuilt_at_both_gradient_scales():
    """`Core/StepCoef.lean` `epsOf`: W_q's eps is the damping claim at the smaller of its gradients at both scales, the
    init one replayed with `gs` flipped. Its copies do not grow and the gradient reads no unsettled minimum, so both
    certify. A size below the rebuilt one may use a reading not rebuilt (open); one above is refused."""
    report = _attention_reports()[1]
    assert report.steps["eps", "W_q"] == report.steps["grad", "W_q"] == "certified"
    resized = lambda q: lambda line: f"coef eps W_q {q}" if line == "coef eps W_q -1" else line
    assert _sized_eps(resized(-2))[1] == ("not implemented", True)
    assert _sized_eps(resized(0))[1] == ("step value", False)


@needs_core
def test_a_broadcast_mean_above_one_stays_a_decided_read():
    """Replay init first: only the other scale can see W_q's oversized training-only mean."""
    def oversized(line):
        return line.replace("gs=training", "gs=init").replace("W_q>1>1", "W_q>width:1>1")

    verdict, blocker = _sized_eps(oversized)
    assert blocker == ("broadcast mean", True)
    assert verdict.startswith("uncertified: at the other gradient scale: the parameter row of W_q:")
    assert "no single value" not in verdict


@needs_core
def test_an_eps_sized_at_init_needs_a_loss_law_that_keeps_its_seed():
    """`otherGrad`: at init the rows read the loss seed as attained, which only a proved law keeps
    (`Netsor.provedLoss`); mse's vanishes as its output nears its target, so the sized eps is not rebuilt."""
    verdict, blocker = _sized_eps(lambda line: line.replace("lossLaw=cross_entropy", "lossLaw=mse"))
    assert blocker == ("not implemented", True)
    assert verdict == "uncertified: the loss input unembed's law is not proved to keep its seed at init"


@cache
def _deep_emitted():
    d, solves = certificate.emit(lambda: derive_for(M.deep_transformer(), ADAM), ADAM)
    return d, plants._classes(solves)


def _deep_steps():
    return _deep_emitted()[1][0]


@cache
def _deep_reports():
    return certificate.check(_deep_emitted()[1], certificate.TRUSTED)


@needs_core
def test_growing_copies_explain_the_unchecked_training_only_mean():
    """The gain is shared over heads: the pick changes with the mean on width and the joint ray, not depth."""
    d, solves = _deep_emitted()
    depth, width, ray = _deep_reports()
    with mock.patch.object(core, "available", lambda: False):
        unavailable = certificate.check(solves, certificate.TRUSTED)
    for gain in ("q_norm", "k_norm"):
        for step in ("grad", "eps"):
            key = step, gain
            assert all(r.steps[key] == certificate.UNAVAILABLE for r in unavailable)
            assert depth.steps[key] == "certified"
            for axis, report, solve in (("width", width, solves[1]), ("ray", ray, solves[2])):
                # Single use, Adam damping power one: remove the common output cotangent from both readings.
                rates = dict.fromkeys(d.solve_axes if axis == "ray" else (axis,), Fraction(1))
                g = d.exponent_at("grad", gain, rates)
                assert isinstance(g, Fraction)
                x, y = solve.steps["grad", gain] - g, solve.steps["eps", gain] - g
                assert report.step_blockers[key] == ("broadcast mean", True)
                why = report.steps[key]
                assert "decided by the engine: no core fact checker" in why, why
                assert "unit mean at training and absence at init" in why, why
                assert f"at fixed training inputs on {axis}: unit mean {x} > absent {y}" in why, why
                assert "no single value holds across all admissible mean tables" in why, why


@cache
def _pinned_stream():
    """Only F caps are listed. All parameters are frozen with given scale 1, all forward
    coordinates are 0, and both residual factors are 1/L. No lex step checks the recipe."""
    e = _deep_steps()
    assert "axis depth" in e.text.splitlines()
    keep = {i: v for i, v in enumerate(e.variables) if v.kind in ("F", "sigma")}
    slots = {i: k for k, i in enumerate(keep)}
    variables = list(keep.values())
    pins = {k: Fraction(0) for k, v in enumerate(variables) if v.kind == "sigma"}
    lines = []
    for line in e.text.splitlines():
        if line.startswith("op "):
            scale = "depth:-1" if " stream=stream " in line else "1"
            lines.append(line.replace(" tr=1 ", " tr=0 ").replace(" factor=free ", f" factor={scale} "))
        elif line.startswith(("stream ", "axis ", "assume ", "xf ", "stated ", "decided ")):
            lines.append(line)
        elif line.startswith("call ") and line.split()[2] == "forward":
            # Keep the ordinary F calls, not auxiliary affine reruns.
            xs = line.split(" xs=")[1].split()[0]
            if any(e.variables[int(i)].kind != "F" for i in re.findall(r"\$(\d+)", xs)):
                continue
            frozen = re.sub(r" (mu|grown)=\S+", r" \1=_", line)
            lines.append(re.sub(r"\$(\d+)", lambda m: f"${slots[int(m[1])]}", frozen))
    for k, v in enumerate(variables):
        lines.append(f"var {k} {v.kind} {v.owner}")
        if k in pins:
            lines.extend([f"given {k} 0", f"pin {k}"])
        else:
            lines.extend([f"row 0 {k}:1", f"why bound {k}"])
    for premise in (assumptions.PER_LAYER_BUFFERS_DIFFER, assumptions.WRITES_MEAN_ZERO_OVER_DEPTH,
                    assumptions.DEPTH_TIED_BLOCKS):
        lines.append("stated " + quote(premise.name, safe=""))
    lines.extend(["point " + " ".join("0" for _ in variables), "coef grad W_q -1"])
    return certificate.rebound(certificate.Emitted("", variables, "", pins, {("grad", "W_q"): Fraction(-1)}), lines)


@needs_core
def test_the_streams_lookup_survives_the_writes_before_the_attention_average():
    """Both depth sums fit the incoming scale; the step passes without any lex steps."""
    e = _pinned_stream()
    report, = certificate.check([e], certificate.TRUSTED)
    assert report.steps["grad", "W_q"] == "certified", report.steps
    with mock.patch.object(core, "available", lambda: False):
        absent, = certificate.check([e], certificate.TRUSTED)
    assert absent.steps["grad", "W_q"] == certificate.UNAVAILABLE


@needs_core
def test_a_pinned_step_cannot_omit_the_last_writes_depth_bound():
    """The listed rows still hold, but L unscaled writes swamp the embedding."""
    e = _pinned_stream()
    lines = _with_fields(e.text.splitlines(), "res_mlp", factor="1")
    report, = certificate.check([certificate.rebound(e, lines)], certificate.TRUSTED)
    assert report.rows[0] == report.rows[1] > 0
    assert "depth-summed" in report.steps["grad", "W_q"], report.steps
    assert "depth-summed" in report.verdicts[Var("sigma", "W_down")]


@needs_core
@pytest.mark.parametrize("write", ["shared", "cancel", "nonlocal"])
def test_a_write_without_a_fresh_copy_keeps_the_attention_average_upper_only(write):
    """Feed U twice, subtract that same U, or reuse a layer's draw."""
    e = _pinned_stream()
    lines = e.text.splitlines()
    if write == "nonlocal":
        i = next(i for i, line in enumerate(lines) if line.startswith("stream "))
        stream, start, end, own, block = lines[i].split()
        draws = own.split(";")
        draws.remove("W_down")
        lines[i] = " ".join((stream, start, end, ";".join(draws), block))
    else:
        lines = _with_fields(lines, "res_mlp", **{"in": "res_attn;W_o"})
        f = {v.owner: i for i, v in enumerate(e.variables) if v.kind == "F"}
        lines = [line.replace(f";${f['W_down']}:1", f";${f['W_o']}:1") if line.startswith("call ") else line
                 for line in lines]
        if write == "cancel":
            edited = [line.replace("%20add%20", "%20sub%20") if " out=res_mlp " in line else line for line in lines]
            assert edited != lines
            lines = edited
    report, = certificate.check([certificate.rebound(e, lines)], certificate.TRUSTED)
    assert "divisor rests on attained divisors at attn, not stated" in report.steps["grad", "W_q"], report.steps


@needs_core
def test_a_norm_gains_own_update_is_attained_only_on_its_products_moments():
    """A gain shared by norms of complementary entries can step where one norm's entries are small, so
    a norm gain's own update rows (`positivity.NORM_OWN_UPDATE`) rest on `product change moments`, which the
    engine states at each trainable norm: withdrawn there, the rows reading that update attained are refused, and the
    norm's desideratum is no longer covered by it."""
    e = _deep_steps()
    premise = quote(assumptions.PRODUCT_CHANGE_MOMENTS.name, safe="")
    norms = {op.output.name for op in M.deep_transformer().ops if op.kind == "norm" and op.param is not None}
    lines = e.text.split("\n")
    kept = [line for line in lines if not (line.split()[:2] == ["stated", premise] and line.split()[-1] in norms)]
    assert len(lines) - len(kept) == len(norms)
    report = _deep_reports()[0]
    without = plants._checked(kept, frozenset(), rebound=True, of=lambda: e)
    refused = {i: why for i, why in without.rejected.items() if why != report.rejected.get(i)}
    passthrough = r"call \d+: passthrough mu's reading is not shown attained"
    covers = rf"the core does not show the desideratum covers ({'|'.join(norms)}): .*"
    assert any(re.fullmatch(passthrough, why) for why in refused.values()), refused
    assert any(re.fullmatch(covers, why) for why in refused.values()), refused
    assert all(re.fullmatch(passthrough, why) or re.fullmatch(covers, why) for why in refused.values()), refused


@needs_core
def test_a_norms_call_with_no_term_in_a_channel_bounds_nothing_there():
    """deep_transformer's norms also read their input's propagated change (channel `prop`, frozen gain), a call putting
    no term in `shared`: their gains' attained shared changes need no attained reading of it (`Core/Divisor.lean`,
    `unprojected`), so the rows' rebuild does not stop there."""
    e = _deep_steps()
    lines = e.text.split("\n")
    norms = {line.split()[1] for line in plants._of(lines, "op ") if " kind=norm " in line}
    prop = {f"call {k}: " for k, line in enumerate(plants._of(lines, "call "))
            if line.split()[1] in norms and " channel=prop " in line}
    report = _deep_reports()[0]
    whys = [*report.verdicts.values(), *report.rejected.values(), *(str(b) for b in report.step_blockers.values())]
    assert prop and not any(call in why for why in whys for call in prop), sorted(set(whys))


def _q_norm_grad(edit=lambda line: line) -> tuple:
    """The first blocker of deep_transformer's W_q gradient, each certificate line edited by ``edit`` (None: dropped)."""
    emitted = _deep_steps()
    lines = [edited for line in emitted.text.split("\n") if (edited := edit(line)) is not None]
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    edited = replace(emitted, text="\n".join(lines), bound_digest=bound)
    report = _deep_reports()[0] if edited == emitted else certificate.check([edited], certificate.TRUSTED)[0]
    return report.step_blockers.get(("grad", "W_q"), ("certified",))


@needs_core
@pytest.mark.parametrize("edit, room", [
    (lambda line: line, True),
    (lambda line: None if line == "stated fixed%20norm%20group%20entries" else line, False),
], ids=["undeclared stated", "undeclared unstated"])
def test_a_fixed_norm_group_has_room_on_its_stated_premise(edit, room):
    """`Core/NormGroup.lean`: deep_transformer's q_norm runs over a fixed head dim without a traced size, which the core
    reads off its bound term (`Core/NormStatistic.lean`); its backward is attained on the stated `fixed norm group
    entries` only. A sent group size is refused (the core decides it)."""
    assert (_q_norm_grad(edit)[0] != "unattained") == room
    with pytest.raises(core.CoreError, match="a sent grpn field"):
        _q_norm_grad(lambda line: line + " grpn=2" if line.startswith("op ") and " out=q_norm " in line else line)


def _q_norm_grad_sized(size: int, edit=lambda line: line) -> tuple:
    """`_q_norm_grad` with deep_transformer's head dim traced at ``size``."""
    dim = Graph.dim

    def sized(self, name, *args, **kwargs):
        return dim(self, name, *args, **({"base_size": size} | kwargs if name == "head_dim" else kwargs))
    with mock.patch.object(Graph, "dim", sized):
        _, solves = certificate.emit(lambda: derive_for(M.deep_transformer(), ADAM), ADAM)
    emitted = plants._classes(solves)[0]
    lines = [kept for line in emitted.text.split("\n") if (kept := edit(line)) is not None]
    edited = certificate.rebound(emitted, lines)
    return certificate.check([edited], certificate.TRUSTED)[0].step_blockers.get(("grad", "W_q"), ("certified",))


@needs_core
@pytest.mark.parametrize("size, edit, room", [
    (2, lambda line: None if line == "stated fixed%20norm%20group%20entries" else line, True),
    (1, lambda line: line, False),
], ids=["two entries", "one entry stated"])
def test_a_fixed_norm_group_has_room_on_two_traced_entries(size, edit, room):
    """`Core/NormStatistic.lean` reads q_norm's entries off its bound term at the traced head size: two entries give an
    rms statistic room without any premise, one never does, whatever is stated."""
    assert (_q_norm_grad_sized(size, edit)[0] != "unattained") == room


def _trainer(build, objective=CROSS_ENTROPY):
    import torch
    from tensor_engine import TrainingScale, trace
    from tensor_engine.setup_plan import Groups

    ids = torch.tensor([[2, 1, 0], [1, 2, 1]])
    targets = ids.roll(-1, 1)
    steps = 7
    tokens = ids.numel() * steps
    traced = trace(build, lambda _: (ids,), (16, 32), {"input_1": "BT"}, objective=objective,
                   scale_bases={"batch": ids.size(0), "tokens": tokens})
    spec = Groups(0.007, (0.82, 0.965), {"width": 32, "batch": 4, "tokens": tokens}, 2e-6, ADAM, 0., stock=True)
    training = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))
    return certificate.Trainer(traced, build(16), spec, training=training, confirmed=frozenset(), steps=steps,
                               seq=ids.size(1), batch=(ids.flatten().tolist(), targets.flatten().tolist()),
                               schedule=None, clip=None, hold_betas=False)


def _emit_trainer(trainer):
    return certificate.emit(lambda: derive_for(trainer.traced.graph, ADAM), ADAM, trainer=trainer)


def _check_trainer_groups(trainer, d, e):
    traced, model, spec = trainer.traced, trainer.model, trainer.groups
    rules = parameterize(d, ADAM, training=trainer.training)
    groups = traced.param_groups(model, rules, traced.bases, spec.base_lr, spec.base_eps, optimizer=ADAM,
                                 base_betas=spec.base_betas, base_weight_decay=spec.base_weight_decay,
                                 reference=spec.reference, stock=True)
    fields = [dict(pair.split("=", 1) for pair in line.split()[2:]) for line in e.text.splitlines()
              if line.startswith("op ")]
    by_name = {f["pname"]: f for f in fields}
    for group in groups:
        name = traced.engine_name(group["name"])
        law, init = traced.base_init[name]
        s = Fraction(init) if law == "normal" else 1
        mu = rules[name].multiplier.value(traced.ratios(traced.bases))
        op, = [op for op in d.graph.ops if op.param is not None and op.param.name == name]
        divisor = -d.params[name].sigma.get("width") - (op.factor.get("width") if op.has_factor else 0)
        assert list(map(Fraction, by_name[name]["adPowers"].split(":"))) == [
            e.steps[kind, name] for kind in ("lr", "eps", "wd")]
        assert Fraction(by_name[name]["adUse"]) == Fraction(op.attrs.get("base_factor", 1.0))
        assert list(map(Fraction, by_name[name]["adGauge"].split(":"))) == [s, mu, divisor]
        assert list(map(Fraction, by_name[name]["adGroup"].split(":"))) == [
            Fraction(init) * Fraction(mu), Fraction(group["lr"]) / s, Fraction(group["eps"]) * s]
    assert "module init redrawn" in certificate.untoken(re.search(r" adSetup=(\S+)", e.text)[1])
    form, a, b, steps, seq, x, y = re.search(r" adRun=(\S+)", e.text)[1].split(":")
    assert form == ADAM.transform_for(d.params[name].param, d.params[name].geometry).step_form
    assert all((Fraction(a), Fraction(b)) == tuple(map(Fraction, g["betas"])) for g in groups)
    assert (int(steps), int(seq)) == (trainer.steps, trainer.seq)
    assert (list(map(int, x.split(","))), list(map(int, y.split(",")))) == trainer.batch
    assert all(g["betas"] != spec.base_betas for g in groups)
    return rules, by_name


@needs_core
def test_trainer_wire_uses_the_rendered_groups_and_refuses_other_trajectories():
    """Fixed and indexed CE close for scheduled AdamW, with and without decay."""
    from torch import nn

    def build(width):
        return nn.Sequential(nn.Embedding(11, width), nn.Linear(width, width, bias=False),
                             nn.Linear(width, 11, bias=False))

    trainer = _trainer(build)
    traced, spec = trainer.traced, trainer.groups
    ratios = {k: Fraction(value) / Fraction(spec.reference[k]) for k, value in traced.bases.items()}

    def emit(**changes):
        return _emit_trainer(replace(trainer, **changes))

    d, (e,) = emit()
    rules, by_name = _check_trainer_groups(trainer, d, e)
    assert core.ask("adam-compile\n" + e.text) == "closed"
    certificate.check([e])
    _, (held,) = emit(hold_betas=True)
    base = tuple(map(Fraction, spec.base_betas))
    assert tuple(map(Fraction, re.search(r" adRun=([^ ]+)", held.text)[1].split(":")[1:3])) == base
    assert core.ask("adam-compile\n" + held.text) == "closed"
    _, (summed,) = _emit_trainer(_trainer(build, replace(CROSS_ENTROPY, batch="sum")))
    assert " adReduction=sum:mean:sum" in summed.text
    with pytest.raises(core.CoreError, match="reduction"):
        core.ask("adam-compile\n" + summed.text)
    with pytest.raises(core.CoreError, match="duplicate gs"):
        core.ask("adam-compile\n" + e.text.replace(" gs=training", " gs=training gs=init"))
    with pytest.raises(core.CoreError, match="seed"):
        core.ask("adam-compile\n" + e.text.replace(" seed=1 ", " seed=width:3 "))
    for field in ("adDecay", "adGroup", "adGauge", "adBase", "adSetup", "adBetas", "adStep", "adInit",
                  "adReduction", "adUnscaled", "adLookup", "adPowers", "adUse"):
        with pytest.raises(core.CoreError, match=field):
            core.ask("adam-compile\n" + re.sub(f" {field}=\\S+", "", e.text, count=1))
    rates = (0.25, 0.5, 0.75, 1., 0.75, 0.25, 0.)
    _, (scheduled,) = emit(schedule=rates)
    sent = (r.split(":") for r in re.search(r" adSchedule=(\S+)", scheduled.text)[1].split(","))
    assert [Fraction(int(m), 2 ** int(k)) for m, k in sent] == list(map(Fraction, rates))
    decay = replace(spec, base_weight_decay=0.02)
    _, (decayed,) = emit(groups=decay)
    for line in decayed.text.splitlines():
        if " adDecay=" in line:
            f = dict(pair.split("=", 1) for pair in line.split()[2:])
            name = f["pname"]
            wd = rules[name].weight_decay.value(ratios, decay.base_weight_decay)
            assert Fraction(f["adDecay"]) == Fraction(wd) * Fraction(by_name[name]["adGauge"].split(":")[0])
    _, (both,) = emit(groups=decay, schedule=rates)
    _, (stream,) = emit(groups=decay, schedule=rates, batch="Order::1:2")
    assert " adBatch=Order%3A%3A1%3A2 " in stream.text and ":-:- " in stream.text
    for other in (scheduled, decayed, both, stream):
        assert core.ask("adam-compile\n" + other.text) == "closed"
    _, (changing,) = emit(batch="shuffled")
    for original in (both, stream):
        bank = re.search(r" adPowers=\S+", original.text)[0]
        for invalid in (" adPowers=-:0:0", " adPowers=0:-:0", " adPowers=0:0:-", bank + bank):
            with pytest.raises(core.CoreError, match="adPowers"):
                core.ask("adam-compile\n" + original.text.replace(bank, invalid, 1))
    bad_decay = re.sub(r" adDecay=\S+", " adDecay=0", both.text)
    short = re.sub(r" adSchedule=\S+", " adSchedule=1/2,1", both.text)
    wrong_size = stream.text.replace("Order%3A%3A1%3A2", "Order%3A%3A1%3A3")
    mixed = e.text.replace("adBatch=-", "adBatch=Order%3A%3A1%3A2")
    for text, reason in [(bad_decay, "decay"), (short, "schedule"), (changing.text, "unsupported changing batch"),
                         (wrong_size, "token count"), (mixed, "ambiguous changing batch")]:
        with pytest.raises(core.CoreError, match=reason):
            core.ask("adam-compile\n" + text)
    with mock.patch.object(core, "_LIB", None):
        with pytest.raises(core.CoreError, match="trainer.*unavailable"):
            emit()


def _trainer_rms(width, eps=None):
    from torch import nn

    model = nn.Sequential(nn.Embedding(11, width), nn.Linear(width, width, bias=False),
                          nn.RMSNorm(width, eps=eps), nn.Linear(width, 11, bias=False))
    nn.init.constant_(model[2].weight, 2.)
    return model


@needs_core
def test_trainer_wire_keeps_runtime_rms_floor_symbolic():
    """Dtype defaults stay symbolic, even on a scheduled, decayed bf16 run. Literal floors stay exact."""
    build = _trainer_rms
    trainer = _trainer(build)
    mixed = build(16)
    mixed[2].double()
    bf16 = _trainer(lambda w: build(w).bfloat16())
    scheduled = replace(bf16, groups=replace(bf16.groups, base_weight_decay=0.02),
                        schedule=(0.5, 0., 1., 1., 0.75, 0.5, 0.25))
    for case in (trainer, replace(trainer, model=build(16).double()), replace(trainer, model=mixed),
                 _trainer(lambda w: build(w).half()), scheduled):
        _, (e,) = _emit_trainer(case)
        assert re.findall(r" adFloor=(\S+)", e.text) == ["runtime"]
        assert core.ask("adam-compile\n" + e.text) == "closed"
    certificate.check([e])
    policy = re.search(r" adFloorPolicy=(\S+)", e.text)[1]
    for edited in (e.text.replace(" adFloorPolicy=" + policy, ""),
                   e.text.replace(policy, policy.rsplit(";", 1)[0]),
                   e.text.replace(policy, policy.replace("bfloat16", "unknown")),
                   e.text.replace(policy, policy.replace("runtime", "1/128")),
                   e.text.replace(policy, policy + " adFloorPolicy=" + policy)):
        with pytest.raises(core.CoreError, match="adFloorPolicy"):
            core.ask("adam-compile\n" + edited)
    for floor in ("0", "-1", "unbound", "width:1"):
        with pytest.raises(core.CoreError, match="adFloor"):
            core.ask("adam-compile\n" + e.text.replace("adFloor=runtime", f"adFloor={floor}"))
    with pytest.raises(core.CoreError, match="duplicate adFloor"):
        core.ask("adam-compile\n" + e.text.replace("adFloor=runtime", "adFloor=1 adFloor=runtime"))
    with pytest.raises(core.CoreError, match="missing adFloor"):
        core.ask("adam-compile\n" + re.sub(r" adFloor=\S+", "", e.text))
    with pytest.raises(core.CoreError, match="digest"):
        certificate.check([replace(e, text=re.sub(r" adFloor=\S+", " adFloor=1", e.text))])

    _, (varying,) = _emit_trainer(_trainer(lambda w: build(w, 1 / w)))
    assert " adUnscaled=width:-1" in varying.text
    with pytest.raises(core.CoreError, match="adUnscaled.*width-dependent"):
        core.ask("adam-compile\n" + varying.text)

    # A valued literal cannot be reinterpreted as a runtime parameter or changed independently.
    literal = _trainer(lambda w: build(w, 0.003))
    d, (other,) = _emit_trainer(literal)
    _check_trainer_groups(literal, d, other)
    assert f" adFloor={Fraction(literal.model[2].eps)}" in other.text
    assert core.ask("adam-compile\n" + other.text) == "closed"
    for floor in ("runtime", "1"):
        with pytest.raises(core.CoreError, match="unsupported term"):
            core.ask("adam-compile\n" + re.sub(r" adFloor=\S+", f" adFloor={floor}", other.text))


@needs_core
def test_trainer_binds_probe_dtypes_and_lookup_pullback():
    """Equal shapes and forward options do not establish the floor policy or the weight gradient."""
    import torch
    from torch import nn
    from tensor_engine import trace
    from tensor_engine.setup_plan import Groups

    ids = torch.tensor([[0, 1, 1], [0, 1, 1]])
    targets = [[1, 1, 3], [1, 1, 0]]
    groups = Groups(0.007, (0.82, 0.965), {"width": 32}, 2e-6, ADAM, 0.02, stock=True)

    def wire(vary=False, **lookup):
        def build(width):
            model = nn.Sequential(nn.Embedding(11, width, **lookup), nn.Linear(width, width, bias=False),
                                  nn.RMSNorm(width, eps=None if vary else 0.003), nn.Linear(width, 11, bias=False))
            nn.init.constant_(model[2].weight, 2.)
            return model if vary and width != 16 else model.double()

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(249)
            traced = trace(build, lambda _: (ids,), (16, 32), {"input_1": "BT"}, objective=CROSS_ENTROPY)
            trainer = certificate.Trainer(traced, build(16), groups, training=None, confirmed=frozenset(),
                                          steps=3, seq=3, batch=(ids.flatten().tolist(), sum(targets, [])),
                                          schedule=(0.5, 0., 1.), clip=None, hold_betas=False)
            _, (e,) = _emit_trainer(trainer)
        certificate.check([e])
        return e

    varying = wire(vary=True)
    policy = re.search(r" adFloorPolicy=(\S+)", varying.text)[1]
    assert policy.split(";") == ["3", "16:runtime:float64:float64:float64:cpu",
                                 "32:runtime:float32:float32:float32:cpu", "64:runtime:float32:float32:float32:cpu"]
    with pytest.raises(core.CoreError, match="adFloorPolicy.*dtype"):
        core.ask("adam-compile\n" + varying.text)
    with pytest.raises(core.CoreError, match="digest"):
        certificate.check([replace(varying, text=varying.text.replace(policy, policy.replace("float64", "float32")))])

    plain = wire()
    assert "adLookup=scatter:-:0:0" in plain.text.split()
    assert core.ask("adam-compile\n" + plain.text) == "closed"
    for opts, mode in [({"scale_grad_by_freq": True}, "-:1:0"), ({"padding_idx": 0}, "0:0:0"),
                       ({"sparse": True}, "-:0:1")]:
        changed = wire(**opts)
        assert f"adLookup=scatter:{mode}" in changed.text.split()
        assert changed.bound_digest != plain.bound_digest
        with pytest.raises(core.CoreError, match="adLookup.*scatter-add"):
            core.ask("adam-compile\n" + changed.text)
        with pytest.raises(core.CoreError, match="digest"):
            certificate.check([replace(changed, text=changed.text.replace(f"scatter:{mode}", "scatter:-:0:0"))])


@needs_core
def test_order_binds_the_embedding_scatter_on_repeated_tokens(tmp_path):
    """Same ordered windows, but only the plain pullback adds every cotangent."""
    import json
    import numpy as np
    import torch
    from torch import nn
    from experiments.release import data, train
    from tensor_engine import trace
    from tensor_engine.setup_plan import Groups

    shard = [0, 1, 1, 0, 1, 1, 3, 1, 2, 4, 0, 0, 5, 4, 1, 6, 6, 0, 7]
    np.asarray(shard, dtype="<u2").tofile(tmp_path / "train.bin")
    (tmp_path / "manifest.json").write_text(json.dumps({
        "dtype": "uint16", "splits": {"train": [{"file": "train.bin"}]}}), encoding="utf-8")
    shards = data.Shards(tmp_path, "train")
    order = data.Order(shards.windows(3), 91)
    batches = [order.global_batch(t, 2) for t in range(3)]
    assert [b.tolist() for b in batches] == [[1, 0], [5, 4], [3, 2]]
    ids, targets = train._batch(shards, order, batches[0], 3, "cpu")
    assert ids.tolist() == [[0, 1, 1], [0, 1, 1]] and targets.tolist() == [[1, 1, 3], [1, 1, 0]]

    def run(**options):
        def build(w):
            return nn.Sequential(nn.Embedding(11, w, **options), nn.Linear(w, w, bias=False),
                                 nn.Linear(w, 11, bias=False)).double()

        torch.manual_seed(249)
        traced = trace(build, lambda _: (ids,), (16, 32), {"input_1": "BT"}, objective=CROSS_ENTROPY)
        model = build(16)
        spec = Groups(0.007, (0.82, 0.965), {"width": 32}, 2e-6, ADAM, 0.02, stock=True)
        trainer = certificate.Trainer(traced, model, spec, training=None, confirmed=frozenset(), steps=3,
                                      seq=3, batch="Order::91:2", schedule=(0.5, 0., 1.), clip=None, hold_betas=False)
        d, (e,) = _emit_trainer(trainer)
        certificate.check([e])
        assert ":-:- adBatch=Order%3A%3A91%3A2 " in e.text
        rules = parameterize(d, ADAM)
        traced.apply_multipliers(model, rules, traced.bases, d.factors)
        torch.manual_seed(78)
        traced.init_(model, rules, traced.bases)
        groups = traced.param_groups(model, rules, traced.bases, spec.base_lr, spec.base_eps, optimizer=ADAM,
                                     base_betas=spec.base_betas, base_weight_decay=spec.base_weight_decay,
                                     reference=spec.reference, stock=True)
        for group in groups:
            group["lr"] *= trainer.schedule[0]
        optim = torch.optim.AdamW(groups)
        emb = model[0](ids)
        emb.retain_grad()
        nn.functional.cross_entropy(model[2](model[1](emb)).flatten(0, 1), targets.flatten()).backward()
        cot = torch.stack([emb.grad[ids == k].sum(dim=0) for k in (0, 1)])
        weight = model[0].weight
        grad = weight.grad[:2]
        optim.step()
        avg = optim.state[weight]["exp_avg"][:2]
        torch.testing.assert_close(avg, grad * (1 - spec.base_betas[0]))
        return e, cot, grad, avg

    with torch.random.fork_rng(devices=[]):
        plain, cot, grad, avg = run()
        freq, freq_cot, freq_grad, freq_avg = run(scale_grad_by_freq=True)
        pad, pad_cot, pad_grad, _ = run(padding_idx=0)
    torch.testing.assert_close(grad, cot)
    torch.testing.assert_close(freq_cot, cot)
    assert cot[1, 0] != 0 and pad_cot[0, 0] != 0
    torch.testing.assert_close(freq_grad[1], cot[1] / 4)
    torch.testing.assert_close(freq_avg[1], avg[1] / 4)
    assert pad_grad[0].count_nonzero() == 0
    assert "adLookup=scatter:-:0:0" in plain.text.split()
    assert core.ask("adam-compile\n" + plain.text) == "closed"
    for other, mode in ((freq, "-:1:0"), (pad, "0:0:0")):
        assert f"adLookup=scatter:{mode}" in other.text.split()
        assert other.bound_digest != plain.bound_digest
        with pytest.raises(core.CoreError, match="adLookup.*scatter-add"):
            core.ask("adam-compile\n" + other.text)
    for field in ("adSetup", "adUnscaled", "adLookup"):
        with pytest.raises(core.CoreError, match=field):
            core.ask("adam-compile\n" + re.sub(f" {field}=\\S+", "", plain.text, count=1))
    with pytest.raises(core.CoreError, match="token count"):
        core.ask("adam-compile\n" + plain.text.replace("Order%3A%3A91%3A2", "Order%3A%3A91%3A3"))


@needs_core
def test_order_checks_rms_policy_on_the_width_probes():
    """Order shares a single floor policy per site, including with lr schedules and decay."""
    def emit(builder):
        t = _trainer(builder)
        _, (e,) = _emit_trainer(replace(t, batch=f"Order:{'e' * 64}:91:2",
                                        groups=replace(t.groups, base_weight_decay=0.02),
                                        schedule=(0.5, 0., 1., 1., 0.75, 0.5, 0.25)))
        certificate.check([e])
        return e.text

    bf16 = emit(lambda w: _trainer_rms(w).bfloat16())
    assert re.findall(r" adFloor=(\S+)", bf16) == ["runtime"]
    assert core.ask("adam-compile\n" + bf16) == "closed"
    with pytest.raises(core.CoreError, match="adFloorPolicy"):
        core.ask("adam-compile\n" + re.sub(r" adFloorPolicy=\S+", "", bf16))
    varying = emit(lambda w: _trainer_rms(w).double() if w == 16 else _trainer_rms(w))
    with pytest.raises(core.CoreError, match="adFloorPolicy.*dtype"):
        core.ask("adam-compile\n" + varying)
    moving = emit(lambda w: _trainer_rms(w, 1 / w))
    with pytest.raises(core.CoreError, match="adUnscaled"):
        core.ask("adam-compile\n" + moving)


@needs_core
def test_trainer_wire_binds_the_executed_score_multiplier():
    """A fixed power doesn't determine the multiplier: use a nondefault SDPA scale."""
    from torch import nn
    from torch.nn import functional as F

    class Attend(nn.Module):
        def __init__(self, eps):
            super().__init__()
            self.eps = eps

        def forward(self, x):
            b, t, _ = x.shape
            z = x.reshape(b, t, -1, 4).transpose(1, 2)
            q = F.rms_norm(z, (4,), eps=self.eps)
            y = F.scaled_dot_product_attention(q, z, z, is_causal=True, scale=0.37)
            return y.transpose(1, 2).reshape(b, t, -1)

    def build(width, eps=0.125):
        return nn.Sequential(nn.Embedding(11, width), Attend(eps), nn.Linear(width, 11, bias=False))

    trainer = _trainer(build)
    _, (e,) = _emit_trainer(trainer)
    score, = [op for op in trainer.traced.graph.ops if "base_factor" in op.attrs]
    fields, = [dict(p.split("=", 1) for p in line.split()[2:]) for line in e.text.splitlines()
               if line.startswith("op ") and " adFactor=" in line]
    assert certificate.untoken(fields["out"]) == score.output.name
    assert Fraction(fields["adFactor"]) == Fraction(score.attrs["base_factor"]) == Fraction(0.37)
    certificate.check([e])
    with pytest.raises(core.CoreError, match="digest"):
        certificate.check([replace(e, text=e.text.replace(f' adFactor={fields["adFactor"]}', ' adFactor=1'))])

    # Compiler probes, not attempts to pass the old digest with a changed graph.
    def compile_bound(text):
        return core.ask("adam-compile\n" + text)

    assert " adFloor=1/8" in e.text and compile_bound(e.text) == "closed"
    _, (runtime,) = _emit_trainer(_trainer(lambda w: build(w, None)))
    assert " adFloor=runtime" in runtime.text and compile_bound(runtime.text) == "closed"
    # Changing windows use exactly the same checked head closure and bound factor.
    _, (stream,) = _emit_trainer(replace(trainer, batch="Order::1:2"))
    assert " adBatch=Order%3A%3A1%3A2 " in stream.text and compile_bound(stream.text) == "closed"
    with pytest.raises(core.CoreError, match="adFactor"):
        compile_bound(re.sub(r" adFactor=\S+", "", stream.text))
    # Keep the probe declaration consistent, so only the valued leaf can catch the mismatch.
    for original, old, new in ((e, "1/8", "runtime"), (e, "1/8", "1/4"), (runtime, "runtime", "1/8")):
        edit = original.text.replace(f"adFloor={old}", f"adFloor={new}").replace(f":{old}:", f":{new}:")
        with pytest.raises(core.CoreError, match="no local rule"):
            compile_bound(edit)
    for value in ("", " adFactor=1/0", " adFactor=1 adFactor=1"):
        with pytest.raises(core.CoreError, match="adFactor"):
            compile_bound(re.sub(r" adFactor=\S+", value, e.text))
    with pytest.raises(core.CoreError, match="adFactor"):
        compile_bound(e.text.replace("kind=softmax", "kind=softmax adFactor=2"))
    vt = fields["vt"]
    assert compile_bound(e.text.replace("kind=contract", "kind=alias")) == "closed"
    for old, new in (("mul 2 2 3", "mul 2 3 2"), ("ein 4 0 1 4 2 2 0 1", "ein 4 0 1 4 2 2 1 0"),
                     ("in 0 4 0 1 2 3 in 1 4 0 4 2 3", "in 1 4 0 4 2 3 in 0 4 0 1 2 3")):
        edit = vt.replace(quote(old), quote(new))
        assert edit != vt and compile_bound(e.text.replace(vt, edit)) == "closed"
    with pytest.raises(core.CoreError, match="no local rule.*move"):
        compile_bound(e.text.replace(quote("radix 2 3 4"), quote("radix 2 4 3")))


@needs_core
def test_trainer_links_grouped_rotary_attention_by_its_index_program():
    from torch import nn
    from torch.nn import functional as F

    class Grouped(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.q = nn.Linear(width, width, bias=False)
            self.kv = nn.Linear(width, width // 2, bias=False)

        def forward(self, x):
            b, t, _ = x.shape
            q = rotary(self.q(x).reshape(b, t, -1, 4), position_scale=1.5, base=1000)
            k = self.kv(x).reshape(b, t, -1, 4).transpose(1, 2)
            y = F.scaled_dot_product_attention(q.transpose(1, 2), k, k, is_causal=True, enable_gqa=True)
            return y.transpose(1, 2).reshape(b, t, -1)

    def build(width):
        return nn.Sequential(nn.Embedding(11, width), Grouped(width), nn.Linear(width, 11, bias=False))

    _, (e,) = _emit_trainer(_trainer(build))
    assert " adFactor=1/2" in e.text and core.ask("adam-compile\n" + e.text) == "closed"
    # Change just the exponentiation base to zero in the valued DAG.
    bad = e.text.replace(quote("c 0x3E8 0x1"), quote("c 0x0 0x1"))
    assert bad != e.text
    with pytest.raises(core.CoreError, match="no local rule.*pow"):
        core.ask("adam-compile\n" + bad)


def _gated_trainer(scale=None, *, down=1., query=1.):
    """Residual product downstream of an optional, explicitly scaled attention branch."""
    from torch import nn

    class Model(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.x = nn.Embedding(11, d)
            if scale is not None:
                self.n = nn.RMSNorm(d)
                self.q, self.k, self.h, self.o = (nn.Linear(d, d, bias=False) for _ in range(4))
            self.m = nn.RMSNorm(d)
            self.u, self.v = (nn.Linear(d, 2 * d, bias=False) for _ in range(2))
            self.w, self.t = nn.Linear(2 * d, d, bias=False), nn.RMSNorm(d)
            self.r = nn.Linear(d, 11, bias=False)

        def forward(self, input_1):
            x = self.x(input_1)
            if scale is not None:
                b, t, _ = x.shape
                y = self.n(x)

                def heads(z):
                    return z.reshape(b, t, -1, 4).transpose(1, 2)

                q, k, v = heads(self.q(y) * query), heads(self.k(y)), heads(self.h(y))
                a = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)
                x = x + self.o(a.transpose(1, 2).reshape(b, t, -1))
            m = self.m(x)
            return self.r(self.t(x + self.w(nn.functional.silu(self.u(m)) * self.v(m)) * down))

    return _trainer(Model)


@needs_core
def test_trained_order_does_not_make_a_zero_multiplier_an_attained_power():
    import torch

    for scale in (0.5, 0.):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(127)
            trainer = _gated_trainer(scale)
        for t in (trainer, replace(trainer, batch="Order::3:2")):
            d, (e,) = _emit_trainer(t)
            assert not d.unresolved
            assert re.findall(r" adFactor=(\S+)", e.text) == [str(Fraction(scale))]
            # Both real-valued programs close. Only the nonzero factor admits order credit.
            assert core.ask("adam-compile\n" + e.text) == "closed"
            report, = certificate.check([e], certificate.TRUSTED)
            for kind in ("grad", "eps"):
                for name in ("q.weight", "k.weight"):
                    key = kind, name
                    assert e.steps[key] == -1
                    if scale:
                        assert report.steps[key] == "certified"
                        assert "mul_backward" in report.step_reads[key][0]
                    else:
                        assert report.step_blockers[key] == ("credit mul_backward", True)


@needs_core
@pytest.mark.parametrize("site, affected", [("w", ("u", "v")), ("q", ("q", "k"))])
def test_trained_order_binds_fused_literal_on_the_actual_use(site, affected):
    """Same gauge and monomial, but zero annihilates both paths. No wire edits for this pair."""
    import torch

    controls = {}
    for value in (0.5, 0., -1.75):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(127)
            trainer = _gated_trainer(down=value) if site == "w" else _gated_trainer(0.5, query=value)
        for indexed, t in enumerate((trainer, replace(trainer, batch="Order::3:2"))):
            d, (e,) = _emit_trainer(t)
            assert not d.unresolved
            op, = [g for g in d.graph.ops if g.param and g.param.name == site + ".weight"]
            assert op.attrs["base_factor"] == value
            line, = [l for l in e.text.splitlines() if l.startswith("op ") and f" pname={site}.weight " in l]
            literal = f" adUse={Fraction(value)} "
            assert line.count(" adUse=") == 1 and literal in line and " adFactor=" not in line
            if indexed in controls:
                old, base = controls[indexed]
                assert old.replace(" adUse=1/2 ", literal) == line
                assert base.bound_digest != e.bound_digest and base.steps == e.steps
            else:
                controls[indexed] = line, e
            assert core.ask("adam-compile\n" + e.text) == "closed"
            report, = certificate.check([e], certificate.TRUSTED)
            keys = [(kind, p + ".weight") for kind in ("grad", "eps") for p in affected]
            for k in keys:
                assert e.steps[k] == -1
                if value:
                    assert report.steps[k] == "certified"
                    assert "mul_backward" in report.step_reads[k][0]
                else:
                    assert report.step_blockers[k] == ("credit mul_backward", True)

            # W's own gradient would otherwise pass *without* using a
            # product exception. Its VJP vanishes just as surely as dL/dp.
            if not value and site == "w":
                for kind in ("grad", "eps"):
                    assert report.step_blockers[kind, "w.weight"] == ("step reading", False)
                    assert "adUse" in report.steps[kind, "w.weight"]

            if value == 0.5:
                changed = e.text.replace(line, line.replace(literal, " adUse=1 "))
                with pytest.raises(core.CoreError, match="digest"):
                    certificate.check([replace(e, text=changed)], certificate.TRUSTED)
                for bad in (" ", " adUse=1/2 adUse=1/2 ", " adUse=1/0 "):
                    wire = certificate.rebound(e, e.text.replace(line, line.replace(literal, bad)).splitlines())
                    with pytest.raises(core.CoreError, match="adUse"):
                        core.ask("adam-compile\n" + wire.text)
                    refused, = certificate.check([wire], certificate.TRUSTED)
                    assert all(refused.step_blockers[k] == ("credit mul_backward", True) for k in keys)
                    assert "certified" not in refused.steps.values()


@needs_core
def test_fused_use_also_guards_ordinary_step_verdicts_without_a_trainer():
    for value in (0.5, 0.):
        graph = _gated_trainer(down=value).traced.graph
        _, (e,) = certificate.emit(lambda: derive_for(graph, ADAM), ADAM)
        assert " adRun=" not in e.text
        c, = certificate.check([e], certificate.TRUSTED)
        k = "grad", "w.weight"
        if value:
            assert c.steps[k] == "certified"
        else:
            assert c.step_blockers[k] == ("step reading", False)
            assert "adUse" in c.steps[k]


@needs_core
def test_refused_bank_cannot_supply_an_unbound_training_power():
    from tensor_engine.assumptions import DECAY_EQUILIBRIUM
    from tensor_engine.calculus import Chain

    class Extra(Chain):
        contract_key = "review@1"

        def weight_decay(self, r, lr, radius="update"):
            return r.sigma * -2

    opt = Extra(ADAM.transform, "adam")
    trainer = _gated_trainer()
    trainer = replace(trainer, groups=replace(trainer.groups, optimizer=opt, base_weight_decay=.125),
                      schedule=(.5, 1., 1., .75, .5, .25, .125))

    def derive():
        d = derive_for(trainer.traced.graph, opt)
        solve.decide(d, DECAY_EQUILIBRIUM, Decision.FAILED, "readout retention unbounded")
        return d

    for t in (trainer, replace(trainer, batch="Order::3:2")):
        _, (e,) = certificate.emit(derive, opt, trainer=t)
        key = "wd", "r.weight"
        assert e.steps[key] == 2
        forged = replace(e, text=e.text.replace("coef wd r.weight 2", "coef wd r.weight 1"))
        assert sum(a != b for a, b in zip(e.text, forged.text, strict=True)) == 1
        assert forged.bound_digest == e.bound_digest and forged.steps == e.steps
        for item in (e, forged):
            with pytest.raises(core.CoreError, match="adPowers"):
                core.ask("adam-compile\n" + item.text)
            report, = certificate.check([item], certificate.TRUSTED)
            assert "weight_decay_equilibrium rests on decay equilibrium" in report.steps[key]
            for kind in ("grad", "eps"):
                if item is e:
                    assert report.step_blockers[kind, "u.weight"] == ("credit mul_backward", True)
                else:   # r's forged decay unbinds its descriptor: no band at r's backward row (`Optim.readsWeight`)
                    assert report.step_blockers[kind, "u.weight"] == ("decided premise", True)
                    assert "backward row of r.weight" in report.steps[kind, "u.weight"]
        # u's own decay forged keeps r's witness bound: u's steps still reach the step row's credit gate
        u_forged = replace(e, text=e.text.replace("coef wd u.weight 1", "coef wd u.weight 2"))
        assert u_forged.text != e.text
        report, = certificate.check([u_forged], certificate.TRUSTED)
        assert "decay equilibrium" in report.steps["wd", "u.weight"]
        for kind in ("grad", "eps"):
            assert report.step_blockers[kind, "u.weight"] == ("credit mul_backward", True)
        # Changing the renderer record as well must invalidate the original digest.
        edited = forged.text.replace(" adPowers=-1:0:2 ", " adPowers=-1:0:1 ")
        assert edited != forged.text
        with pytest.raises(core.CoreError, match="digest"):
            certificate.check([replace(forged, text=edited)], certificate.TRUSTED)



@cache
def _zoo_emitted(name: str):
    derivation, emitted = certificate.emit(lambda: derive_for(getattr(M, name)(), ADAM))
    return derivation, emitted[0]


def _fixed_scale() -> Graph:
    """A linear's output times the fixed literal 1/2 (a scale op without a parameter), its output the loss."""
    g = Graph()
    d = g.dim("d", width=1)
    g.loss(g.scale(g.linear(g.input("x", d, encoding=DENSE), d, "W"), Mono(), "s", base_factor=.5), MSE)
    return g


@cache
def _local_emitted(name: str):
    """The first certificate of a test graph: ``gelu_mlp`` (the mlp with gelu) or ``fixed_scale`` (`_fixed_scale`)."""
    graph = M.mlp(act="gelu") if name == "gelu_mlp" else _fixed_scale()
    derivation, (emitted,) = certificate.emit(lambda: derive_for(graph, ADAM))
    return derivation, emitted


def _bound_terms(edit=None, model: str = "mlp") -> dict:
    """The core's term binding (`term-bind`) of ``model``'s first certificate (a zoo model's or `_local_emitted`'s),
    each line through ``edit(graph, line)``."""
    local = model in ("gelu_mlp", "fixed_scale")
    derivation, emitted = _emitted() if model == "mlp" else _local_emitted(model) if local else _zoo_emitted(model)
    lines = emitted.text.split("\n")
    return term_witness.bindings("\n".join(lines if edit is None else (edit(derivation.graph, l) for l in lines)))


def _first(graph, kind: str) -> int:
    return next(i for i, op in enumerate(graph.ops) if op.kind == kind)


def _shared_dim(graph) -> int:
    """The first op whose term holds two labels on one dim."""
    return next(i for i, op in enumerate(graph.ops) if (v := term_witness.valued(op)) is not None and
                len([lab.dim for lab in v[1] if lab.dim is not None]) > len({lab.dim for lab in v[1] if lab.dim}))


def _pick(kind):
    """The op a plant edits: the first of ``kind``, or ``kind`` itself where it picks."""
    return kind if callable(kind) else lambda graph: _first(graph, kind)


def _line_edit(kind, head: str, change):
    """An edit of the picked op's line starting ``head`` (`op` or `wit`) through ``change(op, line)``."""
    def edit(graph, line):
        i = _pick(kind)(graph)
        return change(graph.ops[i], line) if line.startswith(f"{head} {i} ") else line
    return edit


def _field(key: str, change):
    """A line's percent-encoded ``key`` field, its decoded value through ``change(op, value)``."""
    def edit(op, line):
        old = re.search(rf" {key}=(\S*)", line).group(1)
        new = rulecheck_fields.token(change(op, rulecheck_fields.untoken(old)))
        return line.replace(f" {key}={old}", f" {key}={new}")
    return edit


def _raw(key: str, change):
    """A witness line's ``key`` field through ``change(op, value)``; None drops the field."""
    def edit(op, line):
        old = re.search(rf" {key}=(\S*)", line).group(1)
        new = change(op, old)
        return line.replace(f" {key}={old}", "" if new is None else f" {key}={new}")
    return edit


def _factor_as_three(op, wire: str) -> str:
    """The last value token `f` (the factor leaf: the node values close the wire) read as the constant 3."""
    tokens = wire.split(" ")
    k = len(tokens) - 1 - tokens[::-1].index("f")
    return " ".join([*tokens[:k], "c", "3", "1", *tokens[k + 1:]])


def _values(value: str) -> list[float]:
    """A witness tensor's entries (base64 of big-endian float64s)."""
    data = base64.b64decode(value)
    return list(struct.unpack(f">{len(data) // 8}d", data))


def _tensor(values: list[float]) -> str:
    return base64.b64encode(struct.pack(f">{len(values)}d", *values)).decode()


def _moved(op, value: str) -> str:
    """A tensor's first entry moved by 1."""
    first, *rest = _values(value)
    return _tensor([first + 1, *rest])


def _zeroed(op, value: str) -> str:
    return _tensor([0.0] * len(_values(value)))


def _shortened(op, value: str) -> str:
    """The first input less its first entry."""
    first, *rest = value.split(";")
    return ";".join([_tensor(_values(first)[1:]), *rest])


def _same_dim_apart(op, ve: str) -> str:
    """The second of two labels of ``op``'s term on one dim at an extent one above the first's."""
    labels = term_witness.valued(op)[1]
    i, j = next((i, j) for i, a in enumerate(labels) for j, b in enumerate(labels)
                if i < j and a.dim is not None and a.dim == b.dim)
    extents = ve.split(";")
    extents[j] = str(int(extents[i]) + 1)
    return ";".join(extents)


def _batch_one(op, ve: str) -> str:
    return ";".join(["1", *ve.split(";")[1:]])


def _dropped(graph, line):
    return "" if line.startswith(f"wit {_first(graph, 'act')} ") else line


def _doubled(graph, line):
    return f"{line}\n{line}" if line.startswith(f"wit {_first(graph, 'act')} ") else line


def _why(graph, line):
    i = _first(graph, "act")
    return f"wit {i} why=planted" if line.startswith(f"wit {i} ") else line


def _sharers(emitted, i: int) -> set[int]:
    """The ops whose witness line shares op ``i``'s (`wit k as=i`)."""
    return {int(k) for k, j in re.findall(r"^wit (\d+) as=(\d+)$", emitted.text, re.M) if int(j) == i}


DIFFERS = "its output differs from its kernel's"
# plant -> (edit, the kind of the op it plants at, the projection it unbinds, the core's reason)
TERM_PLANTS = {
    "constant": (_line_edit("linear", "op", _field("vt", _factor_as_three)), "linear", "vt", DIFFERS),
    "function": (_line_edit("act", "op", _field("vt", lambda op, w: w.replace(" relu ", " tanh "))), "act", "vt",
                 DIFFERS),
    "program": (_line_edit("act", "op", _field("prog", lambda op, p: p.replace(" relu ", " tanh "))), "act",
                "prog", DIFFERS),
    "output": (_line_edit("act", "wit", _raw("y", _moved)), "act", "vt", DIFFERS),
    "extent below 2": (_line_edit("act", "wit", _raw("ve", _batch_one)), "act", "vt", "a label of extent below 2"),
    "dims not apart": (_line_edit(_shared_dim, "wit", _raw("ve", _same_dim_apart)), _shared_dim, "vt",
                       "its extents do not tell its dims apart"),
    "no witness": (_dropped, "act", "vt", "no witness"),
    "two witnesses": (_doubled, "act", "vt", "two witnesses"),
    "emitter's reason": (_why, "act", "vt", "no witness: planted"),
    "malformed": (_line_edit("linear", "wit", _raw("dw", lambda op, v: None)), "linear", "vt",
                  "a malformed witness: no dw field"),
    "no parameter gradient": (_line_edit("linear", "wit", _raw("dw", lambda op, v: "_")), "linear", "vt",
                              "a witness not of its op's inputs and parameter"),
    "box": (_line_edit("act", "wit", _raw("x", _shortened)), "act", "vt",
            "a witnessed tensor not over its node's box"),
    "degenerate": (_line_edit("act", "wit", _raw("y", _zeroed)), "act", "vt", "a degenerate witness"),
    "a NaN output": (_line_edit("act", "wit", _raw("y", lambda op, v: _tensor([math.nan, *_values(v)[1:]]))), "act",
                     "vt", DIFFERS),
    "an infinite output": (_line_edit("act", "wit", _raw("y", lambda op, v: _tensor([-math.inf, *_values(v)[1:]]))),
                           "act", "vt", DIFFERS),
    "untied factor": (_line_edit("linear", "op", lambda op, l: re.sub(r" adUse=\S+", "", l)), "linear", "vt",
                      "a factor leaf the certificate does not bind"),
    "floor": (_line_edit("act", "op", _field("prog", lambda op, p: p.replace(" in 0 _ 0 0 ", " in 0 positive 0 0 "))),
              "act", "prog", "an input floor the witnessed input breaks"),
} | {     # the core's base64 decoder, on the act's witnessed output
    f"decoder: {why}": (_line_edit("act", "wit", _raw("y", lambda op, v, bad=bad: bad)), "act", "vt",
                        f"a malformed witness: {reason}")
    for why, bad, reason in (("a bad digit", "AA!A", "a base64 digit !"), ("three pads", "A===", "malformed base64"),
                             ("a pad mid-string", "AA=A", "a base64 digit ="),
                             ("a length not a multiple of 4", "AAAAA", "malformed base64"),
                             ("three bytes", "AAAA", "not a whole number of floats"),
                             ("five bytes", "AAAAAAA=", "not a whole number of floats"))}


@needs_core
def test_every_mlp_term_and_program_binds_to_its_kernels_witness():
    """`Core/TermBind`: each op's valued term and scalar program equal its executed kernel's witnessed output and
    gradients (the clean case of `TERM_PLANTS`)."""
    bound = _bound_terms()
    assert bound["vt"] and bound["prog"] and set(bound["vt"].values()) | set(bound["prog"].values()) == {"ok"}, bound


@needs_core
@pytest.mark.parametrize("plant", TERM_PLANTS)
def test_a_term_its_witness_does_not_bind_is_unbound_with_its_reason(plant):
    """A changed term, program or witness, a witness of the wrong shape, a degenerate, missing or doubled one, extents
    that break the term's labels, an untied factor leaf or a broken input floor leaves that op's term (or program)
    unbound with its reason; every other op stays bound but those sharing its witness (`wit k as=i`), which read its
    verdict or refuse the share."""
    edit, kind, key, reason = TERM_PLANTS[plant]
    i = _pick(kind)(_emitted()[0].graph)
    shared = _sharers(_emitted()[1], i)
    bound = _bound_terms(edit)
    assert bound[key][i] == reason
    assert all(v == "ok" for k, v in bound[key].items() if k != i and k not in shared), bound[key]
    assert all(bound[key][k] in (reason, "a witness shared amiss") for k in shared), bound[key]


@needs_core
def test_an_op_shares_an_earlier_ops_witness_only_where_they_run_one_kernel():
    """`TermBind.witnessTable`: mlp's repeated ops share their first's witness (`wit k as=j`) and bind; a share naming
    an op of another kernel (`sameKernel`) or a later one is refused."""
    text = _emitted()[1].text
    k, j = map(int, re.search(r"^wit (\d+) as=(\d+)$", text, re.M).groups())
    assert term_witness.bindings(text)["vt"][k] == "ok"
    other = next(i for i in range(k) if i != j)
    for target in (other, k + 1):
        edited = text.replace(f"wit {k} as={j}", f"wit {k} as={target}")
        assert term_witness.bindings(edited)["vt"][k] == "a witness shared amiss"


def _program(op):
    """``op``'s scalar program as `prog` sends it: its nodes and its wire before the labelling."""
    defn = term_for(primitives.of(op), op)
    nodes, wire, _ = scalar._guarded(op, defn, "exact")
    return nodes, wire


def _relation_as_leaf(op, prog: str) -> str:
    """Its mask's relation sent as a data-free leaf."""
    return re.sub(r"rel <= (\d+) (\d+) 0 0", "leaf 0 0 0 0 1", prog, count=1)


def _pm_at(op, pm: str, n: int, value: str) -> str:
    entries = pm.split(";")
    entries[n] = value
    return ";".join(entries)


def _unshared_predicate(op, pm: str) -> str:
    """The program's predicate node shares no `vt` node."""
    nodes, _ = _program(op)
    return _pm_at(op, pm, next(n for n, t in enumerate(nodes) if isinstance(t, term.Pred)), "_")


def _both(*edits):
    def edit(graph, line):
        for e in edits:
            line = e(graph, line)
        return line
    return edit


AS_LEAF = _line_edit("softmax", "op", _field("prog", _relation_as_leaf))
PROGRAM_CLEAN = {   # name -> (edit, the kind of the op), each binding its program on attention_block
    "a reshape's regrouping read off its vt node": (None, "reshape"),
    "a causal softmax as sent": (None, "softmax"),
    "its mask's relation as a leaf read off its vt predicate": (AS_LEAF, "softmax"),
}
PROGRAM_PLANTS = {  # name -> (edit, the kind of the op, the program's reason) on attention_block
    "a regrouping read as a copy": (_line_edit("reshape", "op", _field("prog", lambda op, p: p.replace(" radix ",
                                                                                                     " copy "))),
                                    "reshape", "not evaluable: a move outside its instruction's class"),
    "a move on an unshared operand": (_line_edit("reshape", "wit", _raw("pm", lambda op, v: _pm_at(op, v, 0, "_"))),
                                      "reshape", "not evaluable: a move on another operand"),
    "labels of another count": (_line_edit("reshape", "wit", _raw("pm", lambda op, v: _pm_at(op, v, 1, "0"))),
                                "reshape", "its program's labels are not its term's"),
    "a leaf no vt node computes": (_both(AS_LEAF, _line_edit("softmax", "wit", _raw("pm", _unshared_predicate))),
                                   "softmax", "not evaluable: a leaf no shared vt node computes or supplies"),
}


@needs_core
@pytest.mark.parametrize("name", PROGRAM_CLEAN)
def test_a_program_whose_moves_and_leaves_its_term_and_witness_fix_binds(name):
    """A data-free move or leaf binds as the `vt` node it shares (`pm`), a mask at −∞ (the clean cases of
    `PROGRAM_PLANTS`)."""
    edit, kind = PROGRAM_CLEAN[name]
    i = _first(_zoo_emitted("attention_block")[0].graph, kind)
    assert _bound_terms(edit, "attention_block")["prog"][i] == "ok"


@needs_core
@pytest.mark.parametrize("name", PROGRAM_PLANTS)
def test_a_program_move_or_leaf_nothing_binds_is_unbound_with_its_reason(name):
    """A move outside its instruction's class or on an operand it does not share, labels not one to one with its
    term's, a leaf no shared `vt` node computes or supplies: each leaves the program unbound with its reason."""
    edit, kind, reason = PROGRAM_PLANTS[name]
    i = _first(_zoo_emitted("attention_block")[0].graph, kind)
    assert _bound_terms(edit, "attention_block")["prog"][i] == reason


UNTIED = "a factor leaf the certificate does not bind"
ZOO_UNBOUND = {     # model -> projection -> {(kind, the core's reason): ops}
    "lookup_mlp": {"vt": {}, "prog": {}, "row": {}},
    "prenorm_mlp_stack": {"vt": {}, "prog": {}, "row": {}},
    "attention_block": {"vt": {}, "prog": {}, "row": {}},
}


@needs_core
@pytest.mark.parametrize("plant", [None, " silu "], ids=["exact", "read as silu"])
def test_a_gelu_term_binds_to_its_kernel_and_another_function_does_not(plant):
    """`TermEval`'s gelu (erf: `Ops.floatErf`) binds the exact GELU's kernel, term and program; either read as silu
    differs from it."""
    i = _first(_local_emitted("gelu_mlp")[0].graph, "act")
    sharers = {k: "a witness shared amiss" for k in _sharers(_local_emitted("gelu_mlp")[1], i)}
    for key in ("vt", "prog"):
        edit = None if plant is None else _line_edit("act", "op", _field(key, lambda op, w: w.replace(" gelu ", plant)))
        unbound = {j: v for j, v in _bound_terms(edit, "gelu_mlp")[key].items() if v != "ok"}
        assert unbound == ({} if plant is None else {i: DIFFERS} | sharers)


BOUND_VALUE = "a factor leaf not its bound value"
FACTOR_PLANTS = {   # name -> (edit of the scale's op line, the core's reason), on `_fixed_scale`
    "as sent": (None, "ok"),
    "dropped": (lambda op, line: re.sub(r" adFactor=\S+", "", line), UNTIED),
    "moved": (lambda op, line: line.replace(" adFactor=1/2", " adFactor=3"), BOUND_VALUE),
}


@needs_core
@pytest.mark.parametrize("name", FACTOR_PLANTS)
def test_a_fixed_factor_leaf_binds_only_to_its_literal_emitted_without_a_trainer(name):
    """A fixed factor of an op without a parameter is tied to the `adFactor` emitted with or without a trainer: its term
    and program bind as sent; dropped or moved, they are unbound."""
    edit, reason = FACTOR_PLANTS[name]
    i = _first(_local_emitted("fixed_scale")[0].graph, "scale")
    bound = _bound_terms(edit and _line_edit("scale", "op", edit), "fixed_scale")
    assert bound["vt"][i] == bound["prog"][i] == reason


def _rewritten(change):
    """A `vt` field edit: the op's term with each node through ``change(node, inputs)`` operands first (``inputs``: its
    input nodes by index), sent through the shipped encoder (`reads.valued`)."""
    def edit(op, wire):
        defn = term_for(primitives.of(op), op)
        nodes = term.walk(defn.out)
        inputs = {t.index: t for t in nodes if isinstance(t, term.Input)}
        done = {}
        for t in nodes:
            done[t] = change(rebuild(t, done), inputs)
        return reads.valued(op, replace(defn, out=done[defn.out]))[0]
    return edit


def _leaf_at_one(op, vl: str) -> str:
    """The witness's factor leaf at 1."""
    n = next(k for k, t in enumerate(term.walk(term_for(primitives.of(op), op).out)) if isinstance(t, term.Fac))
    return ";".join(f"{n}:{_tensor([1.0])}" if entry.startswith(f"{n}:") else entry for entry in vl.split(";"))


SQUARED = _rewritten(lambda t, inputs: term.Co((), "mul", (t, t)) if isinstance(t, term.Fac) else t)
ON_STREAM = _rewritten(lambda t, inputs: replace(t, step=t.stream) if isinstance(t, term.Fold) else t)
OTHER_CARRY = _rewritten(lambda t, inputs: replace(t, stream=inputs[1]) if isinstance(t, term.Fold) else t)
RESIDUAL_PLANTS = {     # name -> (edit, the projection, the core's reason), on prenorm_mlp_stack's residual
    # its free factor's leaf is the core's `freeLeaf`, whatever value the witness sends or the term reads it at
    "free leaf at 1": (_line_edit("residual", "wit", _raw("vl", _leaf_at_one)), "vt", BOUND_VALUE),
    "free factor squared": (_line_edit("residual", "op", _field("vt", SQUARED)), "vt", DIFFERS),
    # its fold evaluates as its step and carries its op's stream input
    "fold read as its stream": (_line_edit("residual", "op", _field("vt", ON_STREAM)), "vt", DIFFERS),
    "fold carrying the branch": (_line_edit("residual", "op", _field("vt", OTHER_CARRY)), "vt",
                                 "a fold not carrying its op's stream input"),
}


@needs_core
@pytest.mark.parametrize("name", RESIDUAL_PLANTS)
def test_a_residual_free_factor_or_fold_its_witness_does_not_bind_is_unbound(name):
    """The prenorm residual binds as sent (`ZOO_UNBOUND`); a free factor leaf off the core's value, the factor read
    squared, the fold read as its stream or carrying the branch input leave it unbound."""
    edit, key, reason = RESIDUAL_PLANTS[name]
    i = _first(_zoo_emitted("prenorm_mlp_stack")[0].graph, "residual")
    assert _bound_terms(edit, "prenorm_mlp_stack")[key][i] == reason


@needs_core
@pytest.mark.parametrize("model", ZOO_UNBOUND)
def test_the_zoo_binds_every_term_but_the_pinned_ones(model):
    """Each op of a zoo model binds, and each normalised row reads its keys visible, but those pinned with their reason
    (`ZOO_UNBOUND`): none drops out unnoticed."""
    graph = _zoo_emitted(model)[0].graph
    found = {key: dict(Counter((graph.ops[i].kind, v) for i, v in verdicts.items() if v != "ok"))
             for key, verdicts in _bound_terms(model=model).items()}
    assert found == ZOO_UNBOUND[model]


@needs_core
@pytest.mark.parametrize("renders", [True, False], ids=["rendered", "unrendered"])
def test_an_unrendered_optimizer_group_leaves_its_descriptor_unbound(renders):
    """`certificate._witness_lines`: a parameter whose group `torch_bridge.param_groups` does not render gets a reason
    line, `- no param group renders`, which the core reads as its descriptor unbound (`Optim.bindingOf`); a rendered
    one is bound."""
    def emit():
        return certificate.emit(lambda: derive_for(M.mlp(), SGD), SGD)[1][0]
    if renders:
        emitted = emit()
    else:
        with mock.patch("tensor_engine.torch_bridge.param_groups", lambda *args, **kwargs: []):
            emitted = emit()
    report, = certificate.check([emitted], certificate.TRUSTED)
    unrendered = "no optimizer witness (no param group renders)"
    assert report.bindings and all((why == unrendered) != renders for why in report.bindings.values()), report.bindings


def _term_named(emitted: list) -> list[set]:
    """Per solve, the ops a `trusted vt` or `trusted prog` blocker names (`Cert.substitution`: the first op read at its
    safe term), every other trusted and credit family the check names accepted (`DECIDED` too) until none is left."""
    term, accept = ("trusted vt", "trusted prog"), certificate.DECIDED
    while True:
        reports = certificate.check(emitted, accept)
        named = {f for r in reports for f, _ in (*r.blockers.values(), *r.step_blockers.values())
                 if f.startswith(("trusted ", "credit ")) and f not in term}
        if named <= accept:
            return [{m.group(1) for v in r.verdicts.values()
                     if (m := re.search(r"certified only reading (?:vt|prog) at (\S+) as sent", v))} for r in reports]
        accept |= named


@needs_core
def test_a_route_reads_no_ranking_tensor_the_core_does_not_derive():
    """`CertData.readsPast`: the core derives no ranking tensor (`rules.ranking_tensor` walks order-preserving maps,
    which the core does not decide), so a route's calls, which read one past its inputs, find no operand there and its
    rows are not rebuilt: every coefficient of a route graph is uncertified, even reading every Python analysis as sent.
    A pin of a known gap, not a goal."""
    _, emitted = certificate.emit(lambda: derive_for(GRAPHS["moe"](), ADAM), ADAM)
    reports = certificate.check(emitted, certificate.DECIDED | certificate.TRUSTED)
    verdicts = [v for r in reports for v in r.verdicts.values()]
    assert verdicts and all(v.startswith("uncertified") for v in verdicts)
    assert any("no recipe forward call for routed's regime reads" in v for v in verdicts), verdicts[:3]


def _attention_lines(masked: bool):
    """A softmax over pairwise scores (causal, or behind a window keymask) as bound lines, its index, and its scores'."""
    graph = Graph()
    scores = pairwise_scores(graph, graph.dim("feature"))
    if masked:
        scores = graph.keymask(scores, "masked", "window", count=2)
    probs = graph.softmax(scores, "p", mask="none" if masked else "causal")
    index = {op.output: i for i, op in enumerate(graph.ops)}
    return certificate.overlap_lines(graph, frozenset()), index[probs], index[scores]


def _at(i: int, change):
    return lambda lines, i_=i: [change(l) if l.startswith(f"op {i_} ") else l for l in lines]


def _read_back(line: str) -> str:
    """The softmax reading its own output (a tensor made after its reader)."""
    return re.sub(r" in=\S+", " in=p", line)


ROWS = {    # case -> (masked scores, edit of (lines, softmax, scores), the row's verdict)
    "causal over plain scores": (False, None, "ok"),
    "a window keymask upstream": (True, None, "its input masked may hold a hidden key (masked's program may leave an "
                                              "entry non-finite)"),
    "a truncated enc": (True, lambda lines, i, j: _at(i, lambda l: l.replace(" enc=_", " enc=-"))(lines),
                        "its input masked may hold a hidden key (masked's program may leave an entry non-finite)"),
    "made after its reader": (False, lambda lines, i, j: _at(i, _read_back)(lines),
                              "its input p may hold a hidden key (p is made after its reader)"),
    "a producer with no program": (False, lambda lines, i, j: _at(j, lambda l: re.sub(r" prog=\S+", " zero=0", l))(
        lines), "its input scores may hold a hidden key (scores has no program)"),
}


@needs_core
@pytest.mark.parametrize("case", ROWS)
def test_a_softmax_row_reads_its_keys_visible_only_over_finite_inputs(case):
    """`Cert.decideVisibles` (`decideVisibles_closure`): a causal softmax over scores no mask touches reads its keys
    visible; scores a window keymask hides (−∞ entries: no upstream
    mask's rows are decided nonempty), an `enc` field cut short, an input made after its reader or by an op without a
    program assert nothing of its rows, naming the cause."""
    masked, edit, verdict = ROWS[case]
    lines, i, j = _attention_lines(masked)
    lines = lines if edit is None else edit(lines, i, j)
    assert term_witness.bindings("\n".join(lines))["row"] == {i: verdict}


def _fixed_head(extent: int):
    """A linear from a growing dim to a fixed one of ``extent`` (a head dim's), its output the loss."""
    g = Graph()
    d, f = g.dim("d", width=1), g.dim("f", base_size=extent)
    g.loss(g.linear(g.input("x", d, encoding=DENSE), f, "W"), MSE)
    return g


@needs_core
def test_an_op_with_a_fixed_dim_above_the_first_runs_is_witnessed_at_its_extent_and_binds():
    """A fixed dim of 64 is moved in the first run (at most `FIXED_SMALL` kept) and kept in the second: the linear's
    witness holds 64 and its term binds."""
    g = _fixed_head(64)
    derivation, (emitted, *_) = certificate.emit(lambda: derive_for(g, ADAM))
    wit = next(l for l in emitted.text.split("\n") if l.startswith("wit 0 "))
    assert "64" in re.search(r" ve=(\S+)", wit).group(1).split(";")
    assert term_witness.bindings(emitted.text)["vt"][0] == "ok"


@cache
def _moved_head():
    """A map into a fixed dim of 64 (within `FIXED_MAX`: witnessed at its literal) and one from it into a fixed dim of
    200 (above: witnessed moved)."""
    g = Graph()
    d, a, f = g.dim("d", width=1), g.dim("a", base_size=64), g.dim("f", base_size=200)
    g.loss(g.linear(g.linear(g.input("x", d, encoding=DENSE), a, "A"), f, "W"), MSE)
    return certificate.emit(lambda: derive_for(g, ADAM))[1][0]


@needs_core
def test_a_fixed_dim_above_the_second_runs_binds_moved_where_the_term_is_natural_in_it():
    """`TermBind.extentFault`: the fixed dim of 200 is witnessed at a prime, the map's term and program natural in it
    (`Term.natural`), so both bind. Refused: its table declared with a padding row (`pad`); its moved extent the
    literal's of 64 or a dim's of the solve (`extents`); a program label at it that is no moved term label's
    (`movedFault`: the program's node map cut), which the unmoved map shrugs off."""
    emitted = _moved_head()
    lines = emitted.text.split("\n")
    ve = {i: re.search(r" ve=(\S+)", l)[1] for i in (0, 1) for l in lines if l.startswith(f"wit {i} ")}
    *_, d, lit = ve[0].split(";")
    *head, moved = ve[1].split(";")
    assert lit == "64" and head[-1] == "64" and moved != "200"
    assert term_witness.bindings(emitted.text)["vt"] == {0: "ok", 1: "ok"}

    def bound(*edits, key="vt"):
        edited = list(lines)
        for start, old, new in edits:
            k = next(j for j, l in enumerate(edited) if l.startswith(start))
            assert old in edited[k], old
            edited[k] = edited[k].replace(old, new)
        return term_witness.bindings("\n".join(edited))[key]

    moved_to = lambda e: ("wit 1 ", f" ve={ve[1]} ", f" ve={';'.join([*head, e])} ")  # noqa: E731
    assert bound(("op 1 ", " pad=0 ", " pad=1 "))[1] == f"a fixed label of extent 200 witnessed at {moved}"
    assert bound(moved_to("64"))[1] == "a moved fixed label at another's extent"
    other = ("wit 0 ", f" ve={ve[0]} ", f" ve={ve[0][:-len(d + ';' + lit)]}5;{lit} ")
    assert bound(other, moved_to("5"))[1] == "a moved fixed label at a dim's extent in the solve"
    for i in (0, 1):
        pm = re.search(r" pm=(\S+)", next(l for l in lines if l.startswith(f"wit {i} ")))[1]
        cut = ";".join(n if k in (0, 3) else "_" for k, n in enumerate(pm.split(";")))   # no shared node holds the output
        dropped = bound((f"wit {i} ", f" pm={pm} ", f" pm={cut} "), key="prog")[i]
        assert dropped == ("ok" if i == 0 else "a moved fixed label its program reads off its box")


def test_a_second_run_that_fails_gives_its_reason_in_place_of_the_moved_one():
    """The second run failing replaces the first run's moved entry with its own reason."""
    run = term_witness._run

    def failing(graph, buffers, fixed_max):
        if fixed_max > term_witness.FIXED_SMALL:
            raise ValueError("planted")
        return run(graph, buffers, fixed_max)
    with mock.patch.object(term_witness, "_run", failing):
        assert term_witness.witnesses(_fixed_head(64))[0] == "its graph does not run at the witness extents: planted"


@needs_core
def test_a_later_solve_binds_its_terms_on_the_first_solves_witnesses():
    """`TermBind.sharing` (read by `Chain.witnessBound`): the term witnesses are emitted once per derivation, in its
    first solve; a later solve (along another axis: its op lines differ in sizes only) binds each term as the first
    does, through the verdicts too (it names no op the first solve binds), and alone, or with an op's program
    changed, binds none."""
    derivation, emitted = certificate.emit(lambda: derive_for(M.prenorm_mlp_stack(), ADAM), ADAM)
    first, *later = (e.text for e in emitted)
    assert later and not any(line.startswith("wit ") for text in later for line in text.split("\n"))
    own = term_witness.bindings(first)
    bound = {op.output.name for i, op in enumerate(derivation.graph.ops)
             if own["vt"].get(i) == "ok" and own["prog"].get(i, "ok") == "ok"}
    assert bound
    for text in later:
        assert term_witness.bindings(first + "\nsolve\n" + text) == own
        changed = re.sub(r"( prog=)\S+", r"\1-", text, count=1)
        for alone in (text, first + "\nsolve\n" + changed):
            vt = term_witness.bindings(alone)["vt"]
            assert vt and all(why.startswith("no witness") for why in vt.values()), vt
    named = _term_named(emitted)[1:]
    assert all(not ops & bound for ops in named), named
    assert any(ops & bound for ops in _term_named(emitted[1:])), _term_named(emitted[1:])


def _lives(lines: list[str]) -> dict[str, tuple]:
    """The core's gradient flow on ``lines`` (`Cert.livesAnswer`): per op output, its sends, live, attainment's sends
    and attainment's live."""
    reply = core.ask("lives\n" + "\n".join(lines))
    return {out: rest for out, *rest in (row.split(" ") for row in reply.split("\n") if row)}


def _edges(lines: list[str]) -> list[tuple[str, str, str, str]]:
    """Per op input edge of ``lines``: (op output, input tensor, the core's sends bit, attainment's bit)."""
    ins = {re.search(r" out=(\S+) ", line).group(1): re.search(r" in=(\S+) ", line).group(1).split(";")
           for line in lines if line.startswith("op ")}
    return [(out, t, s, a) for out, (sends, _, att, _) in _lives(lines).items() if sends != "-"
            for t, s, a in zip(ins[out], sends.split(";"), att.split(";"))]


@needs_core
def test_attainment_reads_a_gradient_through_a_cut_on_the_stated_premise():
    """`decideAttained`: on mlp (one path) every may-live edge between ops and every live use is attained; without
    `dense gradient support` stated at the parameters' uses none is, also with it stated for the whole derivation; the
    module's own detach (a graph attribute) zeroes a parameter's `live` for both; a planted path around an edge
    withdraws it (`decideAttained_sends`), the clean certificate keeps it; on a residual stack the skip's edges, which
    another path bypasses, are not attained, and an attained edge's tensor has no other may-live reader."""
    _, (e,) = certificate.emit(lambda: derive_for(M.mlp(), ADAM), ADAM)
    lines = e.text.split("\n")
    clean = _lives(lines)
    assert all(live == att_live for _, live, _, att_live in clean.values()), clean
    assert all(a == s for _, t, s, a in _edges(lines) if t in clean), clean
    premised = [line for line in lines if line.startswith("stated dense%20gradient%20support")]
    for kept in ([], [line for line in premised if len(line.split(" ")) == 2]):
        unstated = _lives([line for line in lines if line not in premised or line in kept])
        assert all(att_live == "0" and set(att.split(";")) <= {"0", "-"} for _, _, att, att_live in unstated.values())
    detached = _lives([line.replace(" detached=0 ", " detached=1 ") if " out=W_h1 " in line else line
                       for line in lines])
    assert detached["W_h1"][1] == detached["W_h1"][3] == "0" and detached["W_h1"][0] == clean["W_h1"][0]
    # planted: a second loss input read off b_h1's output (a copy of h1) is a path around h1's edge and W_out's input
    last = max(i for i, line in enumerate(lines) if line.startswith("op "))
    h1 = next(line for line in lines if line.startswith("op ") and " out=h1 " in line)
    copy = re.sub(r"^op \d+ ", f"op {last + 1} ", h1).replace(" out=h1 ", " out=h1b ").replace(" loss=0 ", " loss=1 ")
    for planted in (True, False):
        edges = {(out, t): a for out, t, s, a in _edges(lines[:last + 1] + [copy] * planted + lines[last + 1:])
                 if s == "1"}
        assert (edges[("h1", "b_h1")], edges[("W_out", "h1")], edges[("W_h1", "h0")]) == (
            ("0", "0", "1") if planted else ("1", "1", "1"))
    _, (stack, *_) = certificate.emit(lambda: derive_for(M.prenorm_mlp_stack(), ADAM), ADAM)
    edges = _edges(stack.text.split("\n"))
    readers = Counter(t for _, t, s, _ in edges if s == "1")
    assert {("res", "stream"), ("ln", "stream")} <= {(out, t) for out, t, s, a in edges if s == "1" and a == "0"}
    assert all(readers[t] == 1 for _, t, _, a in edges if a == "1"), edges


@needs_core
def test_a_loss_invariant_parameter_attains_nothing():
    """A key bias the softmax's shift makes gradient-free is frozen (`unstepped_graph`), its parameter holds no
    dense-support premise and its use attains nothing (`Cert.attainParams`)."""
    from tensor_engine.assumptions import LOSS_INVARIANT_PARAMETER
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("model", width=1)
    heads, hd = g.dim("heads", width=1), g.dim("head_dim")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    q, k, v = (g.linear(h, (heads, hd), name) for name in ("W_q", "W_k", "W_v"))
    scores = g.contract(q, g.bias(k, "b_k", zero_init=False), over=hd, name="scores", scale=None,
                        free_axes=("width",))
    g.loss(g.linear(g.reshape(g.attend(g.softmax(scores, "probs"), v, "att"), (d,), "merge"), vocab, "unembed"))
    derived, (e,) = certificate.emit(lambda: derive_for(g, ADAM), ADAM)
    assert derived.unstepped["b_k"][0] == LOSS_INVARIANT_PARAMETER
    lines = e.text.split("\n")
    use = next(re.search(r" out=(\S+) ", line).group(1) for line in lines
               if line.startswith("op ") and re.search(r" pname=b(_|%5F)k ", line))
    assert not any(line.startswith("stated dense%20gradient%20support") and line.endswith(f" {use}") for line in lines)
    assert _lives(lines)[use][3] == "0"


@needs_core
@pytest.mark.parametrize("planted", [True, False], ids=["planted", "clean"])
def test_a_second_op_of_one_output_is_refused(planted):
    """`CertData.line`: a binding is scoped by output, so the core refuses a second op of one output (op 1 given op 0's,
    as the bound lines of a derivation); the clean certificate checks."""
    lines = plants._lines()
    first = re.search(r" out=(\S+) ", next(line for line in lines if line.startswith("op 0 "))).group(1)
    edited = [re.sub(r" out=\S+ ", f" out={first} ", line, count=1) if planted and line.startswith("op 1 ") else line
              for line in lines]
    if planted:
        with pytest.raises(core.CoreError, match=f"two ops of output {first}"):
            plants._checked(edited, rebound=True)
    else:
        assert plants._checked(edited, rebound=True).verdicts
