"""Derivation certificates (`tensor_engine.certificate`, checked by `formal/TensorEngine/Core/Cert.lean`): a clean
certificate's what-if (decided reads accepted: the strict check certifies none of mlp's exponents, each first rejection
a decided read) certifies exponents equal to the derivation's, its report echoes the premises and names what each
certified exponent read, emission changes no exponent, and a call is snapshot as it ran; a hand-built strict
certificate certifies; the row set's completeness is unchecked (a strict failing test). The planted holes are in
`tests/plants/certificate.py`."""
from __future__ import annotations

import re
from dataclasses import replace
from fractions import Fraction
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from tensor_engine import ADAM, certificate, core, derive_for, param_geometry, rules
from tensor_engine.assumptions import Assumptions
from tensor_engine.claims import rests
from tensor_engine.claims import solver_certificates as sc
from tensor_engine.lp import Polyhedron
from tensor_engine.model_zoo import models as M
from tests.derivation_grid import GRAPHS, OPTIMIZERS
from tests.plants import certificate as plants
from tests.prebuild import default_derivation_case  # noqa: F401 (the fixture)

needs_core = pytest.mark.skipif(not core.available(), reason="the verified core is not built (tools/build_core.py)")


@cache
def _emitted():
    derivation, (emitted,) = certificate.emit(lambda: derive_for(M.mlp(), ADAM))
    return derivation, emitted


@needs_core
def test_clean_certifies_the_derivations_exponents():
    derivation, emitted = _emitted()
    report = certificate.check(emitted, what_if=True)
    certified = [v for v, verdict in report.verdicts.items() if verdict == "certified"]
    assert certified, report.verdicts
    point = [line for line in emitted.text.split("\n") if line.startswith("point ")][0].split()[1:]
    for v in certified:
        assert getattr(derivation.scales[v.owner], v.kind).get("width") == Fraction(point[emitted.variables.index(v)])
    strict = certificate.check(emitted)
    assert {v for v, verdict in strict.verdicts.items() if verdict == "certified"} <= set(certified)
    assert all(strict.verdicts[v] == "certified" or "decided by the engine" in strict.verdicts[v] for v in certified)


@needs_core
def test_the_emitted_duals_weigh_only_rows_the_strict_check_accepts_where_such_duals_attain_the_optimum():
    """`_accepted_duals`: mlp's strict check certifies `mu[b_h1]` (`plants._strict_clean`'s hand-built step) and the
    other biases as emitted, which the solve's duals (`plants._emitted`) leave uncertified."""
    _, emitted = _emitted()
    strict, solve_duals = certificate.check(emitted), certificate.check(plants._emitted())
    certified = {str(v) for v, verdict in strict.verdicts.items() if verdict == "certified"}
    assert certified == {"mu[b_in]", plants.CLEAN, "mu[b_out]"}, strict.verdicts
    assert not any(verdict == "certified" for verdict in solve_duals.verdicts.values()), solve_duals.verdicts


@needs_core
def test_the_report_echoes_the_premises_and_what_each_certified_exponent_read():
    derivation, emitted = _emitted()
    report = certificate.check(emitted, what_if=True)
    stated = {s.name for s in derivation.stated} | {s.name for ss in derivation.param_stated.values() for s in ss}
    assert set(report.stated) == stated
    assert report.assume.startswith("ua=") and " aas=" in report.assume
    assert report.what_if
    assert report.reads.keys() == report.fragment.keys() == {v for v, verdict in report.verdicts.items()
                                                              if verdict == "certified"}
    for claims, premises in report.reads.values():
        assert claims and set(premises) <= stated


@needs_core
def test_a_strict_certificate_certifies_at_the_derivations_exponent():
    """`plants._strict_clean`: `mu[b_h1]`'s step weighing only its change bound's rule term and recipe bound reads no
    decided fact, so the strict check certifies it, at the derivation's value, from the claims those rows read."""
    derivation, emitted = _emitted()
    report = plants._strict_clean()
    v = emitted.variables[plants._index(plants.CLEAN)]
    assert not report.what_if and report.verdicts[v] == "certified"
    assert getattr(derivation.scales[v.owner], v.kind).get("width") == emitted.solution[emitted.variables.index(v)]
    assert report.reads[v][0] and report.fragment[v]


def _without_rows(drop: set[int]) -> certificate.Emitted:
    """The emitted certificate with rows ``drop`` left out and x* the lex maximum of the rest, as an engine whose LP
    lacked them would emit it (its solution that maximum)."""
    _, emitted = _emitted()
    lines = emitted.text.split("\n")
    rows = [(plants._form(line.split()[2]), Fraction(line.split()[1])) for line in plants._of(lines, "row ")]
    kept = [r for k, r in enumerate(rows) if k not in drop]
    order = [int(line.split()[1]) for line in plants._of(lines, "step ")]
    n, fixed, steps = len(emitted.variables), {}, {}
    poly = Polyhedron(kept, n)
    for t in order:
        steps[t] = sc.exact_dual(poly, fixed, {t: Fraction(1)})
        fixed[t] = sc.dual_value(kept, steps[t], {t: Fraction(1)}, [fixed.get(i, Fraction(0)) for i in range(n)])
    point = sc._complete_point(kept, n, fixed)
    rows_at = [i for i, line in enumerate(lines) if line.startswith("row ")]
    whys_at = [i for i, line in enumerate(lines) if line.startswith("why ")]
    gone = {rows_at[k] for k in drop} | {whys_at[k] for k in drop}
    out = []
    for i, line in enumerate(lines):
        if i in gone:
            continue
        if line.startswith("point "):
            line = "point " + " ".join(map(str, point))
        elif line.startswith("step "):
            t = int(line.split()[1])
            line = f"step {t} {certificate._form(steps[t])}"
        out.append(line)
    return certificate.Emitted("\n".join(out), emitted.variables, emitted.bound_digest, fixed)


UNSTATED = (plants.GATE, "unbuilt change independence")     # premises mlp's rows rest on, unstated
MISSING = {36, 38}       # two `act_lipschitz` terms of mlp's certificate, bounding `Dshared[h1]` and `Dlocal[h1]`


def test_rows_of_the_derivation_left_out_move_an_exponent():
    """Without `MISSING` the rest's lex maximum puts `sigma[W_out]` at -1/2; the derivation's is -1."""
    derivation, _ = _emitted()
    emitted = _without_rows(MISSING)
    v = next(v for v in emitted.variables if str(v) == "sigma[W_out]")
    assert getattr(derivation.scales[v.owner], v.kind).get("width") == -1
    assert emitted.solution[emitted.variables.index(v)] == Fraction(-1, 2)


@needs_core
@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="the row set is not rebuilt (todo R0): x* is certified lex-max over the listed rows only")
def test_a_certificate_missing_rows_of_the_derivation_is_not_certified():
    """`MISSING` left out under the same bound lines, the premises the rest of its rows rest on stated (what-if)."""
    emitted = _without_rows(MISSING)
    text = emitted.text + "".join(f"\nstated {plants.quote(p, safe='')}" for p in UNSTATED)
    bound = certificate.digest([line for line in text.split("\n") if line.startswith(certificate.BOUND)])
    report = certificate.check(replace(emitted, text=text, bound_digest=bound), what_if=True)
    assert report.verdicts[next(v for v in emitted.variables if str(v) == "sigma[W_out]")] != "certified"


@pytest.mark.parametrize("model", ["mlp", "transformer", "gpt"])
def test_emission_leaves_the_exponents_unchanged(model):
    graph = getattr(M, model)()
    derivation, _ = certificate.emit(lambda: derive_for(graph, ADAM))
    assert derivation.scales == derive_for(graph, ADAM).scales
    reached = {*derivation.stated, *(s for ss in derivation.param_stated.values() for s in ss)}
    assert {(c, s.name) for s in reached for c in s.consequence} <= set(rests.pairs())


@pytest.mark.parametrize("graph", GRAPHS)
def test_the_core_knows_what_each_premise_reached_on_the_grid_rests_on(graph, default_derivation_case):
    """Every (claim, premise) a `Stated` the grid's derivations reach carries is in the core's table
    (`claims.rests.pairs`, generated into `Generated/Rests.lean`)."""
    reached = {s for optimizer in OPTIMIZERS for s in default_derivation_case(graph, optimizer).stated}
    assert {(c, s.name) for s in reached for c in s.consequence} <= set(rests.pairs())


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="a premise per op (`assumptions.bounded_input_range` and its kin) has no table entry: the core "
                          "does not know which claims rest on it (todo R0)")
def test_every_premise_with_a_consequence_is_in_the_cores_table():
    assert rests.computed() == []


def test_the_cores_noise_channels_are_the_engines():
    """`Core/Cert.lean`'s `noiseChannels` (calls it does not rebuild) are `rules.NOISE_CHANNELS`."""
    source = (Path(__file__).parents[1] / "formal/TensorEngine/Core/Cert.lean").read_text(encoding="utf-8")
    listed = re.search(r"def noiseChannels : List String := \[(.*?)\]", source).group(1)
    assert re.findall(r'"([^"]+)"', listed) == [str(c) for c in rules.NOISE_CHANNELS]


def test_the_cores_lookup_encodings_are_the_engines():
    """`Core/Lookup.lean`'s `encodings` are `param_geometry.LOOKUP_ENCODINGS`."""
    source = (Path(__file__).parents[1] / "formal/TensorEngine/Core/Lookup.lean").read_text(encoding="utf-8")
    listed = re.search(r"def encodings : List String := \[(.*?)\]", source).group(1)
    assert set(re.findall(r'"([^"]+)"', listed)) == set(param_geometry.LOOKUP_ENCODINGS)


@needs_core
def test_the_core_decides_lookup_input_whatever_the_op_line_says():
    """An op line's `selects` (the engine's `is_lookup_input`) is not read: lookup_mlp's what-if is the same with every
    op line claiming the opposite."""
    e = plants._lookup_emitted()
    flip = {"selects=1": "selects=0", "selects=0": "selects=1"}
    lines = [re.sub(r"selects=[01]", lambda m: flip[m.group(0)], line) if line.startswith("op ") else line
             for line in e.text.split("\n")]
    assert lines != e.text.split("\n")
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    flipped = certificate.check(replace(e, text="\n".join(lines), bound_digest=bound), what_if=True)
    report = certificate.check(e, what_if=True)
    assert flipped.verdicts == report.verdicts and flipped.rejected == report.rejected
    assert any(verdict == "certified" for verdict in report.verdicts.values())


def _context(assumptions: Assumptions, channel: str):
    return SimpleNamespace(assumptions=assumptions, channel=channel, deviation_axis=None, feeds=[],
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
                                  {0: Fraction(0), 1: Fraction(0)})
    with mock.patch.object(core, "available", lambda: False):
        report = certificate.check(emitted)
    assert report.verdicts == {"x": certificate.UNAVAILABLE, "y": certificate.UNAVAILABLE}
