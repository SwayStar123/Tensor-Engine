"""Derivation certificates (`tensor_engine.certificate`, checked by `formal/TensorEngine/Core/Cert.lean`): a clean
certificate's what-if (the engine's decisions accepted) certifies exponents equal to the derivation's, accepting a
blocker's family moves it on, no what-if accepts a refutation, its report echoes the premises and names what each
certified exponent read, an op's own premise is stated for that op only, emission changes no exponent, and a call is
snapshot as it ran; a hand-built strict step reading no decided fact is held back only by the recipe's rows; the core's
desideratum coverage is within the engine's, and it rebuilds the nondegenerate reads at exact scales; attend's prune
over unknowns replays; a certificate leaving rows out is not certified (the core rebuilds the recipe's rows); every
premise's claims are in the core's table. The planted holes are in `tests/plants/certificate.py`."""
from __future__ import annotations

import re
from dataclasses import replace
from fractions import Fraction
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from tensor_engine import ADAM, MUON, certificate, core, derive_for, measurable, param_geometry, rules
from tensor_engine.assumptions import Assumptions, Structure
from tensor_engine.calculus import SHAMPOO
from tensor_engine.claims import rests
from tensor_engine.claims import solver_certificates as sc
from tensor_engine.model_zoo import models as M
from tests.derivation_grid import GRAPHS, OPTIMIZERS
from tests.plants import certificate as plants
from tools.derivation_certificate import ZOO

needs_core = pytest.mark.skipif(not core.available(), reason="the verified core is not built (tools/build_core.py)")


@cache
def _emitted():
    derivation, (emitted,) = certificate.emit(lambda: derive_for(M.mlp(), ADAM))
    return derivation, emitted


@needs_core
def test_clean_certifies_the_derivations_exponents():
    derivation, emitted = _emitted()
    report = certificate.check(emitted, accept=certificate.DECIDED)
    certified = [v for v, verdict in report.verdicts.items() if verdict == "certified"]
    assert certified, report.verdicts
    point = [line for line in emitted.text.split("\n") if line.startswith("point ")][0].split()[1:]
    for v in certified:
        assert getattr(derivation.scales[v.owner], v.kind).get("width") == Fraction(point[emitted.variables.index(v)])
    strict = certificate.check(emitted)
    assert {str(v) for v, verdict in strict.verdicts.items() if verdict == "certified"} == {
        f"mu[{p}]" for p in ("W_in", "b_in", "W_h1", "b_h1", "W_out", "b_out")} | {"sigma[W_h1]", "sigma[W_out]"}, \
        strict.verdicts


@needs_core
def test_the_report_echoes_the_premises_and_what_each_certified_exponent_read():
    derivation, emitted = _emitted()
    report = certificate.check(emitted, accept=certificate.DECIDED)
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
    """The decay-gate mlp's steps that read its gate's attained change rest on `plants.GATE` (the reading row's premise,
    no claim's), and say so."""
    report = certificate.check(plants._gate_emitted(), certificate.DECIDED | {"desideratum coverage", "init coherence"})
    gated = {str(v) for v, (claims, premises) in report.reads.items() if plants.GATE in premises}
    assert gated == {"sigma[W_h1]", "mu[W_h1]", "sigma[W_out]", "mu[W_out]"}, report.reads
    assert all(premise != plants.GATE for _, premise in rests.pairs())


def test_an_ops_own_premise_is_stated_for_that_op_only():
    """E2: a premise an op's hooks state is emitted per stating op, never for the whole derivation; one only a
    parameter's set holds is emitted for that parameter's uses."""
    derivation, emitted = _emitted()
    lines = [line.split()[1:] for line in emitted.text.split("\n") if line.startswith("stated ")]
    scoped = {}
    for name, *out in lines:
        scoped.setdefault(name, set()).update(out or [None])
    facts = measurable.analyse(derivation.graph)
    own = {}
    for op in derivation.graph.ops:
        for s in measurable.stated(op, facts, derivation.assumptions):
            own.setdefault(certificate._token(s.name), set()).add(certificate.token(op.output.name))
    assert own
    for name, outs in own.items():
        assert scoped[name] == outs, name
    global_names = {certificate._token(s.name) for s in derivation.stated}
    for param, held in derivation.param_stated.items():
        uses = {certificate.token(op.output.name) for op in derivation.graph.ops
                if op.param is not None and op.param.name == param}
        for s in held:
            if (name := certificate._token(s.name)) not in global_names and name not in own:
                assert uses <= scoped[name] and None not in scoped[name], name


@needs_core
def test_accepting_a_blockers_family_moves_it_on_and_no_what_if_accepts_a_refutation():
    """`cert-whatif`: accepting the family (`Cert.familyOf`) of an exponent's strict blocker gives it another blocker or
    certifies it; the core refuses a what-if naming a refuted row's family (`Cert.refusedFamilies`)."""
    _, emitted = _emitted()
    strict = certificate.check(emitted)
    assert strict.blockers
    for v, (family, open_) in strict.blockers.items():
        if open_:
            moved = certificate.check(emitted, frozenset({family}))
            assert moved.verdicts[v] == "certified" or moved.blockers[v][0] != family, (v, family)
    with pytest.raises(core.CoreError, match="no what-if accepts family 'recipe row'"):
        certificate.check(emitted, frozenset({"recipe row"}))


@needs_core
def test_a_strict_step_reading_no_decided_fact_certifies():
    """`plants._strict_clean`: `mu[b_h1]`'s step weighing only its change bound's rule term and recipe bound reads no
    decided fact; with the recipe's rows rebuilt from facts the core decides, it certifies."""
    report = plants._strict_clean()
    assert not report.accepted
    assert report.verdicts[_emitted()[1].variables[plants._index(plants.CLEAN)]] == "certified"


@needs_core
def test_the_emitted_duals_weigh_only_rows_the_strict_check_accepts_where_such_duals_attain_the_optimum():
    """`redual`: these strict LPs certify as emitted, where the solve's duals (`plants._emitted`) weigh a rejected
    row."""
    _, emitted = _emitted()
    strict, solve_duals = certificate.check(emitted), certificate.check(plants._emitted())
    for name in ("mu[b_in]", "mu[b_out]", "sigma[W_out]"):
        v = emitted.variables[plants._index(name)]
        assert strict.verdicts[v] == "certified", strict.verdicts[v]
        assert re.match(r"uncertified: row \d+: ", solve_duals.verdicts[v]), solve_duals.verdicts[v]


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


def _unknown(stated) -> set:
    """The (claim, premise) pairs of ``stated`` the core's table lacks (`rests.pairs`; per op, `rests.by_family`)."""
    pairs, families = set(rests.pairs()), set(rests.by_family())
    return {(c, s.name) for s in stated for c in s.consequence if (c, s.name) not in pairs
            and (c, s.family) not in families}


@pytest.mark.parametrize("model", ["mlp", "transformer", "gpt"])
def test_emission_leaves_the_exponents_unchanged(model):
    graph = getattr(M, model)()
    derivation, _ = certificate.emit(lambda: derive_for(graph, ADAM))
    assert derivation.scales == derive_for(graph, ADAM).scales
    assert not _unknown({*derivation.stated, *(s for ss in derivation.param_stated.values() for s in ss)})


@pytest.mark.parametrize("graph", GRAPHS)
def test_the_core_knows_what_each_premise_reached_on_the_grid_rests_on(graph, default_derivation_case):
    """Every (claim, premise) a `Stated` the grid's derivations reach carries is in the core's table
    (`claims.rests`, generated into `Generated/Rests.lean`)."""
    assert not _unknown({s for optimizer in OPTIMIZERS for s in default_derivation_case(graph, optimizer).stated})


def test_every_premise_with_a_consequence_is_in_the_cores_table():
    assert rests.computed() == []


def test_the_cores_noise_channels_are_the_engines():
    """`Core/CertData.lean`'s `noiseChannels` (calls it does not rebuild) are `rules.NOISE_CHANNELS`."""
    source = (Path(__file__).parents[1] / "formal/TensorEngine/Core/CertData.lean").read_text(encoding="utf-8")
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
    flipped = certificate.check(replace(e, text="\n".join(lines), bound_digest=bound), accept=certificate.DECIDED)
    report = certificate.check(e, accept=certificate.DECIDED)
    assert flipped.verdicts == report.verdicts and flipped.rejected == report.rejected
    assert any(verdict == "certified" for verdict in report.verdicts.values())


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
    flipped = certificate.check(replace(e, text="\n".join(flipped_lines), bound_digest=bound))
    report = certificate.check(e)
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
    report = certificate.check(emitted, accept=certificate.DECIDED)
    reached = set()
    for name, p in graph.params.items():
        if optimizer.structure_for(p, geometry[name]) == Structure.FLAT:
            premises = {s.name for s in optimizer.transform_for(p, geometry[name]).assumes if s.counted_rank}
            assert premises <= {s.name for s in derivation.param_stated[name]} & set(report.stated), name
            reached |= premises
    assert bool(reached) == (optimizer is SHAMPOO), reached
    assert not plants._w_h1_unreplayed(report, lambda: emitted)


@needs_core
@pytest.mark.parametrize("model", ZOO)
def test_the_cores_desideratum_coverage_is_within_the_engines(model):
    """Each zoo solve's ops the core shows the non-laziness desideratum covers (`Cert.covered`, the engine's decided
    reads accepted) are among those the engine imposes it on, and on mlp they are the same."""
    graph = getattr(M, model)()
    lexes = sc.capture(lambda: derive_for(graph, ADAM))
    _, emitted = certificate.emit(lambda: derive_for(graph, ADAM))
    assert len(lexes) == len(emitted)
    for lex, e in zip(lexes, emitted):
        engine = {d.why.removesuffix("'s own change is not below its init scale") for d in lex.desiderata
                  if d.family == "non_lazy"}
        core_ = set(certificate.check(e, accept=certificate.DECIDED).covered)
        assert core_ <= engine, core_ - engine
        if model == "mlp":
            assert core_ == engine == {"W_in", "b_in", "b_h1", "b_out"}


@cache
def _tanh():
    return certificate.emit(lambda: derive_for(M.mlp(act="tanh", biases=False), ADAM))[1][0]


@cache
def _stack():
    return certificate.emit(lambda: derive_for(M.prenorm_mlp_stack(), ADAM))[1][0]


def _rejections(report) -> set[str]:
    return {verdict for verdict in report.verdicts.values() if verdict != "certified"}


@needs_core
def test_the_nondegenerate_reads_are_rebuilt_at_exact_scales():
    """`Cert.nondegenerateRows`: tanh's saturating read of its input is rebuilt at the input's exact scale (met by
    `x*`), and refused once that scale is unknown (its producer's forward reads split); a norm's scale-free read of a
    stream, which has no exact scale, is not one the engine enforces."""
    lines = _tanh().text.split("\n")
    assert not any("nondegenerate" in v for v in _rejections(plants._checked(lines, of=_tanh)))
    producer = next(i for i, line in enumerate(lines) if line.startswith("op ") and " pname=W_h1 " in line)
    lines[producer] = lines[producer].replace(" split=0 ", " split=1 ")
    assert any("the nondegenerate desideratum covers h1's regime reads: an input's exact scale is unknown" in v
               for v in _rejections(plants._checked(lines, rebound=True, of=_tanh)))
    assert not any("nondegenerate" in v for v in _rejections(plants._checked(_stack().text.split("\n"), of=_stack)))


@needs_core
def test_attends_prune_over_unknowns_replays():
    """`pruneKept`: attend's prune over its values' unknowns, which no unknown decides at its forward scales, replays
    there (the engine's decisions accepted, which come first); at its inputs' exact scales an unknown decides it."""
    report = certificate.check(plants._attention(), accept=certificate.DECIDED)
    unknown = [v for v in _rejections(report) if "compares an unknown" in v or "prune over effects" in v]
    assert unknown == ["uncertified: the recipe's rows are not rebuilt: attn's non-lazy row: call 45 at its inputs' "
                       "exact scales: a prune compares an unknown"]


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
                                  {0: Fraction(0), 1: Fraction(0)})
    with mock.patch.object(core, "available", lambda: False):
        report = certificate.check(emitted)
    assert report.verdicts == {"x": certificate.UNAVAILABLE, "y": certificate.UNAVAILABLE}
