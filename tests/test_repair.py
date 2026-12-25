"""The least-deficit report (`tensor_engine.deficit`) and minimal repair (`tensor_engine.repair`) on conflicted
derivations: what `Derivation.unmet` and `repair.find` report, the core's `deficit` check at its boundary, and the
degraded path without the core."""
from fractions import Fraction
from types import SimpleNamespace

import pytest

from tensor_engine import ADAM, Graph, Mono, core, deficit, derive_for, repair
from tensor_engine.exponents import ONE
from tensor_engine.model_zoo import models as M
from tensor_engine.objectives import CROSS_ENTROPY

HELD = {"init_independent_of": ("depth",)}


def branch(scale) -> Graph:
    """A stream with one matrix as its residual branch: ``scale`` None marks the residual (a derived multiplier), ONE
    leaves it unmarked."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.stream(g.linear(g.input("x", d_in), n, "U"), "stream", depth=Mono.of(depth=1))
    g.loss(g.linear(g.residual(h, g.linear(h, n, "W"), "res", scale=scale), d_out, "v"), CROSS_ENTROPY)
    return g


def _rules(d, names) -> dict:
    return {name: (d.params[name].sigma, d.params[name].mu) for name in names}


@pytest.fixture(scope="module")
def qk_norm():
    return derive_for(M.transformer(qk_norm=True), ADAM)


def test_qk_norm_shortfalls_are_the_scores_reads_traded_against_upstream_requirements(qk_norm):
    """Stability makes width's desiderata infeasible: every requirement upstream of each layer's scores read is met,
    each scores read falls short by the least its upstream requirements leave (a certified level), and the report says
    the upper-bound reading does not show it."""
    report = qk_norm.unmet()["conflict"]["width=1"]
    short = [(stage, proved) for stage, proved in report.stages if stage.short]
    assert [[m.why for m in stage.members] for stage, _ in short] == [
        [f"scores{l} is Theta(1) in training (read by probs{l})"] for l in (0, 1)]
    assert all(stage.level == Fraction(1, 2) and not stage.forced and stage.certified and not proved
               for stage, proved in short)
    assert all(stage.level == 0 for stage, _ in report.stages if not stage.short)
    assert short[0][0].trades == (deficit.Trade(((1, Fraction(1)),), Fraction(1, 2)), deficit.Trade((), Fraction(1, 2)))
    lines = report.lines()
    assert lines[0] == str(qk_norm.desiderata_conflicts["width=1"])
    assert f"premise: {deficit.DEFICIT_PRIORITY}" in lines and not any("falls short by" in line for line in lines)


def test_the_core_checks_a_stage_level_and_rejects_a_lowered_one(monkeypatch):
    """Lean-vs-Python boundary of the `deficit` request: the level the search proved is accepted, the same proof for a
    point half an exponent lower is rejected (the proof bounds the slack by the point's value)."""
    captured = []
    real = deficit._certify

    def spy(*args):
        captured.append(args)
        return real(*args)
    monkeypatch.setattr(deficit, "_certify", spy)
    assert derive_for(M.transformer(qk_norm=True, n_layers=1), ADAM).desiderata_conflicts["width=1"].deficits.stages
    assert captured
    names, base, pins, point, disjunctions, slack, earlier, proof = captured[0]
    text = deficit.request(base, sorted(pins), point, disjunctions, slack, earlier, proof)
    assert core.request(text) == "ok accepted"
    lowered = point[:slack] + [point[slack] - Fraction(1, 2)] + point[slack + 1:]
    assert core.request(deficit.request(base, sorted(pins), lowered, disjunctions, slack, earlier, proof)) != \
        "ok accepted"


def test_unmarked_branch_with_depth_free_init_is_repaired_by_the_marked_multiplier():
    """The repair's derivation is the marked graph's: the inserted multiplier derives the marked residual's L^-1, and
    every parameter its rule."""
    report = repair.find(branch(ONE), ADAM, **HELD)
    marked = derive_for(branch(None), ADAM, **HELD)
    first = report.repairs[0]
    assert first.grade == "MINIMUM" and first.remaining is None
    (_, multiplier), = first.multipliers
    assert multiplier == marked.factors["res"] == Mono.of(depth=-1)
    assert _rules(report.derivation, marked.params) == _rules(marked, marked.params)
    assert repair.Site("res", 1) in {site for r in report.repairs for site in (r.multipliers[0][0], *r.equivalents)}
    assert "release the pin: init_independent_of 'depth' alone removes the conflict" in report.lines()
    assert any(line.startswith("insert multiplier") and "(tests/test_repair.py:" in line for line in report.lines())
    assert {op.site for op in M.mlp().ops} == {None}     # a zoo builder's own line would mislead


def test_imposed_branch_scale_admits_no_repair():
    """The alpha = 1/2 tanh stack's conflict (its imposed branch scale against W's non-laziness) survives a free
    multiplier at every site: a certified NoRepair."""
    report = repair.find(M.prenorm_tanh_stack(Fraction(1, 2)), ADAM)
    assert report.repairs == () and report.no_repair is not None and report.no_repair.certified
    assert report.lines()[0].startswith(f"no repair in this menu of {report.no_repair.sites} sites [NoRepair, certified")


@pytest.mark.parametrize("graph", [lambda: branch(ONE), M.mlp], ids=["branch", "mlp"])
def test_saturated_graph_with_every_multiplier_pinned_at_one_derives_the_same_rules(graph):
    """`repair.TRANSPARENCY`, the premise NoRepair rests on: a multiplier of exponent 0 at every menu site moves no
    parameter's rule."""
    g = graph()
    pinned, _ = repair.inserted(g, repair.menu(g), ONE)
    assert _rules(derive_for(pinned, ADAM), g.params) == _rules(derive_for(g, ADAM), g.params)


def test_without_the_core_nothing_is_certified(monkeypatch):
    """Where the core reports itself unavailable, no stage level is certified and no repair is graded MINIMUM or NoRepair
    certified (the engine's own conflicted fixtures need the core to derive at all: streams, attention and zero-init
    liveness refuse without it, so the derivations here still run on it)."""
    absent = SimpleNamespace(available=lambda: False)
    monkeypatch.setattr(deficit, "core", absent)
    monkeypatch.setattr(repair, "core", absent)
    report = repair.find(branch(ONE), ADAM, **HELD)
    assert report.repairs and all(r.grade == "FOUND" for r in report.repairs)
    assert not any("MINIMUM" in line for line in report.lines())
    assert not repair.find(M.prenorm_tanh_stack(Fraction(1, 2)), ADAM).no_repair.certified
    stages = derive_for(M.transformer(qk_norm=True, n_layers=1), ADAM).desiderata_conflicts["width=1"].deficits.stages
    assert any(stage.short for stage in stages) and all(stage.certified is None for stage in stages)
    assert "uncertified (no verified core)" in str(derive_for(M.transformer(qk_norm=True, n_layers=1), ADAM).unmet()[
        "conflict"]["width=1"])


def test_abandoned_enforcement_never_certifies_no_repair(monkeypatch):
    """Plant: enforcement abandoned everywhere (the exact check rejects every enforced solution) proves no conflict, so
    the saturated graph's unmet desiderata certify no NoRepair and the single-site search still finds the marked
    multiplier."""
    from tensor_engine import solve
    monkeypatch.setattr(solve, "_violates", lambda *args: ("non_lazy",))
    report = repair.find(branch(ONE), ADAM, **HELD)
    assert report.no_repair is None and report.repairs[0].multipliers[0][1] == Mono.of(depth=-1)
    assert not any("NoRepair" in line for line in report.lines())
