"""Exact copy ties (`copies.ties`, `Core/Ties.lean`): the core decides the tie from the graph, a tied parameter's update
is read whole in place of an aligned pairing (a bound, decided BOUNDED under `COPY_TIE_PAIRING`, its calls refused by
the certificate checker), and one executed SGD step keeps the tied copies exact."""
from dataclasses import replace
from urllib.parse import quote

import pytest

from tensor_engine import ADAM, SGD, Graph, certificate, copies, derive_for
from tensor_engine.assumptions import (COPY_TIE_PAIRING, TESTED_USE_NONCANCELLATION, UPDATE_INPUT_ALIGNMENT, Decision,
                                       NotMaximal, declared_positions)
from tensor_engine.exponents import ONE
from tensor_engine.graph import Reduction
from tensor_engine.primitives import of
from tensor_engine.model_zoo import models as M
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives.hyper_residual import identity
from tensor_engine.claims.core import captured_regimes, log_regimes
from tests import copy_deviation_audit as audit


def test_the_core_decides_the_tie():
    assert copies.ties(audit.tied_copies(), "n")
    assert [flow.tie for flow in copies.flows(audit.tied_copies())] == [True]


def test_ops_splitting_or_repeating_an_axis_do_not_permute_along_it():
    """`Primitive.permutes`: a GroupNorm's grouped dim and both sides of a repeat are refused; the rest permute."""
    g = Graph()
    d, n, h = g.dim("d", width=1), g.dim("n", base_size=4), g.dim("h", base_size=8)
    x = g.input("x", (n, d), encoding="dense")
    g.norm(x, "grouped", over=Reduction.of(g, (d,), "grouped", groups=2))
    g.norm(x, "plain")
    g.expand(x, (h, d), "repeated", new=())
    permutes = {op.output.name: {axis for axis in ("n", "d", "h") if of(op).permutes(op, axis)} for op in g.ops}
    assert permutes == {"grouped": {"n", "h"}, "plain": {"n", "d", "h"}, "repeated": {"d"}}


@pytest.mark.parametrize("table, exact", [
    ([[2.0]], {"copies", "tabled", "W_tied", "sum"}),                       # one value
    (audit.OFF_AXIS_TABLE, {"copies", "tabled", "W_tied", "sum"}),          # varying only off the axis
    ([[1.0 + k] for k in range(audit.TIE_BASE["n"])], {"copies"}),          # varying along it
], ids=["one_value", "off_axis", "along_axis"])
def test_a_fixed_table_breaks_copies_and_tie_only_along_the_axis(table, exact):
    graph = audit.tied_copies(table=table)
    (flow,) = copies.flows(graph)
    assert set(flow.exact) == exact
    assert flow.tie == (exact != {"copies"})


def test_a_table_on_a_packed_axis_is_alike_only_if_constant_along_it():
    """A packed copy x feature storage axis (`physical_layout.factors`) carries the copy axis: a table varying along
    that storage axis may vary across copies."""
    op = next(o for o in audit.tied_copies(table=audit.OFF_AXIS_TABLE).ops if o.output.name == "tabled")
    n, d = op.inputs[0].dims[-2:]
    op.inputs[0].layout = ("batch", ("mul", n, d))
    count = audit.TIE_BASE["n"] * audit.TIE_BASE["d"]
    op.attrs["table_value"] = [[1.0 + k // audit.TIE_BASE["d"] for k in range(count)]]
    assert not of(op).equivariant_at(op, "n")
    op.attrs["table_value"] = [[3.0] * count]
    assert of(op).equivariant_at(op, "n")


@pytest.mark.parametrize("breaks", audit.TIE_BREAKS)
def test_each_break_flips_the_verdict(breaks):
    graph = audit.tied_copies(breaks)
    assert not copies.ties(graph, "n")
    assert [flow.tie for flow in copies.flows(graph)] == [False]


def _tied_update_regimes(graph, monkeypatch, optimizer=SGD) -> list[set[str]]:
    """The regime names each deviation run of W_tied's change rule with its update live logs (where regimes are read:
    the evaluation's runs, not the LP build's)."""
    runs, real = [], copies._rule_run

    def recorded(op, xs, ins, q, ctx, flow, base, noise=None, tied=False):
        with captured_regimes() as logged:
            out = real(op, xs, ins, q, ctx, flow, base, noise, tied)
        if op.output.name == "W_tied" and q is not None and q.mu is not None and logged is not None:
            runs.append({r.name for _, r in logged or ()})
        if logged:
            log_regimes(logged)
        return out
    monkeypatch.setattr(copies, "_rule_run", recorded)
    derive_for(graph, optimizer)
    return runs


def test_a_tied_update_is_read_as_the_tie(monkeypatch):
    """Its own deviation run logs the tie and never the aligned pairing; with the tie not decided the same run logs
    the aligned pairing."""
    runs = _tied_update_regimes(audit.tied_copies(), monkeypatch)
    assert runs and all(COPY_TIE_PAIRING.name in r and UPDATE_INPUT_ALIGNMENT.name not in r for r in runs)
    monkeypatch.setattr(copies, "ties", lambda graph, axis: False)
    untied = _tied_update_regimes(audit.tied_copies(), monkeypatch)
    assert untied and all(UPDATE_INPUT_ALIGNMENT.name in r and COPY_TIE_PAIRING.name not in r for r in untied)


def test_a_sign_like_tied_update_keeps_its_own_premises(monkeypatch):
    """Under Adam the tie replaces only the aligned pairing: noncancellation and the declared P_eff are still read."""
    runs = _tied_update_regimes(audit.tied_copies(), monkeypatch, ADAM)
    sign = [r for r in runs if TESTED_USE_NONCANCELLATION.name in r]
    assert sign and all(declared_positions(ONE).name in r for r in sign)
    assert all(UPDATE_INPUT_ALIGNMENT.name not in r for r in runs)


def test_the_tied_reading_is_a_decided_bound():
    """The tied rows log the tie, which is decided BOUNDED for W_tied with a `NotMaximal` report and never stated; the
    certificate records the tied call and the decision, and certifies no W_tied step: its copy-deviation rows are
    refused at their kind before any call is replayed (so the `tie=1` refusal is not what blocks them). With no tie,
    none of it."""
    d, (cert,) = certificate.emit(lambda: derive_for(audit.tied_copies(), SGD))
    assert COPY_TIE_PAIRING in d.row_regimes[("delta", "W_tied")]
    assert COPY_TIE_PAIRING not in d.stated and all(COPY_TIE_PAIRING not in s for s in d.param_stated.values())
    (bound,) = [o for o in d.decided if o.name == COPY_TIE_PAIRING.name]
    assert bound.outcome is Decision.BOUNDED and bound.reason.startswith("W_tied: ")
    assert [i.params for i in d.issues if isinstance(i, NotMaximal)] == [("W_tied",)]
    lines = cert.text.split("\n")
    assert [line.split()[2] for line in lines if line.endswith(" tie=1")] == ["delta"]
    assert f"decided {quote(COPY_TIE_PAIRING.name)} copies.trained_terms" in lines
    accept = frozenset({"init coherence", "update structure", "update rank", "propagation share", "update attained"})
    report, = certificate.check([cert], accept)
    (w_tied,) = [verdict for v, verdict in report.verdicts.items() if str(v) == "mu[W_tied]"]
    names = [str(v) for v in cert.variables]
    assert w_tied == (f"uncertified: the recipe's rows are not rebuilt: variable {names.index('T[W_out]')} is of kind "
                      "T, whose rows the checker does not rebuild")
    t = names.index("T[W_tied]")
    justified = dict(enumerate(line for line in lines if line.startswith("why ")))     # row id: its justification
    own = [row for row, why in justified.items() if why.startswith(f"why rule {t} ")]
    assert own and all(report.rejected[row] == f"variable {t} (T) bounds no channel's terms" for row in own)
    drawn = derive_for(audit.tied_copies("drawn"), SGD)
    assert COPY_TIE_PAIRING not in drawn.stated
    assert all(o.name != COPY_TIE_PAIRING.name for o in drawn.decided)


def test_the_checker_refuses_a_tied_call():
    """A row reading a call that sets the tie is refused naming it (`Core/CertData.lean`'s `decidedFields`), and so is
    every verdict: each rests on a row, recipe row or non-lazy row reading the call."""
    _, (cert,) = certificate.emit(lambda: derive_for(M.mlp(), ADAM))
    clean, = certificate.check([cert], accept=frozenset({"init coherence"}))
    assert set(clean.verdicts.values()) == {"certified"}, clean.verdicts
    lines = cert.text.split("\n")
    first = next(i for i, line in enumerate(lines) if line.startswith("call 0 "))
    lines[first] += " tie=1"
    report, = certificate.check([replace(cert, text="\n".join(lines))], accept=frozenset({"init coherence"}))
    refused = ("call 0 sets tie (an exact tie, its update read whole: copies.ties), decided by the engine: no core "
               "fact checker")
    assert report.rejected[0] == f"call 0: {refused}"
    assert all(v.startswith("uncertified: ") and refused in v for v in report.verdicts.values()), report.verdicts


def test_one_executed_step_keeps_tied_copies_exact():
    """Float64 on the shipped `GraphModel` path: the tied copies moved and are identical; a per-copy random readout
    makes them differ."""
    graph = audit.tied_copies()
    values = audit.stepped_copies(graph)
    assert values["W_tied"].abs().max().item() > 0
    assert audit.copy_spread(graph, values, "W_tied", "n") == 0
    drawn = audit.tied_copies("drawn")
    assert audit.copy_spread(drawn, audit.stepped_copies(drawn), "W_tied", "n") > 1e-6
    assert not audit.tie_refuted(graph)


def _paired_tie() -> Graph:
    """A zero-init bias P over (n, n) on a shared scalar, the identity table added and the result squared, its mean read
    out by a shared random readout: an exact tie along n, P's gradient 2 (P + I) only jointly symmetric
    (c1 I + c2 11^T)."""
    g = Graph()
    vocab, d, n, classes = g.dim("vocab"), g.dim("d", width=1), g.dim("n", base_size=audit.COPIES), g.dim("classes")
    P = g.bias(g.expand(g.linear(g.input("tokens", vocab), (), "u"), (n, n), "un", new=(0, 1)), "P", zero_init=True)
    V = g.offset(P, "V", table="eye", table_value=identity(n))
    mean = g.feature_reduce(g.mul(V, V, "sq"), (n, n), (), "mean", "mean", (-2, -1), False)
    g.loss(g.linear(g.expand(mean, (d,), "spread", new=(0,)), classes, "W_out"), CROSS_ENTROPY)
    return g


def test_a_tie_reads_an_update_over_two_copy_dims_as_untied():
    """A tie keeps every update invariant under permuting the copies: over two copy dims that is c1 I + c2 11^T, not
    alike (the executed step's P differs across copies), so its deviation run is a per-copy one, no tied call (P is
    the only parameter on n)."""
    graph = _paired_tie()
    (flow,) = [f for f in copies.flows(graph) if f.axis == "n"]
    assert flow.tie
    assert audit.copy_spread(graph, audit.stepped_copies(graph), "P", "n") > 1e-6
    assert not audit.tie_refuted(graph)
    _, (cert,) = certificate.emit(lambda: derive_for(graph, SGD))
    assert not [line for line in cert.text.split("\n") if line.endswith(" tie=1")]
