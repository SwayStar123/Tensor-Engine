"""Exact copy ties (`copies.ties`, `Core/Ties.lean`): the core decides the tie from the graph, a tied parameter's update
is read whole under `COPY_TIE_PAIRING` instead of an aligned pairing (a bound, decided BOUNDED, its calls refused by the
certificate checker), and one executed SGD step keeps the tied copies exact."""
from dataclasses import replace
from urllib.parse import quote

import pytest

from tensor_engine import ADAM, SGD, certificate, copies, derive_for
from tensor_engine.assumptions import (COPY_TIE_PAIRING, TESTED_USE_NONCANCELLATION, UPDATE_INPUT_ALIGNMENT, Decision,
                                       declared_positions)
from tensor_engine.exponents import ONE
from tensor_engine.model_zoo import models as M
from tensor_engine.claims.core import captured_regimes, log_regimes
from tests import copy_deviation_audit as audit


def test_the_core_decides_the_tie():
    assert copies.ties(audit.tied_copies(), "n")
    assert [flow.tie for flow in copies.flows(audit.tied_copies())] == [True]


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


def test_a_tied_update_is_read_under_the_tie_premise(monkeypatch):
    """Its own deviation run states the tie premise and never the aligned pairing; with the tie not decided the same
    run states the aligned pairing."""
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
    """The derivation states the tie premise on the tied rows, decides it BOUNDED for W_tied, and its certificate
    records the tied call and the decision; with no tie, none of it."""
    d, (cert,) = certificate.emit(lambda: derive_for(audit.tied_copies(), SGD))
    assert COPY_TIE_PAIRING in d.row_regimes[("delta", "W_tied")]
    (bound,) = [o for o in d.decided if o.name == COPY_TIE_PAIRING.name]
    assert bound.outcome is Decision.BOUNDED and bound.reason.startswith("W_tied: ")
    lines = cert.text.split("\n")
    assert [line.split()[2] for line in lines if line.endswith(" tie=1")] == ["delta"]
    assert f"decided {quote(COPY_TIE_PAIRING.name)} copies.trained_terms" in lines
    drawn = derive_for(audit.tied_copies("drawn"), SGD)
    assert COPY_TIE_PAIRING not in drawn.stated
    assert all(o.name != COPY_TIE_PAIRING.name for o in drawn.decided)


def test_the_checker_refuses_a_tied_call():
    """A row reading a call that sets the tie is refused naming it (`Core/Cert.lean`'s `decidedFields`)."""
    _, (cert,) = certificate.emit(lambda: derive_for(M.mlp(), ADAM))
    lines = cert.text.split("\n")
    first = next(i for i, line in enumerate(lines) if line.startswith("call 0 "))
    lines[first] += " tie=1"
    report = certificate.check(replace(cert, text="\n".join(lines)), accept=frozenset({"init coherence"}))
    refused = ("uncertified: row 0: call 0: call 0 sets tie (an exact tie, its update read whole: copies.ties), decided "
               "by the engine: no core fact checker")
    assert report.verdicts[next(iter(report.verdicts))] == refused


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
