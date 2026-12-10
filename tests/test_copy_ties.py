"""Exact copy ties (`copies.ties`, `Core/Ties.lean`): the core decides the tie from the graph, a tied parameter's update
is read under `COPY_TIE_PAIRING` instead of an aligned pairing, and one executed SGD step keeps the tied copies exact."""
import pytest

from tensor_engine import SGD, copies, derive_for
from tensor_engine.assumptions import COPY_TIE_PAIRING, UPDATE_INPUT_ALIGNMENT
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


def _tied_update_regimes(graph, monkeypatch) -> list[set[str]]:
    """The regime names each deviation run of W_tied's change rule with its update live logs (where regimes are read:
    the evaluation's runs, not the LP build's)."""
    runs, real = [], copies._rule_run

    def recorded(op, xs, ins, q, ctx, flow, base, noise=None):
        with captured_regimes() as logged:
            out = real(op, xs, ins, q, ctx, flow, base, noise)
        if op.output.name == "W_tied" and q is not None and q.mu is not None and logged is not None:
            runs.append({r.name for _, r in logged or ()})
        if logged:
            log_regimes(logged)
        return out
    monkeypatch.setattr(copies, "_rule_run", recorded)
    derive_for(graph, SGD)
    return runs


def test_a_tied_update_is_read_under_the_tie_premise(monkeypatch):
    """Its own deviation run states the tie premise and never the aligned pairing; with the tie not decided the same
    run states the aligned pairing."""
    runs = _tied_update_regimes(audit.tied_copies(), monkeypatch)
    assert runs and all(COPY_TIE_PAIRING.name in r and UPDATE_INPUT_ALIGNMENT.name not in r for r in runs)
    monkeypatch.setattr(copies, "ties", lambda graph, axis: False)
    untied = _tied_update_regimes(audit.tied_copies(), monkeypatch)
    assert untied and all(UPDATE_INPUT_ALIGNMENT.name in r and COPY_TIE_PAIRING.name not in r for r in untied)


def test_the_derivation_states_the_tie_premise_for_the_tied_parameter():
    d = derive_for(audit.tied_copies(), SGD)
    assert COPY_TIE_PAIRING in d.param_stated["W_tied"]
    assert COPY_TIE_PAIRING in d.row_regimes[("delta", "W_tied")]
    drawn = derive_for(audit.tied_copies("drawn"), SGD)
    assert COPY_TIE_PAIRING not in drawn.stated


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
