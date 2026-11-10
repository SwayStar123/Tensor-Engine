"""The previous-solve fixed point re-read at the returned point, and its certificate (`tensor_engine.frozen_reads`)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from tensor_engine import ADAM, Mono, derive_for, frozen_reads, solve
from tensor_engine.assumptions import Assumptions
from tensor_engine.desiderata import Desideratum
from tensor_engine.exponents import Affine, Var
from tensor_engine.model_zoo.models import attention_block, readout_into_stack, transformer

FIXED_POINT = "previous-solve fixed point"


def _stated(d) -> bool:
    return any(s.name == FIXED_POINT for s in d.stated) or any(
        s.name == FIXED_POINT for stated in d.param_stated.values() for s in stated)


def _final(monkeypatch, graph, *args):
    """The derivation and the inputs of its final `_check_previous_solve`."""
    seen = {}
    check = solve._check_previous_solve

    def spy(graph, assumptions, known, zero, grown, d):
        seen["inputs"] = (graph, assumptions, known, zero, grown)
        return check(graph, assumptions, known, zero, grown, d)

    monkeypatch.setattr(solve, "_check_previous_solve", spy)
    d = derive_for(graph, *args)
    monkeypatch.setattr(solve, "_check_previous_solve", check)
    return d, seen["inputs"]


def _rules(d) -> dict:
    return {name: (r.sigma, r.mu) for name, r in d.params.items()} | {"factors": dict(d.factors)}


def test_a_certified_fixed_point_states_nothing_and_keeps_its_rules(monkeypatch):
    """transformer (ADAM): every saturation divisor read at 1 at the returned point, its rows monotone in the reads.
    The certificate drops the statement; without it the same rules carry it on the parameters the rows bound."""
    d, (graph, assumptions, known, zero, grown) = _final(monkeypatch, transformer(), ADAM)
    built = solve._built(graph, assumptions, known, zero, grown)
    assert built.frozen_reads and built.frozen_params
    assert all(known[v.owner] == Mono() for v in built.frozen_reads)
    assert frozen_reads.greatest(graph, assumptions, known, zero, grown, built)
    assert not _stated(d) and not d.issues
    monkeypatch.setattr(frozen_reads, "greatest", lambda *args: False)
    uncertified = derive_for(transformer(), ADAM)
    assert _rules(uncertified) == _rules(d)
    assert all(any(s.name == FIXED_POINT for s in uncertified.param_stated[name]) for name in built.frozen_params)


def test_a_read_off_the_returned_point_is_an_issue_and_stays_stated(monkeypatch):
    """The returned point's own scale of a held read, corrupted, no longer matches what the final solve read: an issue
    naming it, and the statement stays. Uncorrupted, the same check is silent."""
    d, (graph, assumptions, known, zero, grown) = _final(monkeypatch, transformer(), ADAM)
    name = next(iter(solve._built(graph, assumptions, known, zero, grown).known_read))
    solve._check_previous_solve(graph, assumptions, known, zero, grown, d)
    assert not d.issues and not _stated(d)
    corrupted = Mono.of(width=-1)
    d.forward = {**d.forward, name: corrupted}
    solve._check_previous_solve(graph, assumptions, known, zero, grown, d)
    assert len(d.issues) == 1 and d.issues[0].startswith("previous-solve fixed point not exact")
    assert f"{name} at 1, its scale at the returned point is {corrupted}" in d.issues[0] and _stated(d)


def test_a_fixed_point_exact_only_on_the_axes_is_reported():
    """readout_into_stack(final_norm=True): the final solve read mid.res at outer^-1/2, the coupled rules' own scale
    is min(1, inner^1/2 outer^-1/2); they agree on each axis, not inside the cone."""
    d = derive_for(readout_into_stack(final_norm=True), ADAM)
    (issue,) = [i for i in d.issues if i.startswith("previous-solve fixed point not exact")]
    assert "mid.res at outer^(-1/2)" in issue and _stated(d)


def test_desiderata_that_read_a_held_divisor_keep_the_statement(monkeypatch):
    """attn_plain with independent activations enforces the desiderata on seq: its non-lazy lower bound reads the
    saturated change of ln_f, which grows as the held residual read falls, so rows at reads 1 need not hold every
    self-consistent point (the formal build's desiderata fail `_monotone`): stated."""
    a = Assumptions(activation_alignment="independent", value_independence="1/2")
    d, (graph, assumptions, known, zero, grown) = _final(monkeypatch, attention_block(), ADAM, a)
    assert d.enforced and _stated(d)
    built = solve._built(graph, assumptions, known, zero, grown)
    axes = {name: f"read {name}" for name in built.known_read}
    formal = solve._build(graph, assumptions, {**known, **{n: Mono.of(**{x: -1}) for n, x in axes.items()}}, zero,
                          grown, True)
    touched = {m: p for m, p in formal.pieces.items() if any(frozen_reads._moves(x, axes.values()) for x in p)}
    splits = frozen_reads._splits(formal)
    assert frozen_reads._monotone(formal.rows, splits, frozenset(axes.values()), touched)
    assert not frozen_reads._monotone(formal.rows, splits + formal.desiderata, frozenset(axes.values()), touched)


def _saturated_system(read: Mono):
    """sigma[a] <= n, sigma[b] <= 1 and sigma[a] below the saturated change min(sigma[b] / t, n), t's scale held at
    ``read`` (`_LPContext.saturate`): a lower bound on a read-dependent minimum."""
    ctx = solve._LPContext(Assumptions(), {"t": read})
    a, b = Affine.var(Var("sigma", "a")), Affine.var(Var("sigma", "b"))
    ctx.le(a, Mono.of(n=1), "a")
    ctx.le(b, Mono(), "b")
    m = ctx.saturate(SimpleNamespace(output=SimpleNamespace(name="y")), b - Affine.var(Var("F", "t")), Mono.of(n=1))
    ctx.disjunctions.append(Desideratum("stability", (a - m,), "a below the saturated change"))
    return SimpleNamespace(rows=ctx.rows, stability=tuple(ctx.disjunctions), pieces=ctx.pieces), [Var("sigma", "a"),
                                                                                                    Var("sigma", "b")]


def test_negative_control_a_lower_bound_on_a_held_read_fails_the_certificate():
    """Executed negative control: t's scale n^-sigma[a] read by the saturation. Started from the top (t at 1), the
    exact lexicographic solve gives sigma[a] = 0, whose own read is 1: a fixed point. Started at t = n^-1 it gives
    sigma[a] = 1, whose own read is n^-1: a lexicographically greater fixed point. The certificate's monotonicity
    check rejects the system."""
    def fixed_point(start: Mono) -> dict:
        read = start
        for _ in range(4):
            system, order = _saturated_system(read)
            variables = sorted({v for e, _ in system.rows for v, _ in e.coeffs}, key=str)
            point = solve._solve_axis(system.rows, variables, order, "n", {}, system.stability)
            own = Mono.of(n=-point[Var("sigma", "a")])
            if own == read:
                return point
            read = own
        raise AssertionError("no fixed point")

    top, low = fixed_point(Mono()), fixed_point(Mono.of(n=-1))
    assert (top[Var("sigma", "a")], top[Var("sigma", "b")]) == (0, 0)
    assert (low[Var("sigma", "a")], low[Var("sigma", "b")]) == (1, 0)      # lexicographically greater
    formal, _ = _saturated_system(Mono.of(**{"read t": -1}))
    touched = {m: p for m, p in formal.pieces.items() if any(frozen_reads._moves(x, {"read t"}) for x in p)}
    assert touched and not frozen_reads._monotone(formal.rows, formal.stability, frozenset({"read t"}), touched)
    # the lower bound dropped, the minimum is only bounded above: monotone
    assert frozen_reads._monotone(formal.rows, formal.stability[:-1], frozenset({"read t"}), touched)


@pytest.mark.parametrize("names, known, returned, off", [
    ({"x"}, {"x": Mono()}, {"x": Mono()}, {}),
    ({"x"}, {"x": Mono.of(n=-1)}, {"x": Mono()}, {"x": (Mono.of(n=-1), Mono())}),
    ({"x"}, {}, {"x": Mono()}, {"x": (None, Mono())}),
])
def test_mismatched_compares_on_the_whole_cone(names, known, returned, off):
    assert frozen_reads.mismatched(names, known, returned) == off
