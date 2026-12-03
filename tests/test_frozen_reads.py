"""The previous-solve fixed point re-read at the returned point, and its certificate (`tensor_engine.frozen_reads`)."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tensor_engine import ADAM, Mono, derive_for, frozen_reads, solve
from tensor_engine.assumptions import Assumptions, Decision
from tensor_engine.desiderata import Desideratum
from tensor_engine.exponents import Affine, NotUniform, Var, mono_min, swept
from tensor_engine.model_zoo.models import attention_block, readout_into_stack, transformer
from tensor_engine.primitives.route import moe_block
from tensor_engine.validate import measure
from tests.derivation_grid import GRAPHS, OPTIMIZERS

FIXED_POINT = "previous-solve fixed point"


def _statement(d) -> str:
    """The text of the derivation's one previous-solve fixed point statement."""
    (statement,) = {s.statement for s in d.stated if s.name == FIXED_POINT}
    return statement


def _stated(d) -> bool:
    return any(s.name == FIXED_POINT for s in d.stated) or any(
        s.name == FIXED_POINT for stated in d.param_stated.values() for s in stated)


def _derived(d) -> bool:
    return [item.outcome for item in d.decided if item.name == FIXED_POINT] == [Decision.DERIVED]


def _final(monkeypatch, graph, *args):
    """The derivation and the inputs of its final `_check_previous_solve`."""
    seen = {}
    check = solve._check_previous_solve

    def spy(graph, assumptions, known, zero, grown, d, built):
        assert built is solve._built(graph, assumptions, known, zero, grown)    # the final solve's own build
        seen["inputs"] = (graph, assumptions, known, zero, grown)
        return check(graph, assumptions, known, zero, grown, d, built)

    monkeypatch.setattr(solve, "_check_previous_solve", spy)
    d = derive_for(graph, *args)
    monkeypatch.setattr(solve, "_check_previous_solve", check)
    return d, seen["inputs"]


def _final_solve(monkeypatch, graph, *args):
    """The inputs of the final `_solve` of ``derive_for(graph, *args)``, and a re-solve of them at other reads."""
    calls = []
    original = solve._solve

    def spy(*inputs, **options):
        calls.append((inputs, options))
        return original(*inputs, **options)

    monkeypatch.setattr(solve, "_solve", spy)
    derive_for(graph, *args)
    monkeypatch.setattr(solve, "_solve", original)
    inputs, options = calls[-1]

    def resolve(known):
        return original(*inputs[:3], known, *inputs[4:], **options)
    return inputs, resolve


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
    assert [(o.name, o.outcome) for o in d.decided if o.name == FIXED_POINT] == [(FIXED_POINT, Decision.DERIVED)]
    monkeypatch.setattr(frozen_reads, "greatest", lambda *args: False)
    uncertified = derive_for(transformer(), ADAM)
    assert _rules(uncertified) == _rules(d)
    assert all(any(s.name == FIXED_POINT for s in uncertified.param_stated[name]) for name in built.frozen_params)
    assert not [o for o in uncertified.decided if o.name == FIXED_POINT]


def test_a_read_off_the_returned_point_is_named_in_the_statement(monkeypatch):
    """The returned point's own scale of a held read, corrupted, no longer matches what the final solve read: the
    statement stays and names it, with no issue. Uncorrupted, the same check is silent."""
    d, (graph, assumptions, known, zero, grown) = _final(monkeypatch, transformer(), ADAM)
    built = solve._built(graph, assumptions, known, zero, grown)
    name = next(iter(built.known_read))
    solve._check_previous_solve(graph, assumptions, known, zero, grown, d, built)
    assert not d.issues and not _stated(d)
    corrupted = Mono.of(width=-1)
    d.forward = {**d.forward, name: corrupted}
    solve._check_previous_solve(graph, assumptions, known, zero, grown, d, built)
    assert not d.issues
    assert f"not exact for {name}: held at 1, its scale at the returned point is {corrupted}" in _statement(d)


def test_a_fixed_point_exact_only_on_the_axes_is_stated():
    """readout_into_stack(final_norm=True): the final solve read mid.res at outer^-1/2, the coupled rules' own scale
    is min(1, inner^1/2 outer^-1/2); they agree on each axis, not inside the cone."""
    d = derive_for(readout_into_stack(final_norm=True), ADAM)
    assert "not exact for mid.res: held at outer^(-1/2)" in _statement(d) and not d.issues


def test_desiderata_that_read_a_held_divisor_keep_the_statement(monkeypatch):
    """Real-graph control: attn_plain with independent activations enforces the desiderata on seq: its non-lazy lower
    bound reads the saturated change of ln_f, which grows as the held residual read falls, so rows at reads 1 need not
    hold every self-consistent point (the formal build's desiderata fail `_monotone`): stated. The failure is
    conservative here: re-solved with res at seq^-1 or n^-1 the point is the same; with embed, W_o and ln_f frozen it
    is not (`test_negative_control_a_refused_desideratum_is_met_from_a_lower_read`)."""
    a = Assumptions(activation_alignment="independent", value_independence="1/2")
    d, (graph, assumptions, known, zero, grown) = _final(monkeypatch, attention_block(), ADAM, a)
    inputs, resolve = _final_solve(monkeypatch, attention_block(), ADAM, a)
    point = _rules(resolve(known))
    assert all(_rules(resolve({**known, "res": low})) == point for low in (Mono.of(seq=-1), Mono.of(n=-1)))
    assert d.enforced and _stated(d)
    built = solve._built(graph, assumptions, known, zero, grown)
    axes = {name: f"read {name}" for name in built.known_read}
    formal = solve.build(graph, assumptions, {**known, **{n: Mono.of(**{x: -1}) for n, x in axes.items()}}, zero,
                          grown, True)
    touched = {m: p for m, p in formal.pieces.items() if any(frozen_reads._moves(x, axes.values()) for x in p)}
    splits = frozen_reads.splits(formal)
    assert frozen_reads._monotone(formal.rows, splits, frozenset(axes.values()), touched)
    assert not frozen_reads._monotone(formal.rows, splits + formal.desiderata, frozenset(axes.values()), touched)


INDEPENDENT = Assumptions(activation_alignment="independent", value_independence="1/2")
HELD = {"embed": Mono.of(seq="-1/2"), "W_o": Mono.of(width="-1/2")}       # given inits of the frozen embed and W_o
BASE = {"vocab": 4096, "d_model": 64, "heads": 2, "head_dim": 32}


def _frozen_attention():
    """attention_block with embed, W_o and ln_f's gain frozen: res changes only through merge, by seq^-1/4."""
    g = attention_block()
    g.freeze("embed", "W_o", "ln_f")
    return g


def _started(monkeypatch, read: Mono):
    """derive_for of `_frozen_attention` whose first solve reads res at ``read`` (`_derive_with` starts at 1)."""
    original = solve._solve

    def started(graph, assumptions, independent, known, *args, **options):
        return original(graph, assumptions, independent, known or {"res": read}, *args, **options)
    monkeypatch.setattr(solve, "_solve", started)
    d = derive_for(_frozen_attention(), ADAM, INDEPENDENT, init=HELD)
    monkeypatch.setattr(solve, "_solve", original)
    return d


def test_negative_control_a_refused_desideratum_is_met_from_a_lower_read(monkeypatch):
    """Executed negative control, shipped ops: `_frozen_attention` (ADAM, independent activations). Started at res's
    read 1, ln_f's non-lazy lower bound asks res's change seq^-1/4 to reach that read: stability refuses the
    desiderata on seq, the order's point is kept (W_v at n^-1/2, res at 1, self-consistent). Started at res =
    seq^-1/4, every desideratum holds: W_v at seq^-1/4 n^-1/2, res's own scale the read, another fixed point. The rows
    alone pass `holds`, but the refused conflict reads ln_f's saturated change, which loosens as the read falls
    (`stays_refused`): stated. Executed with the same draws, merge's forward under the second rules is the first's
    times r^-1/4 along seq (their one difference, W_v's init), to float32 roundoff."""
    d, (graph, assumptions, known, zero, grown) = _final(monkeypatch, _frozen_attention(), ADAM, INDEPENDENT, (), HELD)
    assert known["res"] == d.forward["res"] == Mono() and not d.enforced
    core = d.desiderata_conflicts["seq=1"].conflict
    assert "ln_f's own change is not below its init scale" in [item.why for item in core.desiderata]
    built = solve._built(graph, assumptions, known, zero, grown)
    assert frozen_reads.holds(frozen_reads.formal_system(graph, assumptions, known, zero, grown, built), built)
    assert not frozen_reads.stays_refused(graph, assumptions, known, zero, grown, built, d.desiderata_conflicts,
                                          frozenset(d.given_inits))
    assert _stated(d)
    low = Mono.of(seq="-1/4")
    other = _started(monkeypatch, low)
    assert other.forward["res"] == low and other.enforced == {"non_lazy": ("seq",)} and not other.unmet()
    assert (d.params["W_v"].sigma, other.params["W_v"].sigma) == (Mono.of(width="-1/2"), low + Mono.of(width="-1/2"))
    assert {**_rules(other), "W_v": None} == {**_rules(d), "W_v": None}

    def merge(derivation) -> dict:
        _, _, data, _ = measure(_frozen_attention(), ADAM, "seq", (1, 4, 16), BASE, {}, seq=16, batch=2, seeds=1,
                                derivation=derivation, positions=Mono.of(seq=1))
        return {r: data[r]["forward", "merge"][0] for r in data}
    top, lowered = merge(d), merge(other)
    assert all(lowered[r] / top[r] == pytest.approx(r ** -0.25, rel=1e-6) for r in top)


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


PURE = Assumptions(desiderata=())      # the pure upstream-first order: no desiderata solve to refuse


def _pinned_conflicts(d) -> set:
    """The rays of ``d``'s refused desiderata whose conflict pins a variable other than a given init."""
    given = {f"sigma[{name}]" for name in d.given_inits}
    return {ray for ray, c in d.desiderata_conflicts.items() if c.conflict is None or set(c.conflict.pins) - given}


def test_a_binding_held_read_is_certified(monkeypatch):
    """readout_into_stack (ADAM, pure order): the final solve holds mid.res's trained stream read at 1, and it binds:
    re-solved with it at inner^-1 (resp. outer^-1), mu[mid.down] falls from inner^-1 to min(L^1/2 inner^-2, inner^-1)
    (resp. min(L^1/2 inner^-1 outer^-1, inner^-1)). The rows are monotone in it, so lower reads only lower the
    point: certified, not stated. With the desiderata, the tanh reads of W_a and split (their changes, through
    tanh(W_in) and the summed stream, only upper bounds) and mid.norm's non-laziness (its attained change below its
    init scale) cannot be met from witnessed terms along outer: every row is asked at its necessary condition
    (`solve._necessary_retry`), no ray refused, the same rules, certified and recorded derived (the opened rows move
    no rule; one moving rules would read the held reads uncertified). Left open: split's read there, and mid.norm's
    own change on every ray (the order's point meets it at its change bound); W_a's read is met through attained
    terms at the returned point (`desiderata.attained`)."""
    d, (graph, assumptions, known, zero, grown) = _final(monkeypatch, readout_into_stack(), ADAM, PURE)
    built = solve._built(graph, assumptions, known, zero, grown)
    (name,) = built.known_read
    assert name == "mid.res:trained stream" and known[name] == Mono()
    assert frozen_reads.greatest(graph, assumptions, known, zero, grown, built) and not _stated(d)
    inputs, resolve = _final_solve(monkeypatch, readout_into_stack(), ADAM, PURE)
    assert inputs[3] == known
    assert resolve(known).params["mid.down"].mu == Mono.of(inner=-1)
    for low, lowered in ((Mono.of(inner=-1), Mono.of(depth="1/2", inner=-2)), (Mono.of(outer=-1),
                                                                           Mono.of(depth="1/2", inner=-1, outer=-1))):
        assert resolve({**known, name: low}).params["mid.down"].mu == mono_min([lowered, Mono.of(inner=-1)])
    opened = derive_for(readout_into_stack(), ADAM)
    assert not opened.desiderata_conflicts and not _stated(opened) and _rules(opened) == _rules(d)
    assert not opened.enforced and not any(opening.moved for opening in opened.opened.values())
    split = "split is Theta(1) in training (read by tanh(split))"
    own = "mid.norm's own change is not below its init scale"
    assert _derived(opened)
    assert {ray: {item.why for item in opening.items} for ray, opening in opened.opened.items()} == {
        ray: {own, split} if ray in ("outer=1", "depth=1, outer=1") else {own} for ray in (
            "depth=1", "inner=1", "outer=1", "depth=1, inner=1", "depth=1, outer=1", "inner=1, outer=1")}


@pytest.mark.parametrize("graph, optimizer", [("moe", "muon"), ("moe_unnormalized", "muon"), ("readout_stack", "adam")])
def test_openings_moving_no_rule_leave_the_fixed_point_derived(graph, optimizer):
    """Grid cases whose returned point meets rows only at their bound, moving no rule, nothing enforced: their held
    reads are certified, the fixed point recorded derived (`Decision.DERIVED`), not stated."""
    d = derive_for(GRAPHS[graph](), OPTIMIZERS[optimizer])
    assert d.opened and not any(opening.moved for opening in d.opened.values())
    assert not d.enforced and not d.coupled_unmet and not _stated(d) and _derived(d)


def _attained_minimums(system: frozen_reads.Formal) -> list:
    """The touched minimums of the formal build whose pieces read an attained change (`solve._attained_change`)."""
    return [m for m, pieces in system.touched.items() if any(v.kind.startswith("A") for p in pieces for v, _ in p.coeffs)]


def test_an_attained_change_minimum_joins_the_formal_build(monkeypatch):
    """moe_block (k fixed, ADAM, pure order): ln_f's attained change saturates against the held read of res. At res 1
    the cap is proved and the final solve has ln_f's attained rows without a minimum; on the formal axis it is not, and
    the attained re-run's exact minimum joins the formal LP, so those rows are formal ones: certified. Uncertified, the
    same rules state the fixed point at ln_f, as with the desiderata, refused on joint rays pinning per-axis inits."""
    d, (graph, assumptions, known, zero, grown) = _final(monkeypatch, moe_block(fixed_top=True), ADAM, PURE)
    built = solve._built(graph, assumptions, known, zero, grown)
    assert built.known_read == {"res"} and built.frozen_params == {"ln_f"}
    system = frozen_reads.formal_system(graph, assumptions, known, zero, grown, built)
    assert _attained_minimums(system) and frozen_reads.holds(system, built)
    assert not _stated(d)
    refused = derive_for(moe_block(fixed_top=True), ADAM)
    assert _pinned_conflicts(refused) == set(refused.desiderata_conflicts) and _rules(refused) == _rules(d)
    monkeypatch.setattr(frozen_reads, "greatest", lambda *args: False)
    for uncertified in (derive_for(moe_block(fixed_top=True), ADAM, PURE), refused):
        assert _rules(uncertified) == _rules(d)
        assert [name for name, stated in uncertified.param_stated.items()
                if any(s.name == FIXED_POINT for s in stated)] == ["ln_f"]


def test_negative_control_an_attained_minimum_shrinking_as_the_read_falls_is_stated(monkeypatch):
    """Planted: the attained re-runs' minimums of moe_block (ADAM) read res the other way on the formal axis (their
    piece shrinks as the read falls; at res 1, the concrete builds, nothing changes). Pure order: `_monotone` rejects
    the formal build and the statement stays, on the same rules."""
    plain = derive_for(moe_block(), ADAM, PURE)
    minimum = solve._LPContext.minimum

    def planted(self, op, left, right):
        axes = solve._formal_axes.get()
        if self.minimum_rows is not self.rows and isinstance(left, Affine) and isinstance(left.const, Mono):
            left = left + Mono.of(**{axis: -2 * left.const.get(axis) for axis in axes})
        return minimum(self, op, left, right)
    monkeypatch.setattr(solve._LPContext, "minimum", planted)
    d, (graph, assumptions, known, zero, grown) = _final(monkeypatch, moe_block(), ADAM, PURE)
    built = solve._built(graph, assumptions, known, zero, grown)
    system = frozen_reads.formal_system(graph, assumptions, known, zero, grown, built)
    assert _attained_minimums(system)
    assert not frozen_reads._monotone(system.build.rows, frozen_reads.splits(system.build), system.axes,
                                      system.touched)
    assert _stated(d) and _rules(d) == _rules(plain)


def test_the_formal_build_is_swept_along_the_reads(monkeypatch):
    """transformer (ADAM): the formal build's saturations branch on the formal reads (`NotUniform` without
    `solve.formal`'s unswept choices), so the sweep checks real branches; with them it is uniform and certified."""
    d, (graph, assumptions, known, zero, grown) = _final(monkeypatch, transformer(), ADAM)
    built = solve._built(graph, assumptions, known, zero, grown)
    assert frozen_reads.greatest(graph, assumptions, known, zero, grown, built)
    axes = {name: f"read {name}" for name in built.known_read}
    reads = {**known, **{name: Mono.of(**{axis: -1}) for name, axis in axes.items()}}
    with pytest.raises(NotUniform), swept(axes.values()):
        solve.build(graph, assumptions, reads, zero, grown)

    @contextmanager
    def unexempt(axes):
        with swept(axes):
            yield
    monkeypatch.setattr(solve, "formal", unexempt)
    assert not frozen_reads.greatest(graph, assumptions, known, zero, grown, built)


@pytest.mark.parametrize("extra", ["known_read", "frozen_reads"])
def test_a_formal_build_reading_other_scales_fails_the_certificate(monkeypatch, extra):
    """A formal build whose previous-solve reads differ from the formal ones (a read held at a scale off the formal
    axes) proves nothing about them: refused."""
    d, (graph, assumptions, known, zero, grown) = _final(monkeypatch, transformer(), ADAM)
    built = solve._built(graph, assumptions, known, zero, grown)
    build = solve.build
    stray = {"known_read": "x", "frozen_reads": Var("F", "x")}[extra]

    def straying(*args):
        formal = build(*args)
        return replace(formal, **{extra: getattr(formal, extra) | {stray}})
    monkeypatch.setattr(solve, "build", straying)
    assert not frozen_reads.greatest(graph, assumptions, known, zero, grown, built)


def test_a_formal_proof_holds_at_every_read():
    """`solve._proof` in a formal build: a bound that holds at every read <= 1 is proved; one that holds at read 1
    alone (r^(+1): its answer differs between reads, `NotUniform` when swept) is not, so `_LPContext.saturate` keeps
    the exact minimum where the concrete build at read 1 drops the cap."""
    axis = "read t"
    below, at_one = Affine(Mono.of(**{axis: -1})), Affine(Mono.of(**{axis: 1}))
    with pytest.raises(NotUniform), swept({axis}):
        solve.nonpositive(at_one)
    with solve.formal({axis}):
        assert solve._proof(below) and not solve._proof(at_one)

    def saturated(read: Mono):
        ctx = solve._LPContext(Assumptions(), {"t": read})
        return ctx.saturate(SimpleNamespace(output=SimpleNamespace(name="y")), -Affine.var(Var("F", "t")), Mono())
    assert saturated(Mono()) == Affine(Mono())
    with solve.formal({axis}):
        formal = saturated(Mono.of(**{axis: -1}))
    assert [v.kind for v, _ in formal.coeffs] == ["M"]
