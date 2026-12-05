"""Exact and plain backward sweeps of residual streams."""
from fractions import Fraction

import pytest

from tensor_engine import Assumptions, Graph, Mono, Propagation, fixpoint, solve
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.exponents import ONE, freed, mono_max
from tensor_engine.onset import loss_ignored
from tensor_engine.rules import ParamScales

n = Mono.of


def _block(sigma):
    """One frozen linear residual branch with backward gain n^sigma."""
    graph = Graph()
    width = graph.dim("hidden", base_size=2, width=1)
    start = graph.stream(graph.input("x", width, encoding="dense"), "stream", depth=ONE)
    branch = graph.linear(start, width, "W")
    graph.loss(graph.residual(start, branch, "res", scale=n(width="-1/2")), CROSS_ENTROPY)
    graph.freeze("W")
    return graph, {"W": ParamScales(n(width=sigma), None)}


def _plain_sweeps(graph, fwd, scales, ctx, count):
    """Iterate one stream from empty, with centered parts on its start tensor."""
    start = graph.tensors["stream"]
    stream_of = {op: "stream" for op in graph.ops if solve._in_stream(op)}
    repeated, ignored = solve._repeated_reads(graph, ctx.assumptions), loss_ignored(graph)
    state = {}
    for _ in range(count):
        grad, centered, _ = solve._backward_sweep(graph, fwd, scales, ctx, repeated, stream_of, state, ignored)
        state = {"stream": mono_max(grad[op.output] for op in stream_of)}
        state.update({("stream", axis): value for (t, axis), value in centered.items() if t is start})
        yield grad, centered


def _evaluate(graph, scales, unsettled=False):
    assumptions = solve.resolve_assumptions(graph, Assumptions(propagation=Propagation(), grown_starts=()))
    return solve.evaluate_resolved(graph, scales, assumptions, {}, unsettled=unsettled)


def test_repeated_backward_growth_settles_at_its_cap(monkeypatch):
    """A growth repeated in successive sweeps that later stops at a cap (master stopped it as unconverged): the free
    sweep, on a scratch context, solves the stream gradient and its centered part at their Kleene limits."""
    graph, scales = _block(0)
    ctx = solve._EvalContext(graph, Assumptions(), {})
    start = graph.tensors["stream"]
    part = (start, "copies")
    gain, cap, lag = n(width=1, depth=1), n(width=8, depth=10), n(depth=1)
    extracted = []

    def sweep(graph, fwd, scales, target, repeated, stream_of, state, *args):
        if freed():
            assert target is not ctx and not target.checking
            assert target.numeric_records is ctx.numeric_records and target.numeric_scales is ctx.numeric_scales
            target.require_le(gain, ONE, "free requirement")
            assert not target.issues
            target.issue("free sweep")
            target.certified_map = True
            extracted.append(target)
        x, y = state.get("stream", ONE), state.get(("stream", "copies"), ONE)
        updated = (mono_max([x, y]) + gain).min(cap)
        return dict.fromkeys(graph.tensors.values(), updated), {part: x - lag}, {}

    monkeypatch.setattr(solve, "_backward_sweep", sweep)
    whole, centered = solve._backward(graph, {}, scales, ctx)
    assert ctx.settled and not ctx.issues and len(extracted) == 1
    iterates = list(_plain_sweeps(graph, {}, scales, ctx, 20))
    rays = [{"width": Fraction(1)}, {"depth": Fraction(1)}, {"width": Fraction(2), "depth": Fraction(3)}]
    for solved, series, limit in ((whole[start], [g[start] for g, _ in iterates], cap),
                                  (centered[part], [c[part] for _, c in iterates], cap - lag)):
        assert series[-1].le(solved)
        for ray in rays:
            first, second, third = (v.at(ray) for v in series[:3])
            assert third - second == second - first == gain.at(ray) > 0
            assert solved.at(ray) == series[-1].at(ray) == limit.at(ray)


def test_an_uncapped_backward_gain_is_derived_to_diverge(monkeypatch):
    """The frozen branch's gain n makes the iterates grow linearly in exponent on the divergence witness."""
    graph, scales = _block(1)
    errors = []
    exact = solve._least_fixed_point

    def witnessed(*args):
        try:
            return exact(*args)
        except fixpoint.Diverges as error:
            errors.append(error)
            raise

    monkeypatch.setattr(solve, "_least_fixed_point", witnessed)
    d = _evaluate(graph, scales, unsettled=True)
    (reason,) = d.unsettled
    assert reason.startswith("residual stream gradients diverge (derived): s[stream] = ")
    witness = errors[0]
    assert str(witness) in reason and "no finite least solution" in reason
    gain = n(width=1).at(witness.ray)
    assert gain > 0
    ctx = solve._EvalContext(graph, d.assumptions, {})
    fwd = {t: d.forward[t.name] for t in graph.tensors.values()}
    for i, (grad, _) in enumerate(_plain_sweeps(graph, fwd, scales, ctx, 20), 1):
        assert grad[graph.tensors["stream"]].at(witness.ray) == i * gain


def test_a_contracting_backward_branch_settles_in_plain_sweeps(monkeypatch):
    """A contracting branch keeps the plain-sweep gradients and needs no exact solve."""
    graph, scales = _block("-1/2")
    monkeypatch.setattr(solve, "_least_fixed_point", lambda *args: pytest.fail("plain sweeps should settle"))
    d = _evaluate(graph, scales)
    ctx = solve._EvalContext(graph, d.assumptions, {})
    fwd = {t: d.forward[t.name] for t in graph.tensors.values()}
    grad, _ = list(_plain_sweeps(graph, fwd, scales, ctx, 20))[-1]
    assert d.settled and d.grad == {t.name: value for t, value in grad.items()}
    assert d.grad["stream"] == ONE and d.grad["W"] == n(width="-1/2")


@pytest.mark.parametrize("axis", [":free 0.0", "?unattained"])
def test_a_dimension_on_an_engine_axis_is_refused(axis):
    """A user axis named like a solver's free axis or an unattained mark would alias it in the exact solve."""
    with pytest.raises(ValueError, match="prefix the engine reserves"):
        Graph().dim("hidden", **{axis: 1})


def test_a_refused_backward_solve_is_the_result_and_no_sweep_goes_on(monkeypatch):
    """Where the exact solve is refused (not derived), the evaluation is unsettled with the refusal after the counted
    sweeps (the first reaches the stream's leaf and resets the count); no sweep goes on to the cap the plain sweeps
    would reach at their seventh (master swept on to it, up to 200 sweeps)."""
    graph, scales = _block(0)
    ctx = solve._EvalContext(graph, Assumptions(), {})
    start = graph.tensors["stream"]
    cap = n(width=7)
    swept = []

    def sweep(graph, fwd, scales, target, repeated, stream_of, state, *args):
        swept.append(state)
        updated = (state.get("stream", ONE) + n(width=1)).min(cap)
        return dict.fromkeys(graph.tensors.values(), updated), {}, {}

    def refuse(*args):
        raise solve.Unsolved("test refusal")

    monkeypatch.setattr(solve, "_backward_sweep", sweep)
    monkeypatch.setattr(solve, "_least_fixed_point", refuse)
    whole, _ = solve._backward(graph, {}, scales, ctx)
    last = n(width=solve.SOLVE_AFTER + 1)
    assert len(swept) == solve.SOLVE_AFTER + 1 and whole[start] == last and last.strictly_below(cap)
    assert ctx.unsettled == [f"residual stream gradients are refused: no exact least fixed point: test refusal; "
                             f"last iterate: {{'stream': {last}}}"]
    assert ctx.stream_gradients is None
