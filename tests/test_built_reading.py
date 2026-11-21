"""How a part of a change passes a route's re-selection and a saturated norm (`provenance.built_reading`): the executed
ops' responses (shipped `torch_ops.route` / `torch_ops.norm`, CPU, seconds), and the reading's choice of held
selections."""
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, Assumptions, Mono, derive_for
from tensor_engine import torch_ops
from tensor_engine.exponents import ONE
from tensor_engine.primitives.route import moe_block
from tensor_engine.provenance import built_reading, contractions, selection_steps_alike, upstream_sources
from tensor_engine.rules import operands
from tensor_engine.solve import NO_CHANGE, resolve_assumptions

SHARES = (1 / 16, 1 / 8, 1 / 4, 1 / 2)


def _slope(xs, ys) -> float:
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


def _routed_parts(experts: int, k: int, step: float, share: float, trials: int = 4000, seed: int = 0, per=False):
    """(held score term, flip) means along a built direction q (coordinate 0 of the values), the router's logit step
    of RMS ``step`` with a part of relative size ``share`` correlated with the values' q-projections, sigmoid scores
    renormalised over the top k (Kimi K3's route); ``per``: the flip's projection per trial instead."""
    gen = torch.Generator().manual_seed(seed)
    logits = torch.randn(trials, experts, generator=gen, dtype=torch.float64)
    q = torch.randn(trials, experts, generator=gen, dtype=torch.float64)            # <v_e, q>
    values = torch.cat([q[..., None], torch.randn(trials, experts, 3, generator=gen, dtype=torch.float64)], -1)
    noise = torch.randn(trials, experts, generator=gen, dtype=torch.float64)
    moved = logits + step * (share * q + (1 - share ** 2) ** 0.5 * noise)
    before, after = torch.sigmoid(logits), torch.sigmoid(moved)
    held = logits.topk(k, dim=-1).indices
    stay = torch_ops.route(after, values, k, index=held)
    h = stay - torch_ops.route(before, values, k, index=held)
    j = torch_ops.route(after, values, k) - stay
    return j[..., 0] if per else (h[..., 0].mean().item(), j[..., 0].mean().item())


def test_a_flips_mean_along_a_built_direction_is_linear_in_the_built_share_of_its_step():
    """Its RMS is the root of the swapped fraction, but its mean along a built direction is linear in the built share:
    the swapped members are biased toward it (gpt-6.2 astra / sol); without a built part (the null, at each step, as
    many members swap) there is no signal. Independent draws per condition."""
    for step in (0.05, 0.4):
        held, flip = zip(*(_routed_parts(64, 16, step, share, seed=i) for i, share in enumerate(SHARES)))
        assert abs(_slope(SHARES, flip) - 1) < 0.15
        assert abs(_slope(SHARES, held) - 1) < 0.1
        null = _routed_parts(64, 16, step, 0.0, seed=99, per=True)
        se = null.std().item() / len(null) ** 0.5
        assert abs(null.mean().item()) < 3 * se < flip[2] / 2     # the null calibrated, the signal at share 1/4


def test_a_flips_mean_is_bounded_by_the_held_score_term_below_the_margin_and_along_granularity():
    """At the Gaussian margin law (beta 1) the flip's mean over the held score term's, (r / sigma)^(beta - 1), does not
    grow as the step shrinks below the margin, nor with the members' count at a fixed selected fraction (it falls
    toward its limit there): the built evaluation's held reading drops no order of it."""
    steps = (0.025, 0.05, 0.1, 0.2)
    ratios = [flip / held for held, flip in (_routed_parts(64, 16, r, 0.25, seed=i) for i, r in enumerate(steps))]
    assert -_slope(steps, ratios) < 0.1
    counts = (4, 8, 16)
    along = [flip / held for held, flip in (_routed_parts(4 * g, g, 0.2, 0.25, trials=3000, seed=g) for g in counts)]
    assert _slope(counts, along) < 0.1


def test_a_saturated_norm_passes_a_part_at_its_ratio_to_the_whole():
    """Where the whole step outgrows the input (the norm's change saturates), the response to a part is the part's
    ratio to the whole times the whole's (linear in the part), not the saturated bound a re-run on the part reads: the
    reading a built evaluation still lacks (docs/todo.md, built shares in deep MoE streams)."""
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(400, 256, generator=gen, dtype=torch.float64)
    noise = torch.randn(400, 256, generator=gen, dtype=torch.float64)
    rms = lambda t: t.pow(2).mean(-1).sqrt().mean().item()     # noqa: E731
    for size, rerun_slope in ((0.01, 1), (1024.0, 0)):
        built, rerun = [], []
        for share in SHARES:
            part = torch.zeros_like(x)
            part[:, 0] = size * share * 256 ** 0.5
            moved = x + size * (1 - share ** 2) ** 0.5 * noise + part
            built.append(rms(torch_ops.norm(moved, (-1,)) - torch_ops.norm(moved - part, (-1,))))
            rerun.append(rms(torch_ops.norm(x + part, (-1,)) - torch_ops.norm(x, (-1,))))    # the part alone
        whole = rms(torch_ops.norm(x + size * noise, (-1,)) - torch_ops.norm(x, (-1,)))
        assert abs(_slope(SHARES, built) - 1) < 0.05
        assert all(0.5 < b / (share * whole) < 1.5 for b, share in zip(built, SHARES))
        assert abs(_slope(SHARES, rerun) - rerun_slope) < 0.05


def _sweep_of(graph, scores: tuple[Mono, Mono], ranking: tuple[Mono, Mono]):
    """Forward scales and changes for ``graph``: every route's scores and ranking tensor at the given (forward scale,
    step); everything else at O(1), unchanged."""
    fwd = {t: ONE for t in graph.tensors.values()}
    change = {t: NO_CHANGE for t in graph.tensors.values()}
    channel = next(iter(NO_CHANGE))
    for op in graph.ops:
        if op.kind == "route":
            for t, (x, dx) in ((op.inputs[0], scores), (operands(op)[2], ranking)):
                fwd[t], change[t] = x, {**NO_CHANGE, channel: dx}
    return fwd, change


N = lambda p: Mono.of(width=Fraction(p))      # noqa: E731


@pytest.mark.parametrize("beta, held", [(Fraction(1), True), (Fraction(1, 2), True), (Fraction(1, 4), False)])
def test_the_built_reading_holds_the_selections_only_where_the_flips_are_dominated(beta, held):
    """Scores at O(1) stepping n^-1/2 (s - r = 1/2), the ranking at O(1) stepping n^-1: the flip's mean over the held
    term's is n^(1/2 - beta), bounded for beta >= 1/2 only (read the other way round, n^(1 - beta / 2): not at
    beta 1)."""
    graph = moe_block()
    a = resolve_assumptions(graph, Assumptions(route_margin_exponent=beta))
    fwd, change = _sweep_of(graph, (ONE, N(-1 / 2)), (ONE, N(-1)))
    assert built_reading(graph, a, fwd, change, contractions(graph, a)).held_selection is held


def test_the_built_reading_holds_the_selections_at_a_step_past_the_margin():
    """r > sigma: the flip's mean over the held term's is sigma / r, bounded whatever beta."""
    graph = moe_block()
    a = resolve_assumptions(graph, Assumptions(route_margin_exponent=Fraction(1, 4)))
    fwd, change = _sweep_of(graph, (ONE, N(1 / 2)), (ONE, N(1 / 2)))
    assert built_reading(graph, a, fwd, change, contractions(graph, a)).held_selection


def test_a_ranking_step_without_a_score_step_keeps_the_flips():
    """No held score term then dominates the flips."""
    graph = moe_block()
    a = resolve_assumptions(graph, Assumptions())
    fwd, change = _sweep_of(graph, (ONE, None), (ONE, N(-1 / 2)))
    assert not built_reading(graph, a, fwd, change, contractions(graph, a)).held_selection


def test_a_selection_is_held_only_where_its_steps_updates_are_scaled_alike():
    """`provenance.selection_steps_alike`: the held reading's premise per part. moe_block's router scores and ranking
    are reached by the trained parameters upstream of them: held only where the part scales those updates alike; a
    parameter not upstream does not enter, and one of them with no built part (a common shift cut from the use's
    gradient decides no swap while it dominates the step) refuses the hold."""
    d = derive_for(moe_block(), ADAM)
    (route,) = [op for op in d.graph.ops if op.kind == "route"]
    upstream = {s for s in upstream_sources(d.graph, route.inputs[0])
                if isinstance(s, str) and d.scales[s].mu is not None}
    others = {name for name, s in d.scales.items() if s.mu is not None} - upstream
    assert upstream and others
    alike = dict.fromkeys(upstream, N(-1))
    assert selection_steps_alike(d.graph, d.scales, {**alike, **dict.fromkeys(others, None)})
    for name in upstream:
        assert not selection_steps_alike(d.graph, d.scales, {**alike, name: None})
        assert not selection_steps_alike(d.graph, d.scales, {**alike, name: N(-1 / 2)})


@pytest.mark.parametrize("alike", [True, False])
def test_each_parts_sweep_reads_the_hold_only_where_its_steps_are_alike(alike, monkeypatch):
    """The gate reaches the built sweeps: with the reading held (`built_reading` forced) every part's sweep reads the
    selection held exactly where `selection_steps_alike` allows it."""
    from tensor_engine import provenance, solve
    d = derive_for(moe_block(), ADAM)
    monkeypatch.setattr(provenance, "built_reading", lambda graph, a, *_: replace(a, held_selection=True))
    monkeypatch.setattr(provenance, "selection_steps_alike", lambda *_: alike)
    sweep, held = solve._sweep, []

    def spy(graph, scales, a, *args, **kwargs):
        held.append(a.held_selection)
        return sweep(graph, scales, a, *args, **kwargs)

    monkeypatch.setattr(solve, "_sweep", spy)
    provenance.built_parts(d)
    assert len(held) > 1 and set(held[1:]) == {alike}      # the first: the whole evaluation's own sweep
