"""The propagation reading is derived, not chosen (todo P0.7.1): which part of a change to a layer's input was built
through that layer's own weight transpose, and what the engine does with its size.

`provenance.built_parts` / `derive_propagation` (the derivation), `Assumptions.propagation` (where it lives), the rule
(`rules.propagation_gain`, claims.PROPAGATION_SPLIT) and the solver's fixed point (`solve._derived_propagation`).
`tests/test_propagation_prereg.py` compares the derived reading with the engine's pre-registered predictions.
"""
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import pytest

from tensor_engine import ADAM, SGD, Assumptions, Mono, Propagation, derive_for, rules, solve
from tensor_engine.assumptions import INDEPENDENT_WEIGHTS, GradientScale
from tensor_engine.exponents import ONE
from tensor_engine import provenance
from tensor_engine.provenance import (built_parts, contractions, damp_propagation, derive_propagation,
                                      extrapolate_propagation)
from tensor_engine.rules import ParamScales
from tensor_engine.model_zoo import models as M
from tests.propagation_cases import derived_from

F = Fraction
W = Mono.of(width=1)
L = Mono.of(depth=1)


def full_built() -> Assumptions:
    """The operator-norm bound for every use: the reading the engine had by default before it was derived."""
    return Assumptions(propagation=Propagation())


def parts(d) -> dict:
    return {p.use: p for p in built_parts(d)}


# ----- readouts: the whole change is built (engine finding 7) ------------------------------------------------------

@pytest.mark.parametrize("opt", [SGD, ADAM])
def test_a_readout_is_the_losss_only_consumer_so_its_input_change_is_fully_built(opt):
    d = derive_for(M.mlp(2), opt)
    (p,) = built_parts(d)
    assert (p.use, p.change, p.share) == ("W_out", ONE, ONE)
    assert d.assumptions.propagation == Propagation()          # nothing to list: the default is the whole change built
    assert d.issues == []


@pytest.mark.parametrize("build", [lambda: M.mlp(2), lambda: M.deep_transformer(), lambda: M.deep_transformer(tied=True),
                                   lambda: M.deep_transformer(kv_groups=True), lambda: M.transformer()])
def test_the_derived_reading_is_the_operator_norm_bound_where_every_consumer_is_maximal(build):
    """Where the update can make every consumer of a tensor as large as any other (gauge freedom), each is the largest
    contributor, its share is 0 and the derivation is the old spectral one, exponent for exponent."""
    d, d0 = derive_for(build(), ADAM), derive_for(build(), ADAM, full_built())
    assert d.assumptions.propagation == Propagation()
    assert {n: (r.sigma, r.mu) for n, r in d.params.items()} == {n: (r.sigma, r.mu) for n, r in d0.params.items()}
    assert d.delta == d0.delta and d.forward == d0.forward


def test_contractions_are_the_uses_with_more_fan_in_than_fan_out():
    names = {op.output.name for op in contractions(M.deep_transformer(kv_groups=True))}
    assert names == {"W_k", "W_v", "unembed"}                 # fixed kv heads: fan_out does not grow
    assert {op.output.name for op in contractions(M.deep_transformer())} == {"unembed"}
    assert {op.output.name for op in contractions(M.mlp(3))} == {"W_out"}


# ----- a weak consumer: a vanishing share ----------------------------------------------------------------------------

def audited(side_sigma: Mono, assumptions: Assumptions = Assumptions(), side_mu: Mono = W * -1):
    """`two_heads` evaluated at hand-written scales (an audit, as of a paper's table): W_main at the maximal readout
    scale n^-1, W_side at ``side_sigma`` (and an update of size ``side_mu`` per entry)."""
    g = M.two_heads()
    one = Mono()
    s = {"W_in": ParamScales(one, one), "W_h": ParamScales(W * F(-1, 2), W * -1),
         "W_main": ParamScales(W * -1, W * -1), "W_side": ParamScales(side_sigma, side_mu)}
    return g, solve.evaluate(g, {n: ParamScales(v.sigma, v.mu, v.mu) for n, v in s.items()}, assumptions)


def test_a_consumer_much_weaker_than_the_other_builds_a_vanishing_part_of_the_change():
    """Both heads read h1; W_side's init is n^-1/2 smaller than W_main's, so the gradient it sends to h1 (and from there
    to every upstream update) is n^-1/2 smaller: only an n^-1/2 share of h1's change is built through W_side^T, while
    all of it is built through W_main^T."""
    _, d = audited(W * F(-3, 2))
    p = parts(d)
    assert p["W_main"].share == ONE
    assert p["W_side"].share == W * F(-1, 2)
    assert d.assumptions.propagation == Propagation((("W_side", W * F(-1, 2)),))
    # the coherent gain on the built part is then fi - fo/2 + share = 1/2, not the operator-norm bound's 1
    assert rules.propagation_gain(W, ONE, W * F(-1, 2)) == W * F(1, 2)
    assert rules.propagation_gain(W, ONE, ONE) == W


def test_a_share_that_does_not_settle_inside_the_cone_is_read_on_each_axis(monkeypatch):
    """A built change whose fixed point jumps inside the cone (`solve._sweep`) has no envelope: its share is read on each
    axis alone (exact there) and the product kept, named in `joint_optimality_unchecked`."""
    _, d = audited(W * F(-3, 2))
    real = provenance.built_parts

    def unsettled(derivation, structural=False):
        found = real(derivation, structural)
        return found if isinstance(derivation, provenance._Along) else [replace(p, settled=False) for p in found]

    monkeypatch.setattr(provenance, "built_parts", unsettled)
    assert derive_propagation(d) == Propagation((("W_side", W * F(-1, 2)),))
    assert [n for n in d.joint_optimality_unchecked if n.startswith("built share of W_side:")] == [
        "built share of W_side: its evaluation does not settle inside the cone; the per-axis share n^(-1/2) is kept, "
        "joint optimality is not checked"]


def test_a_use_read_per_axis_for_its_share_iteration_is_noted_as_having_no_joint_fixed_point():
    _, d = audited(W * F(-3, 2))
    assert derive_propagation(d, frozenset({"W_side"})) == Propagation((("W_side", W * F(-1, 2)),))
    assert [n for n in d.joint_optimality_unchecked if n.startswith("built share of W_side:")] == [
        "built share of W_side: its share iteration has no joint fixed point; the per-axis share n^(-1/2) is kept, "
        "joint optimality is not checked"]


def test_the_derived_share_changes_the_audited_change_only_for_the_weak_consumer():
    """With a small update on the weak head (n^-2 per entry, so its own update term is n^-1) the init part's action on
    the change decides its output's change: the operator-norm bound reads sigma + fi - fo/2 = -3/2 + 1 = -1/2, the
    derived share n^-1/2 lowers it by exactly that to -1. The strong head is unchanged."""
    _, derived = audited(W * F(-3, 2), side_mu=W * -2)
    _, bound = audited(W * F(-3, 2), full_built(), side_mu=W * -2)
    assert bound.delta["W_side"] == W * F(-1, 2) and derived.delta["W_side"] == W * -1
    assert derived.delta["W_main"] == bound.delta["W_main"] == ONE
    assert derived.issues == bound.issues == []


def test_a_stop_gradient_input_has_nothing_built_through_the_weight():
    """The side head reads a detached copy of h1: no gradient goes back through W_side^T, so no change of its input is
    built through it (the Z-dot term is empty): its action on the change is the CLT one, fi/2, not the coherent fi."""
    d = derive_for(M.two_heads(detach=True), ADAM)
    p = parts(d)
    assert p["W_main"].share == ONE
    assert p["W_side"].share is None and p["W_side"].change is not None
    r, r0 = d.params["W_side"], derive_for(M.two_heads(detach=True), ADAM, full_built()).params["W_side"]
    # the init the CLT reading allows: sigma + fi/2 <= 0 (n^-1/2) instead of the coherent sigma + fi <= 0 (n^-1)
    assert (r.sigma, r0.sigma) == (W * F(-1, 2), W * -1)
    assert d.issues == []


def test_a_change_built_through_another_weight_is_not_built_through_this_one():
    """`gated_router_stream`: the router R's gradient is a CLT sum over the width at init, so at the first step only an
    n^-1/2 share of the stream's change is built through R^T (measured CLT: `test_propagation_measured.py`). The
    fixed-size K's own update, renormalised, and the coherent gain of K's own share moved the stream by O(1) whatever
    R built; read as built through R (the old reading: share 1) it made R's whole input change built. K's input change
    is built through K^T by its block only (L^-1 of the stream's gradient), not by the readers after the stream."""
    d = derive_for(M.gated_router_stream(), ADAM)
    first = solve._derived_propagation(replace(d.assumptions, gradient_scale=GradientScale.INIT, propagation=None),
                                       lambda a: solve._evaluate(d.graph, d.scales, a, d.evaluated_factors))
    assert first.assumptions.propagation == Propagation((("K", L * -1), ("R", W * F(-1, 2))))
    assert d.assumptions.propagation == Propagation((("K", L * -1),))
    assert INDEPENDENT_WEIGHTS in d.stated and d.issues == []


def test_a_fixed_size_tensor_carries_no_built_part():
    assert provenance.fixed_size(M.gated_router_stream()) == {"K", "kv", "R", "w", "W_out"}


def test_a_given_propagation_is_used_as_is():
    g = M.mlp(2)
    d = derive_for(g, ADAM, Assumptions(propagation=Propagation(default=None)))     # nothing built anywhere
    assert d.assumptions.propagation == Propagation(default=None)
    assert d.params["W_out"].sigma == W * F(-1, 2)            # the old 'independent' reading (its logits grow: TP limit)
    assert d.params["W_out"].sigma != derive_for(g, ADAM).params["W_out"].sigma == W * -1
    a = rules.noise_assumptions(Assumptions(), rules.Channel.NOISE)
    assert a.propagation == Propagation(default=None) and a.propagation.share("anything") is None


def test_derivation_and_evaluation_agree_on_the_derived_reading():
    g = M.two_heads(detach=True)
    d = derive_for(g, SGD)
    e = solve.evaluate(g, d.scales, Assumptions(), d.evaluated_factors)
    assert e.assumptions.propagation == d.assumptions.propagation
    assert e.delta == d.delta and e.grad == d.grad


# ----- the fixed point -----------------------------------------------------------------------------------------------

def test_damped_move_between_shares():
    a = Propagation((("u", W * -1), ("v", None)))
    b = Propagation((("u", ONE), ("w", W * F(-1, 2))))
    half = damp_propagation(a, b, F(1, 2))
    assert half.share("u") == W * F(-1, 2) and half.share("v") == ONE and half.share("w") == W * F(-1, 4)
    assert damp_propagation(a, b, F(1)) == Propagation((("w", W * F(-1, 2)),))          # v: new says the default
    assert damp_propagation(a, a, F(1, 2)) == a


def _step(maps):
    """A fake solver step: the result carries the assumptions it was solved with."""
    calls = []

    def step(a):
        calls.append(a.propagation)
        return SimpleNamespace(assumptions=a, issues=[], settled=True, joint_optimality_unchecked=[])
    return step, calls


def test_an_oscillating_fixed_point_is_found_by_halving_the_step(monkeypatch):
    """The share a solution implies is a decreasing function of the share it was solved with (a larger share makes the
    coherent term bind harder, so the weak consumer's init smaller, so its gradient and share smaller): G(s) = -1/2 - s on
    [-1/2, 0], whose fixed point is -1/4. A plain iteration alternates between 0 and -1/2."""

    def implied(d, per_axis=frozenset(), structural=False):
        s = d.assumptions.propagation.share("u")
        return Propagation((("u", W * F(-1, 2) - s),)) if W * F(-1, 2) - s != ONE else Propagation()
    monkeypatch.setattr(solve, "derive_propagation", implied)
    step, calls = _step(None)
    result = solve._derived_propagation(Assumptions(), step)
    assert result.assumptions.propagation == Propagation((("u", W * F(-1, 4)),))
    assert result.issues == []
    assert calls[0] == Propagation() and len(calls) <= 5


def test_shares_that_never_settle_are_read_as_the_whole_change_built(monkeypatch):
    n = [0]

    def implied(d, per_axis=frozenset(), structural=False):
        n[0] += 1
        return Propagation((("u", W * F(-n[0], 7)),))           # never repeats
    monkeypatch.setattr(solve, "derive_propagation", implied)
    step, _ = _step(None)
    result = solve._derived_propagation(Assumptions(), step)
    assert result.assumptions.propagation == Propagation()
    assert any("did not settle" in i for i in result.issues)
    low = solve._derived_propagation(Assumptions(), step, structural=True)      # the low end's bound: nothing built
    assert low.assumptions.propagation == Propagation(default=None)
    assert any("did not settle" in i and "nothing built" in i for i in low.issues)


def test_shares_without_a_joint_fixed_point_are_read_on_each_axis(monkeypatch):
    """A use whose joint share iteration never settles is iterated again with its share read on each axis alone
    (`derive_propagation`'s per-axis reading), and that fixed point is kept; the other uses stay joint."""
    n, asked = [0], []

    def implied(d, per_axis=frozenset(), structural=False):
        asked.append(per_axis)
        if "u" in per_axis:
            return Propagation((("u", W * F(-1, 2)),))
        n[0] += 1
        return Propagation((("u", W * F(-n[0], 7)),))           # jointly: never repeats
    monkeypatch.setattr(solve, "derive_propagation", implied)
    step, _ = _step(None)
    result = solve._derived_propagation(Assumptions(), step)
    assert result.assumptions.propagation == Propagation((("u", W * F(-1, 2)),))
    assert result.issues == [] and asked[-1] == frozenset({"u"})


def test_a_jumping_share_map_is_left_as_soon_as_a_damped_iterate_maps_back(monkeypatch):
    """G(s) = -1/2 for s > -1/2 and 0 at s <= -1/2 (DeepSeek-V4's w_gate on the width = granularity ray) has no fixed
    point: the plain iteration cycles 0 -> -1/2 -> 0, the halved one maps back onto those states, and the per-axis retry
    starts after 3 evaluations instead of running out the iteration limit."""
    joint = []

    def implied(d, per_axis=frozenset(), structural=False):
        if "u" in per_axis:
            return Propagation((("u", W * F(-1, 4)),))
        joint.append(d.assumptions.propagation)
        s = d.assumptions.propagation.share("u")
        return Propagation((("u", W * F(-1, 2)),)) if s.get("width") > F(-1, 2) else Propagation()
    monkeypatch.setattr(solve, "derive_propagation", implied)
    step, _ = _step(None)
    result = solve._derived_propagation(Assumptions(), step)
    assert result.assumptions.propagation == Propagation((("u", W * F(-1, 4)),))
    assert len(joint) == 3


def test_the_retries_evaluate_each_state_once(monkeypatch):
    """A final step whose joint map jumps (DeepSeek-V4's derive) is iterated from the cheaper step's fixed point, again
    from the start, and then per axis: every state these revisit is evaluated once."""
    calls = []

    def solver(kind):
        def run(a):
            calls.append((kind, a.propagation))
            return SimpleNamespace(assumptions=a, issues=[], settled=True, kind=kind, joint_optimality_unchecked=[])
        return run

    def implied(d, per_axis=frozenset(), structural=False):
        if d.kind == "step":
            return Propagation((("u", W * F(-1, 2)),))
        if "u" in per_axis:
            return Propagation((("u", W * F(-1, 4)),))
        s = d.assumptions.propagation.share("u")
        return Propagation((("u", W * F(-1, 2)),)) if s.get("width") > F(-1, 2) else Propagation()
    monkeypatch.setattr(solve, "derive_propagation", implied)
    result = solve._derived_propagation(Assumptions(), solver("step"), final=solver("final"))
    assert result.assumptions.propagation == Propagation((("u", W * F(-1, 4)),))
    assert len(calls) == len(set(calls)) == 5


def test_a_retry_keeps_only_its_own_notes(monkeypatch):
    """`derive_propagation` notes on the derivation it reads; the joint pass and the per-axis retry read the same
    cached evaluation, so each must note on its own copy: the result carries the retry's note, not the joint pass's."""
    def step(a):
        return SimpleNamespace(assumptions=a, issues=[], settled=True, joint_optimality_unchecked=[])

    def implied(d, per_axis=frozenset(), structural=False):
        d.joint_optimality_unchecked.append("per-axis" if per_axis else "joint")
        if "u" in per_axis:
            return Propagation((("u", W * F(-1, 4)),))
        s = d.assumptions.propagation.share("u")
        return Propagation((("u", W * F(-1, 2)),)) if s.get("width") > F(-1, 2) else Propagation()
    monkeypatch.setattr(solve, "derive_propagation", implied)
    result = solve._derived_propagation(Assumptions(), step)
    assert result.assumptions.propagation == Propagation((("u", W * F(-1, 4)),))
    assert result.joint_optimality_unchecked == ["per-axis"]


def test_derive_propagation_lists_only_non_default_shares():
    d = derive_for(M.two_heads(detach=True), ADAM)
    assert derive_propagation(d) == Propagation((("W_side", None),))
    assert d.assumptions.propagation == derive_propagation(d)           # the derivation is its own fixed point


# ----- a weight used in both orientations (the opposite orientation is a built source) ------------------------------

@pytest.mark.parametrize("opt", [SGD, ADAM])
def test_the_forward_pass_through_the_opposite_orientation_builds_the_change_a_detached_input_has(opt):
    """W acts on a stop-gradient copy of W^T c (c moved by trained layers): no gradient reaches that input through a use
    of W in W's own orientation, but the input IS W^T applied to a change, so W acts on it coherently (W W^T c). The
    gradient-only derivation read it as independent (share None): the forward pass of the other orientation is a source."""
    p = parts(derive_for(M.tied_roundtrip(), opt))
    assert p["Wf"].change is not None and p["Wf"].share == ONE
    # the control: the same graph with the transposed use its own weight: nothing is built through W^T
    assert parts(derive_for(M.tied_roundtrip(tied=False), opt))["Wf"].share is None


def test_without_the_opposite_orientation_source_the_roundtrip_reads_as_independent(monkeypatch):
    monkeypatch.setattr(provenance, "_built_through_opposite_uses", lambda *args: (None, True))
    assert parts(derive_for(M.tied_roundtrip(), ADAM))["Wf"].share is None


def test_a_tied_head_has_no_opposite_source_because_the_embedding_lookup_has_no_input_change():
    """The tied head's other orientation is the embedding lookup, whose input is a one-hot token: nothing moves there, so
    the forward source is empty and the tied head's share is the untied head's: the whole change."""
    tied, untied = (parts(derive_for(M.deep_transformer(tied=t), ADAM)) for t in (True, False))
    assert tied["unembed"].share == untied["unembed"].share == ONE


# ----- the fixed point does not depend on where the iteration starts ----------------------------------------------

STARTS = {"whole": Propagation(), "nothing": Propagation(default=None),
          "weak": Propagation(default=W * F(-1, 4)), "mixed": Propagation((("W_side", W * F(-1, 2)),), None)}


@pytest.mark.parametrize("build", [M.two_heads, lambda: M.two_heads(detach=True), M.tied_roundtrip,
                                   lambda: M.mlp(2), lambda: M.deep_transformer(tied=True)])
@pytest.mark.parametrize("opt", [SGD, ADAM])
def test_every_start_reaches_the_same_fixed_point(build, opt):
    """The shares and the parameterization are mutually dependent (`solve._derived_propagation`); starting from the whole
    change built, from nothing built, from a weak share and from a mixed one gives the same shares and the same
    parameterization, with no 'did not settle' issue (a few graphs here; every pre-registered model, five starts: the
    draft)."""
    results = []
    for start in STARTS.values():
        d = derived_from(build(), opt, start)
        results.append((str(d.assumptions.propagation), {n: (r.sigma, r.mu) for n, r in d.params.items()}, d.issues))
    assert all(r == results[0] for r in results), results
    assert results[0][2] == []


def test_extrapolation_lands_on_the_limit_of_a_halving_sequence_exactly():
    """Under the halving step the shares converge geometrically (ratio 1/2); Aitken's extrapolation of three iterates is
    their exact limit, per use and axis, so the iteration ends after a few derivations (with halving alone it would
    approach 0 only as 2^-k and fall back to 'did not settle')."""
    seq = [Propagation((("a", W * F(-1)), ("b", W * F(-1, 2) + Mono.of(depth=-1)))),
           Propagation((("a", W * F(-1, 2)), ("b", W * F(-1, 4) + Mono.of(depth=F(-1, 2))))),
           Propagation((("a", W * F(-1, 4)), ("b", W * F(-1, 8) + Mono.of(depth=F(-1, 4)))))]
    assert extrapolate_propagation(seq) == Propagation()          # both shares reach 0 (the default: whole change built)
    assert extrapolate_propagation([seq[2], seq[2], seq[2]]) is None      # nothing moves


def test_the_two_consumer_fixed_point_equations_have_one_solution():
    """The mechanism, in the class where consumers couple only through the total gradient T of their common input:
    a consumer's strength x (the exponent of what it sends back) obeys x = min(A, B + T - x) (its init is the largest the
    stability bound allows, c - share, with share = x - T), whose unique solution is x = min(A, (B + T) / 2); and
    T = max(K, max_u x_u(T)) is a contraction of the real line (slope <= 1/2), so T, hence every share, is unique. Checked
    on random instances against a brute-force scan of the fixed-point equations."""
    import random
    rng = random.Random(0)
    for _ in range(200):
        K = F(rng.randint(-8, 0), 4)
        consumers = [(F(rng.randint(-8, 0), 4), F(rng.randint(-8, 0), 4)) for _ in range(rng.randint(1, 4))]

        def x(T, A, B):
            return min(A, (B + T) / 2)

        def f(T):
            return max([K] + [x(T, A, B) for A, B in consumers])
        T = F(-100)
        for _ in range(80):
            T = f(T)
        assert abs(f(T) - T) < F(1, 10 ** 9)
        for T2 in (F(rng.randint(-40, 4), 4) for _ in range(5)):        # slope <= 1/2: |f(T) - f(T2)| <= |T - T2| / 2
            assert abs(f(T) - f(T2)) <= abs(T - T2) / 2
        # the equations themselves: every x_u = min(A, B + T - x_u) at the solution, and T = max(K, x_u)
        for A, B in consumers:
            xu = x(T, A, B)
            assert abs(xu - min(A, B + T - xu)) < F(1, 10 ** 6) or xu == A
