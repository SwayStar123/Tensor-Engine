"""The propagation reading is derived, not chosen (todo P0.7.1): which part of a change to a layer's input was built
through that layer's own weight transpose, and what the engine does with its size.

`provenance.built_parts` / `derive_propagation` (the derivation), `Assumptions.propagation` (where it lives), the rule
(`rules.propagation_gain`, claims.PROPAGATION_SPLIT) and the solver's fixed point (`solve._derived_propagation`).
`tests/test_propagation_prereg.py` compares the derived reading with the engine's pre-registered predictions.
"""
from fractions import Fraction
from types import SimpleNamespace

import pytest

from tensor_engine import ADAM, SGD, Assumptions, Mono, Propagation, derive_for, rules, solve
from tensor_engine.exponents import ONE
from tensor_engine.provenance import built_parts, contractions, damp_propagation, derive_propagation
from tensor_engine.rules import ParamScales
from tests import models as M

F = Fraction
W = Mono.of(width=1)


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
        return SimpleNamespace(assumptions=a, issues=[])
    return step, calls


def test_an_oscillating_fixed_point_is_found_by_halving_the_step(monkeypatch):
    """The share a solution implies is a decreasing function of the share it was solved with (a larger share makes the
    coherent term bind harder, so the weak consumer's init smaller, so its gradient and share smaller): G(s) = -1/2 - s on
    [-1/2, 0], whose fixed point is -1/4. A plain iteration alternates between 0 and -1/2."""
    from tensor_engine import provenance

    def implied(d):
        s = d.assumptions.propagation.share("u")
        return Propagation((("u", W * F(-1, 2) - s),)) if W * F(-1, 2) - s != ONE else Propagation()
    monkeypatch.setattr(provenance, "derive_propagation", implied)
    step, calls = _step(None)
    result = solve._derived_propagation(Assumptions(), step)
    assert result.assumptions.propagation == Propagation((("u", W * F(-1, 4)),))
    assert result.issues == []
    assert calls[0] == Propagation() and len(calls) <= 5


def test_shares_that_never_settle_are_read_as_the_whole_change_built(monkeypatch):
    from tensor_engine import provenance
    n = [0]

    def implied(d):
        n[0] += 1
        return Propagation((("u", W * F(-n[0], 7)),))           # never repeats
    monkeypatch.setattr(provenance, "derive_propagation", implied)
    step, _ = _step(None)
    result = solve._derived_propagation(Assumptions(), step)
    assert result.assumptions.propagation == Propagation()
    assert any("did not settle" in i for i in result.issues)


def test_derive_propagation_lists_only_non_default_shares():
    d = derive_for(M.two_heads(detach=True), ADAM)
    assert derive_propagation(d) == Propagation((("W_side", None),))
    assert d.assumptions.propagation == derive_propagation(d)           # the derivation is its own fixed point
