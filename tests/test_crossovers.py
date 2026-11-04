"""`Derivation.crossovers`: where a dropped claim term outweighs the leading one below a width a base size sets (per op),
and the crossovers each forward and change row rests on (the closure behind `Derivation.unsound`)."""
import math
from dataclasses import replace
from fractions import Fraction

import pytest

from tensor_engine import ADAM, SGD, Graph, Mono, derive_for, solve
from tensor_engine.claims import CLAIMS, SIGN_UPDATE_COHERENCE
from tensor_engine.claims.core import TERMS_KINDS, Claim
from tensor_engine.claims.trained_rules import CANONICAL_BUILT_PART
from tensor_engine.crossover import UNIT_CROSSOVER_CONSTANT, BaseCount, crossovers
from tensor_engine.primitives.hyper_residual import conformance_graph

HALF = Fraction(1, 2)
TOLERANCE = 0.15


def head(vocab_size=50, uses=200, width_out=False):
    """features (width, base 32) -> W1 -> d (width, base 64) -> head -> vocab (fixed, base ``vocab_size``; or growing),
    every use summing over ``uses`` positions per step at the base build."""
    g = Graph()
    features = g.dim("features", width=1, base_size=32)
    d = g.dim("d", width=1, base_size=64)
    vocab = g.dim("vocab", width=1, base_size=vocab_size) if width_out else g.dim("vocab", base_size=vocab_size)
    h = g.linear(g.input("x", features, encoding="dense"), d, "W1", base_uses=uses)
    g.loss(g.linear(h, vocab, "head", base_uses=uses))
    return g


def test_every_claim_with_several_terms_declares_its_counts_and_kind():
    """No default: a claim with several terms names its count arguments (possibly none) and how its terms combine."""
    assert all(c.counts is not None and c.terms_kind in TERMS_KINDS for c in CLAIMS.values() if len(c.terms) > 1)
    terms = ((("a", Fraction(1)),), (("b", Fraction(1)),))
    with pytest.raises(ValueError, match="declares its counts"):
        Claim("two_terms", "a test", "x", terms, "True", terms_kind="identity")
    with pytest.raises(ValueError, match="declares its terms_kind"):
        Claim("two_terms", "a test", "x", terms, "True", counts=())
    with pytest.raises(ValueError, match="declares its terms_kind"):
        Claim("two_terms", "a test", "x", terms, "True", counts=(), terms_kind="sum")


def test_a_fixed_fan_out_head_under_adam_has_the_sign_law_and_propagation_split_crossovers():
    """The head's change: Adam's coherent term n^2/P_eff beats the CLT one n only past n* = (pi/2) P_eff / n_base
    (exact constant 2/pi; P_eff <= the uses, so an upper bound), and W's coherent action on the change built through its
    transpose (fan_in - fan_out/2) beats the CLT one past n* = V / n_base (constants 1, the share read at 1: not an upper
    bound). W1's update has the sign law's, at its own fan-in. The head's change reads W1's change, so rests on its
    crossovers too; no init scale rests on any."""
    d = derive_for(head(), ADAM)
    by = {(c.claim, c.tensor): c for found in d.crossovers.values() for c in found}
    assert set(by) == {("sign_update_coherence", "W1"), ("sign_update_coherence", "head"),
                       ("propagation_split", "head")}
    first, sign = by["sign_update_coherence", "W1"], by["sign_update_coherence", "head"]
    split = by["propagation_split", "head"]
    for c, fan_in in ((first, 32), (sign, 64)):
        assert (c.quantity, c.axis, c.kind, c.leading, c.dropped) == ("delta", "width", "identity", 1, HALF)
        assert c.base == (BaseCount("positions", f"{c.tensor}'s uses per step (batch x positions)", Mono(), 200,
                                    bound=True),)
        assert c.crossover == pytest.approx(math.pi / 2 * 200 / fan_in)
        assert c.constant == pytest.approx(2 / math.pi) and c.conservative and c.stated == ()
    assert (split.quantity, split.leading, split.dropped, split.kind) == ("delta", 1, HALF, "identity")
    assert split.base == (BaseCount("fan_out", "fan-out vocab", Mono(), 50),)
    assert split.crossover == pytest.approx(50 / 64) and split.constant == 1.0 and split.unit == ("share",)
    assert not split.conservative and split.under == (CANONICAL_BUILT_PART,)
    assert split.stated == (CANONICAL_BUILT_PART, UNIT_CROSSOVER_CONSTANT)
    assert {CANONICAL_BUILT_PART, UNIT_CROSSOVER_CONSTANT} <= set(d.stated)
    assert CANONICAL_BUILT_PART.name in str(split)
    # local slope 1 - w/2, w = 1 / (1 + (n/n*)): within 0.15 once n >= n* (0.5/0.15 - 1)
    assert sign.min_ratio(TOLERANCE) == pytest.approx(sign.crossover * 7 / 3)
    assert sign.min_ratio(0.5) == 0.0
    assert {key: set(found) for key, found in d.crossovers.items()} == {
        ("delta", "W1"): {first}, ("delta", "head"): {sign, split, first}}
    assert d.crossovers_along("width") == d.crossovers and d.crossovers_along("depth") == {}


def test_the_closure_over_includes_a_dominated_input():
    """W1's update lowered by n^-1 no longer leads the head's change, whose row still rests on W1's sign law: the
    closure follows what each rule reads, not which term leads."""
    g = head()
    d = derive_for(g, ADAM)
    lowered = Mono.of(width=-1)
    scales = {**d.scales, "W1": replace(d.scales["W1"], mu=d.scales["W1"].mu + lowered,
                                        grown=d.scales["W1"].grown + lowered)}
    e = solve.evaluate(g, scales, d.assumptions, d.factors)
    assert e.delta["head"].at({"width": 1}) > e.delta["W1"].at({"width": 1})
    assert e.crossovers["delta", "W1"] and set(e.crossovers["delta", "W1"]) <= set(e.crossovers["delta", "head"])


@pytest.mark.parametrize("kind", [k for k in TERMS_KINDS if k != "identity"])
def test_a_claim_not_an_identity_gives_crossovers_that_are_not_upper_bounds(kind):
    """The sign law's readings at n = N, P_eff <= 200 uses: the same crossover read from a claim whose terms are a
    bound, alternatives or a lower bound is not conservative and carries its kind."""
    reads = [(SIGN_UPDATE_COHERENCE, (("fan_in", Mono.of(width=1)), ("positions", Mono())))]
    counts = (BaseCount("positions", "uses", Mono(), 200, bound=True),)
    (identity,) = crossovers("W", "delta", reads, counts)
    (other,) = crossovers("W", "delta", [(replace(SIGN_UPDATE_COHERENCE, terms_kind=kind), reads[0][1])], counts)
    assert identity.conservative and identity.kind == "identity"
    assert other == replace(identity, kind=kind, conservative=False)
    assert f"its terms are {kind}" in str(other)


def test_an_unknown_base_leaves_the_crossover_unknown():
    """A hand-built graph without traced use counts: the sign law's crossover is set by an unknown base."""
    g = head()
    g.base_uses.clear()
    d = derive_for(g, ADAM)
    (sign,) = [c for c in d.crossovers["delta", "head"] if (c.claim, c.tensor) == ("sign_update_coherence", "head")]
    assert sign.base[0].base is None and sign.crossover is None and sign.min_ratio(TOLERANCE) is None


@pytest.mark.parametrize("optimizer, uses", [(SGD, 200), (ADAM, 1)])
def test_no_base_size_sets_dominance_no_crossover(optimizer, uses):
    """A growing fan-out (both propagation terms grow alike), and SGD's single aligned term or Adam over one position
    (P_eff = 1: no fixed count above 1): no crossover."""
    d = derive_for(head(uses=uses, width_out=True), optimizer)
    assert d.crossovers == {} and UNIT_CROSSOVER_CONSTANT not in d.stated


def test_a_copy_deviation_runs_readings_count_as_its_change_rules():
    """The per-copy update's deviation run of a head (`copies`) reads the sign law: its crossovers are its op's change
    row's (kept under the deviation's quantity), and every change reading that row's rests on them."""
    d = derive_for(conformance_graph(), ADAM, init_independent_of=("depth",))
    deviation = {c for c in d.crossovers["delta", "W_head_pre"] if c.quantity == "deviation@n"}
    assert ("sign_update_coherence", "W_head_pre") in {(c.claim, c.tensor) for c in deviation}
    assert deviation <= set(d.crossovers["delta", "head"])
    assert {quantity for quantity, _ in d.crossovers} <= {"forward", "delta"}


def test_crossovers_refuse_a_sweep_that_read_its_init_scales():
    """A sweep given the init scales runs no forward rule: its readings, so its crossovers, are not there."""
    g = head()
    d = derive_for(g, ADAM)
    ctx, _, _, _ = solve._sweep(g, d.scales, d.assumptions, d.evaluated_factors, forward=d.forward)
    with pytest.raises(RuntimeError, match="crossovers would be dropped"):
        solve._crossovers(g, ctx, d.assumptions)


def test_a_claim_states_the_assumption_its_identity_holds_under():
    """Only an identity can hold under an assumption; every crossover of such a claim carries it."""
    terms = ((("a", Fraction(1)),), (("b", Fraction(1)),))
    with pytest.raises(ValueError, match="identity_under needs terms_kind 'identity'"):
        Claim("two_terms", "a test", "x", terms, "True", counts=(), terms_kind="bound",
              identity_under=CANONICAL_BUILT_PART)
    under = [c.name for c in CLAIMS.values() if c.identity_under is not None]
    assert under == ["propagation_split", "route_weights_split"]
