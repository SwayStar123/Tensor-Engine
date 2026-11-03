"""`Derivation.crossovers`: where a dropped claim term outweighs the leading one below a width a base size sets, and how
the slope errors of the crossovers a row rests on combine."""
import math
from dataclasses import replace
from fractions import Fraction

import pytest

from tensor_engine import ADAM, SGD, Graph, Mono, derive_for, solve
from tensor_engine.claims import CLAIMS
from tensor_engine.claims.core import Claim
from tensor_engine.crossover import UNIT_CROSSOVER_CONSTANT, BaseCount, Contribution, Crossover, Crossovers
from tensor_engine.exponents import ONE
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


def test_every_claim_with_several_terms_declares_its_counts():
    """No default: a claim with several terms names its count arguments (possibly none), or is refused."""
    assert all(c.counts is not None for c in CLAIMS.values() if len(c.terms) > 1)
    with pytest.raises(ValueError, match="declares its counts"):
        Claim("two_terms", "a test", "x", ((("a", Fraction(1)),), (("b", Fraction(1)),)), "True")


def test_a_fixed_fan_out_head_under_adam_has_the_sign_law_and_propagation_split_crossovers():
    """The head's change: Adam's coherent term n^2/P_eff beats the CLT one n only past n* = (pi/2) P_eff (exact constant
    2/pi; P_eff <= the uses, so an upper bound), and W's coherent action on the change built through its transpose
    (fan_in - fan_out/2) beats the CLT one past n* = V/share^2 (constants 1, the share read at 1: a lower bound). W1's
    update has the sign law's, at its own fan-in. The head's change adds its own update to W1's change acting through
    it: the latter rests on W1's row, both on the head's rule's readings (not split by term)."""
    d = derive_for(head(), ADAM)
    uses = BaseCount("positions", "head's uses per step (batch x positions)", Mono(), 200, bound=True)
    fan_out = BaseCount("fan_out", "fan-out vocab", Mono(), 50)
    own = {(c.claim, c.tensor, c.quantity): c for c in d.crossovers.every()}
    assert set(own) == {("sign_update_coherence", "W1", "delta"), ("sign_update_coherence", "head", "delta"),
                        ("propagation_split", "head", "delta")}
    sign, split = own["sign_update_coherence", "head", "delta"], own["propagation_split", "head", "delta"]
    first = own["sign_update_coherence", "W1", "delta"]
    assert first.crossover == pytest.approx(math.pi / 2 * 200 / 32)
    assert first.base == (BaseCount("positions", "W1's uses per step (batch x positions)", Mono(), 200, bound=True),)
    assert (sign.axis, sign.leading, sign.dropped, sign.base) == ("width", 1, HALF, (uses,))
    assert sign.crossover == pytest.approx(math.pi / 2 * 200 / 64)
    assert sign.constant == pytest.approx(2 / math.pi) and sign.conservative and sign.stated == ()
    assert (split.axis, split.leading, split.dropped, split.base) == ("width", 1, HALF, (fan_out,))
    assert split.crossover == pytest.approx(50 / 64) and split.constant == 1.0 and split.unit == ("share",)
    assert not split.conservative and split.stated == (UNIT_CROSSOVER_CONSTANT,)
    assert UNIT_CROSSOVER_CONSTANT in d.stated
    # local slope 1 - w/2, w = 1 / (1 + (n/n*)): within 0.15 once n >= n* (0.5/0.15 - 1)
    assert sign.min_ratio(TOLERANCE) == pytest.approx(sign.crossover * 7 / 3)
    assert sign.min_ratio(0.5) == 0.0
    assert d.crossovers.rows["width"] == {
        ("delta", "W1"): (Contribution((first,), ()),),
        ("delta", "head"): (Contribution((sign, split), (("delta", "W1"),)), Contribution((sign, split), ()))}
    assert d.crossovers.along("width") == {("delta", "W1"): (first,), ("delta", "head"): (sign, split, first)}
    assert not d.crossovers.conservative(("delta", "head"), "width")


def test_a_dominated_contribution_passes_on_no_crossover():
    """W1's update lowered by n^-1: its change no longer co-leads the head's, so the head's row rests on the head's own
    readings only, while W1's row keeps its sign law."""
    g = head()
    d = derive_for(g, ADAM)
    lowered = Mono.of(width=-1)
    scales = {**d.scales, "W1": replace(d.scales["W1"], mu=d.scales["W1"].mu + lowered,
                                        grown=d.scales["W1"].grown + lowered)}
    e = solve.evaluate(g, scales, d.assumptions, d.factors)
    assert e.delta["head"].at({"width": 1}) > e.delta["W1"].at({"width": 1})
    rows = e.crossovers.rows["width"]
    assert {c.claim for c in e.crossovers.rests_on(("delta", "W1"), "width")} == {"sign_update_coherence"}
    assert [part.rests_on for part in rows["delta", "head"]] == [()]
    assert {c.tensor for c in e.crossovers.rests_on(("delta", "head"), "width")} == {"head"}


def _crossover(tensor, at, gap=HALF):
    return Crossover(tensor, "delta", "width", "claim", Fraction(1), 1 - gap, (), at, 2, 1.0, (), True)


def test_slope_errors_add_along_a_chain_and_parallel_contributions_take_the_largest():
    """b rests on a's row in series with its own c2, or on c3 alone: error(b) = max(c1 + c2, c3) at every ratio; the
    minimum ratio is the smallest where that is at most the tolerance."""
    c1, c2, c3 = _crossover("a", 1.0), _crossover("b", 2.0), _crossover("b", 6.0)
    errors = Crossovers({"width": {("delta", "a"): (Contribution((c1,), ()),),
                                   ("delta", "b"): (Contribution((c2,), (("delta", "a"),)),
                                                    Contribution((c3,), ()))}})
    for ratio in (0.0, 1.0, 5.0, 40.0):
        expected = max(c1.error(ratio) + c2.error(ratio), c3.error(ratio))
        assert errors.error(ratio, "width")[("delta", "b")] == pytest.approx(expected, rel=1e-12)
    low = errors.min_ratio(("delta", "b"), "width", TOLERANCE)
    b = ("delta", "b")
    assert errors.error(low, "width")[b] <= TOLERANCE < errors.error(low * (1 - 2e-6), "width")[b]
    assert low > max(c.min_ratio(TOLERANCE) for c in (c1, c2, c3))


@pytest.mark.parametrize("depth", [1, 3])
def test_a_stream_chain_is_followed_once_per_block_and_once_more(depth):
    """A member row resting on itself through a crossover c: after its base depth + 1 passes its error is that many c."""
    c = _crossover("w", 2.0)
    member = ("delta", "s")
    errors = Crossovers({"width": {member: (Contribution((c,), (member,)),)}}, {"s": (depth, (member,))})
    assert errors.error(1.0, "width")[member] == pytest.approx((depth + 1) * c.error(1.0), rel=1e-12)
    unknown = Crossovers({"width": {member: (Contribution((c,), (member,)),)}}, {"s": (None, (member,))})
    assert unknown.unknown(member, "width") == ("residual stream s's base depth is unknown",)
    assert unknown.min_ratio(member, "width", TOLERANCE) is None


def test_an_unknown_base_leaves_the_crossover_and_the_minimum_width_unknown():
    """A hand-built graph without traced use counts: the sign law's crossover is set by an unknown base."""
    g = head()
    g.base_uses.clear()
    d = derive_for(g, ADAM)
    (sign,) = [c for c in d.crossovers.rests_on(("delta", "head"), "width")
               if (c.claim, c.tensor) == ("sign_update_coherence", "head")]
    assert sign.base[0].base is None and sign.crossover is None and sign.min_ratio(TOLERANCE) is None
    assert str(sign) in d.crossovers.unknown(("delta", "head"), "width")
    assert d.crossovers.min_ratio(("delta", "head"), "width", TOLERANCE) is None


@pytest.mark.parametrize("optimizer, uses", [(SGD, 200), (ADAM, 1)])
def test_no_base_size_sets_dominance_no_crossover(optimizer, uses):
    """A growing fan-out (both propagation terms grow alike), and SGD's single aligned term or Adam over one position
    (P_eff = 1: no fixed count above 1): no crossover."""
    d = derive_for(head(uses=uses, width_out=True), optimizer)
    assert d.crossovers.every() == () and UNIT_CROSSOVER_CONSTANT not in d.stated


def test_a_copy_deviation_keeps_its_runs_readings_and_a_change_reading_it_rests_on_its_row():
    """The per-copy update's deviation run of a head (`copies`) reads the sign law: it is the deviation row's; a change
    rule reading a copy deviation logs it as a row it rests on."""
    d = derive_for(conformance_graph(), ADAM, init_independent_of=("depth",))
    assert {(c.claim, c.quantity) for c in d.crossovers.rests_on(("deviation@n", "W_head_pre"), "width")} >= {
        ("sign_update_coherence", "deviation@n")}
    g = d.graph
    op = next(op for op in g.ops if op.output.name == "res")
    ctx = solve._EvalContext(g, d.assumptions, d.evaluated_factors)
    ctx.deviations = {(op.inputs[0], "n"): ONE}
    with ctx.rule(op, "delta"):
        assert ctx.deviation(op.inputs[0], "n") == [ONE]
    assert ctx.deviation_reads == {("res", "delta"): {("deviation@n", op.inputs[0].name)}}


def test_crossovers_refuse_a_sweep_that_read_its_init_scales():
    """A sweep given the init scales runs no forward rule: its readings, so its crossovers, are not there."""
    g = head()
    d = derive_for(g, ADAM)
    ctx, fwd, change, _ = solve._sweep(g, d.scales, d.assumptions, d.evaluated_factors, forward=d.forward)
    with pytest.raises(RuntimeError, match="crossovers would be dropped"):
        solve._crossovers(g, ctx, d.scales, fwd, change)
