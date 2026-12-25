"""`Derivation.crossovers`: where a dropped claim term outweighs the leading one below a width a base size sets (per op),
and the crossovers each forward and change row rests on (the closure behind `Derivation.unsound`); which rows each one
moves and how (`Derivation.crossover_reach`)."""
import math
from dataclasses import replace
from fractions import Fraction

import mpmath as mp
import numpy as np
import pytest

from tensor_engine import crossover as crossover_module
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine import ADAM, SGD, Graph, Mono, copies, derive_for, provenance, solve
from tensor_engine.claims import CLAIMS, SIGN_UPDATE_COHERENCE
from tensor_engine.claims.routing import ROUTED_EFFECTIVE_POSITIONS
from tensor_engine.claims.core import TERMS_BOUNDS, TERMS_KINDS, Claim
from tensor_engine.claims.trained_rules import CANONICAL_BUILT_PART
from tensor_engine.crossover import (CROSSOVER_PROBE, CYCLE_RATE, DIAGNOSTIC_CROSSOVER_CONSTANT, LOWERS, MIXED, PROBE,
                                     RAISES, BaseCount, Crossover, Reach, coverage_max_ratio, crossovers, reach)
from tensor_engine.errors import DerivationError
from tensor_engine.primitives.route import moe_block
from tensor_engine.rules import Assumptions
from tensor_engine.primitives.hyper_residual import conformance_graph
from tests.cached import copied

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
    g.loss(g.linear(h, vocab, "head", base_uses=uses), CROSS_ENTROPY)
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
    assert split.stated == (CANONICAL_BUILT_PART,) and split.conventions == (DIAGNOSTIC_CROSSOVER_CONSTANT,)
    assert CANONICAL_BUILT_PART in d.stated and DIAGNOSTIC_CROSSOVER_CONSTANT not in d.stated
    assert DIAGNOSTIC_CROSSOVER_CONSTANT in d.conventions
    assert CANONICAL_BUILT_PART.name in str(split)
    # local slope 1 - w/2, w = 1 / (1 + (n/n*)): within 0.15 once n >= n* (0.5/0.15 - 1)
    assert sign.min_ratio(TOLERANCE) == pytest.approx(sign.crossover * 7 / 3)
    assert sign.min_ratio(0.5) == 0.0
    assert {key: set(found) for key, found in d.crossovers.items()} == {
        ("delta", "W1"): {first}, ("delta", "head"): {sign, split, first}}
    assert d.crossovers_along("width", step=1) == d.crossovers and d.crossovers_along("depth", step=1) == {}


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
    claim = replace(SIGN_UPDATE_COHERENCE, terms_kind=kind, bounds=TERMS_BOUNDS.get(kind))
    (other,) = crossovers("W", "delta", [(claim, reads[0][1])], counts)
    assert identity.conservative and identity.kind == "identity"
    assert other == replace(identity, kind=kind, conservative=False)
    assert f"its terms are {kind}" in str(other)


def test_the_routed_positions_crossover_reads_the_constants_its_lean_identity_fixes():
    """P_eff is the harmonic count 1 / E[1 / M] = (n + 1) q / (1 - (1 - q)^(n + 1)), not E M: the Lean identity states
    that binomial sum and max(1, (n + 1) q) <= P_eff <= 1 + n q, the terms' constants (1, 1) generated into both ends
    (another value changes the statement). Along experts at P <= 64 uses, k = 2 of N = 8 members, the dropped term
    P k / N falls to 1 at 16x the base experts; P over-reads n, so an upper bound, with no unit constant stated."""
    lean = ROUTED_EFFECTIVE_POSITIONS.lean()
    assert "= (1 - (1 - q) ^ (n + 1)) / (((n : ℝ) + 1) * q)" in lean
    assert "≤ (1 : ℝ) * 1 + (1 : ℝ) * (n * q)" in lean and "max ((1 : ℝ) * 1) ((1 : ℝ) *" in lean
    two = replace(ROUTED_EFFECTIVE_POSITIONS, term_constants=(Fraction(2), Fraction(1)))
    assert "≤ (2 : ℝ) * 1 + (1 : ℝ) * (n * q)" in two.lean()
    with pytest.raises(KeyError, match=r"\{t0\}"):
        replace(ROUTED_EFFECTIVE_POSITIONS, term_constants=None).lean()
    experts = Mono.of(experts=1)
    reads = [(ROUTED_EFFECTIVE_POSITIONS, (("positions", Mono()), ("top", Mono()), ("members", experts)))]
    counts = (BaseCount("positions", "uses", Mono(), 64, bound=True), BaseCount("top", "selected", Mono(), 2),
              BaseCount("members", "members", experts, 8))
    (c,) = crossovers("W", "delta", reads, counts)
    assert (c.leading, c.dropped, c.constant, c.unit) == (0, -1, 1.0, ())
    assert c.crossover == pytest.approx(16) and c.conservative and c.stated == ()


@pytest.mark.parametrize("fan_in", [32, 128])
def test_a_routed_sign_gain_turns_coherent_where_p_k_over_n_falls_to_two_over_pi_n(fan_in):
    """The sign law read at P_eff's dropped term P k / N (`crossover.composed`): along experts, at P = 64 uses, k = 2
    of N = 8 and fan-in n, its coherent term (2/pi) n^2 N / (P k) overtakes n at N = (pi/2) P k / n, a ratio
    (pi/2) 16 / n to the base, and leads (exponent 1/2 over 0) only below P_eff's own crossover at 16x, whose counts it
    lists, named as the composition (not the sign claim's own reading). A width axis on which P_eff has no crossover
    adds none."""
    experts = Mono.of(experts=1)
    effective = {"positions": Mono(), "top": Mono(), "members": experts}
    counts = (BaseCount("fan_in", "fan-in", Mono.of(width=1), fan_in),
              BaseCount("positions", "uses", Mono(), 64, bound=True), BaseCount("top", "selected", Mono(), 2),
              BaseCount("members", "members", experts, 8))
    (onset,) = crossover_module.composed("W", "delta", SIGN_UPDATE_COHERENCE, {"fan_in": Mono.of(width=1)},
                                         "positions", ROUTED_EFFECTIVE_POSITIONS, effective, counts)
    assert (onset.axis, onset.leading, onset.dropped, onset.holds) == ("experts", Fraction(1, 2), 0, "above")
    assert onset.claim == "sign_update_coherence of routed_effective_positions"
    assert onset.crossover == pytest.approx(math.pi / 2 * 16 / fan_in, rel=1e-12)
    assert {c.input for c in onset.others} == {"positions", "top", "members"}


def test_an_unknown_base_leaves_the_crossover_unknown():
    """A hand-built graph without traced use counts: the sign law's crossover is set by an unknown base."""
    g = head()
    g.base_uses.clear()
    d = derive_for(g, ADAM)
    (sign,) = [c for c in d.crossovers["delta", "head"] if (c.claim, c.tensor) == ("sign_update_coherence", "head")]
    assert sign.base[0].base is None and sign.crossover is None and sign.min_ratio(TOLERANCE) is None


def test_a_claim_argument_read_by_counts_of_different_bases_is_unknown():
    """Two counts reading one argument with different base values leave the crossover unknown in either order
    (`crossovers`, through `_read`); a repeat of one base reads that count, as one count alone does; none reading it
    (absent, another input, another size) leaves it unknown."""
    experts = Mono.of(experts=1)
    reads = [(ROUTED_EFFECTIVE_POSITIONS, (("positions", Mono()), ("top", Mono()), ("members", experts)))]
    rest = (BaseCount("top", "selected", Mono(), 2), BaseCount("members", "members", experts, 8))
    a, b = (BaseCount("positions", f"uses {base}", Mono(), base, bound=True) for base in (64, 32))
    for positions in ((a, b), (b, a)):
        (c,) = crossovers("W", "delta", reads, (*positions, *rest))
        assert c.crossover is None and c.base[0].base is None, positions
    for positions in ((a,), (a, replace(a, what="again"))):
        (c,) = crossovers("W", "delta", reads, (*positions, *rest))
        assert c.crossover == pytest.approx(16) and c.base[0] is a, positions
    for positions in ((), (replace(a, input="fan_in"),), (replace(a, size=Mono.of(width=-1)),)):    # none reads it
        (c,) = crossovers("W", "delta", reads, (*positions, *rest))
        assert c.crossover is None and c.base[0].base is None, positions


@pytest.mark.parametrize("optimizer, uses", [(SGD, 200), (ADAM, 1)])
def test_no_base_size_sets_dominance_no_crossover(optimizer, uses):
    """A growing fan-out (both propagation terms grow alike), and SGD's single aligned term or Adam over one position
    (P_eff = 1: no fixed count above 1): no crossover."""
    d = derive_for(head(uses=uses, width_out=True), optimizer)
    assert d.crossovers == {} and DIAGNOSTIC_CROSSOVER_CONSTANT not in d.conventions


def test_a_copy_deviation_runs_readings_count_as_its_change_rules():
    """The per-copy update's deviation run of a head (`copies`) reads the sign law: its crossovers are its op's change
    row's (kept under the deviation's quantity), and every change reading that row's rests on them."""
    d = _shared_stream()
    deviation = {c for c in d.crossovers["delta", "W_head_pre"] if c.quantity == "deviation@n"}
    assert ("sign_update_coherence", "W_head_pre") in {(c.claim, c.tensor) for c in deviation}
    assert deviation <= set(d.crossovers["delta", "head"])
    assert {quantity for quantity, _ in d.crossovers} <= {"forward", "delta"}


def test_crossovers_refuse_a_sweep_that_read_its_init_scales():
    """A sweep given the init scales runs no forward rule: its readings, so its crossovers, are not there."""
    g = head()
    d = derive_for(g, ADAM)
    ctx, fwd, _, _ = solve._sweep(g, d.scales, d.assumptions, d.evaluated_factors, forward=d.forward)
    with pytest.raises(RuntimeError, match="crossovers would be dropped"):
        solve._crossovers(g, ctx, d.assumptions, fwd)


def test_a_claim_states_the_assumption_its_identity_holds_under():
    """Only an identity can hold under an assumption; every crossover of such a claim carries it."""
    terms = ((("a", Fraction(1)),), (("b", Fraction(1)),))
    with pytest.raises(ValueError, match="identity_under needs terms_kind 'identity'"):
        Claim("two_terms", "a test", "x", terms, "True", counts=(), terms_kind="bound",
              identity_under=CANONICAL_BUILT_PART)
    under = [c.name for c in CLAIMS.values() if c.identity_under is not None]
    assert under == ["propagation_split", "route_weights_split"]


def _reach_of(d, axis, key):
    return {(r.crossover.claim, r.crossover.tensor): (r.direction, r.coefficient) for r in d.crossover_reach(axis)[key]}


@copied
def _moe_at_init():
    return derive_for(moe_block(), ADAM, Assumptions(gradient_scale="init"))


def test_a_claim_read_with_a_negative_coefficient_raises_the_rows_it_reaches():
    """The MoE block along experts under Adam: P_eff (claims.ROUTED_EFFECTIVE_POSITIONS, 1 + P k / N, its dropped term
    P k / N leading at the base) enters a sign update's coherent part as fan_in^2 / P_eff, so each member's change
    reads its value with coefficient -1/2: its crossover raises them (findings 2026-11-04, routed +0.27 above the
    engine), while the router's propagation split lowers them; the routed change gets both."""
    d = _moe_at_init()
    assert _reach_of(d, "experts", ("delta", "gate")) == {
        ("routed_effective_positions", "W_gate"): (RAISES, Fraction(-1, 2))}
    routed = _reach_of(d, "experts", ("delta", "routed"))
    assert routed[("routed_effective_positions", "W_down")] == (RAISES, Fraction(-1, 2))
    assert routed[("propagation_split", "W_router")] == (LOWERS, 1)
    (gate,) = d.crossover_reach("experts")["delta", "gate"]
    assert gate.tied and gate.mixed      # a path mix (`PATH_MIX`): no single power law
    with pytest.raises(ValueError, match="path mix"):
        gate.law()


def test_a_crossover_reaches_only_the_rows_it_moves():
    """The closure (`Derivation.crossovers`) attaches every upstream crossover to a row reading it; the reach keeps the
    rows whose slope a probe of the claim moves: the final norm's change reads the stream but is invariant to its
    scale, and W1's crossover does not reach the head's init scale."""
    d = _moe_at_init()
    assert d.crossovers_along("experts", step=1)["delta", "ln_f"]
    assert ("delta", "ln_f") not in d.crossover_reach("experts")
    reached = {key for key in d.crossover_reach("width")}
    assert reached <= set(d.crossovers_along("width", step=1)) and reached != set(d.crossovers_along("width", step=1))


def test_the_head_under_adam_is_lowered_by_its_own_and_w1s_crossovers():
    d = derive_for(head(), ADAM)
    assert _reach_of(d, "width", ("delta", "head")) == {
        ("sign_update_coherence", "head"): (LOWERS, 1), ("propagation_split", "head"): (LOWERS, 1),
        ("sign_update_coherence", "W1"): (LOWERS, 1)}
    assert all(key[0] == "delta" for key in d.crossover_reach("width"))


def test_reach_reads_the_direction_off_the_probes():
    """``reach`` on slopes: moved with the claim (lowers), against it (raises), at a tie only one side moves (the
    coefficient is the side that does), unmoved (None), or both ways (mixed)."""
    c = next(iter(derive_for(head(), ADAM).crossovers["delta", "head"]))
    step = PROBE * (c.leading - c.dropped)
    assert reach(c, 0, -step, step, -1) == Reach(c, LOWERS, 1)
    assert reach(c, 0, step / 2, -step / 2, 1) == Reach(c, RAISES, Fraction(-1, 2))
    assert reach(c, 0, 0, step, 0) == Reach(c, LOWERS, 1, tied=True)    # a tie: lowering one branch keeps the max
    assert reach(c, 0, 0, 0, 0) is None and reach(c, None, None, None, None) is None
    assert reach(c, 0, -step, -step, -1) == Reach(      # lowered and raised both lower it
        c, MIXED, None, "the probes disagree in direction: per unit of the claim it falls by 1 when the claim is "
                        "lowered and rises by -1 when raised, and moves by -1 with the whole gap lowered")
    assert reach(c, 0, -step, step, 1).direction == MIXED        # lowered by the whole gap, it rises
    assert reach(c, 0, 0, 0, -1) == Reach(c, MIXED, None, "only the whole-gap probe moves it (by -1): the small "
                                                          "probes give no direction or coefficient")
    assert reach(c, 0, None, step, 0) == Reach(c, MIXED, None, "it changes under some probes of the claim and not "
                                                               "under others")


def test_slope_shift_is_the_dropped_terms_range_on_the_grid():
    """One unmixed crossover lowering a row: the low end is the least-squares slope of (kappa / p) ln(1 + b u) at its
    crossover's b, the high end 0, and a raising one mirrors it; a path mix may read it twice (`PATH_MIX`); no crossover
    adds nothing; a claim that is not an identity, or an unknown crossover, derives no range."""
    c = replace(next(iter(derive_for(head(), ADAM).crossovers["delta", "head"])), crossover=2.0)
    ratios = np.array([1, 2, 4, 8, 16, 32], dtype=float)
    x = np.log(ratios)
    lowers = Reach(c, LOWERS, 1)
    q, gap = lowers.law()
    rate = float(q * gap)
    low = np.polyfit(x, np.log1p(2.0 ** rate * ratios ** -rate) / float(q), 1)[0]
    shift = crossover_module.slope_shift
    assert shift([lowers], ratios, x) == pytest.approx((low, 0.0)) and low < 0
    assert shift([Reach(c, LOWERS, 1, tied=True)], ratios, x) == pytest.approx((low, 0.0))
    raised = shift([Reach(c, RAISES, Fraction(-1))], ratios, x)
    assert raised == pytest.approx((0.0, -low))
    assert shift([], ratios, x) == (0.0, 0.0)
    assert shift([Reach(replace(c, kind="bound"), LOWERS, 1)], ratios, x) is None
    assert shift([Reach(replace(c, crossover=None), LOWERS, 1)], ratios, x) is None
    assert shift([lowers], ratios[::-1], x[::-1]) is None


@pytest.mark.parametrize("tied", [False, True])
def test_slope_shift_bounds_every_coefficient_in_its_box(tied):
    """Two crossovers on one row, lowering or raising: the slope of the law at coefficients drawn in the box (a path
    mix's atom reading each in both amplitudes, or not) lies within the derived range."""
    base = next(iter(derive_for(head(), ADAM).crossovers["delta", "head"]))
    ratios = np.array([1, 2, 4, 8, 16, 32], dtype=float)
    x = np.log(ratios)
    rng = np.random.default_rng(0)
    for direction, coefficient in ((LOWERS, Fraction(1)), (RAISES, Fraction(-1))):
        reached = [Reach(replace(base, crossover=cross), direction, coefficient, tied=tied) for cross in (0.5, 3.0)]
        low, high = crossover_module.slope_shift(reached, ratios, x)
        assert low < high and 0.0 in (low, high)
        q = float(base.power / coefficient)
        rates = [float(base.power * (base.leading - base.dropped))] * 2
        caps = [r.crossover.crossover ** rate for r, rate in zip(reached, rates)]
        for _ in range(200):
            b = rng.uniform(0, 1, 2) * caps
            if tied:        # an atom: each crossover read in both amplitudes or not at all
                s = rng.integers(0, 2, 2) * 2
                y = sum(s_k / 2 * np.log1p(b_k * ratios ** -rate) / q for s_k, b_k, rate in zip(s, b, rates))
            else:
                y = np.log1p(sum(b_k * ratios ** -rate for b_k, rate in zip(b, rates))) / q
            assert low - 1e-12 <= np.polyfit(x, y, 1)[0] <= high + 1e-12


def test_reach_marks_a_tie_where_only_one_small_probe_moves_the_row():
    """Only one small probe moving the row is a tie (`PATH_MIX`): a part not reading the claim ties with one reading
    it, and the coefficient is the moving side's. Equal sides that both move are no tie, and neither is a reach without
    a coefficient; a tie always has one."""
    c = next(iter(derive_for(head(), ADAM).crossovers["delta", "head"]))
    step = PROBE * (c.leading - c.dropped)
    up = reach(c, 0, 0, 3 * step, 0)
    assert up == Reach(c, LOWERS, 3, tied=True) and up.mixed
    with pytest.raises(ValueError, match="path mix"):
        up.law()
    assert reach(c, 0, -step, 0, -1) == Reach(c, LOWERS, 1, tied=True)      # only the lowered probe moves it
    assert reach(c, 0, step / 2, 0, 1) == Reach(c, RAISES, Fraction(-1, 2), tied=True)
    both = reach(c, 0, -step, step, -1)
    assert both == Reach(c, LOWERS, 1) and not both.tied and not both.mixed
    assert not reach(c, 0, 0, 5 * step, 0, diverging=True).tied
    with pytest.raises(ValueError, match="a tie's reach"):
        Reach(c, LOWERS, None, "a test", tied=True)


def test_reach_derives_no_coefficient_where_the_probes_sides_differ():
    """A breakpoint: branches of coefficients 1 and 2 tie at the base, so lowering the claim moves the row by the slower
    one and raising it by the faster; the row carries both terms, which one law does not describe. Equal sides keep
    theirs."""
    c = next(iter(derive_for(head(), ADAM).crossovers["delta", "head"]))
    step = PROBE * (c.leading - c.dropped)
    assert reach(c, 0, -step, 2 * step, -1) == Reach(
        c, LOWERS, None, "a breakpoint: the probes move it by 1 lowered and 2 raised per unit of the claim")
    assert reach(c, 0, 2 * step, -step, 1) == Reach(
        c, RAISES, None, "a breakpoint: the probes move it by -2 lowered and -1 raised per unit of the claim")
    assert reach(c, 0, -2 * step, 2 * step, -1) == Reach(c, LOWERS, 2)


def test_a_reach_states_why_exactly_where_it_derives_no_one_sided_law():
    c = next(iter(derive_for(head(), ADAM).crossovers["delta", "head"]))
    for direction, coefficient, why in ((MIXED, None, None), (LOWERS, None, None), (LOWERS, 1, "a cause")):
        with pytest.raises(ValueError, match="states why"):
            Reach(c, direction, coefficient, why)


def test_an_unsettled_derivation_reads_every_crossover_row_undetermined_without_probing(monkeypatch):
    """Its sweep did not reach the streams' fixed point, so neither would its re-run on the ray: every row a crossover
    rests on is mixed, naming why, and no probe sweep runs (DeepSeek SP: 24 min of sweeps that ended the same way)."""
    d = replace(derive_for(head(), ADAM), unsettled=("a stand-in reason",))
    monkeypatch.setattr(solve, "_probed_rows", lambda *args: pytest.fail("probed an unsettled derivation"))
    reaches = [r for rs in d.crossover_reach("width").values() for r in rs]
    assert reaches and all(r.direction == MIXED and r.why == "the derivation's own sweep does not settle"
                           for r in reaches)


def test_reach_refuses_rows_that_are_not_its_sweeps():
    """The probes compare with the derivation's own sweep, re-run at its scales: rows edited after the fact are
    refused, not read."""
    d = derive_for(head(), ADAM)
    d.delta["head"] = d.delta["head"] + Mono.of(width=1)
    with pytest.raises(RuntimeError, match="does not give its rows"):
        d.crossover_reach("width")


def test_a_raise_that_does_not_settle_gives_the_sign_only():
    """A raised claim whose sweep does not settle (`solve.PROBE_SWEEPS`) and whose hops do not grow periodically: the
    row rose, so it moves with the claim, but whether the raised side's slope matches the lowered one's is unknown, so
    no coefficient is derived."""
    c = next(iter(derive_for(head(), ADAM).crossovers["delta", "head"]))
    step = PROBE * (c.leading - c.dropped)
    diverging = "the raised probe's sweep does not settle and its hops do not grow periodically, so its response " \
                "{} gives the sign only"
    assert reach(c, 0, 0, 5 * step, 0, diverging=True) == Reach(c, LOWERS, None, diverging.format(5))
    assert reach(c, 0, -step, 5 * step, -1, diverging=True) == Reach(c, LOWERS, None, diverging.format(5))
    assert reach(c, 0, step, -5 * step, 1, diverging=True) == Reach(c, RAISES, None, diverging.format(-5))


def test_the_reach_states_its_probe():
    """A derivation whose crossovers were probed states the probe's premises (`crossover.CROSSOVER_PROBE`)."""
    d = derive_for(head(), ADAM)
    assert CROSSOVER_PROBE not in d.conventions
    d.crossover_reach("width")
    assert CROSSOVER_PROBE in d.conventions and CROSSOVER_PROBE not in d.stated


def _stream():
    return derive_for(conformance_graph(), ADAM, init_independent_of=("depth",))


_shared_stream = copied(_stream)       # not for a test that patches what the derivation reads


def _stream_derivation(derive=_stream):
    """The conformance graph's derivation (an mHC stream) with its width crossovers' reach read."""
    d = derive()
    return d, d.crossover_reach("width")


def test_a_raise_lifting_a_gain_one_cycle_reads_its_rise_per_hop():
    """The raised claim lifts a cycle of gain 1, so the raised sweep has no fixed point; the row's coefficient is the
    growth per hop, one pass's claim coefficient (`crossover.CYCLE_RATE`), marked as a cycle's (mixed: `PATH_MIX`): a
    cycle's reach without one is refused, and its law is one pass's. Each hop adds the raised mixing change once:
    hyper_residual's change rule reads the mixing's change acting on the stream's own change
    (`FIXED_SUM_ANNIHILATION`), so the per-hop rise is 1."""
    d, reached = _stream_derivation(_shared_stream)
    for key in (("delta", "res"), ("delta", "collapse")):
        assert reached[key]
        assert all(r.direction == LOWERS and r.coefficient == 1 and r.why is None for r in reached[key])
        assert {r.crossover.tensor for r in reached[key]} >= {"W_res", "W_post"}
    assert CYCLE_RATE in d.conventions
    c = next(c for c in d.crossovers["delta", "res"]
             if (c.tensor, c.quantity, c.claim) == ("W_res", "deviation@n", "propagation_split"))
    along = provenance.along_ray(d, {"width": 1})
    probe = ({(c.tensor, c.quantity): {(c.claim, c.leading, c.dropped)}}, -PROBE)
    assert solve._probed_rows(along, probe, solve.PROBE_SWEEPS)[1] is False
    base, _ = solve._probed_rows(along, None)
    rows, grew = solve._hop_rates(along, solve._fixed_point(along), probe)
    assert {("delta", "res"), ("delta", "collapse")} <= grew
    own = [r for r in reached["delta", "res"] if r.crossover == c]
    assert own and all(r.cycle for r in own)
    assert rows["delta", "res"] == base["delta", "res"] + PROBE * (c.leading - c.dropped)
    cycles = [r for key in (("delta", "res"), ("delta", "collapse")) for r in reached[key] if r.cycle]
    assert cycles and all(r.coefficient == 1 and r.mixed for r in cycles)
    with pytest.raises(ValueError, match="growth per hop"):
        Reach(cycles[0].crossover, MIXED, None, "a test", cycle=True)
    with pytest.raises(ValueError, match="path mix"):
        cycles[0].law()


def test_a_raise_without_periodic_growth_gives_the_sign_only(monkeypatch):
    """Where the raised sweep's hops do not grow periodically (`solve._hop_rates` finds none), the reach reads the
    sign only: no coefficient, naming why."""
    monkeypatch.setattr(solve, "_hop_rates", lambda *args: None)
    d, reached = _stream_derivation()
    sign_only = [r for r in reached["delta", "res"] if r.crossover.tensor == "W_res"
                 and r.crossover.quantity == "deviation@n" and r.crossover.claim == "propagation_split"]
    assert sign_only
    for r in sign_only:
        assert r.coefficient is None and "do not grow periodically" in r.why
    assert CYCLE_RATE not in d.conventions


def _run_copy_deviations(derive, **options):
    """The mHC stream's (``derive``'s) copy deviations (`copies.deviations` with ``options``) on a fresh context; the
    context."""
    along = provenance.along_ray(derive(), {"width": 1})
    graph, scales = along.graph, along.scales
    (flow,) = copies.flows(graph)
    updates = {name: scales[name].mu for name in flow.per_copy}
    ctx, fwd, change, _ = solve._sweep(graph, scales, along.assumptions, along.evaluated_factors)
    copies.deviations(graph, flow, fwd, change, scales, updates, ctx, **options)
    return ctx


def test_copy_deviations_that_do_not_settle_within_their_sweeps_unsettle_their_context():
    """The mHC stream's copy deviations (the stream's deviation feeds its own blocks) need three passes: with fewer the
    context is unsettled, naming the sweeps; with three it settles."""
    short = _run_copy_deviations(_shared_stream, sweeps=2)
    assert short.settled is False
    assert any("copy deviations along n did not reach a fixed point within 2 sweeps" in i for i in short.issues)
    enough = _run_copy_deviations(_shared_stream, sweeps=3)
    assert enough.settled is True
    assert not any("did not reach a fixed point" in i for i in enough.issues)


def test_copy_deviations_default_to_the_stream_iteration_cap_and_unsettle_past_it(monkeypatch):
    """Without ``sweeps`` the cap is `solve.MAX_STREAM_ITERATIONS`: the mHC stream's deviations, needing three passes,
    run out at 2 and unsettle the context (they were once cut off there silently)."""
    assert _run_copy_deviations(_shared_stream).settled is True
    monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 2)
    ctx = _run_copy_deviations(_stream)
    assert ctx.settled is False
    assert any("did not reach a fixed point within 2 sweeps" in issue for issue in ctx.issues)


def test_a_failing_hop_names_its_cause(monkeypatch):
    """A raised probe whose hops fail leaves its rows mixed, naming the failure."""
    def failing(*args):
        raise DerivationError("a test failure")

    monkeypatch.setattr(solve, "_hop_rates", failing)
    _, reached = _stream_derivation()
    mixed = [r for r in reached["delta", "res"] if (r.crossover.tensor, r.crossover.quantity, r.crossover.claim)
             == ("W_res", "deviation@n", "propagation_split")]
    assert mixed
    assert all(r.direction == MIXED and "its raised probe's hops fail (a test failure)" in r.why for r in mixed)


def test_periodic_rates_read_growth_per_period():
    """`solve._periodic_rates`: a growing row reads its base slope plus its growth per hop (over its period) and is
    returned in the growing set, a settled row its last slope."""
    base = {"a": 5, "b": 7}
    rising = [{"a": n, "b": 3} for n in range(14)]
    assert solve._periodic_rates(rising, base) == ({"a": 6, "b": 3}, {"a"})
    stepped = [{"a": 2 * (n // 2), "b": 3} for n in range(14)]
    assert solve._periodic_rates(stepped, base) == ({"a": 6, "b": 3}, {"a"})
    assert solve._periodic_rates([{"a": 4, "b": 3}] * 14, base) == ({"a": 4, "b": 3}, set())


def test_periodic_rates_find_no_period_for_irregular_rows():
    """`solve._periodic_rates`: growth that does not repeat at every hop of the window has no rates (an irregular
    phase, a one-off None). A growing row whose base has no change reads its last slope, which `crossover.reach` reads
    mixed."""
    assert solve._periodic_rates([{"a": n * n} for n in range(14)], {"a": 0}) is None
    odd_phase = [{"a": n if n % 2 == 0 else 100 + n * n} for n in range(15)]
    assert solve._periodic_rates(odd_phase, {"a": 0}) is None
    flipping = [{"a": 3} for _ in range(14)]
    flipping[-2] = {"a": None}
    assert solve._periodic_rates(flipping, {"a": 0}) is None
    no_base = solve._periodic_rates([{"a": n} for n in range(14)], {"a": None})
    assert no_base == ({"a": 13}, {"a"})
    target = next(iter(derive_for(head(), ADAM).crossovers["delta", "head"]))
    reached = reach(target, None, None, no_base[0]["a"], None)
    assert reached.direction == MIXED and "under some probes of the claim and not under others" in reached.why


def _coverage(draws: int, covered: int, along=0, dropped=Fraction(-1)) -> Crossover:
    """A coverage 1 - (1 - q)^P over P = ``draws`` growing as n^``along``, P q = ``covered`` as n^``dropped``."""
    counts = (BaseCount("covered", "P q", Mono.of(n=dropped), covered),
              BaseCount("draws", "P", Mono.of(n=along), draws))
    return Crossover("t", "delta", "n", "c", "coverage", Fraction(0), Fraction(dropped), counts,
                     covered ** (-1 / float(dropped)), 1, 1.0, (), False, holds="below")


def _first_departure(draws, covered, along, dropped, tolerance, decades=8, digits=40):
    """Independently: the first ratio, on a grid log-spaced from where q = 1 or P = 1 ends the ray (or from r = e^-60),
    at which the slope of log(1 - (1 - q)^P) in log r (mpmath, ``digits`` digits) exceeds ``tolerance``, refined by
    bisection; inf when none up to r = 10^decades."""
    with mp.workdps(digits):
        a = mp.mpf(along.numerator) / along.denominator
        b = mp.mpf(dropped.numerator) / dropped.denominator - a
        q0 = mp.mpf(covered) / draws

        def excess(u):
            def log_p(x):
                return mp.log(-mp.expm1(draws * mp.exp(a * x) * mp.log1p(-q0 * mp.exp(b * x))))
            return abs(mp.diff(log_p, u)) - tolerance
        ends = [(mp.log(q0) / -b, b)] + ([(mp.log(draws) / -a, -a)] if a else [])
        low = max([end for end, rate in ends if rate < 0], default=mp.mpf(-60))
        high = min([end for end, rate in ends if rate > 0], default=mp.log(mp.mpf(10) ** decades))
        grid = [low + (high - low) * mp.mpf(10) ** (-30 + 30 * mp.mpf(k) / 3000) for k in range(3001)]
        assert excess(grid[0]) < 0
        for left, right in zip(grid, grid[1:]):
            if excess(right) > 0:
                return mp.exp(mp.findroot(excess, (left, right), solver="bisect", maxsteps=4 * digits,
                                          tol=mp.mpf(10) ** (-digits + 10)))
        return mp.exp(high) if high < mp.log(mp.mpf(10) ** decades) else math.inf


@pytest.mark.parametrize("draws, covered, along, dropped", [
    (2, 1, 0, Fraction(-1)), (8, 4, 0, Fraction(-1)), (64, 32, 0, Fraction(-1)),
    (8, 4, 1, Fraction(-2)),                            # P grows, q ~ n^-3
    (2, 1, Fraction(1, 2), Fraction(-1, 10)),           # P grows: the slope rises past the tolerance, then falls to
                                                        # |a + b| below it (no limit or monotone reading sees it)
    (16, 1, Fraction(1, 4), Fraction(-1, 20)),          # ... and never crosses it: unbounded
    (8, 4, -1, Fraction(-1, 2)),                        # P shrinks faster than P q: q grows, the ray starts at 0
], ids=str)
def test_a_coverage_holds_until_its_exact_slope_departs_by_the_tolerance(draws, covered, along, dropped):
    """`coverage_max_ratio` against an independent numerical solve of the slope of log(1 - (1 - q)^P) in log r."""
    expected = _first_departure(draws, covered, along, dropped, TOLERANCE)
    assert _coverage(draws, covered, along, dropped).max_ratio(TOLERANCE) == pytest.approx(expected, rel=1e-6)


def test_coverage_edge_cases():
    """P = 1 fixed: the slope is b everywhere, so the exponent holds only up to q = 1 (here the base); a tolerance
    above |b| is never crossed; no tolerance reads the crossover; P < 1 at the base is refused."""
    assert _coverage(1, 1).max_ratio(TOLERANCE) == 1.0
    c = _coverage(8, 4)
    assert c.max_ratio(2.0) == math.inf and c.max_ratio() == c.crossover
    with pytest.raises(DerivationError, match="needs P >= 1"):
        coverage_max_ratio(replace(c, base=(BaseCount("covered", "P q", Mono.of(n=-1), 1),
                                            BaseCount("draws", "P", Mono(), Fraction(1, 2)))), TOLERANCE)
    with pytest.raises(ValueError, match="below crossover's terms are alternatives, an identity or a coverage"):
        replace(c, kind="bound")


def test_a_below_identity_departs_where_the_dropped_term_reaches_its_share():
    """A sum m r^g + e (a norm's eps, g = -1, crossover where m r^g = e): its log slope g m r^g / (m r^g + e) departs
    from g by ``tolerance`` where e / (m r^g) = tolerance / (|g| - tolerance), i.e. at crossover / 9 for 0.1; a gap
    within the tolerance never departs."""
    c = Crossover("t", "forward", "n", "c", "identity", Fraction(-1), Fraction(0), (), 100.0, 1, 1.0, (), False,
                  holds="below")
    ratio = c.max_ratio(0.1)
    assert ratio == pytest.approx(100.0 / 9)
    slope = -1 / (1 + ratio / 100.0)        # m r^-1 / (m r^-1 + e) with m r^-1 = e at r = 100
    assert slope == pytest.approx(-0.9)
    assert c.max_ratio() == 100.0 and replace(c, leading=Fraction(-1, 20)).max_ratio(0.1) == math.inf
    for unit in (replace(c, constant=None), replace(c, unit=("eps",))):     # no derived constant: no slope reading
        assert unit.max_ratio(0.1) == 100.0


@pytest.mark.parametrize("draws, covered, along, dropped, expected", [
    (8, 4, Fraction(-1, 1000), Fraction(-2, 1000), math.inf),   # slope within |a| + |b|: held to the ray's end, P^1000
    (4, 4, -1, Fraction(-1), 4.0),                              # q = 1 identically (b = 0): p = 1, held to P = 1 (r = 4)
    (4, 4, -1, Fraction(-2), None),                             # q = 1 at the base, q ~ 1/r: independent solve
], ids=str)
def test_a_coverage_search_survives_overflow_and_a_certain_cover(draws, covered, along, dropped, expected):
    """No OverflowError or nan: a ray end beyond the float range reads inf, a certain cover (q = 1) holds to its end."""
    if expected is None:
        expected = _first_departure(draws, covered, along, Fraction(dropped), TOLERANCE)
    assert _coverage(draws, covered, along, dropped).max_ratio(TOLERANCE) == pytest.approx(expected, rel=1e-6)


def test_a_coverage_departure_just_below_float_overflow_is_finite():
    """A departure at r ~ 1.0038e308 (representable, log r = 709.7 > 709) is found, not read as inf."""
    tolerance = 0.0008597369002496463
    expected = _first_departure(2, 1, 0, Fraction(-1, 1000), tolerance, decades=309)
    assert expected < math.inf
    assert _coverage(2, 1, 0, Fraction(-1, 1000)).max_ratio(tolerance) == pytest.approx(expected, rel=1e-6)


def test_a_coverage_departure_past_an_overflowing_draw_count_is_exact():
    """P = 2000 r^2 overflows a float long before the departure at r ~ 1.655e308: the search reads P, q and P y in
    log space (a product of floats departed at 5.77e160, where the true slope is 4.7e-12)."""
    tolerance = 0.006426415660625267
    expected = _first_departure(2000, 1000, 2, Fraction(-1, 100), tolerance, decades=309, digits=100)
    assert 1.6e308 < expected < math.inf
    assert _coverage(2000, 1000, 2, Fraction(-1, 100)).max_ratio(tolerance) == pytest.approx(expected, rel=1e-6)


def test_a_coverage_starting_where_q_rounds_to_one_is_certified():
    """At the ray's start log q = -5.55e-17, which a float exp rounds to q = 1 (log1p(-1) raises): the certificate reads
    q in outward-rounded intervals."""
    c = _coverage(287, 193, Fraction(1, 4), Fraction(-1, 10))
    expected = _first_departure(287, 193, Fraction(1, 4), Fraction(-1, 10), 0.1)
    assert c.max_ratio(0.1) == pytest.approx(expected, rel=1e-6)


def test_a_coverage_departure_a_hair_below_the_largest_float_is_finite():
    """A departure at 1.7976931348083871e308 (100-digit mpmath), 3e-11 below the largest float in log ratio, is
    reported finite: the certified prefix's end is rounded down, never up to inf."""
    tolerance = 0.006428914463400074
    expected = _first_departure(2000, 1000, 2, Fraction(-1, 100), tolerance, decades=309, digits=100)
    found = _coverage(2000, 1000, 2, Fraction(-1, 100)).max_ratio(tolerance)
    with mp.workdps(100):
        assert 0 < mp.mpf(found) <= expected < mp.mpf(float.fromhex('0x1.fffffffffffffp+1023'))
        assert mp.mpf(found) / expected > 1 - mp.mpf('1e-12')


@pytest.mark.parametrize("draws, covered, along, tolerance", [
    (10, 5, Fraction(-1), 2),
    (22, 11, Fraction(-5020873643994785, 1152921504606846976), 0.15),
])
def test_a_coverage_ray_endpoint_is_rounded_conservatively(draws, covered, along, tolerance):
    """Constant q: the slope stays within tolerance until P = 1, including a ray ending just below float overflow."""
    found = _coverage(draws, covered, along, along).max_ratio(tolerance)
    with mp.workdps(100):
        endpoint = mp.exp(mp.log(draws) / (-mp.mpf(along.numerator) / along.denominator))
        assert abs(mp.mpf(along.numerator) / along.denominator) < tolerance
        assert 0 < mp.mpf(found) <= endpoint
        assert mp.mpf(found) / endpoint > 1 - mp.mpf('1e-14')


def test_a_coverage_refuses_a_covered_count_that_does_not_shrink():
    c = _coverage(8, 4, 0, Fraction(1, 2))
    with pytest.raises(DerivationError, match="P q shrinking"):
        coverage_max_ratio(c, TOLERANCE)


def test_a_coverage_search_exhausting_its_steps_is_undetermined(monkeypatch):
    """The un-capped search departs at a finite ratio; with one step allowed it is undetermined (None, read as crossed)."""
    c = _coverage(8, 4)
    assert c.max_ratio(TOLERANCE) < math.inf
    monkeypatch.setattr(crossover_module, "COVERAGE_STEPS", 1)
    assert c.max_ratio(TOLERANCE) is None
    assert c.crossed_by(1.0, 1.0, TOLERANCE)


def test_a_crossover_past_the_float_range_saturates_to_inf():
    """The sign law at n = N with a fan-in exponent so small that its gap puts the crossover past the float range (a
    damped share iterate's exponents): the ratio is finite but past the largest float: it saturates to inf, not an overflow."""
    def at(power):
        fan_in = Mono.of(width=power)
        counts = (BaseCount("positions", "uses", Mono(), 200, bound=True), BaseCount("fan_in", "fan-in", fan_in, 64))
        (found,) = crossovers("W", "delta", [(SIGN_UPDATE_COHERENCE, (("fan_in", fan_in), ("positions", Mono())))],
                              counts)
        return found

    finite, tiny = at(1), at(Fraction(1, 65536))
    exponent = mp.log(finite.crossover) * float(finite.leading - finite.dropped) / float(tiny.leading - tiny.dropped)
    assert mp.exp(exponent) > mp.mpf(1.7976931348623157e308)
    assert tiny.crossover == math.inf and "inf (past the float range) times the base width" in str(tiny)


@pytest.mark.parametrize("ratio, printed", [(0.0, "at 0x the base width"), (math.inf, "at inf (past the float range) times the base width")])
def test_a_unit_reading_prints_a_zero_or_infinite_crossover_as_is(ratio, printed):
    """A unit reading prints its crossover's magnitude (~1eKx), which 0 and inf do not have: they print as they are."""
    reads = [(SIGN_UPDATE_COHERENCE, (("fan_in", Mono.of(width=1)), ("positions", Mono())))]
    (found,) = crossovers("W", "delta", reads, (BaseCount("positions", "uses", Mono(), 200, bound=True),))
    shown = str(replace(found, crossover=ratio, unit=("share",)))
    assert printed in shown and "~1e" not in shown


def test_a_saturated_crossover_scaled_by_a_factor_below_one_is_unknown_not_nan():
    """A crossover saturated to inf has lost its magnitude: times a factor below 1 (here underflowed to 0) the ratio may
    be finite, so `min_ratio` and `max_ratio` say unknown (inf * 0 was nan); a factor at least 1 keeps it inf."""
    above = Crossover("t", "forward", "n", "c", "identity", Fraction(3, 20000), Fraction(0), (), math.inf, 1, 1.0, (),
                     False)
    below = Crossover("t", "forward", "n", "c", "identity", Fraction(-3, 10000), Fraction(0), (), math.inf, 1, 1.0, (),
                      False, holds="below")
    tolerance = 1e-4
    assert above.min_ratio(tolerance) is None and below.max_ratio(tolerance) is None
    assert replace(above, leading=Fraction(1)).min_ratio(0.1) == math.inf       # factor 9
    assert replace(above, crossover=1.0).min_ratio(tolerance) == 5e-324     # 0.5^(20000/3), rounded up


def test_a_sign_read_reports_both_readings_and_its_crossover_only_where_p_eff_is_declared():
    """`finite_width.readings`: each sign read's aligned step (the derived rule's) and its decorrelated one, apart by
    the sign law's two terms at the rule's sizes, each with the decay held beside it; the crossover is the declared
    decomposition's meeting pi P_eff / 2 - 1 over the base fan-in, None undeclared (no default P_eff)."""
    from tensor_engine import effective_positions, finite_width, parameterize
    d = derive_for(head(), ADAM)
    rules = parameterize(d, ADAM)
    bare = {r.param: r for r in finite_width.readings(d, ADAM, "width")}
    assert set(bare) == {"W1", "head"} and all(r.crossover is None and r.why == "P_eff undeclared" for r in bare.values())
    term = {name: sum(SIGN_UPDATE_COHERENCE.coef(i, name) for i in (0,)) - SIGN_UPDATE_COHERENCE.coef(1, name)
            for name in ("fan_in", "positions")}
    gap = Mono.of(width=term["fan_in"])                 # the positions' count is fixed along width
    for name, r in bare.items():
        assert r.aligned == (rules[name].lr, rules[name].weight_decay)
        assert r.decorrelated == (r.aligned[0] + gap, r.aligned[1] - gap)
    law = effective_positions.decomposed(effective_positions.signal_share(8, 0.05), 4.0, 64.0)
    placed = {r.param: r for r in finite_width.readings(d, ADAM, "width", law, damping=0.0)}
    meeting = math.pi * law.value / 2 - 1
    for name, fan_in in (("W1", 32), ("head", 64)):
        assert placed[name].why is None and placed[name].crossover == pytest.approx((meeting / fan_in,) * 2)
        assert (placed[name].aligned, placed[name].decorrelated) == (bare[name].aligned, bare[name].decorrelated)
    init = {r.param: r for r in finite_width.readings(d, ADAM, "width", decay_radius="init")}
    assert init["W1"].decorrelated == bare["W1"].decorrelated      # the two radius readings coincide there only
    assert init["W1"].aligned[1] != bare["W1"].aligned[1]


def _two_layer(rates, **first):
    g = Graph(uses=Mono.of(batch=1, seq=1))
    features, hidden = g.dim("features", width=1, base_size=32), g.dim("d", width=1, base_size=64)
    h = g.linear(g.input("x", features, encoding="dense"), hidden, "W1", **first)
    g.loss(g.linear(h, g.dim("vocab", base_size=50), "head"), CROSS_ENTROPY)
    return derive_for(g.along(rates), ADAM)


def _terms(d, name):
    (pair,) = {(c.leading, c.dropped) for cs in d.crossovers.values() for c in cs
               if c.tensor == name and c.claim == SIGN_UPDATE_COHERENCE.name}
    return pair


@pytest.mark.parametrize("seq", [Fraction(1, 2), Fraction(2)], ids=str)
def test_both_readings_read_the_rules_terms_where_the_positions_grow(seq):
    """Positions growing along the ray leave the readings at the terms the rule read (`Crossover.leading`,
    ``dropped``): the decorrelated lr stays the fan-in's half power above the aligned one, not the count's bound."""
    from tensor_engine import finite_width, parameterize
    d = _two_layer({"width": Fraction(1), "seq": seq})
    rules = parameterize(d, ADAM)
    found = {r.param: r for r in finite_width.readings(d, ADAM, "t")}
    assert set(found) == {"W1", "head"}
    for name, r in found.items():
        leading, dropped = _terms(d, name)
        assert r.aligned == (rules[name].lr, rules[name].weight_decay)
        assert r.decorrelated[0] == r.aligned[0] + Mono.of(t=leading - dropped) and leading > dropped


def test_the_rules_reading_is_the_decorrelated_one_where_it_read_the_fan_ins_own_term():
    """A fixed fan-in under a growing count: the rule read the incoherent term (the fan-in's own, the larger there),
    so its lr is the decorrelated reading and the aligned one sits the terms' gap above it."""
    from tensor_engine import finite_width, parameterize
    d = _two_layer({"width": Fraction(0), "seq": Fraction(1)}, positions=Mono.of(seq=1))
    rules = parameterize(d, ADAM)
    found = {r.param: r for r in finite_width.readings(d, ADAM, "t")}
    assert set(found) == {"W1"}
    for name, r in found.items():
        leading, dropped = _terms(d, name)
        assert leading == 0 > dropped       # the fan-in's own term, fixed along the ray
        assert r.decorrelated == (rules[name].lr, rules[name].weight_decay)
        assert r.aligned[0] == r.decorrelated[0] + Mono.of(t=leading - dropped)
