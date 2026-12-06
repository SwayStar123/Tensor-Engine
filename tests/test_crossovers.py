"""`Derivation.crossovers`: where a dropped claim term outweighs the leading one below a width a base size sets (per op),
and the crossovers each forward and change row rests on (the closure behind `Derivation.unsound`); which rows each one
moves and how (`Derivation.crossover_reach`)."""
import copy
import math
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace
from unittest import mock

import mpmath as mp
import numpy as np
import pytest

from tensor_engine import crossover as crossover_module
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine import ADAM, SGD, Graph, Mono, copies, derive_for, onset, provenance, solve, validate
from tensor_engine.claims import CLAIMS, SIGN_UPDATE_COHERENCE
from tensor_engine.claims.routing import ROUTED_EFFECTIVE_POSITIONS
from tensor_engine.claims.core import TERMS_BOUNDS, TERMS_KINDS, Claim
from tensor_engine.claims.trained_rules import CANONICAL_BUILT_PART
from tensor_engine.crossover import (CROSSOVER_PROBE, CYCLE_PERSISTS, CYCLE_RATE, LOWERS, MIXED, PROBE, RAISES,
                                     UNIT_CROSSOVER_CONSTANT, BaseCount, Crossover, Reach, coverage_max_ratio,
                                     crossovers, reach)
from tensor_engine.errors import DerivationError, NoLimit
from tensor_engine.exponents import ONE, freed, is_mono, mono_max, mono_min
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
    assert split.stated == (CANONICAL_BUILT_PART, UNIT_CROSSOVER_CONSTANT)
    assert {CANONICAL_BUILT_PART, UNIT_CROSSOVER_CONSTANT} <= set(d.stated)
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
    """E M = 1 + n q exactly: the terms' constants (1, 1) are the claim's, generated into its Lean identity (another
    value changes the statement). Along experts at P <= 64 uses, k = 2 of N = 8 members, the dropped term P k / N
    falls to 1 at 16x the base experts; P over-reads n, so an upper bound, with no unit constant stated."""
    assert "= (1 : ℝ) * 1 + (1 : ℝ) * (n * q)" in ROUTED_EFFECTIVE_POSITIONS.lean()
    two = replace(ROUTED_EFFECTIVE_POSITIONS, term_constants=(Fraction(2), Fraction(1)))
    assert "= (2 : ℝ) * 1 + (1 : ℝ) * (n * q)" in two.lean()
    with pytest.raises(KeyError, match=r"\{t0\}"):
        replace(ROUTED_EFFECTIVE_POSITIONS, term_constants=None).lean()
    experts = Mono.of(experts=1)
    reads = [(ROUTED_EFFECTIVE_POSITIONS, (("positions", Mono()), ("top", Mono()), ("members", experts)))]
    counts = (BaseCount("positions", "uses", Mono(), 64, bound=True), BaseCount("top", "selected", Mono(), 2),
              BaseCount("members", "members", experts, 8))
    (c,) = crossovers("W", "delta", reads, counts)
    assert (c.leading, c.dropped, c.constant, c.unit) == (0, -1, 1.0, ())
    assert c.crossover == pytest.approx(16) and c.conservative and c.stated == ()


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
    assert d.crossovers == {} and UNIT_CROSSOVER_CONSTANT not in d.stated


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
    assert not reach(c, 0, -step, 2 * step, -1).tied        # a breakpoint: no coefficient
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


def _planted_raise(monkeypatch, kind: str) -> str:
    """`solve._sweep` with each raised probe's context also unsettled, as ``kind`` (`solve.Unreached`), by a planted
    reason, which is returned: no shipped graph's settled derivation has a raised probe derived to diverge or jump, so
    only that outcome is planted; the derivation, its sweeps and `_reach` are the shipped ones."""
    real, why = solve._sweep, f"planted: a {kind} outcome"

    def sweep(*args, **kwargs):
        out = real(*args, **kwargs)
        probe = solve._PROBE.get()
        if probe is not None and probe[1] < 0:
            out[0].unsettle(why, kind)
        return out
    monkeypatch.setattr(solve, "_sweep", sweep)
    return why


@pytest.mark.parametrize("kind, hop", [("diverges", "grown"), ("diverges", "flat"), ("diverges", "none"),
                                       ("jumps", "flat")])
def test_only_a_raised_probe_derived_to_diverge_is_hopped(monkeypatch, kind, hop):
    """`_probed_rows` carries the raised sweep's outcome, no rows (its last iterate is no result). Derived to diverge,
    the probe is hopped (`_hop_rates`). The head's raised sweeps settle, so its real hops rise by nothing ("flat"):
    no reading, as where no period fits ("none"), mixed naming it. Hops reported to grow the head's change (planted,
    "grown") give the settled probes' reach marked a cycle's, on `CYCLE_RATE`. Derived to jump (a finite fixed point
    no scale is: no growth to hop, no slope to read), it is not hopped: mixed with the solve's reason."""
    expected = derive_for(head(), ADAM).crossover_reach("width")
    why = _planted_raise(monkeypatch, kind)
    hops, real, grown = [], solve._hop_rates, ("delta", "head")
    hopped = {"grown": lambda *args: solve._Hops(real(*args).rates, {grown}), "flat": real,
              "none": lambda *args: None}[hop]
    monkeypatch.setattr(solve, "_hop_rates", lambda *args: hops.append(args) or hopped(*args))
    d = derive_for(head(), ADAM)
    c = next(iter(d.crossovers["delta", "head"]))
    probe = ({(c.tensor, c.quantity): {(c.claim, c.leading, c.dropped)}}, -PROBE)
    assert solve._probed_rows(provenance.along_ray(d, {"width": 1}), probe) == (None, {why: kind})
    reached = d.crossover_reach("width")
    assert bool(hops) == (kind == solve.DIVERGES)
    if hop == "grown":
        cycles = tuple(replace(r, cycle=True) if r.coefficient is not None else r for r in expected[grown])
        assert reached == {**expected, grown: cycles} and any(r.cycle for r in cycles)
        assert CYCLE_RATE in d.reach_stated("width")
        return
    cause = (f"its raised probe's sweep does not settle: {why}" if kind == solve.JUMPS else
             f"its raised probe's sweep diverges (derived) and its hops grow no row periodically (periods up to "
             f"{solve.MAX_PERIOD}): no reading")
    assert reached and all(r.direction == MIXED and r.why == cause for rs in reached.values() for r in rs)
    assert CYCLE_RATE not in d.reach_stated("width")


def test_the_reach_states_its_probe():
    """A derivation's reach states the probe's premises (`crossover.CROSSOVER_PROBE`), its `stated` as derived."""
    d = derive_for(head(), ADAM)
    stated = d.stated
    assert d.crossover_reach("width") and CROSSOVER_PROBE in d.reach_stated("width")
    assert d.stated == stated and CROSSOVER_PROBE not in stated


COPIES = {"copy.copy": copy.copy, "replace": replace, "deepcopy": copy.deepcopy}


@pytest.mark.parametrize("copy_of", COPIES.values(), ids=COPIES)
def test_a_copy_s_reach_leaves_the_original_to_state_its_own_probe(copy_of):
    """The reach read on a copy first: the original still probes for its own (7a4ea21: it read the copy's reach off
    the memo they shared, under `copy.copy` and `replace`)."""
    d = derive_for(head(), ADAM)
    twin = copy_of(d)
    assert twin.crossover_reach("width") and CROSSOVER_PROBE in twin.reach_stated("width") and d.memo.reach == {}
    assert d.crossover_reach("width") == twin.crossover_reach("width") and CROSSOVER_PROBE in d.reach_stated("width")


ZETA = "zero[w]"    # a zero-init parameter's axis (`onset.init_reading`)
LIMIT = frozenset({ZETA})
# fan-in n along the ray, uses fixed, z falling as the parameter vanishes
INPUTS = {"fan_in": Mono.of(t=1), "positions": Mono(), "z": Mono.from_dict({ZETA: -1})}
F = Fraction


def sign_with(*extra, terms=SIGN_UPDATE_COHERENCE.terms) -> Claim:
    """The sign claim (n vs n^1/2) with ``terms`` and the ``extra`` ones, its constants not derived."""
    return replace(SIGN_UPDATE_COHERENCE, terms=terms + extra, term_constants=None)


def listed(claim, limit=LIMIT) -> list:
    """(axis, leading, dropped) of ``claim``'s crossovers at `INPUTS` read in the limit of ``limit``."""
    found = crossover_module.crossovers("w", "delta", ((claim, tuple(INPUTS.items())),), (), limit)
    return [(c.axis, c.leading, c.dropped) for c in found]


def shifted_in_limit(claim, kinds, limit=LIMIT) -> list:
    """``claim``'s terms at `INPUTS` under a lowering probe of its (leading, dropped) ``kinds`` read in the limit of
    ``limit`` (`crossover.probe`)."""
    terms = [sum((INPUTS[name] * c for name, c in term), Mono()) for term in claim.terms]
    probe = crossover_module.probe({(claim.name, *kind) for kind in kinds}, "w", "delta", PROBE, (), limit_axes=limit)
    return probe(claim, INPUTS, terms)


VANISHING = (("fan_in", F(1, 2)), ("positions", F(1)), ("z", F(1)))     # n^1/2 per use, zero in the limit
# live n over n^1/2, in fan-in alone (no count fixed: no crossover), beside a vanishing term
INVENTED = sign_with(VANISHING, terms=((("fan_in", F(1)),), (("fan_in", F(1, 2)),)))
ON_TOP = sign_with((("fan_in", F(2)), ("z", F(1))))     # the sign claim with a vanishing n^2 on top


def test_a_probe_in_a_zero_init_limit_moves_only_a_crossover_of_the_live_terms():
    """Read in the limit of a zero-init parameter's axis, a claim's term falling in it is zero, no term: a probe
    moves the live terms of a crossover of theirs alone (9c2b810: the live n over n^1/2 lowered, a pair with no
    crossover, as a vanishing term's crossover has its rates: an invented reach)."""
    kind = [(1, F(1, 2))]
    assert shifted_in_limit(INVENTED, kind, frozenset()) != shifted_in_limit(INVENTED, kind)
    assert shifted_in_limit(INVENTED, kind) == shifted_in_limit(INVENTED, [])
    lowered = shifted_in_limit(ON_TOP, kind)
    assert lowered[1:] == shifted_in_limit(ON_TOP, [])[1:] and lowered[0] == Mono.of(t=1 - PROBE / 2)
    assert shifted_in_limit(ON_TOP, [(2, 1), (2, F(1, 2))]) == shifted_in_limit(ON_TOP, [])


def test_a_claims_crossovers_in_a_zero_init_limit_are_its_live_terms():
    """Listed in the limit of a zero-init parameter's axis, a claim's crossovers are its live terms' alone, along the
    other axes (9c2b810: listed off every term, along the limit's axis too, so the live pair under a vanishing term on
    top was missed); a term rising in it has no limit (refused)."""
    assert listed(INVENTED, frozenset()) == [("t", 1, F(1, 2)), (ZETA, 0, -1)] and listed(INVENTED) == []
    assert listed(ON_TOP, frozenset()) == [("t", 2, 1), (ZETA, 0, -1)]
    assert listed(ON_TOP) == listed(SIGN_UPDATE_COHERENCE) == [("t", 1, F(1, 2))]
    with pytest.raises(NoLimit, match="no limit as a zero-init parameter vanishes"):
        listed(sign_with((("fan_in", F(1, 2)), ("z", F(-1)))))


def test_a_vanishing_input_cancelled_or_at_power_zero_is_a_live_term():
    """In a zero-init limit a term z / z, or z^0, is 1: live and read along the other axes, as a constant term is
    (b5b3fd4: z^0 read the term at z's exponent, z / z refused it)."""
    assert listed(sign_with((("z", F(1)), ("z", F(-1))))) == [("t", 1, F(1, 2)), ("t", 1, 0)]
    assert listed(sign_with((("fan_in", F(3)), ("z", F(0))))) == listed(sign_with((("fan_in", F(3)),))) == [("t", 3, 1)]


ZETA_Z = "zero[z]"
LIMIT_Z = frozenset({ZETA_Z})


def _floored(zero_normed: bool = False):
    """A zero-init residual write z, then a normaliser of z itself (``zero_normed``, eps-free) or of the stream behind
    a stop-gradient, so that its forward is the only init row it can leave with no limit."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    z = g.linear(g.norm(h, "ln"), d, "z", zero_init=True)
    h = g.add(h, z, "res")
    h = g.add(h, g.stop_gradient(g.norm(z if zero_normed else h, "zn"), "sg"), "res2")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "head"), CROSS_ENTROPY)
    return g


def floored_at(res, limit) -> dict:
    """(axis, leading, dropped, holds) of `_floored`'s floored-divisor crossovers, its stream ``res`` at init."""
    d = derive_for(_floored(), ADAM)
    fwd = {d.graph.tensors[name]: res if name == "res" else v for name, v in d.forward.items()}
    return {k: [(c.axis, c.leading, c.dropped, c.holds) for c in found]
            for k, found in solve._eps_crossovers(d.graph, fwd, limit).items()}


def test_a_floored_divisors_crossover_in_a_zero_init_limit_is_its_moments_limits():
    """In a zero-init limit a floored divisor's crossover reads its moment's limit: the stream max(n^1/2, n^2 / zeta)
    as n^1/2, not as n^2."""
    stream = mono_max([Mono.of(width=F(1, 2)), Mono.from_dict({"width": 2, ZETA_Z: -1})])
    assert floored_at(stream, LIMIT_Z) == floored_at(Mono.of(width=F(1, 2)), frozenset()) \
        == {("forward", "zn"): [("width", 1, 0, "above")]}
    assert floored_at(stream, frozenset()) == {("forward", "zn"): [("width", 4, 0, "above")]}


def test_an_eps_free_divisor_of_a_vanishing_moment_refuses_the_init_reading():
    """A normaliser on its eps-free branch whose moment vanishes as a zero-init parameter does is eps-dominated at
    every size: its forward reading holds nowhere, so the init reading is refused (`NoLimit`; b5b3fd4: no crossover
    listed, the eps-free reading kept); a normaliser of a stream the write joins has a limit."""
    with pytest.raises(NoLimit, match="zn: its divisor's moment vanishes as a zero-init parameter does"):
        onset.init_reading(derive_for(_floored(zero_normed=True), ADAM))
    assert onset.init_reading(derive_for(_floored(), ADAM)).limit_axes == LIMIT_Z
    with pytest.raises(NoLimit, match="its divisor's moment vanishes"):
        floored_at(Mono.from_dict({"width": 2, ZETA_Z: -1}), LIMIT_Z)


def _refusing(quantity: str):
    """`crossover.crossovers`, refusing (`NoLimit`) a ``quantity`` rule's claim readings in a zero-init limit."""
    real = crossover_module.crossovers

    def listing(name, q, reads, counts, limit_axes):
        if q == quantity and limit_axes:
            raise NoLimit("planted")
        return real(name, q, reads, counts, limit_axes)
    return listing


def test_a_change_rules_claim_with_no_limit_leaves_the_init_readings_other_rows():
    """A change rule's claim reading with no limit in a zero-init limit lists no crossover of its change row, an issue
    (nothing reads an init reading's change rows): its forward and gradient rows and their crossovers stand (b5b3fd4:
    the whole init reading refused, so every forward row compared at init); a forward rule's refuses it."""
    d = derive_for(_floored(), ADAM)
    plain = onset.init_reading(d)
    with mock.patch.object(crossover_module, "crossovers", _refusing("delta")):
        read = onset.init_reading(d)
    assert (read.forward, read.grad) == (plain.forward, plain.grad)
    assert {k: v for k, v in read.crossovers.items() if k[0] != "delta"} == \
        {k: v for k, v in plain.crossovers.items() if k[0] != "delta"}
    assert any(k[0] == "delta" for k in plain.crossovers) and not any(k[0] == "delta" for k in read.crossovers)
    assert "planted: the crossovers of z's change rule are not listed" in " ".join(read.issues)
    with mock.patch.object(crossover_module, "crossovers", _refusing("forward")):
        with pytest.raises(NoLimit, match="planted"):
            onset.init_reading(d)


def test_a_refused_init_reading_leaves_each_forward_row_undetermined():
    """A refused init reading (`NoLimit`): the compared reading's forward rows are undetermined with its reason, with no
    crossover, unsoundness or reach, and the comparison checks them undetermined, its change rows as derived (b5b3fd4:
    the init reading kept the normaliser's eps-free reading and compared each row at it)."""
    d = derive_for(_floored(zero_normed=True), ADAM)
    reading = validate.compared_reading(d, first_pass=True)
    assert all(str(v).startswith("undetermined (its init reading is refused: zn: its divisor's moment vanishes")
               for v in reading.forward.values())
    rows = (reading.crossovers, reading.unsound, reading.crossover_reach("width"))
    assert not any(k[0] == "forward" for field in rows for k in field)
    ratios = (1.0, 2.0, 4.0)
    keys = [("forward", "zn"), ("forward", "res"), ("delta", "res")]
    data = {r: {k: [r ** 0.5 * (1 + 0.01 * s) for s in range(3)] for k in keys} for r in ratios}
    checks = {(c.quantity, c.name): c for c in validate.compare(d.graph, d, "width", ratios, data)}
    for key in keys[:2]:
        assert math.isnan(checks[key].engine) and "its init reading is refused" in checks[key].undetermined, key
    assert checks["delta", "res"].undetermined is None
    assert checks["delta", "res"].engine == validate.engine_slope(reading.delta["res"], "width", ratios)


def test_a_refused_init_reading_leaves_each_row_it_reads_undetermined_at_the_init_scale():
    """At the init gradient scale (the fuzz runs'), a first pass reads its gradient and parameter rows off the init
    reading too: refused (`NoLimit`), they are undetermined with its reason as the forward rows are, the change rows
    and an own row no first step sizes (it reads no gradient) compared (a9e953e: `validate.gradient_reading` raised
    `NoLimit`, so the whole comparison was lost; 6bcbedc: the own row was undetermined too)."""
    d = derive_for(_floored(zero_normed=True), ADAM)
    ratios = (1.0, 2.0, 4.0)
    keys = [("forward", "res"), ("grad", "res"), ("param", "z"), ("delta", "res"), ("own", "z")]
    data = {r: {k: [r ** 0.5 * (1 + 0.01 * s) for s in range(3)] for k in keys} for r in ratios}
    grads = validate.gradient_reading(d, "init", True)[0]
    earliest = validate.earliest_on(grads, "width", ratios)
    executed = validate.Executed(tuple(np.log(ratios)), None, True, earliest=earliest)
    checks = {(c.quantity, c.name): c for c in validate._checks(d.graph, d, None, "width", ratios, data, "init",
                                                                 executed, step=1)}
    for key in keys[:3]:
        assert math.isnan(checks[key].engine) and checks[key].undetermined.startswith(
            "undetermined (its init reading is refused: zn: its divisor's moment vanishes"), key
    delta = validate.compared_reading(d, first_pass=True).delta["res"]
    assert checks["delta", "res"].undetermined is None
    assert checks["delta", "res"].engine == validate.engine_slope(delta, "width", ratios)
    own = validate.own_bounded(d, "z", "width", ratios, None, executed=executed)[0]
    assert checks["own", "z"].undetermined is None
    assert checks["own", "z"].engine == validate.engine_slope(own, "width", ratios)


def _stream():
    return derive_for(conformance_graph(), ADAM, init_independent_of=("depth",))


_shared_stream = copied(_stream)       # not for a test that patches what the derivation reads


def _stream_derivation(derive=_stream):
    """The conformance graph's derivation (an mHC stream) with its width crossovers' reach read."""
    d = derive()
    return d, d.crossover_reach("width")


def _mhc_raise(d):
    """The mHC stream's W_res deviation propagation-split crossover on the res change, and its raised probe."""
    c = next(c for c in d.crossovers["delta", "res"]
             if (c.tensor, c.quantity, c.claim) == ("W_res", "deviation@n", "propagation_split"))
    return c, ({(c.tensor, c.quantity): {(c.claim, c.leading, c.dropped)}}, -PROBE)


def test_a_raised_probe_the_solve_refuses_reaches_its_rows_mixed_unhopped(monkeypatch):
    """The mHC stream's raised W_res deviation claim: the copy deviations' exact solve refuses the raised sweep (res'
    change rule reads a swept deviation: the map is not extractable). A refusal derives no divergence, so the probe
    has no reading: every row the crossover rests on is mixed with the solve's reason, nothing is hopped and no
    `CYCLE_RATE` is stated."""
    monkeypatch.setattr(solve, "_hop_rates", lambda *args: pytest.fail("hopped a probe the solve refused"))
    d, reached = _stream_derivation()
    c, probe = _mhc_raise(d)
    rows, unreached = solve._probed_rows(provenance.along_ray(d, {"width": 1}), probe)
    (why,) = unreached
    assert rows is None and unreached[why] == solve.REFUSED
    assert why.startswith("copy deviations along n are refused: the sweep's map is not extractable at the delta rule "
                          "of res: ")
    own = [r for key, rs in reached.items() if c in d.crossovers[key] for r in rs if r.crossover == c]
    assert own and len(own) == sum(c in cs for cs in d.crossovers.values())
    assert all(r.direction == MIXED and r.why == f"its raised probe's sweep does not settle: {why}" for r in own)
    assert CYCLE_RATE not in d.reach_stated("width")


def test_hops_of_a_raise_lifting_a_gain_one_cycle_read_its_rise_per_hop():
    """`_hop_rates` on the mHC stream's raised W_res deviation claim, hopped from the unprobed fixed point: each hop
    adds the raised mixing change once (hyper_residual's change rule reads the mixing's change acting on the stream's
    own change, `FIXED_SUM_ANNIHILATION`), so the res and collapse changes rise by 1 per unit of the claim a hop. A
    cycle's reach carries that growth (`crossover.CYCLE_RATE`) and is a path mix (`PATH_MIX`), with no one-pass law."""
    d = _shared_stream()
    c, probe = _mhc_raise(d)
    along = provenance.along_ray(d, {"width": 1})
    base, _ = solve._probed_rows(along, None)
    rows, grew, why = solve._hop_rates(along, solve._fixed_point(along), probe)
    assert {("delta", "res"), ("delta", "collapse")} <= grew
    assert rows["delta", "res"] == base["delta", "res"] + PROBE * (c.leading - c.dropped)
    cycle = Reach(c, LOWERS, Fraction(1), cycle=True)
    assert cycle.mixed
    with pytest.raises(ValueError, match="growth per hop"):
        Reach(c, MIXED, None, "a test", cycle=True)
    with pytest.raises(ValueError, match="path mix"):
        cycle.law()


def _run_copy_deviations(derive, wrap=None):
    """The mHC stream's (``derive``'s) copy deviations (`copies.deviations`, with `copies.deviation_pass` replaced by
    ``wrap`` of it if given) on a fresh context; the context."""
    along = provenance.along_ray(derive(), {"width": 1})
    graph, scales = along.graph, along.scales
    (flow,) = copies.flows(graph)
    updates = {name: scales[name].mu for name in flow.per_copy}
    ctx, fwd, change, _ = solve._sweep(graph, scales, along.assumptions, along.evaluated_factors)
    with pytest.MonkeyPatch.context() as patch:
        if wrap:
            patch.setattr(copies, "deviation_pass", wrap(copies.deviation_pass))
        copies.deviations(graph, flow, fwd, change, scales, updates, ctx)
    return ctx


def _growing(real):
    """``real`` with each trained part also at least its last sweep's plus n: no finite fixed point."""
    def grown(graph, flow, fwd, change, scales, updates, ctx, previous):
        parts = real(graph, flow, fwd, change, scales, updates, ctx, previous)
        return {t: (init, mono_max([v for v in (trained, previous[t][1] + Mono.of(width=1) if t in previous
                                                and previous[t][1] is not None else None) if v is not None]))
                for t, (init, trained) in parts.items()}
    return grown


def test_copy_deviations_the_exact_solve_refuses_unsettle_the_mhc_stream_s_context():
    """A deviation growing by n a sweep on the mHC stream: past the plain sweeps the solve cannot extract the map (res'
    change rule reads a swept deviation), so the context is unsettled with that refusal as the reason, no sweep going
    on."""
    ctx = _run_copy_deviations(_stream, _growing)
    assert ctx.settled is False
    (reason,) = [i for i in ctx.issues if i.startswith("copy deviations along n")]
    assert reason.startswith("copy deviations along n are refused: the sweep's map is not extractable at the delta "
                             "rule of res: a read of ")


def test_a_failing_hop_names_its_cause(monkeypatch):
    """A raised probe derived to diverge (planted: `_planted_raise`) whose hops fail leaves its rows mixed, naming
    the failure."""
    def failing(*args):
        raise DerivationError("a test failure")

    _planted_raise(monkeypatch, solve.DIVERGES)
    monkeypatch.setattr(solve, "_hop_rates", failing)
    reached = derive_for(head(), ADAM).crossover_reach("width")
    assert reached and all(r.direction == MIXED and r.why == "its raised probe's hops fail (a test failure)"
                           for rs in reached.values() for r in rs)


T = Mono.of(t=1)


def _divergent_and_capped(x, y):
    """The review's map: x grows for good, y grows until a cap far beyond the trail (`solve.PROBE_HOPS`)."""
    return x + T, mono_min([y + T, T * 100])


def _affine(x, y):
    return x + T, y


def _type_tested(x, y):
    """A hop telling a monomial from an envelope on a growing scale: refused on a free axis (`exponents.is_mono`)."""
    return x + T if is_mono(y) else x, y + T


def _stub_hop(step, certified=True):
    """A `solve._hop` whose state is the stream changes x, y, mapped by ``step``, and whose rows are those changes."""
    def hop(along, state, like, checking=True):
        x, y = step(state[0]["s"]["x"], state[0]["s"]["y"])
        ctx = SimpleNamespace(deviation_parts={}, certified_map=certified and bool(freed()))
        return {"s": {"x": x, "y": y}}, {}, ctx, {("delta", "x"): x, ("delta", "y"): y}
    return hop


def _stub_hops(monkeypatch, step, certified=True):
    """`solve._hop_rates` from x = y = t^0 hopped by `_stub_hop` (the certificate's run included)."""
    monkeypatch.setattr(solve, "_hop", _stub_hop(step, certified))
    start = ({"s": {"x": ONE, "y": ONE}}, {}, SimpleNamespace(deviation_parts={}), {("delta", "x"): ONE,
                                                                                   ("delta", "y"): ONE})
    return solve._hop_rates(None, start, ({}, -PROBE))


def test_hops_growing_only_until_a_cap_beyond_the_trail_are_not_certified(monkeypatch):
    """The trail's 32 hops show x and y both rising by 1 a hop; the certificate's period run from "last + k periods"
    gives y = min(y + k + 1, t^100), not y + k + 1: the growth does not persist, so no row is read as a cycle's (x's
    growth alone does not make the state's orbit affine)."""
    hopped = _stub_hops(monkeypatch, _divergent_and_capped)
    assert ("delta", "y") not in hopped[1] and not hopped[1]
    assert hopped.rates is None and hopped.why.startswith(
        "the growth is not certified to persist: a period of hops does not advance the state by its growth")


def test_hops_of_an_affine_map_are_certified_with_their_rate_per_hop(monkeypatch):
    """x grows by t a hop for good: certified (no `CYCLE_PERSISTS`), x read at its base slope plus 1, y settled."""
    assert _stub_hops(monkeypatch, _affine) == solve._Hops({("delta", "x"): 1, ("delta", "y"): 0}, {("delta", "x")})


def test_a_period_two_orbit_reads_a_settled_row_only_where_its_phases_agree(monkeypatch):
    """Period 2. z alternating t^0, t (rising x by z each hop): z does not rise over the period but its slope is 0 at
    one hop and 1 at the other, so the probe has no one raised reading. x, y swapped and x raised by t each hop: both
    rise by t a period from different phases' offsets, each read at 1/2 a hop, and a settled row w at t every hop is
    read at 1."""
    def alternating(x, z):
        return x + z, T - z
    hopped = _stub_hops(monkeypatch, alternating)
    assert hopped.rates is None and not hopped.grown
    assert hopped.why == ("row ('delta', 'y') does not rise over a period but its slope differs between the period's "
                          "hops: 1, 0")

    real = _stub_hop(lambda x, y: (y + T, x))

    def with_settled(*args, **kwargs):
        streams, deviations, ctx, rows = real(*args, **kwargs)
        return streams, deviations, ctx, {**rows, ("delta", "w"): T}
    monkeypatch.setattr(solve, "_hop", with_settled)
    start = ({"s": {"x": ONE, "y": ONE}}, {}, SimpleNamespace(deviation_parts={}), {("delta", "x"): ONE,
                                                                                   ("delta", "y"): ONE})
    assert solve._hop_rates(None, start, ({}, -PROBE)) == solve._Hops(
        {("delta", "x"): HALF, ("delta", "y"): HALF, ("delta", "w"): 1}, {("delta", "x"), ("delta", "y")})


def test_a_row_not_one_monomial_in_the_periods_refutes_the_hops(monkeypatch):
    """The state grows affinely but a row reads max(x, t^100): flat at t^100 until x crosses it, rising after, so not
    one monomial in the periods."""
    real = _stub_hop(_affine)

    def capped_row(*args, **kwargs):
        streams, deviations, ctx, rows = real(*args, **kwargs)
        return streams, deviations, ctx, {**rows, ("delta", "x"): mono_max([rows["delta", "x"], T * 100])}
    monkeypatch.setattr(solve, "_hop", capped_row)
    start = ({"s": {"x": ONE, "y": ONE}}, {}, SimpleNamespace(deviation_parts={}), {("delta", "x"): T * 100,
                                                                                   ("delta", "y"): ONE})
    hopped = solve._hop_rates(None, start, ({}, -PROBE))
    assert hopped.rates is None and hopped.why.startswith(
        "the growth is not certified to persist: row ('delta', 'x') is not one monomial")


@pytest.mark.parametrize("step, certified, cause", [
    (_type_tested, True, "the hop's map is not extractable at a read: a type test of"),
    (_affine, False, "the hop is not the engine's propagation: its map is not certified")])
def test_hops_whose_map_is_not_extractable_keep_the_trail_s_reading_sampled(monkeypatch, step, certified, cause):
    """Neither certified nor refuted: the trail's rows' reading (`solve._periodic_rates`), its cause kept for
    `CYCLE_PERSISTS`."""
    hopped = _stub_hops(monkeypatch, step, certified)
    rates = {("delta", "x"): 1, ("delta", "y"): 1 if step is _type_tested else 0}
    assert hopped.rates == rates and hopped.grown == {key for key, rate in rates.items() if rate}
    assert hopped.why.startswith(cause)


def _hopping_head(monkeypatch, step):
    """The head's derivation, each raised probe of its width reach derived to diverge (`_planted_raise`) and hopped
    from x = y = t^0 by ``step`` (`_stub_hop`), x added to the head's change and y to W1's."""
    _planted_raise(monkeypatch, solve.DIVERGES)
    real, real_hop, stub, base = solve._fixed_point, solve._hop, _stub_hop(step), {}

    def fixed_point(along):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(solve, "_hop", real_hop)
            _, deviations, ctx, rows = real(along)
        base.update(rows)
        return {"s": {"x": ONE, "y": ONE}}, deviations, ctx, rows

    def hop(along, state, like, checking=True):
        streams, deviations, ctx, rows = stub(along, state, like, checking)
        return streams, deviations, ctx, {**base, ("delta", "head"): base["delta", "head"] + rows["delta", "x"],
                                          ("delta", "W1"): base["delta", "W1"] + rows["delta", "y"]}
    monkeypatch.setattr(solve, "_fixed_point", fixed_point)
    monkeypatch.setattr(solve, "_hop", hop)
    return derive_for(head(), ADAM)


def _hopped_head(monkeypatch, step):
    """(`_hopping_head`, its width reach)."""
    d = _hopping_head(monkeypatch, step)
    return d, d.crossover_reach("width")


@pytest.mark.parametrize("step", [_divergent_and_capped, _affine, _type_tested])
def test_the_reach_reads_hops_certified_sampled_or_not_at_all(monkeypatch, step):
    """Refuted hops give no reading, naming why; certified ones mark the growing rows' reach a cycle's on
    `CYCLE_RATE`; ones whose map is not extractable do too, and mark every reach read with them sampled, on
    `CYCLE_PERSISTS` as well."""
    d, reached = _hopped_head(monkeypatch, step)
    reaches = [r for rs in reached.values() for r in rs]
    if step is _divergent_and_capped:
        cause = ("its hops give no reading: the growth is not certified to persist: a period of hops does not advance "
                 "the state")
        assert reaches and all(r.direction == MIXED and cause in r.why for r in reaches)
        assert CYCLE_RATE not in d.reach_stated("width") and not any(r.cycle for r in reaches)
        return
    sampled = step is _type_tested
    assert {key for key, rs in reached.items() if any(r.cycle for r in rs)} == (
        {("delta", "head"), ("delta", "W1")} if sampled else {("delta", "head")})
    assert all(r.sampled == sampled for r in reaches)
    assert CYCLE_RATE in d.reach_stated("width") and (CYCLE_PERSISTS in d.reach_stated("width")) == sampled


def _grown_and_raised_flat(x, y):
    """The review's trail: x grows by t a hop (through a type test: not extractable), y jumps to t and stays."""
    return x + T if is_mono(x) else x, T


@pytest.mark.parametrize("copy_of", COPIES.values(), ids=COPIES)
def test_a_copy_s_sampled_reach_leaves_the_original_to_state_its_own_sample(monkeypatch, copy_of):
    """As above for hops read sampled (`_type_tested`): the original's reach states `CYCLE_PERSISTS` too (7a4ea21:
    dropped)."""
    d = _hopping_head(monkeypatch, _type_tested)
    twin = copy_of(d)
    assert CYCLE_PERSISTS in twin.reach_stated("width") and d.memo.reach == {}
    assert CYCLE_PERSISTS in d.reach_stated("width")


def test_a_sampled_reading_marks_a_settled_row_s_reach_sampled_too(monkeypatch):
    """Sampled hops (`_grown_and_raised_flat`) grow the head's change, a cycle's reach; W1's change settles one slope
    above its base: not a cycle, but read off the same trail, so its reach is sampled too, on `CYCLE_PERSISTS`."""
    d, reached = _hopped_head(monkeypatch, _grown_and_raised_flat)
    assert any(r.cycle and r.sampled for r in reached["delta", "head"])
    assert reached["delta", "W1"] and all(r.sampled and not r.cycle for r in reached["delta", "W1"])
    assert CYCLE_PERSISTS in d.reach_stated("width")


def test_periodic_rates_read_growth_per_period():
    """`solve._periodic_rates`: a growing row reads its base slope plus its growth per hop (over its period) and is
    returned in the growing set, a settled row its slope where it is one at every hop of the period (else no
    reading)."""
    base = {"a": 5, "b": 7}
    rising = [{"a": n, "b": 3} for n in range(14)]
    assert solve._periodic_rates(rising, base) == solve._Hops({"a": 6, "b": 3}, {"a"})
    stepped = [{"a": 2 * (n // 2), "b": 3} for n in range(14)]
    assert solve._periodic_rates(stepped, base) == solve._Hops({"a": 6, "b": 3}, {"a"})
    assert solve._periodic_rates([{"a": 4, "b": 3}] * 14, base) == solve._Hops({"a": 4, "b": 3}, set())
    alternating = [{"a": 2 * (n // 2), "b": n % 2} for n in range(14)]
    assert solve._periodic_rates(alternating, base) == solve._Hops(None, set(), (
        "row b does not rise over a period but its slope differs between the period's hops: 0, 1"))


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
    assert no_base == solve._Hops({"a": 13}, {"a"})
    target = next(iter(derive_for(head(), ADAM).crossovers["delta", "head"]))
    reached = reach(target, None, None, no_base.rates["a"], None)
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
