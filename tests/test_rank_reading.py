"""The shared rank reading (`calculus.read_rank`) of every transform with ``rank="auto"``: r = min(R, b_in, b_out) in
the limit, the regime of the term of smallest exponent, and the crossover above which it takes over from a term
smaller at the declared base counts, carried by the derivation at the use's change row with its premise stated.
Expected values come from the declared counts through a two-term oracle (`_expected`), independent of the engine's
walk."""
from tensor_engine.objectives import CROSS_ENTROPY
import json
import math
from dataclasses import replace
from fractions import Fraction

import numpy as np
import mpmath as mp
import pytest

from tensor_engine import Mono, derive_for, parameterize, primitives, rules
from tensor_engine.parameterization import COEFFICIENTS
from tensor_engine.errors import DerivationError
from tensor_engine.claims import FLAT_UPDATE_ACTION
from tensor_engine.assumptions import BALANCED_EXPOSURE, ROUTED_SELECTION, ExactRank, Structure
from tensor_engine.calculus import (ADAM, INPUT_SET_DRIFT, LAG_LIFT, MUON, RANK_READING, Assignment, Chain,
                                    Elementwise, Grafted, Kronecker, Orthogonal, Rotated, Sphere, Wrapper, _ONE_TERM,
                                    _lifted_crossings, _outer_products, counted_rank, read_rank)
from tensor_engine.crossover import DIAGNOSTIC_CROSSOVER_CONSTANT, BaseCount, crossovers
from tensor_engine.dual import Dual
from tensor_engine.exponents import ONE, mono_min
from tensor_engine.graph import Graph
from tensor_engine.param_geometry import (UNRECORDED, ParamGeometry, Share, is_matrix, is_vector, param_geometry,
                                          routed_share)
from tensor_engine.rules_data import export_rules, load_rules
from tensor_engine.update_norms import SIGN_TERM_COUNT, Balanced, PostSecondMoment, SignOrthogonal, UnitRMS
from tests.cached import cache
from tests.test_lag_count import lift_bounds

FAN = 64            # the hidden matrix W's base fans
FEW, MANY = 16, 256     # R below and above them


def _graph(base_uses: int | None, uses=ONE):
    """Dense input (8) -> W_in -> W (FAN x FAN, width) -> head (8); every use counted ``base_uses`` at the base,
    growing like ``uses``."""
    g = Graph(uses=uses)
    d_in, d, out = g.dim("in", base_size=8), g.dim("d", width=1, base_size=FAN), g.dim("out", base_size=8)
    h = g.act(g.linear(g.input("x", d_in, encoding="dense"), d, "W_in", base_uses=base_uses), "relu", name="h0")
    h = g.act(g.linear(h, d, "W", base_uses=base_uses), "relu", name="h1")
    g.loss(g.linear(h, out, "head", base_uses=base_uses))
    return g


@cache
def _rank_derivation(base_uses, transform=Orthogonal(rank="auto")):
    return derive_for(_graph(base_uses), Chain(transform))


def _muon_ends(uses):
    """Muon's lag lift interval at ``uses`` directions per lag (checked against its partial counts and execution in
    tests/test_lag_count.py)."""
    return lift_bounds(Orthogonal(), uses)


def _muon_lift(uses):
    """The interval's high end (the stationary L where the partial counts stay below it)."""
    return _muon_ends(uses)[1]


GRID = 2 ** (np.arange(0, 24 * 64 + 1) / 64)       # ratios 1 .. 2^24 in steps of 2^(1/64): the oracle's resolution


def _step_one(r, e_r, fan, e_fan, derived):
    """[(holds, ratio)] bounding where ``derived`` holds along an axis, r = min(R, fan) of two monomial terms, closed
    form."""
    (b0, e0), (b1, e1) = sorted([(r, e_r), (fan, e_fan)], key=lambda t: (t[0], t[1]))
    if e1 >= e0:
        return [] if derived == e0 else [("below", 1.0)]
    meet = (b1 / b0) ** (1 / float(e0 - e1))
    return [("below", meet)] if derived == e0 else [("above", meet)] if derived == e1 else [("below", 1.0)]


def _two_terms(r, e_r, fan, e_fan, derived, lift):
    """[(holds, ratio, constant)] bounding where the exponent ``derived`` holds along an axis, r = min(lift(R) R, fan)
    of two terms, scanned on `GRID`: the first stretch of ``derived`` ends in "below", the last starts with "above"; the
    constant the lift at the meeting (independent of the engine's bracketing)."""
    uses = r * GRID ** float(e_r)
    lifted = np.array([lift(u) for u in uses]) * uses
    exps = np.where(lifted <= fan * GRID ** float(e_fan), e_r, e_fan)
    holds = exps == derived
    if not holds.any():
        return [("below", 1.0, lift(r))]
    out = []
    first = int(np.argmax(holds))
    if not holds[first:].all():
        end = first + int(np.argmin(holds[first:]))
        out.append(("below", GRID[end], lift(uses[end])))
    start = len(holds) - 1 - int(np.argmax(holds[::-1]))     # the last stretch's start
    while start > 0 and holds[start - 1]:
        start -= 1
    if start > 0:
        out.append(("above", GRID[start], lift(uses[start])))
    return out


def _limit_is_uses(r, uses, fan, size) -> bool:
    """Whether R (base ``r``, scale ``uses``) is the smaller of min(R, fan) in the limit: exponent-wise below the fan,
    or of its scale and at most its base."""
    assert uses.le(size) or size.le(uses), "incomparable terms have no one limit"
    return uses.le(size) and (uses != size or r <= fan)


def _expected(geometry, ends=None):
    """(rank, {(axis, holds, regime): (ratio, constant)}) of W's r = min(R, fan) (its two fans equal): the term smaller
    in the limit, R's size (exactly) or "full", with that term's exponent per axis. Step one reads R (constant 1); past
    it R is L R for L at either end of ``ends(R)``, and the most conservative bound holds per side; one "any" where
    they coincide. ``ends`` None (undetermined): past step one R moves by an unknown factor: an "above" where the
    other term, of larger exponent, may undercut the limit's, unknown (None); the step-one bound otherwise."""
    r, fan = geometry.base_uses, geometry.base_fan_out
    assert geometry.base_read_fan_in == fan and geometry.read_fan_in == geometry.fan_out
    uses_limit = _limit_is_uses(r, geometry.uses, fan, geometry.fan_out)
    crossings = {}
    for axis in sorted(geometry.uses.axes | geometry.fan_out.axes):
        e_r, e_fan = geometry.uses.get(axis), geometry.fan_out.get(axis)
        derived = e_r if uses_limit else e_fan
        at_one = [(h, x, 1.0) for h, x in _step_one(r, e_r, fan, e_fan, derived)]
        if ends:
            later = at_one + [crossing for end in (0, 1) for crossing in
                              _two_terms(r, e_r, fan, e_fan, derived, lambda u, end=end: ends(u)[end])]
        else:           # the other term's exponent, against the limit's (R moved, or the fan with R moved)
            other = e_fan if uses_limit else e_r
            later = [("above", None, None)] if other > derived else at_one
        for holds, pick, unknown in (("above", max, math.inf), ("below", min, -math.inf)):
            ones = [(x, constant) for h, x, constant in at_one if h == holds]
            pasts = [(x, constant) for h, x, constant in later if h == holds]
            one = pick(ones, key=lambda pair: pair[0]) if ones else None
            past = pick(pasts, key=lambda pair: unknown if pair[0] is None else pair[0]) if pasts else None
            if (one is not None and past is not None and None not in past and past[1] <= 1.0
                    and one[0] <= past[0] <= one[0] * 2 ** (1 / 64)):
                past = one          # a lift of at most one at the meeting moves nothing; the scan rounds it up
            if one is not None and one == past:
                crossings[axis, holds, "any"] = one
                continue
            if one is not None:
                crossings[axis, holds, "step one"] = one
            if past is not None:
                crossings[axis, holds, "past step one"] = past
    unlifted_one = r == 1 and geometry.uses == ONE and ends is not None and ends(r)[1] == 1
    rank = "one" if unlifted_one else ExactRank(geometry.uses) if uses_limit else "full"
    return rank, crossings


def _matches(found, expected):
    """The derivation's rank crossovers {(axis, holds, regime): (ratio, constant)} against the oracle's: step one's
    (and "any") exactly, past step one's to the oracle scan's resolution."""
    assert found.keys() == expected.keys()
    for key, (ratio, constant) in expected.items():
        exact = key[2] != "past step one" or ratio is None
        assert (found[key][0] is None) == (ratio is None), key
        if ratio is not None:
            assert found[key][0] == pytest.approx(ratio, rel=1e-12 if exact else 2 ** (1 / 64) - 1), key
        if constant is None or exact:
            assert found[key][1] == constant, key
        else:
            assert found[key][1] == pytest.approx(constant, rel=1e-2), key


def _read(geometry, lifted_by=Orthogonal()):
    return read_rank(geometry, lifted_by)


def _rank_crossovers(d, tensor="W"):
    return {(c.axis, c.holds, c.regime): (c.crossover, c.constant) for c in d.crossovers.get(("delta", tensor), ())
            if c.claim == RANK_READING.name and c.tensor == tensor}


def _resolved(transform):
    """The rank-reading part of a resolved transform: a graft's direction, a wrapper's inner."""
    if isinstance(transform, Grafted):
        return transform.direction
    return transform.inner if isinstance(transform, Wrapper) else transform


# each with whether its outermost step declares Muon's lag lift (`Transform.lag_lift`): Muon, Dual's
# spectral step and UnitRMS by shape (over either) do; Shampoo's rests on the group's betas, SOAP, a graft
# and a post-moment do not
TRANSFORMS = [(Orthogonal(rank="auto"), True), (Dual(rank="auto"), True), (Kronecker(rank="auto"), False),
              (Rotated(rank="auto"), False),
              (Grafted(Elementwise(damped=False), Kronecker(rank="auto")), False),
              (Grafted(Orthogonal(rank="auto"), Orthogonal(rank="auto")), False),
              (UnitRMS(Orthogonal(rank="auto")), True), (UnitRMS(Orthogonal(rank="auto"), by="actual"), False),
              (UnitRMS(Dual(rank="auto")), True),
              (PostSecondMoment(Orthogonal(rank="auto"), block="rows"), False)]


@pytest.mark.parametrize("base_uses", [FEW, MANY])
@pytest.mark.parametrize("transform,lifts", TRANSFORMS, ids=lambda t: getattr(t, "name", str(t)))
def test_every_rank_reading_transform_reads_the_shared_rank_and_its_crossover(transform, lifts, base_uses):
    graph = _graph(base_uses)
    geometry = param_geometry(graph)["W"]
    rank, crossings = _expected(geometry, _muon_ends if lifts else None)
    step_one = {key[:2] for key in _expected(geometry)[1] if key[2] != "past step one"}
    assert step_one == ({("width", "above")} if base_uses == MANY else set())    # a fixed R above the fan: past it
    optimizer = Chain(transform)
    reading = optimizer.rank_reading(graph.params["W"], geometry)
    assert reading.rank == rank == _resolved(transform.resolved(geometry)).rank
    assert reading.crossings == _read(geometry, transform).crossings
    d = _rank_derivation(base_uses, transform)
    _matches(_rank_crossovers(d), crossings)
    assert {RANK_READING, LAG_LIFT} <= set(d.stated) and {RANK_READING, LAG_LIFT} <= set(d.param_stated["W"])
    rank_crossovers = [c for c in d.crossovers[("delta", "W")] if c.claim == RANK_READING.name]
    assert all(RANK_READING in c.stated for c in rank_crossovers)
    assert all((DIAGNOSTIC_CROSSOVER_CONSTANT in c.conventions) == (c.constant is None) for c in rank_crossovers)
    if lifts and base_uses == FEW:      # 16 R below the fan, L R above it: the lift adds the width crossing
        assert {key for key in crossings if key[:2] not in step_one} == {("width", "above", "past step one")}


def test_dual_lifts_by_muons_response_only_outside_a_max_of_uses():
    """In a max of uses' norms Dual rescales the governing use's step by a gradient-dependent factor: no per-lag
    response; on a plain spectral step, Muon's."""
    geometry = param_geometry(_graph(FEW))["W"]
    dual = Dual(rank="auto")
    assert dual.rank_reading(geometry).lifted_by == replace(dual, uses=geometry.norm.uses) and not geometry.norm.uses
    assert dual.lag_lift == Orthogonal().lag_lift is not None
    assert replace(dual, uses=(geometry.norm,)).lag_lift is None


@pytest.mark.parametrize("base_uses", [FEW, MANY])
def test_a_rank_crossovers_ratio_bounds_the_side_its_exponent_holds_on(base_uses):
    """A min's exponent is exact on its stretch: an "above" crossing's minimum ratio is the crossing itself (0 for a
    tolerance past the exponents' gap), a "below" one bounds the ratio from above only."""
    d = _rank_derivation(base_uses)
    found = [c for c in d.crossovers[("delta", "W")] if c.claim == RANK_READING.name]
    expected = _expected(param_geometry(_graph(base_uses))["W"], _muon_ends)[1]
    assert {(c.holds, c.regime) for c in found} == {(h, regime) for _, h, regime in expected}
    for c in found:
        gap = abs(float(c.leading - c.dropped))
        if c.holds == "above":
            assert c.leading < c.dropped and c.min_ratio(gap / 2) == c.crossover > 1 and c.max_ratio() == math.inf
            assert c.crossed_by(c.crossover / 2, c.crossover) and not c.crossed_by(c.crossover, 2 * c.crossover)
            assert not replace(c, kind="identity").crossed_by(c.crossover / 2, c.crossover)
            with pytest.raises(ValueError, match="dropped exponent exceeds the leading one"):
                replace(c, kind="identity").min_ratio(gap / 2)
        else:
            assert c.leading > c.dropped and c.min_ratio(gap / 2) == 0.0 and c.max_ratio() == c.crossover >= 1
            assert c.crossed_by(1, 2 * c.crossover) and not c.crossed_by(1, c.crossover)
        assert c.min_ratio(gap) == 0.0


def test_an_entrywise_post_moment_checks_its_inner_rank_once_it_is_read():
    """PostSecondMoment's default (entrywise) block refuses a rank-capped flat inner: an "auto" inner constructs, and is
    checked at each parameter's reading. Full rank derives, while fixed and growing flat caps are refused."""
    transform = PostSecondMoment(Orthogonal(rank="auto"))
    graph = _graph(MANY, Mono.of(width=1))       # R ~ n above the fans ~ n: full in the limit
    geometry = param_geometry(graph)["W"]
    rank, crossings = _expected(geometry)        # the post-moment declares no lift
    assert transform.resolved(geometry).inner.rank == rank == "full"
    _matches(_rank_crossovers(derive_for(graph, Chain(transform))), crossings)
    for base_uses, uses in ((1, ONE), (FEW, ONE), (MANY, ONE), (FEW, Mono.of(width=1))):
        graph = _graph(base_uses, uses)
        rank = ExactRank(uses)
        assert _read(param_geometry(graph)["W"]).rank == rank
        with pytest.raises(DerivationError, match="entrywise normalised flat step below full rank is not derived"):
            derive_for(graph, Chain(transform))


@pytest.mark.parametrize("transform", [t for t, _ in TRANSFORMS], ids=lambda t: t.name)
def test_auto_refuses_unknown_base_counts(transform):
    graph = _graph(None)
    with pytest.raises(DerivationError, match="parameter W_in: rank 'auto': unknown base uses per step"):
        derive_for(graph, Chain(transform))


@pytest.mark.parametrize("transform", [Kronecker, Rotated])
def test_auto_refuses_blocks(transform):
    """A block's rank is min(R, b_in, b_out) over the block's fans, which carry no base size to read it at."""
    block = (Mono.of(width=1), ONE)
    with pytest.raises(ValueError, match="rank 'auto' with block .*no base size"):
        transform(rank="auto", block=block)
    assert transform(rank="one", block=block).rank == "one"


@pytest.mark.parametrize("optimizer", [
    Assignment([(is_vector, ADAM, None), (is_matrix, Chain(Orthogonal(rank="auto")), None)], "assigned"),
    Sphere(Chain(Orthogonal(rank="auto")))], ids=lambda o: o.name)
def test_assignments_delegate_the_reading_to_each_parameters_optimizer(optimizer):
    graph = _graph(MANY)
    geometry = param_geometry(graph)
    expected = _read(geometry["W"], Orthogonal(rank="auto"))
    assert optimizer.rank_reading(graph.params["W"], geometry["W"]) == expected
    _matches(_rank_crossovers(derive_for(graph, optimizer)), _expected(geometry["W"], _muon_ends)[1])


def _geometry(fan_in, fan_out, uses, bases):
    """A hand-built geometry: scales and base counts (fan_in, fan_out, uses)."""
    return ParamGeometry(fan_in, fan_out, uses=uses, base_fan_in=bases[0], base_fan_out=bases[1], base_uses=bases[2])


def test_ties_at_the_base_read_the_term_smallest_along_every_axis():
    """Tied at the base, the term of smallest exponent reads, R first among equal ones: fixed and growing R each read
    their own exponent, with no crossover."""
    n = Mono.of(width=1)
    fixed = _read(_geometry(n, n, ONE, (FAN, FAN, FAN)))
    assert (fixed.rank, fixed.base, fixed.crossings) == (ExactRank(ONE), FAN, ())
    grown = _read(_geometry(n, n, n, (FAN, FAN, FAN)))
    assert (grown.rank, dict(grown.limits)["width"].input, grown.crossings) == (ExactRank(n), "uses", ())


@pytest.mark.parametrize("base_uses", [FEW, FAN, MANY])
def test_terms_smallest_along_different_axes_read_their_envelope(base_uses):
    """R growing along batch and the fans along width: in the limit R is the smaller along width, a fan along batch,
    whatever their base sizes, so r is min(B, n) on every ray (fixed along each axis alone, ~ t on the joint one). Each
    axis's regime starts where its limit's term passes the other: along batch at FAN / R if R starts below the fans,
    along width at R / FAN if above."""
    n, batch = Mono.of(width=1), Mono.of(batch=1)
    reading = _read(_geometry(n, n, batch, (FAN, FAN, base_uses)))
    assert reading.rank == ExactRank(mono_min((batch, n))) and dict(reading.derived) == {"batch": 0, "width": 0}
    assert {axis: term.input for axis, term in reading.limits} == {"batch": "fan_in", "width": "uses"}
    assert reading.rank.r.at({"batch": Fraction(1), "width": Fraction(1)}) == 1
    expected = ([("batch", "above", FAN / base_uses)] if base_uses < FAN else
                [("width", "above", base_uses / FAN)] if base_uses > FAN else [])
    assert [(c.axis, c.holds, c.ratio) for c in reading.crossings] == expected


def test_a_fixed_r_above_fans_growing_at_different_rates_holds_past_the_last_meeting():
    """A fixed R (2048) above both fans at the base, fan_out ~ n^2 (base 4) and fan_in ~ n (64): r is R in the limit
    (exponent 0), holding above fan_in's meeting at 2048 / 64 = 32, the later one (fan_out's is at 512^(1/2)), and the
    transform and a flat update's gain read it."""
    g = Graph(uses=ONE)
    d, wide = g.dim("d", width=1, base_size=64), g.dim("o", width=2, base_size=4)
    h = g.act(g.linear(g.input("x", g.dim("in", base_size=8), encoding="dense"), d, "W_in", base_uses=2048), "relu",
              name="h0")
    h = g.act(g.linear(h, wide, "W", base_uses=2048), "relu", name="h1")
    g.loss(g.linear(h, g.dim("out", base_size=8), "head", base_uses=2048))
    geometry = param_geometry(g)["W"]
    reading = _read(geometry)
    assert (reading.rank, reading.base, dict(reading.limits)["width"].input, reading.derived) == (
        ExactRank(ONE), 4, "uses", (("width", 0),))
    (above,) = reading.crossings
    assert (above.axis, above.holds, above.derived, above.other) == ("width", "above", 0, 1)
    assert above.ratio == pytest.approx(2048 / 64) and [c.input for c in above.counts] == ["fan_in", "uses"]
    _reads_exactly(geometry, ONE)


def _reads_exactly(geometry, r):
    """Every rank-reading transform's counted rank is r, and a flat update's gain the claim's term at rank r."""
    fi, fo = geometry.read_fan_in, geometry.fan_out
    for transform, _ in TRANSFORMS:
        cap = _resolved(transform.resolved(geometry)).cap
        assert counted_rank(cap, fi, fo) == r, transform.name
        assert rules.update_gains(fi, fo, Structure.FLAT, rank=cap) == FLAT_UPDATE_ACTION.restricted((0,)).exponent(
            update=ONE, fan_in=fi, rank=r, x=ONE)


@pytest.mark.parametrize("rates,base_uses", [((1, 1), 8), ((2, 1), 8), ((2, 1), 4 * FAN)])
def test_a_joint_ray_reads_the_limit_of_its_projected_counts(rates, base_uses):
    """R ~ seq and fans ~ width read min(seq, n); projected onto the ray seq = t^a, width = t^b (`Graph.along`) that is
    one term's: at equal rates R (8 below the fans' 64) reads exactly; R growing faster reads "full" above where it
    meets the fans (8 t^2 = 64 t at t = 8), and so does one above them at the base (no crossover). The derivation's
    crossovers are the oracle's."""
    graph = _graph(base_uses, Mono.of(seq=1))
    assert _read(param_geometry(graph)["W"]).rank == ExactRank(mono_min((Mono.of(seq=1), Mono.of(width=1))))
    projected = graph.along({"seq": Fraction(rates[0]), "width": Fraction(rates[1])})
    geometry = param_geometry(projected)["W"]
    rank, crossings = _expected(geometry, _muon_ends)
    reading = _read(geometry)
    assert reading.rank == rank == (ExactRank(Mono.of(t=1)) if rates == (1, 1) else "full")
    assert [(c.holds, c.ratio) for c in reading.crossings] == ([("above", 8.0)] if (rates, base_uses) == ((2, 1), 8)
                                                               else [])
    _matches(_rank_crossovers(derive_for(projected, Chain(Orthogonal(rank="auto")))), crossings)


def test_a_fixed_count_bounds_fans_growing_along_different_axes_on_every_ray():
    """R = 256 fixed above fan_in ~ width and fan_out ~ heads (128 each at the base): along each axis alone the other
    fan is fixed below R, so each axis's limit is a fan, but on the joint ray both fans grow past R. r is R's fixed
    count on every ray, not "full"; the full-rank check refuses the same fixed count as a distinct-input cap there."""
    from tensor_engine.calculus import full_rank_reading
    width, heads = Mono.of(width=1), Mono.of(heads=1)
    geometry = _geometry(width, heads, ONE, (128, 128, 256))
    reading = _read(geometry)
    assert {axis: term.input for axis, term in reading.limits} == {"heads": "fan_in", "width": "fan_out"}
    assert reading.rank == ExactRank(ONE)
    capped = replace(geometry, uses=width, base_uses=None, input_sets=((ONE, 256),))
    assert capped.input_set == (ONE, 256)
    with pytest.raises(DerivationError, match="rank 'full' .* below both fans in the limit on the ray"):
        full_rank_reading(capped)


@pytest.mark.parametrize("transform", [Orthogonal(rank="auto"), Kronecker(rank="auto")], ids=lambda t: t.name)
def test_an_envelope_reading_derives_as_the_cap_it_is(transform):
    """R ~ seq against fans ~ width reads min(seq, n): derived and parameterised on the declared counts, the rules'
    coefficients are those of the declared cap seq on undeclared counts, whose counted rank is the same envelope (the
    reading alone carries its crossovers, `rank_crossovers`)."""
    seq = Mono.of(seq=1)
    declared, undeclared = _graph(8, seq), _graph(None, seq)
    auto = Chain(transform)
    capped = Chain(replace(transform, rank=seq))
    d = derive_for(declared, auto)
    assert dict(d.assumptions.update_ranks)["W"] == ExactRank(mono_min((seq, Mono.of(width=1))))
    read, given = parameterize(d, auto), parameterize(derive_for(undeclared, capped), capped)
    assert {name: [getattr(r, c) for c in COEFFICIENTS] for name, r in read.items()} == {
        name: [getattr(r, c) for c in COEFFICIENTS] for name, r in given.items()}


@pytest.mark.parametrize("transform,past", [(Orthogonal(rank="auto"), set()),
                                            (Kronecker(rank="auto"), {("seq", "above", "past step one")})],
                         ids=["muon", "shampoo"])
def test_a_fixed_fan_tied_by_a_count_growing_elsewhere_is_full(transform, past):
    """R = 8 seq against W_in's fixed fan-in 8 (and the head's fixed fan-out 8): tied along width, but R only grows
    along seq, so the fixed fan is r on every ray: "full", with no crossover at step one and none along width at any
    step. Past step one Muon's lift (at least one here) keeps R above the fan; Shampoo's undetermined lift may lower R
    below it, so along seq its regime starts at an unknown ratio."""
    geometry = param_geometry(_graph(8, Mono.of(seq=1)))
    for name in ("W_in", "head"):
        reading = transform.rank_reading(geometry[name])
        assert (reading.rank, reading.crossings) == ("full", ()), name
        assert {(c.axis, c.holds, regime) for c, _, regime in reading.bounds} == past, name


@pytest.mark.parametrize("fan_in", [100, 10 ** 6])
def test_a_lifted_r_past_a_fan_at_the_base_adds_an_above_crossing_past_step_one(fan_in):
    """A fixed R (50) is smallest at the base against fan_out ~ n (64) and a fixed fan_in: r = 50 holds at every ratio
    at step one. Lifted, L R passes fan_out at the base, which is then r until it meets min(L R, fan_in): the derived
    exponent 0 holds only above there, past step one (constant L where it meets L R, counts unlifted)."""
    reading = _read(_geometry(ONE, Mono.of(width=1), ONE, (fan_in, 64, 50)), Orthogonal(rank="auto"))
    assert (reading.rank, reading.crossings) == (ExactRank(ONE), ())
    (above,) = reading.crossovers_at("W")
    lift = _muon_lift(50)
    meets = min(lift * 50, fan_in)
    assert lift * 50 > 100 and (above.holds, above.regime) == ("above", "past step one")
    assert above.crossover == pytest.approx(meets / 64, rel=1e-12)
    assert [c.input for c in above.base] == ["fan_out", "uses" if meets < fan_in else "fan_in"]
    assert above.constant == (pytest.approx(lift) if meets < fan_in else 1.0)
    assert all(c.base == 50 for c in above.base if c.input == "uses")
    assert not above.applies(1) and above.applies(2)
    with pytest.raises(ValueError, match="steps count from 1"):
        above.applies(0)


def test_a_lift_interval_bounds_the_above_side_by_its_high_end_past_step_one():
    """fan_out ~ n (base 4) below a fixed R = 11 and a fixed fan_in: r is R in the limit, holding above where fan_out
    meets it at 11 / 4. Muon's partial lift at R = 11 dips below 1 and rises above it (`lift_bounds`), so past step one
    R lies anywhere in [L_lo, L_hi] 11: the conservative end of the above side is L_hi 11 / 4 (constant L_hi), not the
    earlier L_lo 11 / 4."""
    low, high = _muon_ends(11)
    reading = _read(_geometry(ONE, Mono.of(width=1), ONE, (1000, 4, 11)), Orthogonal(rank="auto"))
    first, past = reading.crossovers_at("W")
    assert low < 1 < high and (first.regime, first.holds, first.crossover) == ("step one", "above", 11 / 4)
    assert (past.regime, past.holds) == ("past step one", "above")
    assert past.crossover == pytest.approx(high * 11 / 4, rel=1e-9) and past.constant == pytest.approx(high)


def test_an_undetermined_lift_past_step_one_is_an_unknown_crossover_not_none():
    """R = 4 below the fans (64), fixed: Muon's lift (determined) puts L R past them at the base and adds an "above"
    crossing past step one; Shampoo declares no per-lag response, so the same crossing is there at an unknown ratio,
    which a measurement past step one is taken to cross and one of step 1 is not."""
    graph = _graph(4, ONE)
    (muon,) = _rank_crossovers(derive_for(graph, Chain(Orthogonal(rank="auto")))).items()
    assert muon[0] == ("width", "above", "past step one") and muon[1][0] > 1
    d = derive_for(graph, Chain(Kronecker(rank="auto")))
    assert _rank_crossovers(d) == {("width", "above", "past step one"): (None, None)}
    assert not d.crossed_along("width", (1, 2), step=1).get(("delta", "W"))
    crossed = d.crossed_along("width", (1, 2), step=2)[("delta", "W")]       # W's, and W_in's its change rests on
    assert {c.tensor for c in crossed} == {"W", "W_in"}
    assert all(c.crossover is None and LAG_LIFT in c.under for c in crossed)


def test_a_lifted_crossing_along_rs_own_axis_solves_l_of_r_times_r():
    """R ~ n (base 16) below fans ~ n^2 (base 64): R reads, exponent 1, at every ratio at step one. Lifted, L(R) R
    (not monotone in R) starts above the fans, which overtake it where 64 x^2 = L(16 x) 16 x: the derived exponent
    holds only above there, with L read at that R. Checked against the oracle's scan (`_two_terms`)."""
    n = Mono.of(width=1)
    reading = _read(_geometry(Mono.of(width=2), Mono.of(width=2), n, (64, 64, 16)), Orthogonal(rank="auto"))
    assert reading.crossings == ()
    (above,) = reading.crossovers_at("W")
    ((holds, ratio, constant),) = _two_terms(16, 1, 64, 2, 1, _muon_lift)
    assert (above.holds, above.regime, holds) == ("above", "past step one", "above")
    step = GRID[1] / GRID[0]        # the oracle's grid: the meeting lies within one step below the point it reports
    assert above.crossover == pytest.approx(ratio, rel=step - 1)
    assert above.constant == pytest.approx(constant, rel=abs(_muon_lift(16 * ratio / step) / constant - 1))
    x = above.crossover         # the safe-side boundary of the certified meeting enclosure
    assert 64 * x * x == pytest.approx(_muon_lift(16 * x) * 16 * x, rel=1e-9)


def test_a_lifted_meeting_beyond_the_old_cutoff_keeps_the_varying_lift():
    """The meeting beyond R = 2^40 uses the infinite stationary history at its own R, checked at 80 digits."""
    n = Mono.of(width=1)
    uses = BaseCount("uses", "uses", n, 2 ** 20)
    fan = BaseCount("fan_in", "fan", Mono.of(width=Fraction(5, 4)), 2 ** 12)
    (below,) = _lifted_crossings("width", Fraction(5, 4), (uses, fan), Orthogonal(), 1)
    from tensor_engine.newton_schulz import NEWTON_SCHULZ, NEWTON_SCHULZ_STEPS
    with mp.workdps(80):
        a, b, c = map(mp.mpf, NEWTON_SCHULZ)
        mu = mp.mpf(Orthogonal().momentum)
        h0 = mp.mpf(1 + Orthogonal().momentum)
        norm = h0 ** 2 + mu ** 4 / (1 - mu ** 2)

        def mapped(s):
            for _ in range(NEWTON_SCHULZ_STEPS):
                s = a * s + b * s ** 3 + c * s ** 5
            return s

        def lift(x):
            r = 2 ** 20 * x
            return mp.fsum(mapped(h / mp.sqrt(norm * r)) ** 2
                           for h in [h0, *(mu ** (k + 1) for k in range(1, 1024))]) / mapped(1 / mp.sqrt(r)) ** 2

        root = mp.findroot(lambda s: s / 4 - mp.log(256 * lift(mp.exp(s))), 32 * mp.log(2))
        expected = float(mp.exp(root))
        assert below[0].holds == "below" and below[0].ratio == pytest.approx(expected, rel=1e-9)
        assert below[0].ratio <= mp.exp(root)       # the safe side
        # the constant is the lift's enclosed high end at the crossing, at most its width and the lift's log slope
        # over the log distance to the root away from the 80-digit lift there
        q, lifted = 1 / (2 ** 20 * below[0].ratio), Orthogonal().lag_lift
        high = lifted.enclose(q, q).high
        band = mp.exp(lifted.lipschitz(q) * (root - mp.log(below[0].ratio))) * (1 + mp.mpf(high[1] - high[0]) / high[0])
        assert lift(mp.exp(root)) <= below[1] <= lift(mp.exp(root)) * band
        frozen = (2 ** 8 * _muon_lift(2.0 ** 40)) ** 4
        assert abs(frozen / expected - 1) > 1e-9
    assert below[0].counts == (fan, uses)
    # a shrinking R = 64 / x (a routed share) below the fan at the lift's low end: its stretch ends at one term per
    # step, x = 64, unlifted
    shrinking = BaseCount("uses", "uses", Mono.of(width=-1), 64)
    assert shrinking.base * _muon_ends(shrinking.base)[0] < fan.base
    ((end, constant),) = _lifted_crossings("width", Fraction(-1), (shrinking, fan), Orthogonal(), 0)
    assert (end.holds, end.ratio, end.other, end.counts, constant) == ("below", pytest.approx(shrinking.base), 0,
                                                                       (shrinking, _ONE_TERM), 1.0)


def test_a_measurement_past_step_one_is_bounded_by_the_lifted_crossing_only_there():
    """16 uses below the hidden fan (64), L 16 above it: the lift adds an "above" crossing along width past step one.
    A step-1 measurement over ratios 1..4 crosses nothing; one through a later step crosses the lifted one."""
    d = _rank_derivation(FEW)
    assert not d.crossed_along("width", (1, 2, 4), step=1).get(("delta", "W"))
    (crossed,) = d.crossed_along("width", (1, 2, 4), step=2)[("delta", "W")]
    assert (crossed.regime, crossed.holds) == ("past step one", "above") and crossed.crossover > 4


def test_a_graft_carries_both_parts_crossings():
    """The graft keeps its Muon norm's crossings."""
    geometry = param_geometry(_graph(MANY, ONE))["W"]
    graft = Grafted(Orthogonal(rank="auto"), SignOrthogonal(rank="auto"))
    assert graft.rank_reading(geometry).crossings == _read(geometry, graft).crossings != ()


def test_one_sided_rotation_requires_a_declared_rank_one():
    """One-sided SOAP has no derived lag response to establish its one-coordinate premise."""
    one_sided = Rotated(True, False, rank="auto")
    one, few, many = (param_geometry(_graph(r, ONE))["W"] for r in (1, FEW, MANY))
    full = param_geometry(_graph(MANY, Mono.of(width=1)))["W"]
    assert read_rank(one, None).rank == "one"
    assert Rotated(True, False, rank="one").resolved(one).rank == "one"
    for geometry, rank in ((one, ExactRank(ONE)), (few, ExactRank(ONE)), (many, ExactRank(ONE)), (full, "full")):
        assert _expected(geometry)[0] == _read(geometry, one_sided).rank == rank
        with pytest.raises(DerivationError, match="one-sided SOAP has only the rank-one model"):
            one_sided.resolved(geometry)


def test_sign_orthogonal_reads_the_shared_reading_alone():
    """B (`update_norms.SIGN_TERM_COUNT`): Sign(M) of a fixed term count keeps a Theta(1) stable rank, so "auto" is the
    reading's rank even when the count exceeds the fans at the base."""
    exact, few, many = (param_geometry(_graph(r, ONE))["W"] for r in (1, FEW, MANY))
    assert (_read(exact).rank, _read(few).rank, _read(many).rank) == (ExactRank(ONE),) * 3
    for momentum in (0.0, 0.95):
        for geometry in (exact, few, many):
            sign = SignOrthogonal(rank="auto", momentum=momentum)
            resolved = sign.resolved(geometry)
            expected = "one" if geometry is exact and momentum == 0 else ExactRank(ONE)
            assert resolved.rank == read_rank(geometry, sign).rank == expected
            assert resolved.cap == ONE and SIGN_TERM_COUNT in resolved.assumes
    with pytest.raises(DerivationError, match="unknown base"):
        SignOrthogonal(rank="auto").resolved(param_geometry(_graph(None, ONE))["W"])


@pytest.mark.parametrize("base_uses,momentum", [(4, 0.95), (FEW, 0.0), (MANY, 0.95), (1, 0.95), (1, 0.0)])
def test_sign_orthogonal_carries_the_crossovers_of_its_reading(base_uses, momentum):
    """Its exponents carry the shared reading's crossovers, with an unknown lag-lift boundary past step one except
    for one term without momentum."""
    graph = _graph(base_uses, ONE)
    sign = SignOrthogonal(rank="auto", momentum=momentum)
    d = derive_for(graph, Chain(sign))
    geometry = param_geometry(graph)
    for name in ("W_in", "W", "head"):
        reading = read_rank(geometry[name], sign)
        expected = {(c.axis, c.holds, c.regime): (c.crossover, c.constant) for c in reading.crossovers_at(name)}
        assert _rank_crossovers(d, name) == expected, name
    one_term = (base_uses, momentum) == (1, 0.0)
    assert {RANK_READING, SIGN_TERM_COUNT} <= set(d.param_stated["W"])
    if base_uses == MANY:
        (crossing,) = read_rank(geometry["W"], sign).crossings
        assert (crossing.axis, crossing.holds, crossing.ratio) == ("width", "above", MANY / FAN)
    found = _rank_crossovers(d).items()
    unknown = any(regime == "past step one" and ratio is None for (_, _, regime), (ratio, _) in found)
    assert unknown == (not one_term)


def _vocab_graph(vocab_size: int):
    """Embedding of a one-hot vocab -> norm -> hidden W (FAN x FAN) -> head, R = 1024 per use at the base."""
    g = Graph(uses=Mono.of(batch=1))
    vocab, d = g.dim("vocab", base_size=vocab_size), g.dim("d", width=1, base_size=FAN)
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed", base_uses=1024), "ln")
    g.loss(g.linear(g.act(g.linear(x, d, "W", base_uses=1024), "relu", name="h"), g.dim("out", base_size=8),
                    "head", base_uses=1024))
    return g


def test_vocab_caps_the_rank_through_position_wise_ops():
    """W's inputs take at most V values per step (`input_set`), so with R_base >> V the fixed V is the reading at every
    width (fixed counted rank): below the fans at the base with no crossover, above them holding past the width where
    the fans reach V."""
    small = param_geometry(_vocab_graph(16))["W"]
    assert small.input_set == (ONE, 16)
    reading = _read(small)
    assert (reading.rank, reading.base, reading.crossings) == (ExactRank(ONE), 16, ())
    resolved = Orthogonal(rank="auto").resolved(small)
    assert (resolved.rank, resolved.structure) == (ExactRank(ONE), Structure.FLAT)
    large = param_geometry(_vocab_graph(4 * FAN))["W"]
    (crossing,) = _read(large).crossings
    assert _read(large).rank == ExactRank(ONE)
    assert (crossing.axis, crossing.holds, crossing.ratio) == ("width", "above", 4 * FAN / FAN)
    assert [c.input for c in crossing.counts] == ["fan_in", "input_set"]


def _fixed_vocab_graph(vocab_size: int, base_uses: int = 1024):
    """`_vocab_graph` with W reading the one-hot tokens through a parameter-free op: inputs that do not drift."""
    g = Graph(uses=Mono.of(batch=1))
    d = g.dim("d", width=1, base_size=FAN)
    x = g.act(g.input("tokens", g.dim("vocab", base_size=vocab_size)), "tanh", name="t")
    g.loss(g.linear(g.act(g.linear(x, d, "W", base_uses=base_uses), "relu", name="h"), g.dim("out", base_size=8),
                    "head", base_uses=base_uses))
    return g


@pytest.mark.parametrize("kind", [Balanced, SignOrthogonal])
def test_rank_crossover_reports_an_unknown_lift_when_the_use_count_grows(kind):
    """One fixed distinct input caps rank at the base, where the lag lift exists. Growing uses leave its domain."""
    geometry = param_geometry(_fixed_vocab_graph(1, base_uses=1))["W"]
    transform = kind(rank="auto", momentum=0)
    reading = transform.rank_reading(geometry)
    assert transform.resolved(geometry).rank == reading.rank == "one"
    assert {term.input for _, term in reading.limits} == {"input_set"}     # r along every axis
    assert transform.lag_lift.constant and transform.lag_lift.single_direction     # L = 1, at one direction only
    (crossing,) = reading.crossovers_at("W")
    assert (crossing.axis, crossing.holds, crossing.regime) == ("batch", "above", "past step one")
    assert (crossing.crossover, crossing.constant) == (None, None)
    assert tuple(term.input for term in crossing.base) == ("uses", "input_set")    # r below it, then above


@pytest.mark.parametrize("make", [_vocab_graph, _fixed_vocab_graph])
def test_a_drifting_input_set_is_undetermined_past_step_one_and_a_fixed_one_exact(make):
    """V = 256 above the fans (64), R = 1024 above both: the fixed V, holding above 256 / 64 = 4x along width at step
    one. W's inputs behind a trained embedding drift across the momentum window, so past step one that crossing (V
    moved by an unknown factor) is unknown, `INPUT_SET_DRIFT` stated; raw tokens through a parameter-free op keep V
    exact at every step, and Muon's lift moves only R, which is past V already: one crossing of regime "any"."""
    graph = make(4 * FAN)
    geometry = param_geometry(graph)["W"]
    drifting = make is _vocab_graph
    assert geometry.input_set == (ONE, 4 * FAN) and geometry.input_drifts == drifting
    d = derive_for(graph, Chain(Orthogonal(rank="auto")))
    found = _rank_crossovers(d)
    if drifting:
        assert found == {("width", "above", "step one"): (4.0, 1.0), ("width", "above", "past step one"): (None, None)}
    else:
        assert found == {("width", "above", "any"): (4.0, 1.0)}
    assert (INPUT_SET_DRIFT in d.param_stated["W"]) == drifting
    readings = [c for c in d.crossovers[("delta", "W")] if c.claim == RANK_READING.name]
    geometries = param_geometry(graph)
    assert all((INPUT_SET_DRIFT in c.under) == geometries[c.tensor].input_drifts for c in readings)
    # the embed reads raw tokens: its crossover, carried into W's change, holds at every step
    assert {(c.regime, INPUT_SET_DRIFT in c.under) for c in readings if c.tensor != "W"} == (
        {("any", False)} if drifting else set())


def _blocks(kind: str, vocab_size: int):
    """A lookup -> norm feeding W (FAN x FAN) inside a residual stream's block, a depth stack's block, or as a routed
    member of a stack of 8 (top-2), then a head; every use counted 1024 at the base."""
    g = Graph(uses=Mono.of(batch=1))
    vocab, d = g.dim("vocab", base_size=vocab_size), g.dim("d", width=1, base_size=FAN)
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed", base_uses=1024), "ln")
    if kind == "stream":
        h = g.stream(x, "stream", depth=Mono.of(depth=1))
        up = g.act(g.linear(g.norm(h, "ln_mlp"), d, "W", base_uses=1024), "relu", "act")
        h = g.residual(h, g.linear(up, d, "W_down", base_uses=1024), "res")
    elif kind == "depth_stack":
        stack = g.depth_stack(x, "stack", depth=Mono.of(depth=1))
        h = g.depth_push(stack, g.linear(g.norm(g.depth_read(stack, "read"), "ln_read"), d, "W", base_uses=1024),
                         "push")
    else:
        experts, top = g.dim("experts", base_size=8), g.dim("top", base_size=2)
        scores = g.act(g.linear(x, experts, "gate", base_uses=1024), "sigmoid", "scores")
        h = g.route(scores, g.grouped(x, experts, d, "W", base_uses=1024), experts, top, "routed")
    g.loss(g.linear(h, g.dim("out", base_size=8), "head", base_uses=1024))
    return g


@pytest.mark.parametrize("vocab_size", [1, 4])
@pytest.mark.parametrize("kind", ["stream", "depth_stack", "grouped"])
def test_stacked_blocks_and_members_read_the_vocab_cap(kind, vocab_size):
    """W in a repeated block or a routed member still reads V distinct inputs per step when V caps its rank."""
    geometry = param_geometry(_blocks(kind, vocab_size))["W"]
    assert geometry.input_set == (ONE, vocab_size)
    reading = _read(geometry)
    assert (reading.rank, reading.base) == (ExactRank(ONE), vocab_size)
    resolved = Orthogonal(rank="auto").resolved(geometry)
    assert (resolved.rank, resolved.structure) == (ExactRank(ONE), Structure.FLAT)


def test_incomparable_input_sets_refuse_only_the_reading():
    """W reads two vocabs growing along different axes: a derivation reading no rank runs; "auto" is refused."""
    g = Graph(uses=Mono.of(batch=1))
    d = g.dim("d", width=1, base_size=FAN)
    xs = [g.norm(g.linear(g.input(f"t{i}", vocab), d, f"e{i}", base_uses=1024), f"n{i}")
          for i, vocab in enumerate((g.dim("v0", width=1, base_size=16), g.dim("v1", depth=1, base_size=16)))]
    h = g.add(g.linear(xs[0], d, "W", base_uses=1024), g.linear(xs[1], d, "W1", shared="W", base_uses=1024), "s")
    g.loss(g.linear(h, g.dim("out", base_size=8), "head", base_uses=1024))
    derive_for(g, ADAM)
    with pytest.raises(DerivationError, match="parameter W: distinct-input bounds .* are incomparable"):
        derive_for(g, Chain(Orthogonal(rank="auto")))


def _moe_graph(base_uses: int, experts_grow: bool = False, members: int = 8, selected: int = 2):
    """Dense input -> norm -> a top-``selected`` of ``members`` experts (up, down: FAN x FAN, width) -> head, every use
    counted ``base_uses`` at the base."""
    g = Graph(uses=ONE)
    d, ff = g.dim("d", width=1, base_size=FAN), g.dim("ff", width=1, base_size=FAN)
    experts = g.dim("experts", base_size=members, width=int(experts_grow))
    top = g.dim("top", base_size=selected)
    x = g.norm(g.input("x", d, encoding="dense"), "ln")
    scores = g.act(g.linear(x, experts, "gate", base_uses=base_uses), "sigmoid", "scores")
    hidden = g.act(g.grouped(x, experts, ff, "up", base_uses=base_uses), "relu", "expert_hidden")
    h = g.route(scores, g.grouped(hidden, experts, d, "down", base_uses=base_uses), experts, top, "routed")
    g.loss(g.linear(h, g.dim("out", base_size=8), "head", base_uses=base_uses))
    return g


@pytest.mark.parametrize("base_uses", [4 * FEW, 4 * MANY])
def test_a_routed_member_reads_its_share_of_the_uses(base_uses):
    """An expert's gradient sums over the k / N of the positions that select it (the route's exposure): R is that
    share of the uses, so 4 * FEW uses at top-2 of 8 read FEW, 4 * MANY read MANY (the fixed share, holding past the
    width where the fans meet it). The router's one matrix spans the members: its gradient sums over every use. The
    share rests on the route's balance (`BALANCED_EXPOSURE`), stated with the reading."""
    graph = _moe_graph(base_uses)
    gate = next(op for op in graph.ops if op.param is not None and op.param.name == "gate")
    assert "support_over" in gate.attrs and param_geometry(graph)["gate"].routed == (None,)
    (op,) = (op for op in graph.ops if op.output.name == "up")
    geometry = param_geometry(graph)["up"]
    assert geometry.routed == (Share(op.attrs["exposure_scale"], op.attrs["exposure_constant"]),)
    share = geometry.base_uses * op.attrs["exposure_constant"]
    assert share in (FEW, MANY) and geometry.uses + op.attrs["exposure_scale"] == geometry.uses
    rank, crossings = _expected(replace(geometry, base_uses=int(share), routed=()), _muon_ends)
    assert _read(geometry).rank == rank and _read(geometry).base == min(share, FAN)
    assert _read(geometry).stated == (RANK_READING, BALANCED_EXPOSURE, LAG_LIFT)
    assert _read(param_geometry(graph)["gate"]).stated == (RANK_READING, LAG_LIFT)
    derivation = derive_for(graph, Chain(Orthogonal(rank="auto")))
    _matches(_rank_crossovers(derivation, "up"), crossings)
    found = [c for c in derivation.crossovers.get(("delta", "up"), ()) if c.claim == RANK_READING.name]
    assert len(found) == len(crossings) and all(BALANCED_EXPOSURE in c.under for c in found)


@pytest.mark.parametrize("base_uses", [4 * FEW, 4 * MANY])
def test_a_routed_members_base_counts_agree_with_the_rank_readings_share(base_uses):
    """The member's cap on a flat update's rank is the share the rank reading reads (one `use_terms`); the router's
    stays the full uses. A member's `positions` stays the full uses: `ROUTED_EFFECTIVE_POSITIONS` takes them as its
    argument and applies k / N itself (a P_eff bound). The claim crossover on the cap sits at the reading's count."""
    graph = _moe_graph(base_uses)
    geometry = param_geometry(graph)
    reading = _outer_products(geometry["up"])[0]
    counts = {}
    for op in graph.ops:
        if op.output.name in ("up", "gate"):
            counts[op.output.name] = {c.input: c for c in primitives.of(op).base_counts(op, graph)}
    cap, positions = counts["up"]["cap"], counts["up"]["positions"]
    assert (cap.size, cap.base) == (reading.size, reading.base) and cap.base < base_uses
    assert (positions.size, positions.base) == (geometry["up"].uses, geometry["up"].base_uses)
    for name in ("cap", "positions"):
        assert (counts["gate"][name].size, counts["gate"][name].base) == (geometry["gate"].uses,
                                                                          geometry["gate"].base_uses)
    inputs = (("update", ONE), ("fan_in", Mono.of(width=1)), ("rank", Mono.of(width=1)), ("cap", reading.size),
              ("x", ONE))
    (found,) = (c for c in crossovers("up", "delta", [(FLAT_UPDATE_ACTION, inputs)], tuple(counts["up"].values()))
                if c.axis == "width")
    assert found.base == (cap,) and found.crossover == pytest.approx(reading.base / FAN)


def test_a_routed_members_terms_are_an_exact_mean_and_its_selected_members_whole():
    """k / N of uses that it does not divide is a routed member's expected terms per step, kept exact, not truncated
    (`use_terms`: a mean under `BALANCED_EXPOSURE`); a count of selected members k must be whole (`routed_share`)."""
    graph = _moe_graph(4 * MANY + 1)
    assert _outer_products(param_geometry(graph)["up"])[0].base == (4 * MANY + 1) / 4
    derive_for(graph, Chain(Orthogonal(rank="auto")))
    with pytest.raises(DerivationError, match="not a whole count"):
        routed_share(5, Fraction(1, 4), "members selected")


def test_a_routed_members_exact_mean_reaches_its_certified_crossover():
    """4 * MANY uses at top 1 of 3: the member's terms are 4 * MANY / 3, meeting the fans FAN w at w = 4 / 3 exactly,
    which no float is. The regime holds above it, so each crossover the rank reading, the derivation and the cap's claim
    advertise is at least 4 / 3 (rounded up from the exact mean, not from its float, which rounds below), and the rules
    export keeps the mean exact."""
    graph = _moe_graph(4 * MANY, members=3, selected=1)
    share = _outer_products(param_geometry(graph)["up"])[0]
    assert share.base == Fraction(4 * MANY, 3)
    exact = share.base / FAN
    (crossing,) = _read(param_geometry(graph)["up"]).crossings
    d = derive_for(graph, Chain(Orthogonal(rank="auto")))
    (op,) = (op for op in graph.ops if op.output.name == "up")
    counts = {c.input: c for c in primitives.of(op).base_counts(op, graph)}
    assert counts["cap"].base == share.base
    inputs = (("update", ONE), ("fan_in", Mono.of(width=1)), ("rank", Mono.of(width=1)), ("cap", share.size),
              ("x", ONE))
    (claimed,) = crossovers("up", "delta", [(FLAT_UPDATE_ACTION, inputs)], tuple(counts.values()))
    derived = _rank_crossovers(d, "up")[("width", "above", "step one")][0]
    assert (crossing.holds, claimed.holds) == ("above", "above")
    assert all(exact <= Fraction(ratio) <= exact * (1 + Fraction(1, 2 ** 50))
               for ratio in (crossing.ratio, claimed.crossover, derived))
    data = json.loads(json.dumps(export_rules(d, parameterize(d, Chain(Orthogonal(rank="auto"))),
                                              optimizer=Chain(Orthogonal(rank="auto")), base_sizes={"width": FAN})))
    assert {b.base for c in load_rules(data).crossovers[("delta", "up")] for b in c.base} >= {share.base}


@pytest.mark.parametrize("base_uses", [4 * FEW, 4 * MANY])
def test_a_routed_member_whose_share_shrinks_reads_it_until_one_term_per_step(base_uses):
    """Experts growing with the width at a fixed k: each sees a share k / N of the uses that shrinks along the width.
    The shrinking share is r in the limit, until it is one term per step: there the member goes unselected at some
    steps, the derivation's `ROUTED_SELECTION` crossover, which the reading states. Above the fans at the base
    (4 * MANY) its regime starts where it meets them, (MANY / FAN)^(1/2); below them (4 * FEW) at the base. Past step
    one the lifted reading never outlasts it."""
    graph = _moe_graph(base_uses, experts_grow=True)
    geometry = param_geometry(graph)["up"]
    share = _outer_products(geometry)[0]
    reading = _read(geometry)
    assert share.size.get("width") == -1 and any(_ONE_TERM in c.counts for c, _, _ in reading.bounds)
    assert reading.stated == (RANK_READING, BALANCED_EXPOSURE, LAG_LIFT, ROUTED_SELECTION)
    assert (reading.rank, reading.base) == (ExactRank(share.size), min(share.base, FAN))
    above = [("above", pytest.approx((share.base / FAN) ** 0.5))] if share.base > FAN else []
    assert [(c.holds, c.ratio) for c in reading.crossings if c.axis == "width"] == above + [("below", share.base)]
    d = derive_for(graph, Chain(Orthogonal(rank="auto")))
    found = _rank_crossovers(d, "up")
    (selection,) = (c.crossover for c in d.crossovers[("delta", "up")]
                    if c.claim == ROUTED_SELECTION.name and c.axis == "width")
    assert selection == pytest.approx(share.base)
    assert [ratio for (axis, holds, regime), (ratio, _) in found.items()
            if (axis, holds) == ("width", "below") and regime != "past step one"] == [pytest.approx(selection)]
    assert all(ratio <= selection * (1 + 1e-12) for (axis, holds, _), (ratio, _) in found.items()
               if axis == "width" and holds == "below")


@pytest.mark.parametrize("optimizer", [Orthogonal, Kronecker, Rotated])
def test_a_declared_shrinking_rank_is_refused_as_a_mono_or_an_exact_rank(optimizer):
    for rank in (Mono.of(width=-1), ExactRank(Mono.of(width=-1))):
        with pytest.raises(ValueError, match="cannot shrink along an axis"):
            optimizer(rank=rank)
    with pytest.raises(TypeError):      # only `read_rank` marks a shrinking r as read
        ExactRank(Mono.of(width=-1), read=True)
    assert not ExactRank(Mono.of(width=-1)).read
    assert ExactRank.reading(Mono.of(width=-1)).read


def unrecorded_member_graph() -> Graph:
    """Expert matrices ``up`` with a support declared over the experts on a use no route carries: their share is
    unrecorded (`refresh_routed_support` keeps it; a routed member's exposure it rewrites from its route)."""
    graph = Graph(uses=ONE)
    d, ff = graph.dim("d", width=1, base_size=FAN), graph.dim("ff", width=1, base_size=FAN)
    experts, top = graph.dim("experts", base_size=8), graph.dim("top", base_size=2)
    up = graph.grouped(graph.norm(graph.input("x", d, encoding="dense"), "ln"), experts, ff, "up", base_uses=4 * MANY)
    up.producer.attrs.update(support_over=experts, support=top.size)
    graph.loss(graph.linear(graph.act(up, "relu", "h"), graph.dim("out", base_size=8), "head", base_uses=4 * MANY))
    return graph


def test_an_unrecorded_member_share_refuses_the_rank_reading_and_parameterize_not_the_derive():
    """A routed member whose exposure is not recorded has no share to read: "auto" refuses it, naming why; a step
    reading no rank derives; `parameterize` refuses (every rule records its parameter's exposure)."""
    graph = unrecorded_member_graph()
    assert param_geometry(graph)["up"].routed == (UNRECORDED,) == (Share(None, None),)
    with pytest.raises(DerivationError, match="parameter up: rank 'auto': a routed member's share k / N is not recorded"):
        derive_for(graph, Chain(Orthogonal(rank="auto")))
    for optimizer in (ADAM, Chain(Orthogonal())):
        d = derive_for(graph, optimizer)
        assert d.settled and d.issues == []
        with pytest.raises(DerivationError, match="up: a routed share k / N is not recorded .*data exposure"):
            parameterize(d, optimizer)


@pytest.mark.parametrize("base_uses", [FEW, MANY])
def test_rank_crossovers_round_trip_through_the_rules_export(base_uses):
    optimizer = Chain(Orthogonal(rank="auto"))
    d = _rank_derivation(base_uses, optimizer.transform)
    data = json.loads(json.dumps(export_rules(d, parameterize(d, optimizer), optimizer=optimizer,
                                              base_sizes={"width": FAN})))
    loaded = load_rules(data).crossovers
    assert loaded == d.crossovers and _rank_crossovers(d)
    assert {c.holds for c in loaded[("delta", "W")] if c.claim == RANK_READING.name} == {
        h for _, h, _ in _expected(param_geometry(_graph(base_uses))["W"], _muon_ends)[1]}


def test_an_optimizers_settings_reach_every_transform_it_runs():
    """`Optimizer.with_settings`: a rank reaches each rule's transform (and a chain's vector rule), the optimizer kind
    and every other setting kept."""
    sphere = Sphere(Chain(Orthogonal()), edge=Chain(Balanced()), exclude_input=True)
    read = sphere.with_settings(rank="auto")
    assert type(read) is Sphere and read.name == sphere.name
    for (applies, before, manifold), (applies_read, after, manifold_read) in zip(sphere.rules, read.rules):
        assert (applies_read, manifold_read, after.name) == (applies, manifold, before.name)
        assert after.transform == replace(before.transform, rank="auto")
        assert after.vectors == after.transform.vectors()
    assert sphere.rules[0][1].transform.rank == "full"


def _grouped_at(base: dict):
    """The grouped conformance case's graph at the counts its measurement runs (`validate.at_measurement`)."""
    from tensor_engine import validate
    from tensor_engine.primitives import conformance_cases
    from tensor_engine.primitives.grouped import grouped_block
    kwargs = dict(conformance_cases()["grouped"].kwargs)
    return validate.at_measurement(grouped_block(), base, {}, batch=kwargs["batch"], seq=kwargs["seq"])


HIDDEN = ("W_q", "W_block", "W_o")      # the grouped case's matrices whose fans both grow: HyperP's Muon on a sphere


def _own_crossings(d, name, premise):
    """(axis, side, ratio) of ``name``'s own crossovers of ``premise`` bounding optimizer step one."""
    return {(c.axis, c.holds, c.crossover) for c in d.crossovers[("delta", name)]
            if c.claim == premise.name and c.tensor == name and c.applies(1)}


@pytest.mark.parametrize("optimizer", ["hyperp", "shampoo"])
def test_a_full_rank_the_rules_rest_on_is_read_off_the_declared_counts(optimizer):
    """A1 (docs/research/fuzz_report.md): a normalised sphere step's lr is its update's entry scale, which a flat update's
    counted rank sets, so HyperP's MuonH at rank "full" rests on `FULL_RANK_GRADIENT`, as Shampoo's singular-value map
    does (plain Muon does not: its unit singular values make the lr rank-free). The grouped case declares its counts,
    so the rank is read off them: the vocabulary V caps it in the limit (a fixed rank, not "full"), holding above V
    over the smaller base fan along width (both grow like it); plain Muon keeps "full" and reads nothing."""
    from tensor_engine.calculus import FULL_RANK_GRADIENT, MUON, RANK_READING, SHAMPOO
    from tensor_engine.geometry import HYPERP
    from tensor_engine.primitives.grouped import GROUPED_BASE as base
    chain = {"hyperp": HYPERP, "shampoo": SHAMPOO}[optimizer]
    graph = _grouped_at(base)
    geometry, d, muon = param_geometry(graph), derive_for(graph, chain), derive_for(graph, MUON)
    for name in HIDDEN:
        assert RANK_READING in d.param_stated[name]
        assert chain.transform_for(graph.params[name], geometry[name]).cap == ExactRank(ONE)     # V, fixed
        ratio = base["vocab"] / min(geometry[name].base_read_fan_in, geometry[name].base_fan_out)
        assert _own_crossings(d, name, RANK_READING) == {("width", "above", ratio)}
    assert not any(found for found in muon.crossovers.values()
                   for c in found if c.claim in (RANK_READING.name, FULL_RANK_GRADIENT.name))


def _two_layer(base_uses: int | None):
    """The external review's A1 case: dense input -> W_in -> relu -> W (width x width) -> relu -> head (8 classes),
    ``base_uses`` uses per step at the base (one example, one position: 1)."""
    g = Graph()
    d_in, d, out = g.dim("in", base_size=8), g.dim("d", width=1, base_size=32), g.dim("out", base_size=8)
    h = g.act(g.linear(g.input("x", d_in, encoding="dense"), d, "W_in", base_uses=base_uses), "relu", name="h0")
    h = g.act(g.linear(h, d, "W", base_uses=base_uses), "relu", name="h1")
    g.loss(g.linear(h, out, "head", base_uses=base_uses), CROSS_ENTROPY)
    return g


def test_a_full_rank_premise_is_read_against_the_declared_uses_per_step():
    """A1, the external review's case: one example at one position makes W's gradient rank one. Declared, the uses
    give a fixed flat MuonH reading with momentum. Undeclared uses leave the full-rank premise stated. Fixed uses above
    the fans at the base are the rank in the limit, holding past the width where the fans meet them."""
    from tensor_engine.calculus import FULL_RANK_GRADIENT, RANK_READING
    from tensor_engine.geometry import HYPERP
    one = derive_for(_two_layer(1), HYPERP)
    transform = HYPERP.transform_for(one.graph.params["W"], param_geometry(one.graph)["W"])
    assert (transform.cap, transform.structure) == (ExactRank(ONE), Structure.FLAT)
    assert RANK_READING in one.param_stated["W"] and FULL_RANK_GRADIENT not in one.stated
    undeclared = derive_for(_two_layer(None), HYPERP)
    assert FULL_RANK_GRADIENT in undeclared.stated and FULL_RANK_GRADIENT in undeclared.param_stated["W"]
    many = derive_for(_two_layer(1024), HYPERP)
    assert _own_crossings(many, "W", RANK_READING) == {("width", "above", 1024 / 32)}


def test_hyperp_conforms_on_the_one_example_case():
    """The external review's measurement: at one example and one position HyperP's hidden change grew like
    width^+0.49 under full rank; with the fixed-rank reading from the declared uses, every row conforms."""
    from tensor_engine import validate
    from tensor_engine.geometry import HYPERP
    checks = validate.conformance(_two_layer(None), HYPERP, "width", ratios=(1, 2, 4),
                                  base={"in": 8, "d": 32, "out": 8}, batch=1, seq=1, seeds=64)
    assert all(c.undetermined is None for c in checks)
    assert validate.off(checks, validate.SMALL_SIZES) == []


def _cap_graph(fan_in: int, fan_out: int, vocab: int | None = 64, vocab_width: int = 0):
    """tokens (``vocab``, growing like width^``vocab_width``) -> embed -> norm -> W (``fan_in`` -> ``fan_out``, both
    growing like width) -> head, with no uses per step declared; a vocab of None leaves its base unknown."""
    g = Graph(uses=Mono.of(batch=1))
    tokens = g.dim("vocab", base_size=vocab, width=vocab_width)
    d_in, d_out = g.dim("in", width=1, base_size=fan_in), g.dim("out", width=1, base_size=fan_out)
    x = g.norm(g.linear(g.input("tokens", tokens), d_in, "embed"), "ln")
    g.loss(g.linear(g.linear(x, d_out, "W"), g.dim("classes", base_size=8), "head"))
    return g


@pytest.mark.parametrize("fans", [(48, 32), (32, 48)])
def test_the_full_rank_check_reads_the_cap_against_both_fans_in_the_limit(fans):
    """Without declared uses the full rank is checked against the distinct inputs alone. A fixed V = 64 falls below
    both growing fans in the limit, whatever the base sizes: refused (so is a V below them at the base). A V ~ width^2
    (base 16) ends below neither: full, holding above where it passes the fan smaller there, 32 / 16 = 2, whichever
    fan that is; with V's base unknown the premise is only stated."""
    from tensor_engine.calculus import full_rank_reading
    for graph in (_cap_graph(*fans), _cap_graph(*(4 * f for f in fans))):
        with pytest.raises(DerivationError, match="rank 'full' .* cap the gradient's rank below both fans in the limit "
                                                  "along width"):
            full_rank_reading(param_geometry(graph)["W"])
    reading = full_rank_reading(param_geometry(_cap_graph(*fans, vocab=16, vocab_width=2))["W"])
    assert reading.rank == "full" and [(c.axis, c.holds, c.ratio) for c in reading.crossings] == [
        ("width", "above", min(fans) / 16)]
    assert full_rank_reading(param_geometry(_cap_graph(*fans, vocab=None))["W"]) is None


RANK_ONE = [Orthogonal(rank="one"), Rotated(rank="one"), Kronecker(rank="one"), Dual(rank="one"),
            SignOrthogonal(rank="one"), Balanced(rank="one")]


@pytest.mark.parametrize("transform", RANK_ONE, ids=lambda t: t.name)
def test_a_declared_rank_one_is_refused_where_the_counts_read_more_terms(transform):
    """A declared rank one (`rank_one_gradient`) is checked against the declared counts: at 16 uses per step W_in's
    gradient reads rank 8 at the base (its fan-in), refused; at one use per step growing with the batch it reads
    rank one at the base but its fixed fan-in 8 in the limit, refused. With W_in frozen (a fresh frozen weight never
    steps), W at one use per step growing like width^(1/2) reads that growing count in the limit, refused except in a
    first-step probe (`first_step_probe`: the base counts only), and W at 16 fixed uses is refused at the base. One
    fixed use per step reads rank one and derives; undeclared uses leave it stated."""
    optimizer = Chain(transform)
    refused = r"parameter {}: rank 'one' .* rank {} at the base and, in the limit, its {}"
    with pytest.raises(DerivationError, match=refused.format("W_in", 8, "read fan-in")):
        derive_for(_graph(FEW, ONE), optimizer)
    with pytest.raises(DerivationError, match=refused.format("W_in", 1, r"read fan-in \(base 8")):
        derive_for(_graph(1, Mono.of(batch=1)), optimizer)
    growing = _graph(1, Mono.of(width=Fraction(1, 2)))
    growing.freeze("W_in")
    with pytest.raises(DerivationError, match=refused.format("W", 1, r"uses per step.*growth n")):
        derive_for(growing, optimizer)
    geometry = param_geometry(growing)["W"]
    assert optimizer.first_step_probe().transform_for(growing.params["W"], geometry).cap == ONE
    frozen = _graph(FEW, ONE)
    frozen.freeze("W_in")
    with pytest.raises(DerivationError, match=refused.format("W", FEW, "uses per step")):
        derive_for(frozen, optimizer)
    from tensor_engine.calculus import RANK_ONE_GRADIENT
    for graph in (_graph(1, ONE), _graph(None, ONE)):
        assert RANK_ONE_GRADIENT in derive_for(graph, optimizer).param_stated["W"]


@pytest.mark.parametrize("transform", RANK_ONE, ids=lambda t: t.name)
def test_a_declared_rank_one_holds_where_a_fixed_fan_of_one_caps_the_rank(transform):
    """Control: a d x 1 head over 16 uses per step reads rank one off its fixed fan-out of 1 (`read_rank` names it
    "full", the fans' min): a declared rank one derives."""
    from tensor_engine.calculus import RANK_ONE_GRADIENT
    g = Graph(uses=ONE)
    d, one = g.dim("d", width=1, base_size=FAN), g.dim("one", base_size=1)
    g.loss(g.linear(g.input("x", d, encoding="dense"), one, "head", base_uses=FEW))
    assert read_rank(param_geometry(g)["head"], transform).rank == "full"
    assert RANK_ONE_GRADIENT in derive_for(g, Chain(transform)).param_stated["head"]


def test_a_normalised_sphere_steps_change_follows_the_vocabularys_fixed_rank_past_its_crossover():
    """A1 measured: the vocabulary caps the hidden gradients' rank in the limit, and HyperP's hidden changes follow the
    fixed-rank rule read there (a normalised step's spectral norm ~ 1 / sqrt(r) at a fixed r; the full-rank rule grew
    with width past the cap). Over 1..4x the crossovers (2x, 4x) are inside the fit: those rows are undetermined by
    the reading; from 4x, at or past every one, every row is determined and conforms."""
    from tensor_engine import validate
    from tensor_engine.calculus import RANK_READING
    from tensor_engine.geometry import HYPERP
    from tensor_engine.primitives import conformance_cases
    case = conformance_cases()["grouped"]
    below = validate.conformance(case.graph(), HYPERP, "width", **dict(case.kwargs, ratios=(1, 2, 4)))
    crossed = {c.name: c for c in below if c.undetermined is not None}
    assert set(HIDDEN) <= set(crossed) and all(RANK_READING.name in c.undetermined for c in crossed.values())
    past = validate.conformance(case.graph(), HYPERP, "width", **dict(case.kwargs, ratios=(4, 8, 16)))
    assert all(c.undetermined is None for c in past)
    assert validate.off(past, case.allowance) == []


def test_hyperp_on_the_grouped_case_conforms_along_groups():
    """HyperP's fast-tier run of the grouped case, which leaves HyperP out for its width run (`grouped.py`): along
    groups d_model is fixed, so the vocabulary's cap never binds and every row is determined and conforms."""
    from tensor_engine import validate
    from tensor_engine.geometry import HYPERP
    from tensor_engine.primitives import conformance_cases
    case = conformance_cases()["grouped"]
    checks = validate.expect(validate.conformance(case.graph(), HYPERP, "groups", **dict(case.kwargs)),
                             case.deviations(), "groups")
    assert all(c.undetermined is None for c in checks)
    assert validate.off(checks, case.allowance) == []


def test_a_rank_crossover_reaches_only_the_fields_reading_the_rank_and_is_enforced():
    """R = 256 fixed against fans ~ width (64 at the base): HyperP's normalised sphere step reads r = R in the limit, so
    its lr (n^-1/2) holds only past width R (~4x at step one) and the base lies off it: `param_groups` takes only the
    base. Muon's action per unit lr reads no rank: no crossover reaches its rule (`rank_crossovers`)."""
    import torch
    from tensor_engine.geometry import HYPERP
    from tensor_engine.torch_bridge import param_groups
    from tests.derivation_grid import _rank_graph
    graph = _rank_graph("dense", 256, ONE)
    rule = parameterize(derive_for(graph, HYPERP), HYPERP)["W"]
    assert rule.lr == Mono.of(width="-1/2") and {p.fields for p in rule.past_crossover} == {("lr",)}
    assert min(p.at for p in rule.past_crossover) == pytest.approx(4.0)
    assert not parameterize(derive_for(graph, MUON), MUON)["W"].past_crossover
    weight = torch.nn.Parameter(torch.zeros(64, 64))

    def groups(width):
        return param_groups({"W": weight}, {"W": rule}, {"width": width}, 0.01, 1e-8, optimizer=HYPERP, graph=graph,
                            base_betas=(0.9, 0.95))
    assert groups(1)
    for width in (2, 8):
        with pytest.raises(DerivationError, match="rank reading limit .* the base build lies off"):
            groups(width)
