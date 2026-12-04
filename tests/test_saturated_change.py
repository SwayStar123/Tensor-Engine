"""A change read at its cap (`crossover.SATURATED`): a norm over a fixed-size head reading growing features through a
fan_in^-1 projection. The norm input is CLT-small at init and moved by Theta(1), so its relative change grows as
width^1/2 until it meets the norm's full rotation at a base-constant-set width; the first step is measured below it."""
import math
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
import torch
from torch import nn

from tensor_engine import ADAM, SGD, crossover, derive_for, finite_width, parameterize, solve
from tensor_engine.assumptions import Assumptions
from tensor_engine.bounds import LOWER, UPPER, Bound
from tensor_engine.crossover import RAISES, SATURATED, Crossover, Reach
from tensor_engine.exponents import ONE, Mono, swept
from tensor_engine.frontend import Traced, trace
from tensor_engine.validate import (Check, Unresolved, _closed, _saturation_range, fired, module_conformance,
                                    powered_seeds)
from tests.test_module_conformance import MODULE_SIZES

RATIOS = (1.0, 4.0, 16.0, 64.0)
SEEDS = powered_seeds(9)


class NormedProjection(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(16, width, bias=False)
        self.proj = nn.Linear(width, 16, bias=False)
        self.norm = nn.RMSNorm(16)
        self.out = nn.Linear(16, 8, bias=False)

    def forward(self, x):
        return self.out(self.norm(self.proj(torch.relu(self.up(x)))))


class FreeProjection(NormedProjection):
    """Its norm's divisor without a floor: the chord law's (`Primitive.cap_slope`)."""
    def __init__(self, width):
        super().__init__(width)
        self.norm = nn.RMSNorm(16, eps=0.0)


class TwoHeads(nn.Module):
    """Two floor-free capped heads over the growing features, summed: the readout rests on both caps."""
    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(16, width, bias=False)
        self.proj_a, self.proj_b = nn.Linear(width, 16, bias=False), nn.Linear(width, 16, bias=False)
        self.norm_a, self.norm_b = nn.RMSNorm(16, eps=0.0), nn.RMSNorm(16, eps=0.0)
        self.out = nn.Linear(16, 8, bias=False)

    def forward(self, x):
        h = torch.relu(self.up(x))
        return self.out(self.norm_a(self.proj_a(h)) + self.norm_b(self.proj_b(h)))


class NormedFeatures(nn.Module):
    """A norm over the growing features: its input Theta(1), moved by Theta(1), so its cap never binds."""
    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(16, width, bias=False)
        self.norm = nn.RMSNorm(width)
        self.out = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        return self.out(self.norm(torch.relu(self.up(x))))


class NormedReadout(FreeProjection):
    """The capped readout plus a shift reading no norm: the sum's change rests on the cap, the shift's own rows not."""
    def __init__(self, width):
        super().__init__(width)
        self.shift = nn.Parameter(torch.zeros(8))

    def forward(self, x):
        return super().forward(x) + self.shift


EXAMPLE = lambda model: (torch.randn(8, 16),)  # noqa: E731


@pytest.fixture(scope="module")
def traced():
    return trace(NormedProjection, EXAMPLE, (16, 32), {"x": "BF"})


def _checks(traced, build=NormedProjection, share=None, optimizer=ADAM, d=None, **run) -> list[Check]:
    d = derive_for(traced.graph, optimizer, Assumptions(parallel_share=share)) if d is None else d
    result = module_conformance(build, EXAMPLE, traced, d, parameterize(d, optimizer), optimizer, ratios=RATIOS,
                                seeds=SEEDS, **run)
    return [c for c in result["width"] if isinstance(c, Check)]


def test_saturation_recorded_at_derived_exponents(traced):
    """The norm's change rule records the saturation: capped at its output's derived change, dropping its input's
    derived relative change."""
    d = derive_for(traced.graph, ADAM)
    (found,) = [c for c in d.crossovers["delta", "norm.weight"] if c.claim == crossover.SATURATED]
    relative = d.delta["proj.weight"].get("width") - d.forward["proj.weight"].get("width")
    assert (found.tensor, found.axis, found.leading, found.dropped, found.crossover) == (
        "norm.weight", "width", d.delta["norm.weight"].get("width"), relative, None)


def test_no_saturation_where_the_cap_does_not_bind():
    d = derive_for(trace(NormedFeatures, EXAMPLE, (16, 32), {"x": "BF"}).graph, ADAM)
    assert not [c for cs in d.crossovers.values() for c in cs if c.claim == crossover.SATURATED]


def test_chord_slope_bounds_the_turn_of_a_direction():
    """`crossover.chord_slope` against the turn of u / |u| computed from vectors: its log-slope in the relative change
    R, by central differences over a grid of R and parallel shares p in [-share, share], never exceeds it and reaches
    it within the grid's resolution; transverse it is 1. Codex's point (p = -0.9, R = 1): a relative change growing as
    n^1/2 turns the direction by 0.684 per log n, past [0, 1/2]."""
    def turn(r, p):
        u, v = np.array([1.0, 0.0]), np.array([p, math.sqrt(1 - p * p)])
        y = u + r * v
        return np.linalg.norm(y / np.linalg.norm(y) - u)

    def slope(r, p, h=1e-5):
        return (math.log(turn(r * math.exp(h), p)) - math.log(turn(r * math.exp(-h), p))) / (2 * h)
    assert abs(slope(1.0, -0.9) / 2 - 0.684) < 1e-3
    for share in (0.0, 0.3, 0.9):
        grid = max(slope(r, p) for r in np.exp(np.linspace(-6, 6, 241)) for p in np.linspace(-share, share, 21))
        assert crossover.chord_slope(share) - 1e-3 <= grid <= crossover.chord_slope(share) + 1e-6, share
    assert crossover.chord_slope(0) == 1 and crossover.chord_slope(0.9) / 2 >= 0.684


def test_a_sign_step_is_not_transverse():
    """Why a declared share is refused under a sign-like step (`crossover.nonlinearly_moved`): under u . g = 0 (Euler's
    identity) sign(g) . u over |u| |sign(g)| reaches toward sqrt(1 - 1/n) over n entries (one small entry of u opposing
    n - 1 equal ones), at batch 1 alone; Codex's u = (1, -2), g = (2, 1) gives u . sign(g) = -1."""
    rng = np.random.default_rng(0)
    for n in (2, 5, 50):
        bound = math.sqrt(1 - 1 / n)
        for _ in range(2000):
            u, g = rng.standard_normal((2, n))
            s = np.sign(g - (g @ u) / (u @ u) * u)
            assert abs(u @ s) / (np.linalg.norm(u) * np.linalg.norm(s)) < bound
        u = np.array([-1e-6] + [1.0] * (n - 1))
        g = np.array([n - 1.0] + [1e-6] * (n - 1))
        s = np.sign(g)
        assert abs(u @ g) < 1e-12 and bound - 1e-6 < abs(u @ s) / (np.linalg.norm(u) * np.linalg.norm(s)) < bound
    assert np.array([1, -2]) @ np.array([2, 1]) == 0 and np.array([1, -2]) @ np.sign([2, 1]) == -1


def test_undeclared_parallel_share_leaves_reached_rows_undetermined(traced):
    """Codex's counterexample (a step against its input turns the direction faster than its relative change grows) makes
    [capped, uncapped] no band: with no parallel share declared (`Assumptions.parallel_share`) the rows the cap moves,
    and the class steps read through them, are undetermined with their coverage lost; a declared one is refused under
    Adam (no step linear in its gradient: Codex's round-2 counterexample), and under SGD a floored divisor has no slope
    law."""
    free = trace(FreeProjection, EXAMPLE, (16, 32), {"x": "BF"})
    for model, build, share, optimizer, why in (
            (traced, NormedProjection, None, ADAM, "no parallel share is declared"),
            (free, FreeProjection, Fraction(0), ADAM, "a step not known linear in its gradient moves its input"),
            (traced, NormedProjection, Fraction(0), SGD, "its op has no slope law")):
        checks = {(c.quantity, c.name): c for c in _checks(model, build, share, optimizer)}
        for key in ("delta", "norm.weight"), ("delta", "out.weight"), ("step", "proj.weight"):
            c = checks[key]
            assert c.unresolved == {Unresolved.CROSSOVER} and why in c.undetermined, (key, c)


def test_a_share_is_refused_only_where_a_nonlinear_step_reaches_the_input():
    """`crossover.nonlinearly_moved` keys on the parameters upstream of the cap's input: a nonlinear step only
    downstream of it (the readout's) or on the cap's own gain leaves its slope; one upstream (the projection's) refuses
    it, as does an optimizer not known (`derive` alone: `Assumptions.nonlinear_steps` None)."""
    traced = trace(FreeProjection, EXAMPLE, (16, 32), {"x": "BF"})
    d = derive_for(traced.graph, SGD, Assumptions(parallel_share=Fraction(0)))

    def slope(nonlinear):
        found = solve.derive(traced.graph, replace(d.assumptions, nonlinear_steps=nonlinear))
        (cap,) = [c for c in found.crossovers["delta", "norm.weight"] if c.claim == SATURATED]
        return cap.slope
    assert slope(()) == slope(("out.weight", "norm.weight")) == 1
    assert slope(("proj.weight",)) is None and slope(None) is None


@pytest.mark.parametrize("share", [Fraction(0), Fraction(9, 10)])
def test_declared_rows_banded_at_the_chord_slope(share):
    """A declared share on a floor-free norm: each row the cap moves is gated between its derived slope and that plus
    its reach's coefficient times the gap times the chord slope (`crossover.chord_slope`; one cap, so linear), the
    class steps reading them widened by the same on their closed side, resting on the stated share; none fails."""
    traced = trace(FreeProjection, EXAMPLE, (16, 32), {"x": "BF"})
    d = derive_for(traced.graph, SGD, Assumptions(parallel_share=share))
    (cap,) = [c for c in d.crossovers["delta", "norm.weight"] if c.claim == SATURATED]
    assert cap.slope == crossover.chord_slope(share)
    reach = d.crossover_reach("width", saturations=True)
    checks = {(c.quantity, c.name): c for c in _checks(traced, FreeProjection, share, SGD)}
    edges = {}
    for key in ("delta", "norm.weight"), ("delta", "out.weight"):
        (r,) = reach[key]
        edges[key] = float(r.coefficient * (cap.dropped - cap.leading) * cap.slope)
        c = checks[key]
        assert (c.undetermined, c.bound.side, c.bound.slack, c.ceiling) == (None, LOWER, 0.0, c.engine + edges[key])
        assert "parallel share" in {s.name for s in c.stated}
    for key in ("step", "proj.weight"), ("decay", "proj.weight"):
        c = checks[key]
        assert (c.undetermined, c.bound.side, c.bound.slack) == (None, UPPER, edges["delta", "out.weight"])
    assert fired(list(checks.values()), MODULE_SIZES) == []


def test_planted_growth_past_the_saturation_band_fails(monkeypatch):
    """Planted fault with the saturation recorded: the shift's lr grows as the width (a misrendered group). Its step's
    class row reads the loss input, which rests on the cap: gated in the band, not dropped, it fails; so does its own
    change, which its own reading's cap does not move (two-sided). A growth within the band's gap would pass."""
    traced = trace(NormedReadout, EXAMPLE, (16, 32), {"x": "BF"})
    assert fired(_checks(traced, NormedReadout, Fraction(0), SGD), MODULE_SIZES) == []
    clean = Traced.param_groups

    def grown(self, model, rules, scale, *args, **options):
        groups = clean(self, model, rules, scale, *args, **options)
        for group in groups:
            if any(p is model.shift for p in group["params"]):
                group["lr"] *= 32 * scale["width"] / 16
        return groups
    monkeypatch.setattr(Traced, "param_groups", grown)
    checks = _checks(traced, NormedReadout, Fraction(0), SGD)
    failed = {tuple(line.split()[:2]) for line in fired(checks, MODULE_SIZES)}
    assert {("step", "shift"), ("own", "shift")} <= failed, failed      # its own reading's add is not capped


def test_a_symbolic_sweep_records_no_saturation(traced):
    """In a symbolic sweep (`exponents.swept`) min(s, 1) of a growth axis s reduces alike on every slice; reading s's
    axes to record it would differ between them, so a proof's saturation is never recorded."""
    ctx = solve._EvalContext(traced.graph, solve.Assumptions(), {})
    op = traced.graph.ops[0]
    with ctx.rule(op, "delta"), swept({"s"}):
        assert ctx.saturate(op, Mono.of(s=1), ONE) == ONE and ctx.saturating == []


def test_planted_unrecorded_saturation_fails(traced, monkeypatch):
    """Planted fault: without the saturation's record the measured pre-crossover growth fails the asymptotic rows
    (`derive_for` is not cached across calls, so the patch reaches the derivation)."""
    monkeypatch.setattr(crossover, "saturated", lambda *args: [])
    failed = fired(_checks(traced), MODULE_SIZES)
    assert any(line.split()[:2] == ["step", "proj.weight"] for line in failed), failed


class _Box:
    """A reading whose rows are ``rows`` of the caps' shifts (`Derivation.capped_rows`: each share times its gap)."""
    assumptions = Assumptions()

    def __init__(self, caps, rows):
        self.caps, self.rows = caps, rows

    def capped_rows(self, axis, shares):
        return self.rows(*(shares[c] * (c.dropped - c.leading) for c in self.caps))


def test_caps_are_read_jointly_over_their_box():
    """Codex's counterexample: two caps whose shifts s, t in [0, 1/2] move a row to max((s + t) / 2, s + t - 1/8) move
    it by 3/8 each alone and 7/8 together: the range is the box corners' (no sum or max of single probes), gated with
    one allowance on it. A cap moving only a use another use dominates leaves the largest where derived: (0, 0), so it
    relaxes nothing. A cap moving a row both ways, one with no slope bound, corners showing a response not monotone in
    a shift (|s - t|) or changing which rows move give no range."""
    c = Crossover("a", "delta", "width", SATURATED, "alternatives", Fraction(0), Fraction(1, 2), (), None, 1, None, (),
                  False, slope=Fraction(1))
    other, row = replace(c, tensor="b"), ("delta", "y")
    reached = {row: (Reach(c, RAISES, Fraction(1)), Reach(other, RAISES, Fraction(1)))}
    joint = _Box((c, other), lambda s, t: {row: max((s + t) / 2, s + t - Fraction(1, 8))})
    alone = _Box((c,), lambda s: {row: max(s / 2, s - Fraction(1, 8))})
    band = _saturation_range(joint, "width", [row], reached, [c, other])
    assert band[:2] == (0, Fraction(7, 8))
    assert _saturation_range(alone, "width", [row], reached, [c])[:2] == (0, Fraction(3, 8))
    bound, floor, ceiling = _closed(None, None, Mono(), "width", RATIOS, band)
    gated = [Check("delta", "y", 0.0, y, 0.01, 9, bound, floor, ceiling=ceiling).failure(0.1, 0.05)
             for y in (0.95, 1.05)]
    assert gated[0] is None and gated[1]
    uses = [("delta", "u"), ("delta", "v")]
    dominated = _Box((c,), lambda s: {uses[0]: s - 2, uses[1]: Fraction(0)})
    assert _saturation_range(dominated, "width", uses, {uses[0]: reached[row][:1]}, [c])[:2] == (0, 0)
    mixed = {row: (Reach(c, crossover.MIXED, None, "a breakpoint"),)}
    for box, found, caps in (
            (joint, mixed, [c]), (joint, reached, [replace(c, slope=None)]),
            (_Box((c, other), lambda s, t: {row: abs(s - t)}), reached, [c, other]),
            (_Box((c,), lambda s: {row: s if s else None, ("delta", "z"): Fraction(-1)}), reached, [c])):
        assert _saturation_range(box, "width", [row, ("delta", "z")], found, caps)[0] is None


def test_attainment_is_resolved_before_the_band():
    """Codex's counterexample: an upper bound whose attained floor equals the derived slope (0) reads two-sided, then
    a +1/2 rise across a cap is gated in [0, 1/2] with one allowance (`_closed`, the gate's own path), not cleared by
    the floor branch; an upper bound's closed side and its floor move with the range."""
    bound, floor, ceiling = _closed(Bound(UPPER, "attained", floor=Mono()), None, Mono(), "width", RATIOS,
                                    (Fraction(0), Fraction(1, 2), "a cap"))

    def check(measured):
        return Check("delta", "y", 0.0, measured, 0.01, 9, bound, floor, ceiling=ceiling)
    assert check(0.5).failure(0.1, 0.05) is None and check(0.55).failure(0.1, 0.05) is None
    assert check(0.7).failure(0.1, 0.05) and check(-0.2).failure(0.1, 0.05)
    upper, floor, ceiling = _closed(Bound(UPPER, "attained", floor=Mono.of(width=Fraction(-1, 5))), None, Mono(),
                                    "width", RATIOS, (Fraction(-1, 4), Fraction(1, 2), "caps"))
    assert (upper.side, upper.slack, floor, ceiling) == (UPPER, 0.5, pytest.approx(-0.45), None)


def test_two_caps_are_moved_each_at_its_own_site():
    """The joint probe moves each cap by its own share (`Derivation.capped_rows`): each head's change rises by its gap
    times its share alone, the summed readout by the larger; gated in their joint band, none fails."""
    traced = trace(TwoHeads, EXAMPLE, (16, 32), {"x": "BF"})
    d = derive_for(traced.graph, SGD, Assumptions(parallel_share=Fraction(0)))
    caps = {c.tensor: c for cs in d.crossovers.values() for c in cs if c.claim == SATURATED}
    a, b = caps["norm_a.weight"], caps["norm_b.weight"]
    base = d.capped_rows("width", {a: Fraction(0), b: Fraction(0)})
    for shares in ((1, 0), (0, 1), (1, 1)):
        rows = d.capped_rows("width", dict(zip((a, b), map(Fraction, shares))))
        for cap, share in zip((a, b), shares):
            key = ("delta", cap.tensor)
            assert rows[key] - base[key] == share * (cap.dropped - cap.leading)
    checks = _checks(traced, TwoHeads, Fraction(0), SGD)
    (readout,) = [c for c in checks if (c.quantity, c.name) == ("delta", "out.weight")]
    assert readout.undetermined is None and readout.ceiling > readout.engine
    assert fired(checks, MODULE_SIZES) == []


@pytest.fixture(scope="module")
def free():
    return trace(FreeProjection, EXAMPLE, (16, 32), {"x": "BF"})


def _located(traced, lr: float, declared=None, base=None):
    """``traced``'s derivation with its saturations located from the executed base build's constants at ``lr``."""
    d = derive_for(traced.graph, ADAM)
    base = finite_width.BaseConstants.of(traced, parameterize(d, ADAM), lr) if base is None else base
    return finite_width.declare(d, ADAM, finite_width.counted(d) if declared is None else declared, base=base,
                                damping=0.0)


def _rotations(d) -> list[Crossover]:
    return [c for cs in d.crossovers.values() for c in cs if c.claim == SATURATED and c.kind == "rotation"]


def _record(d) -> str:
    (record,) = [s for s in d.stated if s.name == "undetermined finite-width reads"]
    return record.statement


def test_location_is_the_own_steps_closed_form(free):
    """From the base constants: R^2(r) = (lr / std)^2 (m1^2 f r / P_eff + 1 - m1^2 / P_eff) at the sign limit (one
    moving row share, P_eff 8 counted, fan-in f = 16 r), so R = 1 at r = (1 - b) / a, nothing measured; advisory, it
    is crossed at every ratio."""
    (P,) = {p.value for p in finite_width.counted(derive_for(free.graph, ADAM)).values()}
    d = _located(free, 1e-3)
    q, m1sq = (1e-3 / free.base_init["proj.weight"][1]) ** 2, 2 / math.pi
    a, b = q * m1sq * 16 / P, q * (1 - m1sq / P)
    located = _rotations(d)
    assert located and {(c.tensor, c.regime, c.conservative) for c in located} == {("norm.weight", "step one", True)}
    for c in located:
        assert c.crossover == pytest.approx((1 - b) / a, rel=1e-5) and c.crossover > max(RATIOS)
        assert finite_width.SATURATION_OWN_STEP in c.under and c.past_ratio() is None
        assert c.crossed_by(c.crossover * 2, c.crossover * 4, 0.25)
        assert any(x.claim == SATURATED and x.regime == "past step one" and x.crossover is None
                   for x in d.crossovers["delta", c.tensor])


def test_unlocated_where_a_premise_is_not_declared_or_met(traced, free):
    """Each refusal is recorded with why: no base constants, the producing read's law undeclared, its base lr or init
    undeclared or its init 0 (no relative change to read); Codex's: a floored divisor (`Primitive.cap_slope`) and a
    gain not uniform at the base build."""
    d = derive_for(free.graph, ADAM)
    bare = finite_width.declare(d, ADAM, finite_width.counted(d), damping=0.0)
    executed = finite_width.BaseConstants.of(free, parameterize(d, ADAM), 1e-3)
    assert not _rotations(bare) and "norm.weight: saturation unlocated: no base constants are declared" in _record(bare)
    for refused, why in (
            (_located(free, 1e-3, declared={}), "proj.weight is no sign read with a certified first-step law"),
            (_located(free, 1e-3, base=finite_width.BaseConstants({}, {"norm.weight": 0.0})),
             "proj.weight's base lr or init is undeclared"),
            (_located(free, 1e-3, base=replace(executed, init={**executed.init, "proj.weight": 0.0})),
             "proj.weight's base init is 0"),
            (_located(traced, 1e-3), "its cap has no chord law"),
            (_located(free, 1e-3, base=replace(executed, init={**executed.init, "norm.weight": 0.1})),
             "its gain norm.weight is not declared uniform")):
        assert not _rotations(refused) and why in _record(refused), why


def test_base_constants_are_validated(free):
    """A nonpositive or non-finite lr, a negative init std, constants of a parameter the derivation lacks, and constants
    read under a unit gauge (whose multipliers carry the base gains) refuse."""
    for lr, init in ({"proj.weight": 0.0}, {}), ({"proj.weight": math.nan}, {}), ({}, {"proj.weight": -1.0}):
        with pytest.raises(ValueError, match="base constants of"):
            finite_width.BaseConstants(lr, init)
    with pytest.raises(ValueError, match="no such parameter"):
        _located(free, 1e-3, base=finite_width.BaseConstants({"missing": 1e-3}, {}))
    rules = parameterize(derive_for(free.graph, ADAM), ADAM)
    with pytest.raises(ValueError, match="unit gauge"):
        finite_width.BaseConstants.of(free, {name: replace(r, unit=True) for name, r in rules.items()}, 1e-3)


@pytest.mark.parametrize("lr", [1e-4, 1.0])
def test_a_location_gates_nothing(free, lr, monkeypatch):
    """Codex's counterexamples: the own step's meeting may precede the true one (two sign steps cancelling) and
    per-cap tolerances add over caps, so a location decides no row. Below it (lr 1e-4: past ratio 64) or above it
    (lr 1: at the base already) the rows the cap moves stay undetermined as with no base constants. Planted: a location
    read as passed (`Crossover.past_ratio`) closes them at the capped exponent above it."""
    d = _located(free, lr)
    (rotation,) = set(_rotations(d))
    assert rotation.crossover > max(RATIOS) if lr < 1 else rotation.crossover <= min(RATIOS)
    bare = derive_for(free.graph, ADAM)
    keys = ("delta", "norm.weight"), ("delta", "out.weight")

    def rows(derivation):
        checks = {(c.quantity, c.name): c
                  for c in _checks(free, FreeProjection, d=derivation, base_lr=lr, base_eps=1e-12)}
        return [checks[key] for key in keys]
    unlocated = rows(finite_width.declare(bare, ADAM, finite_width.counted(bare), damping=0.0))
    for located, without in zip(rows(d), unlocated):
        assert located.unresolved == without.unresolved == {Unresolved.CROSSOVER}, (located, without)
    if lr < 1:
        return
    past = Crossover.past_ratio
    monkeypatch.setattr(Crossover, "past_ratio",
                        lambda c, tolerance=None: c.crossover if c.kind == "rotation" else past(c, tolerance))
    assert all(c.undetermined is None for c in rows(d))
