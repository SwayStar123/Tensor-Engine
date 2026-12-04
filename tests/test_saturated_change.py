"""A change read at its cap (`crossover.SATURATED`): a norm over a fixed-size head reading growing features through a
fan_in^-1 projection. The norm input is CLT-small at init and moved by Theta(1), so its relative change grows as
width^1/2 until it meets the norm's full rotation at a base-constant-set width (`finite_width.BaseConstants`)."""
import math
from dataclasses import replace
from fractions import Fraction

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, crossover, derive_for, finite_width, parameterize, solve
from tensor_engine.bounds import LOWER, UPPER
from tensor_engine.exponents import ONE, Mono, swept
from tensor_engine.frontend import Traced, trace
from tensor_engine.validate import (SMALL_SIZES, Check, _saturation_band, fired, module_conformance,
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


class NormedFeatures(nn.Module):
    """A norm over the growing features: its input Theta(1), moved by Theta(1), so its cap never binds."""
    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(16, width, bias=False)
        self.norm = nn.RMSNorm(width)
        self.out = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        return self.out(self.norm(torch.relu(self.up(x))))


class NormedReadout(NormedProjection):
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


def _checks(traced, d=None, lr: float = 1e-3, build=NormedProjection) -> list[Check]:
    d = derive_for(traced.graph, ADAM) if d is None else d
    result = module_conformance(build, EXAMPLE, traced, d, parameterize(d, ADAM), ADAM, ratios=RATIOS, seeds=SEEDS,
                                base_lr=lr)
    return [c for c in result["width"] if isinstance(c, Check)]


def _base(traced, lr: float) -> finite_width.BaseConstants:
    """The gate's base constants: its lr for every group and the traced init at the reference build (multipliers 1)."""
    init = {name: std for name, (kind, std) in traced.base_init.items() if kind == "normal"}
    return finite_width.BaseConstants({name: lr for name in init}, init)


def _located(traced, lr: float, declared=None):
    d = derive_for(traced.graph, ADAM)
    return finite_width.declare(d, ADAM, finite_width.counted(d) if declared is None else declared,
                                base=_base(traced, lr), damping=0.0)


def _rotations(d) -> list[crossover.Crossover]:
    return [c for cs in d.crossovers.values() for c in cs if c.claim == crossover.SATURATED and c.kind == "rotation"]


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


def test_first_step_rows_banded(traced):
    """Measured across the saturation, the change rows it raises are gated between the capped exponent and the
    uncapped one (its whole-gap probe's, `crossover.Reach.whole`), and the steps reading them (the gate's failing
    rows before), upper-bounded as one class's step, widened by that gap: none undetermined, none failed."""
    d = derive_for(traced.graph, ADAM)
    (found,) = [c for c in d.crossovers["delta", "norm.weight"] if c.claim == crossover.SATURATED]
    gap = float(found.dropped - found.leading)
    checks = {(c.quantity, c.name): c for c in _checks(traced)}
    for key in ("delta", "norm.weight"), ("delta", "out.weight"):
        c = checks[key]
        assert (c.undetermined, c.bound.side, c.ceiling) == (None, LOWER, c.engine + gap)
    for key in ("step", "proj.weight"), ("decay", "proj.weight"):
        c = checks[key]
        assert (c.undetermined, c.bound.side, c.bound.slack) == (None, UPPER, gap)
    assert fired(list(checks.values()), MODULE_SIZES) == []


def test_planted_growth_past_the_saturation_band_fails(monkeypatch):
    """Planted fault with the saturation recorded: the shift's lr grows as the width (a misrendered group). Its step's
    class row reads the loss input, which rests on the cap: gated in the band, not dropped, it fails; so does its own
    change, which its own reading's cap does not move (two-sided). A growth within the band's gap would pass."""
    traced = trace(NormedReadout, EXAMPLE, (16, 32), {"x": "BF"})
    assert fired(_checks(traced, build=NormedReadout), MODULE_SIZES) == []
    clean = Traced.param_groups

    def grown(self, model, rules, scale, *args, **options):
        groups = clean(self, model, rules, scale, *args, **options)
        for group in groups:
            if any(p is model.shift for p in group["params"]):
                group["lr"] *= 32 * scale["width"] / 16
        return groups
    monkeypatch.setattr(Traced, "param_groups", grown)
    failed = {tuple(line.split()[:2]) for line in fired(_checks(traced, build=NormedReadout), MODULE_SIZES)}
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


def test_location_is_the_own_steps_closed_form(traced):
    """From the base constants: R^2(r) = (lr / std)^2 (m1^2 f r / P_eff + 1 - m1^2 / P_eff) at the sign limit (one
    moving row share, P_eff 8 counted, fan-in f = 16 r), so R = 1 at r = (1 - b) / a, nothing measured."""
    (P,) = {p.value for p in finite_width.counted(derive_for(traced.graph, ADAM)).values()}
    d = _located(traced, 1e-3)
    q, m1sq = (1e-3 / traced.base_init["proj.weight"][1]) ** 2, 2 / math.pi
    a, b = q * m1sq * 16 / P, q * (1 - m1sq / P)
    located = _rotations(d)
    assert located and {(c.tensor, c.regime, c.conservative) for c in located} == {("norm.weight", "step one", True)}
    for c in located:
        assert c.crossover == pytest.approx((1 - b) / a, rel=1e-5)
        assert finite_width.SATURATION_OWN_STEP in c.under
        assert any(x.claim == crossover.SATURATED and x.regime == "past step one" and x.crossover is None
                   for x in d.crossovers["delta", c.tensor])


def test_unlocated_without_base_constants_or_a_certified_law(traced):
    """No declared base: the saturation stays unlocated; a declared base with the producing read's law undeclared
    (P_eff not certified there): unlocated, with why in the stated undetermined reads."""
    d = derive_for(traced.graph, ADAM)
    assert not _rotations(finite_width.declare(d, ADAM, finite_width.counted(d), damping=0.0))
    refused = _located(traced, 1e-3, declared={})
    (record,) = [s for s in refused.stated if s.name == "undetermined finite-width reads"]
    assert not _rotations(refused)
    assert "norm.weight: saturation unlocated: proj.weight is no sign read with a certified first-step law" in (
        record.statement)
    d = derive_for(traced.graph, ADAM)
    bare = finite_width.declare(d, ADAM, finite_width.counted(d), base=finite_width.BaseConstants({}, {}), damping=0.0)
    (record,) = [s for s in bare.stated if s.name == "undetermined finite-width reads"]
    assert not _rotations(bare) and "proj.weight's base lr or init is undeclared" in record.statement


@pytest.mark.parametrize("lr, below", [(1e-4, True), (1e-3, True), (0.3, False), (1.0, False)])
def test_gate_places_widths_on_the_located_side(traced, lr, below):
    """Executed: below the located width (lr 1e-4, 1e-3: past ratio 64) the saturated rows are gated in the band the
    location crosses, and measure its uncapped exponent; above it (lr 0.3, 1.0: at the base already) they are
    compared two-sided at the capped one. The location bounds n* from above, so only the side above it is decided."""
    d = _located(traced, lr)
    (rotation,) = set(_rotations(d))
    past = rotation.min_ratio(SMALL_SIZES)
    checks = _checks(traced, d, lr)
    assert fired(checks, MODULE_SIZES) == []
    rows = [c for c in checks if (c.quantity, c.name) in {("delta", "norm.weight"), ("delta", "out.weight")}]
    assert rows and all(c.undetermined is None for c in rows)
    assert (past > max(RATIOS)) if below else (past <= min(RATIOS))
    if below:
        gap = float(rotation.dropped - rotation.leading)
        assert all((c.bound.side, c.ceiling) == (LOWER, c.engine + gap) for c in rows)
        uncapped = [replace(c, engine=float(rotation.dropped), bound=None, ceiling=None) for c in rows]
        assert fired(uncapped, MODULE_SIZES) == []
        assert all(abs(c.measured - c.engine) < abs(c.measured - float(rotation.leading)) for c in uncapped)
    else:
        assert all(c.bound is None for c in rows)


def test_planted_misplaced_location_fails(traced, monkeypatch):
    """Planted fault: a location at the base build (the cap reached at every width) compares the rows measured below
    it at the capped exponent, and the gate fails them."""
    monkeypatch.setattr(crossover, "rotation_ratio", lambda *args: 0.0)
    monkeypatch.setattr(finite_width, "rotation_ratio", lambda *args: 0.0)
    failed = fired(_checks(traced, _located(traced, 1e-3)), MODULE_SIZES)
    assert any(line.split()[:2] == ["step", "proj.weight"] for line in failed), failed


def test_a_band_takes_the_farthest_rows_summed_crossings_one_way(traced):
    """Across a path through several caps a row moves by the sum of their whole-gap probes; over several rows the
    farthest bounds the check; rows moved opposite ways, or a crossing no row's reach covers, give no band."""
    (c,) = [c for c in derive_for(traced.graph, ADAM).crossovers["delta", "norm.weight"]
            if c.claim == crossover.SATURATED]
    other = replace(c, tensor="other")

    def moved(x, direction, whole):
        return crossover.Reach(x, direction, Fraction(1), whole=Fraction(whole))
    up = crossover.RAISES
    band = _saturation_band([c, other], [(moved(c, up, "1/2"), moved(other, up, "1/2")), (moved(c, up, "3/4"),)])
    assert band[:2] == (LOWER, 1.0)
    assert _saturation_band([c], [(moved(c, up, "1/2"),), (moved(c, crossover.LOWERS, "-1/2"),)]) is None
    assert _saturation_band([c, other], [(moved(c, up, "1/2"),)]) is None
