"""A change read at its cap (`crossover.SATURATED`): a norm over a fixed-size head reading growing features through a
fan_in^-1 projection. The norm input is CLT-small at init and moved by Theta(1), so its relative change grows as
width^1/2 until it meets the norm's full rotation at a base-constant-set width; the first step is measured below it."""
from dataclasses import replace
from fractions import Fraction

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, crossover, derive_for, parameterize, solve
from tensor_engine.bounds import LOWER, UPPER
from tensor_engine.exponents import ONE, Mono, swept
from tensor_engine.frontend import Traced, trace
from tensor_engine.validate import Check, _saturation_band, fired, module_conformance, powered_seeds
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


def _checks(traced, build=NormedProjection) -> list[Check]:
    d = derive_for(traced.graph, ADAM)
    result = module_conformance(build, EXAMPLE, traced, d, parameterize(d, ADAM), ADAM, ratios=RATIOS, seeds=SEEDS)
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
    assert fired(_checks(traced, NormedReadout), MODULE_SIZES) == []
    clean = Traced.param_groups

    def grown(self, model, rules, scale, *args, **options):
        groups = clean(self, model, rules, scale, *args, **options)
        for group in groups:
            if any(p is model.shift for p in group["params"]):
                group["lr"] *= 32 * scale["width"] / 16
        return groups
    monkeypatch.setattr(Traced, "param_groups", grown)
    failed = {tuple(line.split()[:2]) for line in fired(_checks(traced, NormedReadout), MODULE_SIZES)}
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
