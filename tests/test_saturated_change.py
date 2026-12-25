"""A change read at its cap (`crossover.SATURATED`): a norm over a fixed-size head reading growing features through a
fan_in^-1 projection. The norm input is CLT-small at init and moved by Theta(1), so its relative change grows as
width^1/2 until it meets the norm's full rotation at a base-constant-set width; the first step is measured below it."""
import math
from fractions import Fraction

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, crossover, derive_for, parameterize, solve
from tensor_engine.assumptions import Assumptions, GradientScale
from tensor_engine.exponents import ONE, Mono, swept
from tensor_engine.frontend import trace
from tensor_engine.validate import Check, fired, module_conformance, powered_seeds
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


class DataHead(nn.Module):
    """The fixed head reads the width-n data: no trained input moves coherently with its projection."""
    def __init__(self, width):
        super().__init__()
        self.proj = nn.Linear(width, 16, bias=False)
        self.norm = nn.RMSNorm(16)
        self.out = nn.Linear(16, 8, bias=False)

    def forward(self, x):
        return self.out(self.norm(self.proj(x)))


class NormedFeatures(nn.Module):
    """A norm over the growing features: its input Theta(1), moved by Theta(1), so its cap never binds."""
    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(16, width, bias=False)
        self.norm = nn.RMSNorm(width)
        self.out = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        return self.out(self.norm(torch.relu(self.up(x))))


EXAMPLE = lambda model: (torch.randn(8, 16),)  # noqa: E731


@pytest.fixture(scope="module")
def traced():
    return trace(NormedProjection, EXAMPLE, (16, 32), {"x": "BF"})


@pytest.fixture(scope="module")
def checks(traced) -> list[Check]:
    return _checks(traced)


def _checks(traced) -> list[Check]:
    d = derive_for(traced.graph, ADAM)
    result = module_conformance(NormedProjection, EXAMPLE, traced, d, parameterize(d, ADAM), ADAM, ratios=RATIOS,
                                seeds=SEEDS)
    return [c for c in result["width"] if isinstance(c, Check)]


def test_saturation_recorded_at_derived_exponents(traced):
    """The norm's change rule records the saturation: capped at its output's derived change, dropping its input's
    derived relative change."""
    d = derive_for(traced.graph, ADAM)
    (found,) = [c for c in d.crossovers["delta", "norm.weight"] if c.claim == crossover.SATURATED]
    relative = d.delta["proj.weight"].get("width") - d.forward["proj.weight"].get("width")
    assert (found.tensor, found.axis, found.leading, found.dropped, found.crossover) == (
        "norm.weight", "width", d.delta["norm.weight"].get("width"), relative, None)


def test_a_head_on_data_reads_no_readout_and_no_saturation():
    """The projection's fan_in^-1 init comes from the coherent change of its trained input ('readout coherence'):
    reading data, the head's projection takes init fan_in^-1/2 at the same update, and its norm saturates nothing."""
    d = derive_for(trace(DataHead, lambda m: (torch.randn(8, m.proj.in_features),), (16, 32), {"x": "BF"}).graph, ADAM)
    r = d.params["proj.weight"]
    assert (r.sigma.get("width"), r.mu.get("width")) == (Fraction(-1, 2), Fraction(-1))
    assert not [c for cs in d.crossovers.values() for c in cs if c.claim == crossover.SATURATED]


def test_no_saturation_where_the_cap_does_not_bind():
    d = derive_for(trace(NormedFeatures, EXAMPLE, (16, 32), {"x": "BF"}).graph, ADAM)
    assert not [c for cs in d.crossovers.values() for c in cs if c.claim == crossover.SATURATED]


def test_first_step_rows_crossed(traced, checks):
    """The change rows resting on the saturation are undetermined across it, each keeping its capped exponent
    (`Check.capped`) and its crossing the jump its saturation carries (the norm's input's relative change over its
    cap); the step and decay reading them are decided at the capped exponent and fail there (they grow as the uncapped
    term below the meeting), the only rows that fail, still carrying the saturation's crossing and `capped`."""
    d = derive_for(traced.graph, ADAM)
    resting = {key for key, cs in d.crossovers.items()
               if key[0] == "delta" and any(c.claim == crossover.SATURATED for c in cs)}
    crossed = {(c.quantity, c.name): c for c in checks
               if c.undetermined is not None and any(x.claim == crossover.SATURATED for x in c.crossings)}
    assert resting and {key for key in crossed if key[0] != "own"} == resting      # own rows: their own test
    by_key = {(c.quantity, c.name): c for c in checks}
    for quantity in ("step", "decay"):
        c = by_key[quantity, "proj.weight"]
        assert c.undetermined is None and c.engine == c.capped == by_key["delta", "out.weight"].capped, c
        assert {x.claim for x in c.crossings} == {crossover.SATURATED}, c
    assert all(c.capped is not None and math.isnan(c.engine) for c in crossed.values())
    norm = crossed["delta", "norm.weight"]
    assert norm.capped == float(d.delta["norm.weight"].get("width"))
    (jump,) = {x.dropped - x.leading for x in norm.crossings if x.claim == crossover.SATURATED}
    assert jump == d.delta["proj.weight"].get("width") - d.forward["proj.weight"].get("width") - norm.capped
    assert sorted(f.split()[:2] for f in fired(checks, MODULE_SIZES)) == [["decay", "proj.weight"],
                                                                         ["step", "proj.weight"]]


def test_an_own_row_reading_a_saturated_change_is_undetermined(checks):
    """An own row reads its uses' change rows, which a saturation leaves never passed or failed
    (`crossover.SATURATED_CHANGE`): an own row crossing one is undetermined too, not decided at the capped exponent."""
    own = [c for c in checks if c.quantity == "own" and any(x.claim == crossover.SATURATED for x in c.crossings)]
    assert own and all(c.undetermined is not None and math.isnan(c.engine) for c in own), own


def test_a_saturation_reaches_only_the_change_rows_on_its_forward_path(traced):
    """The record's scope (`crossover.SATURATED_CHANGE`): the capped change and the change rows it feeds forward, at
    either gradient scale; neither the change rows upstream of it nor any gradient, parameter or forward row."""
    for scale in GradientScale:
        d = derive_for(traced.graph, ADAM, Assumptions(gradient_scale=scale))
        resting = {key for key, cs in d.crossovers.items() if any(c.claim == crossover.SATURATED for c in cs)}
        assert {("delta", "norm.weight"), ("delta", "out.weight")} <= resting, (scale, resting)
        assert {kind for kind, _ in resting} == {"delta"}, (scale, resting)
        assert not {("delta", "up.weight"), ("delta", "proj.weight")} & resting, (scale, resting)


def test_planted_unrecorded_saturation_fails(traced, monkeypatch):
    """Planted fault: without the saturation's record the measured pre-crossover growth fails the asymptotic rows
    (`derive_for` is not cached across calls, so the patch reaches the derivation)."""
    monkeypatch.setattr(crossover, "saturated", lambda *args: [])
    failed = fired(_checks(traced), MODULE_SIZES)
    assert any(line.split()[:2] == ["step", "proj.weight"] for line in failed), failed


def test_a_symbolic_sweep_records_no_saturation(traced):
    """In a symbolic sweep (`exponents.swept`) min(s, 1) of a growth axis s reduces alike on every slice; reading s's
    axes to record it would differ between them, so a proof's saturation is never recorded."""
    ctx = solve._EvalContext(traced.graph, solve.Assumptions(), {})
    op = traced.graph.ops[0]
    with ctx.rule(op, "delta"), swept({"s"}):
        assert ctx.saturate(op, Mono.of(s=1), ONE) == ONE and ctx.saturating == []
