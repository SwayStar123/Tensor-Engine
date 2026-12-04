"""A change read at its cap (`crossover.SATURATED`): a norm over a fixed-size head reading growing features through a
fan_in^-1 projection. The norm input is CLT-small at init and moved by Theta(1), so its relative change grows as
width^1/2 until it meets the norm's full rotation at a base-constant-set width; the first step is measured below it."""
from fractions import Fraction

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, SGD, crossover, derive_for, finite_width, parameterize, solve
from tensor_engine.assumptions import Assumptions, GradientScale
from tensor_engine.effective_positions import declared
from tensor_engine.exponents import ONE, Mono, swept
from tensor_engine.frontend import trace
from tensor_engine.primitives.route import moe_block
from tensor_engine.validate import Check, fired, held_reading, module_conformance, powered_seeds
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


def _checks(traced) -> list[Check]:
    d = derive_for(traced.graph, ADAM)
    result = module_conformance(NormedProjection, EXAMPLE, traced, d, parameterize(d, ADAM), ADAM, ratios=RATIOS,
                                seeds=SEEDS)
    return [c for c in result["width"] if isinstance(c, Check)]


def _saturated(crossovers: dict) -> set:
    return {key for key, cs in crossovers.items() if any(c.claim == crossover.SATURATED for c in cs)}


def _crossed(checks) -> set:
    return {(c.quantity, c.name) for c in checks
            if c.undetermined is not None and any(x.claim == crossover.SATURATED for x in c.crossings)}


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


def test_first_step_rows_crossed(traced):
    """The change rows resting on the saturation, the steps reading them (the gate's failing rows before), and the eps
    damped, eps and update rows of an eps sized at the training-scale gradient resting on it
    (`validate.eps_sized_crossings`) are undetermined across it, none failed; the init-scale gradient row compared
    keeps its verdict."""
    resting = {key for key in _saturated(derive_for(traced.graph, ADAM).crossovers) if key[0] == "delta"}
    checks = _checks(traced)
    eps = {("damped", "proj.weight"), ("eps", "proj.weight"), ("update", "proj.weight")}
    assert resting and resting | eps | {("step", "proj.weight"), ("decay", "proj.weight")} <= _crossed(checks)
    (gradient,) = [c for c in checks if (c.quantity, c.name) == ("param", "proj.weight")]
    assert gradient.undetermined is None
    assert fired(checks, MODULE_SIZES) == []


def test_rows_reading_a_saturated_gradient_rest_on_it(traced):
    """At the training gradient scale a parameter row reads its uses' trained input changes; at the init scale Adam's
    eps is sized at that training-scale row (`solve.size_eps`); and a step sized by its gradient reads its parameter
    row (`solve.rests_on`): each carries the saturation."""
    for scale in GradientScale:
        d = derive_for(traced.graph, ADAM, Assumptions(gradient_scale=scale))
        found = _saturated(d.crossovers)
        steps = {("delta", op.output.name) for op in d.graph.ops if op.param is not None
                 and op.param.name in d.gradient_sized and ("param", op.param.name) in found}
        assert ("param", "out.weight") in found, (scale, found)
        # at the init scale up.weight's own gradient rests on nothing: its step reaches the saturation through its eps
        assert ("delta", "up.weight") in steps, (scale, found)
        assert steps <= found, (scale, found)


def test_training_scale_rows_crossed_in_both_sweeps(traced):
    """Read at the training gradient scale (`module_conformance` re-reads the derivation there), with a declared P_eff
    whose meeting starts a second sweep (`validate._past_sweep`): in both sweeps the head's parameter row and its eps
    damping rest on the saturation (unplaced, so still crossed), while the norm's forward row and the head's gradient
    row, which read no trained change, keep their verdicts."""
    d = derive_for(traced.graph, ADAM)
    placed = finite_width.declare(d, ADAM, declared(16.0, "a test's declared P_eff"), damping=0.0)
    result = module_conformance(NormedProjection, EXAMPLE, traced, placed, parameterize(d, ADAM), ADAM, ratios=RATIOS,
                                seeds=SEEDS, gradient_scale=GradientScale.TRAINING, past=True, axes=("width",))
    assert result.sweeps["width"].ratios is not None
    for checks in (result["width"], result.past["width"]["width"]):
        checks = [c for c in checks if isinstance(c, Check)]
        assert {("param", "out.weight"), ("damped", "out.weight")} <= _crossed(checks)
        siblings = [c for c in checks if (c.quantity, c.name) in {("forward", "norm.weight"), ("grad", "out.weight")}]
        assert len(siblings) == 2 and all(c.undetermined is None for c in siblings), siblings
        assert fired(checks, MODULE_SIZES) == []


def test_a_held_route_keeps_what_its_steps_still_rest_on():
    """`validate.held_reading` re-reads the change rows with the selections held, which removes the route's flip term
    and its saturation. At the training scale a step sized by its gradient still reads its free parameter row resting
    on it, so its change row keeps it (the unembedding after the route); at the init scale nothing else rests on it,
    and the held rows drop it."""
    for scale in GradientScale:
        d = derive_for(moe_block(), SGD, Assumptions(gradient_scale=scale))
        free = _saturated(d.crossovers)
        held = _saturated(held_reading(d).crossovers)
        steps = {("delta", op.output.name) for op in d.graph.ops if op.param is not None
                 and op.param.name in d.gradient_sized and ("param", op.param.name) in free}
        assert ("delta", "unembed") in free, (scale, free)
        assert (("delta", "unembed") in held) == (scale == GradientScale.TRAINING), (scale, held)
        assert steps <= held, (scale, steps - held)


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
