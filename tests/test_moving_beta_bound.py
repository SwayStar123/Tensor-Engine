"""The moving-beta step bound (`MOVING_BETA_STEP_BOUND`) as `schedule` decides it from a transform's step-bound filters
(claim `adam_clock_bound` (d), a corrected EMA over an EMA), on the executed steps (`Elementwise.execute`) with
per-step betas."""
from __future__ import annotations

import math
from fractions import Fraction

import pytest
import torch

from tensor_engine import Mono
from tensor_engine.assumptions import MOVING_BETA_STEP_BOUND, REPRESENTABLE_SECOND_MOMENT, Decision, Rung
from tensor_engine.calculus import Elementwise, Identity, MemoryClocks, transform_rule_data
from tensor_engine.claims import ADAM_CLOCK_BOUND
from tensor_engine.filter_transforms import AdEMAMix, Corrected
from tensor_engine.sde import TrainingScale, schedule

MATCHED_SCALE = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))    # the matched horizon


def _clock(scheduled) -> str:
    """How `schedule` treats the moving-beta step bound at this use: "corrected" (an `adam_clock_bound` record in
    `ScheduleExponents.decided`, not stated) or "stated"."""
    stated = MOVING_BETA_STEP_BOUND in scheduled.assumes
    records = [o for o in scheduled.decided if o.name == MOVING_BETA_STEP_BOUND.name]
    assert not (stated and records) and len(records) <= 1 and all(o.outcome is Decision.DERIVED for o in records)
    if not records:
        assert stated
        return "stated"
    assert records[0].reason.split(" ")[0] == ADAM_CLOCK_BOUND.name
    return "corrected"

def _steps(transform, gradients, betas, eps=0.0, dtype=torch.float64):
    """The executed step after each update; ``betas``: one (b1, b2) pair, or one per update."""
    state, out = {}, []
    for t, g in enumerate(gradients, start=1):
        pair = betas if isinstance(betas[0], float) else betas[t - 1]
        out.append(transform.execute(torch.tensor([[g]], dtype=dtype), state, t, pair, eps).item())
    return out


def _adam_dir_s(gradients, betas, eps):
    """Lean `adamDirS` at each count: per-step EMAs, each corrected by 1 minus the product of its betas."""
    m = v = 0.0
    pa = pb = 1.0
    out = []
    for g, (a, b) in zip(gradients, betas):
        m, v, pa, pb = a * m + (1 - a) * g, b * v + (1 - b) * g * g, pa * a, pb * b
        out.append(m / (1 - pa) / (math.sqrt(v / (1 - pb)) + eps))
    return out


def test_the_lean_mirror_is_the_executed_step():
    """`adamDirS` (per-step betas) has no Lean differential: its recursion is checked here against
    `Elementwise.execute`."""
    rng = torch.Generator().manual_seed(2)
    g = torch.randn(200, generator=rng).tolist()
    pairs = [(0.5 + 0.49 * torch.rand(1, generator=rng).item(), 0.5 + 0.499 * torch.rand(1, generator=rng).item())
             for _ in g]
    for eps in (0.0, 1e-3):
        assert _steps(Elementwise(), g, pairs, eps) == pytest.approx(_adam_dir_s(g, pairs, eps), rel=1e-12)


def test_the_clock_discharge_needs_a_positive_eps():
    """At eps = 0 a zero state and g = 0 make the executed step 0/0 = nan where Lean's `adamDir` reads x/0 = 0, so
    `adam_clock_bound` (d) proves the bound only for a group whose base eps (scaled by a positive factor) is > 0."""
    assert math.isnan(_steps(Elementwise(), [0.0], (0.9, 0.999))[0])
    assert _steps(Elementwise(), [0.0], (0.9, 0.999), eps=1e-8)[0] == 0.0
    scale = TrainingScale(Mono.of(tokens=-1))

    def clock(**kwargs):
        return _clock(schedule(Elementwise(), scale, betas=(0.9, 0.999), **kwargs))

    assert clock() == clock(eps=0.0) == "stated" and clock(eps=1e-8) == "corrected"


def test_one_clock_decides_the_bound_from_the_step_filters():
    """`schedule` decides the bound exactly where a claim covers it: one clock, base b1^2 < b2 (`check_betas`' own
    condition, both betas below 1), eps > 0 and a second moment that is an EMA; corrected only for an EMA numerator, with
    eps outside the root (`adam_clock_bound` (d) is about m / (sqrt v + eps))."""
    scale = TrainingScale(Mono.of(tokens=-1))

    def clock(transform=Elementwise(), betas=(0.9, 0.95), eps=1e-8):
        return _clock(schedule(transform, scale, betas=betas, eps=eps))

    def clocked(first, second):
        return transform_rule_data(Elementwise(), memory_clocks=MemoryClocks(first, second))

    step = Mono.of(batch=1, tokens=-1)
    for betas in ((0.9, 0.95), (0.9, 0.9), (0.9, 0.85), (0.9, 0.82), (0.4, 0.3)):
        assert clock(betas=betas) == "corrected"                     # b2 above or below b1: one route
    assert clock(clocked(step, step)) == "corrected"
    assert clock(betas=(0.75, 0.5625)) == clock(betas=(0.75, 0.5)) == "stated"  # b2 <= b1^2 (`check_betas` refuses)
    assert clock(betas=(1.0, 0.9)) == "stated"                       # b1 = 1: no first gap to move
    assert clock(eps=None) == clock(eps=0.0) == "stated"             # 0/0 at a zero state
    assert clock(clocked(step, step * 2)) == "stated"                # different clocks
    assert clock(Elementwise(memory_class="hybrid")) == "stated"     # b1 fixed
    for other in (AdEMAMix(), Elementwise(moment="rows")):
        assert clock(other) == "stated"     # a corrected numerator of two EMAs; a block second moment
    assert clock(Corrected(Elementwise())) == "corrected"           # Adam on the corrected gradient c
    assert clock(Elementwise(power=2)) == "stated"                  # eps inside the root: not (d)'s step
    for unmoved in (Elementwise(memory_class="fixed"), Elementwise(damped=False), Identity()):
        assert MOVING_BETA_STEP_BOUND not in schedule(unmoved, scale, betas=(0.9, 0.95)).assumes  # no moving V


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16], ids=str)
@pytest.mark.parametrize("betas, bound", [((0.9, 0.999), 10.0), ((0.9, 0.9), 1.0)], ids=["moving", "equal"])
def test_the_discharge_needs_a_representable_second_moment(betas, bound, dtype):
    """A positive eps still leaves a step past the bound (kappa^-1/2 = 10, 1 for equal betas) when (1 - b2) g^2
    underflows in the state's dtype to 0 and the step is g / eps (zero state, g just above the numerator's range):
    even when the real-valued bound applies. A larger eps bounds this particular executed step, but schedule keeps
    the numerical premise explicit at either eps because the rendered betas and state dtype are not known here."""
    tiny = torch.finfo(dtype).tiny
    floor = math.sqrt(tiny) / (1 - betas[1])
    g, low = (1e-200, 1e-250) if dtype == torch.float64 else (1e-25, 1e-30)
    assert abs(_steps(Elementwise(), [g], betas, eps=low, dtype=dtype)[0]) > 100 * bound
    assert abs(_steps(Elementwise(), [g], betas, eps=2 * floor, dtype=dtype)[0]) < bound
    scale = TrainingScale(Mono.of(tokens=-1))

    for eps in (low, 2 * floor):
        scheduled = schedule(Elementwise(), scale, betas=betas, eps=eps)
        assert REPRESENTABLE_SECOND_MOMENT in scheduled.assumes and REPRESENTABLE_SECOND_MOMENT.rung is Rung.STATED
        assert _clock(scheduled) == "corrected"


def test_the_rendered_bfloat16_clock_keeps_representability_stated():
    """The base-betas eps floor misses underflow after both beta gaps transfer by 2^-40 (review R8)."""
    betas, eps = (0.5, 0.75), 2.0 ** -60
    assert eps >= math.sqrt(torch.finfo(torch.bfloat16).tiny) / (1 - betas[1])
    rendered = tuple(1 - (1 - beta) * 2.0 ** -40 for beta in betas)
    state = {}
    step = Elementwise().execute(torch.tensor([[2.0 ** -49]], dtype=torch.bfloat16), state, 1, rendered, eps)
    assert state["v"].item() == 0.0
    assert step.item() == 2048.0 > math.sqrt(2)

    scheduled = schedule(Elementwise(), MATCHED_SCALE, betas=betas, eps=eps)
    assert _clock(scheduled) == "corrected"
    assert REPRESENTABLE_SECOND_MOMENT in scheduled.assumes and REPRESENTABLE_SECOND_MOMENT.rung is Rung.STATED
