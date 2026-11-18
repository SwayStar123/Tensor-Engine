"""Premises of two credited claims read beyond their Lean statements: sde_steps (B <= D) and round_nearest_stall."""
from __future__ import annotations

from fractions import Fraction

import pytest
import torch

from tensor_engine import sde
from tensor_engine.calculus import Elementwise
from tensor_engine.claims import ROUND_NEAREST_STALL
from tensor_engine.exponents import Mono
from tensor_engine.formats import BF16, FP16
from tensor_engine.precision.accumulation import SWAMPING_AT_RMS, Rounding, _error
from tensor_engine.primitives.base import Accumulation


def test_schedule_reads_d_over_b_steps_and_states_at_least_one():
    """K = D/B falls below the one step a run takes once B outgrows D: the schedule states B <= D."""
    s = sde.schedule(Elementwise(), sde.TrainingScale.weak_force(), betas=(0.9, 0.999), eps=1e-8)
    assert s.steps == Mono.of(tokens=1, batch=-1)
    assert sde.AT_LEAST_ONE_STEP in s.assumes


ACC = Accumulation("dot", Mono.of(width=1), Mono.of(width=Fraction(1, 2)))     # a sum of K independent terms


def test_bf16_nearest_absorbs_typical_terms_from_the_reported_crossing():
    """Executed bf16 round-to-nearest sums of unit terms: a sixteenth of the way to the engine's crossing (`breaks`)
    most terms still move; past it nearly half are absorbed."""
    k0 = 1024
    crossing = int(_error("y", ACC, BF16, Rounding.NEAREST, k0).breaks(1e9, "width", 1.0) * k0)
    torch.manual_seed(0)
    terms = torch.randn(2 * crossing, 16, dtype=torch.float64).to(torch.bfloat16)
    s = torch.zeros(16, dtype=torch.bfloat16)
    absorbed = torch.zeros(len(terms))
    for i, t in enumerate(terms):
        new = s + t
        absorbed[i] = ((new == s) & (t != 0)).double().mean()
        s = new
    assert absorbed[crossing // 32:crossing // 16].mean() < 0.15
    assert absorbed[crossing:].mean() > 0.4


@pytest.mark.parametrize("fmt", [BF16, FP16])
@pytest.mark.parametrize("rounding", list(Rounding))
def test_move_bound_reads_state_swamping_at_rms(fmt, rounding):
    """Wherever the move bound is read (round to nearest), its RMS and normal-partial-sum premise is stated."""
    e = _error("y", ACC, fmt, rounding, 1024)
    assert (e.swamping is not None) == (rounding == Rounding.NEAREST) == (SWAMPING_AT_RMS in e.stated)


def test_move_needs_normal_partial_sum():
    """`SWAMPING_AT_RMS`'s normal-sum premise: a subnormal fp16 partial sum absorbs a term far above the move bound."""
    s = torch.tensor(1.013e-6, dtype=torch.float16)
    assert 0 < s.item() < torch.finfo(torch.float16).smallest_normal
    t = 40 * float(ROUND_NEAREST_STALL.value("move")) * float(FP16.unit_roundoff) * s.item()
    absorbed = torch.tensor(s.item() + t, dtype=torch.float64).to(torch.float16)    # fp16 round to nearest
    assert absorbed.item() == s.item()
