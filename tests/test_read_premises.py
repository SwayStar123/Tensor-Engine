"""Premises of two credited claims read beyond their Lean statements: sde_steps (B <= D) and round_nearest_stall."""
from __future__ import annotations

import math
from fractions import Fraction

import torch

from tensor_engine import sde
from tensor_engine.calculus import Elementwise
from tensor_engine.claims import ROUND_NEAREST_STALL, SDE_FILTER_PARTIAL_SUM, SDE_STEPS
from tensor_engine.exponents import Mono
from tensor_engine.formats import BF16, FP16
from tensor_engine.precision.accumulation import SWAMPING_AT_RMS, Rounding, _error
from tensor_engine.precision.lint import _swamped
from tensor_engine.primitives.base import Accumulation


def test_schedule_steps_outside_lean_range_and_stated():
    s = sde.schedule(Elementwise(), sde.TrainingScale.weak_force(), betas=(0.9, 0.999), eps=1e-8)
    assert s.steps == Mono.of(tokens=1, batch=-1)
    d0, b0 = 2**20, 2**10
    ratio = 2**12                       # batch grown past D: the executed step count is 1, the exponent reads 0.25
    engine = (d0 / b0) * ratio ** float(s.steps.get("batch"))
    assert engine < 1 <= math.ceil(d0 / (b0 * ratio))
    assert sde.AT_LEAST_ONE_STEP in s.assumes
    assert {SDE_STEPS.name, SDE_FILTER_PARTIAL_SUM.name} <= set(sde.AT_LEAST_ONE_STEP.consequence)


def test_accumulation_move_read_at_rms_is_stated():
    acc = Accumulation("dot", Mono.of(width=1), Mono.of(width=Fraction(1, 2)))
    k0 = 1024
    e = _error("y", acc, BF16, Rounding.NEAREST, k0)
    assert SWAMPING_AT_RMS in e.stated
    assert ROUND_NEAREST_STALL.name in SWAMPING_AT_RMS.consequence
    assert SWAMPING_AT_RMS not in _error("y", acc, BF16, Rounding.STOCHASTIC, k0).stated
    # executed bf16 round-to-nearest adds below the reported crossing: terms are already absorbed
    k = int(e.breaks(1e9, "width", 1.0) * k0) // 4
    torch.manual_seed(0)
    s = torch.zeros((), dtype=torch.bfloat16)
    absorbed = 0
    for x in torch.randn(k, dtype=torch.float64).to(torch.bfloat16):
        new = s + x
        absorbed += int(new == s and x != 0)
        s = new
    assert absorbed > 0
    assert "UPPER BOUND" not in type(e).breaks.__doc__


def test_move_needs_normal_partial_sum():
    s = torch.tensor(1.013e-6, dtype=torch.float16)
    assert 0 < s.item() < torch.finfo(torch.float16).smallest_normal
    u = float(FP16.unit_roundoff)
    t = 40 * u * s.item()                   # a (wider-format) term far above u|s|: the move bound's |t| > u|s|
    assert t > u * s.item()
    absorbed = torch.tensor(s.item() + t, dtype=torch.float64).to(torch.float16)    # fp16 round to nearest
    assert absorbed.item() == s.item()
    assert "normal" in SWAMPING_AT_RMS.statement


def test_lint_stall_wording_not_sure():
    assert "surely" not in _swamped.__doc__
    from tensor_engine.precision import lint
    import inspect
    assert "surely from" not in inspect.getsource(lint._accumulation)
