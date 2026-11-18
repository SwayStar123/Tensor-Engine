"""Executed negative controls for claims whose engine reading was narrowed to what Lean proves, one section each."""
from __future__ import annotations

from fractions import Fraction

import pytest
import torch

from tensor_engine import derive, torch_ops
from tensor_engine.assumptions import NORMAL_PARTIAL_SUMS
from tensor_engine.claims import FIXED_SUM_ANNIHILATION, ROUND_NEAREST_STALL
from tensor_engine.claims.core import Bounds
from tensor_engine.formats import BF16, FP16
from tensor_engine.model_zoo.models import mlp, multi_stream
from tensor_engine.precision.accumulation import accumulation_errors
from tensor_engine.precision.stagnation import stays
from tools.formalization_map import conditions


# ----- round_nearest_stall: the move constant is tight; its move part needs a normal partial sum ---------------------

_FORMATS = ((FP16, torch.float16), (BF16, torch.bfloat16))


def _rounds_to(w: float, d: float, dtype) -> float:
    """One round-to-nearest-even of the exact w + d into ``dtype`` (float64 holds w + d exactly here)."""
    return (torch.tensor(w, dtype=torch.float64) + d).to(dtype).item()


@pytest.mark.parametrize("fmt, dtype", _FORMATS, ids=lambda f: getattr(f, "name", ""))
@pytest.mark.parametrize("e", (0, 7))
def test_round_nearest_move_threshold_is_tight_at_a_power_of_two(fmt, dtype, e):
    """At w = 2^e every 0 < d < move u|w| is absorbed (the Lean tightness conjunct), just above it the sum moves."""
    move, u, w = float(ROUND_NEAREST_STALL.value("move")), float(fmt.unit_roundoff), 2.0 ** e
    for share in (0.51, 0.75, 0.99):
        d = share * move * u * w
        assert _rounds_to(w, d, dtype) == w and stays(fmt, w, d)
    d = 1.01 * move * u * w
    assert _rounds_to(w, d, dtype) != w and not stays(fmt, w, d)


@pytest.mark.parametrize("fmt, dtype", _FORMATS, ids=lambda f: getattr(f, "name", ""))
@pytest.mark.parametrize("below", (4, 64))
def test_round_nearest_move_fails_on_a_subnormal_partial_sum(fmt, dtype, below):
    """A subnormal w absorbs a term of 4 move u|w|, so the swamping readers state `NORMAL_PARTIAL_SUMS`."""
    w = float(fmt.min_normal) / below
    d = 4 * float(ROUND_NEAREST_STALL.value("move")) * float(fmt.unit_roundoff) * w
    assert w != 0 and _rounds_to(w, d, dtype) == w and stays(fmt, Fraction(w), Fraction(d))
    assert "normal partial sums" in conditions(ROUND_NEAREST_STALL)
    errors = accumulation_errors(derive(mlp(2)), fmt, "nearest")
    assert errors and all(NORMAL_PARTIAL_SUMS in e.stated for e in errors if e.swamping is not None)
    assert all(NORMAL_PARTIAL_SUMS not in e.stated for e in accumulation_errors(derive(mlp(2)), fmt, "stochastic"))


# ----- fixed_sum_annihilation: an upper bound only; zero-sum columns can annihilate a nonzero deviation ------------

def _rms(t: torch.Tensor) -> float:
    return t.pow(2).mean().sqrt().item()


@pytest.mark.parametrize("d", (256, 4096))
def test_fixed_sum_annihilation_is_not_attained(d):
    """Three streams, deviation (e, -e, 0), a change with zero column sums orthogonal to it: the mix's change is 0."""
    torch.manual_seed(0)
    m, e = torch.randn(1, d, dtype=torch.float64), torch.randn(1, d, dtype=torch.float64)
    x = m + torch.cat([e, -e, torch.zeros_like(e)])
    mixing = torch.full((3, 3), 1 / 3, dtype=torch.float64)
    change = 0.1 * torch.tensor([[1., 1., 1.], [1., 1., 1.], [-2., -2., -2.]], dtype=torch.float64)
    dy = torch_ops.mix_streams(mixing + change, x) - torch_ops.mix_streams(mixing, x)
    deviation = x - x.mean(0, keepdim=True)
    assert _rms(change) > 0.1 and _rms(deviation) > 0.5
    assert _rms(dy) < 1e-12 * _rms(change) * _rms(deviation)
    assert FIXED_SUM_ANNIHILATION.unattained and FIXED_SUM_ANNIHILATION.bounds is Bounds.UPPER


@pytest.mark.parametrize("n", (3, 8))
def test_fixed_sum_annihilation_bound_holds_executed(n):
    """The Cauchy-Schwarz conjunct on the executed mix: ms(dM X) <= n^2 ms(dM) ms(X - mean) for zero-sum columns."""
    torch.manual_seed(1)
    for _ in range(20):
        change = torch.randn(n, n, dtype=torch.float64)
        change -= change.mean(0, keepdim=True)
        x = torch.randn(n, 64, dtype=torch.float64) + torch.randn(1, 64, dtype=torch.float64)
        dy = torch_ops.mix_streams(change, x)
        deviation = x - x.mean(0, keepdim=True)
        assert _rms(dy) ** 2 <= n ** 2 * _rms(change) ** 2 * _rms(deviation) ** 2


def test_fixed_sum_mix_change_is_read_unattained():
    """The eps = 0 mHC stack's stream mixing: its change is bounded, no longer read attained."""
    d = derive(multi_stream(blocks=1, eps=0.0))
    assert d.delta["mixed0"] is not None and d.attained_delta["mixed0"] is None
