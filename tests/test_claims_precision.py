"""The Precision claims: the Lean grid model is `formats.Format`'s, and the precision rules compute from the claims."""
from dataclasses import replace
from fractions import Fraction

import pytest

from tensor_engine import ADAM, derive
from tensor_engine.claims import ROUND_NEAREST_STALL, STOCHASTIC_ROUNDING_VARIANCE
from tensor_engine.exponents import Mono
from tensor_engine.formats import BF16, FORMATS, floor_log2
from tensor_engine.model_zoo.models import mlp
from tensor_engine.precision import accumulation, rounding, stagnation
from tensor_engine.precision.accumulation import accumulation_errors
from tensor_engine.precision.quantity import Quantity
from tensor_engine.precision.rounding import RoundingNoise, sr_variance
from tensor_engine.precision.stagnation import StepLaw, fixes, stays
from tests.patching import patch_claim
from tests.test_precision_accumulation import block


@pytest.mark.parametrize("fmt", list(FORMATS.values()), ids=list(FORMATS))
def test_formats_are_the_lean_grid(fmt):
    """`Precision.ulp t emin`: smallest normal 2^emin, subnormal spacing 2^(emin - t + 1), t >= 1."""
    emin = floor_log2(fmt.min_normal)
    assert fmt.min_normal == Fraction(2) ** emin
    assert fmt.min_subnormal == Fraction(2) ** (emin - fmt.significand_bits + 1)
    assert fmt.significand_bits >= 1 and fmt.unit_roundoff == Fraction(1, 2 ** fmt.significand_bits)
    assert (fmt.max / fmt.ulp(fmt.max)).denominator == 1      # the largest value is a grid point


def test_stays_obeys_the_claimed_bounds():
    """`stays` (exact round to nearest even) on normal BF16 grid points, read against the claim's constants."""
    u, stall, move = BF16.unit_roundoff, ROUND_NEAREST_STALL.value("stall"), ROUND_NEAREST_STALL.value("move")
    for w in (Fraction(1), Fraction(3, 2), BF16.min_normal, 2 * BF16.min_normal - BF16.ulp(BF16.min_normal)):
        for sign in (1, -1):
            assert stays(BF16, w, sign * stall * u * w * Fraction(99, 100))
            assert not stays(BF16, w, sign * move * u * w * Fraction(101, 100))
    assert stays(BF16, 1, -u / 2) and not stays(BF16, 1, -u / 2 - u / 64)    # the power of two: tight below


def test_stagnation_rules_read_the_stall_claim(monkeypatch):
    before = {fix.name: fix.bound for fix in fixes(BF16)}
    patch_claim(monkeypatch, stagnation, "ROUND_NEAREST_STALL",
                replace(ROUND_NEAREST_STALL, constants=(("stall", Fraction(1, 4)), ("move", Fraction(1)))))
    after = {fix.name: fix.bound for fix in fixes(BF16)}
    assert after["fp32 master weights"] == before["fp32 master weights"] / 2
    assert after["Kahan-compensated update"] == before["Kahan-compensated update"] / 2


def test_stagnation_crossing_reads_the_stall_claim(monkeypatch):
    d = derive(mlp())

    def guaranteed():
        (record,) = [r for r in stagnation.stagnation(d, ADAM, BF16, StepLaw.GAUSSIAN, 0.5, {"W_h1": (0.125, 1e-3)},
                                                      {"width": 64}) if r.param == "W_h1"]
        return record.guaranteed["width"]

    before = guaranteed()
    patch_claim(monkeypatch, stagnation, "ROUND_NEAREST_STALL",
                replace(ROUND_NEAREST_STALL, constants=(("stall", Fraction(1, 4)), ("move", Fraction(1)))))
    # the step / weight ratio scales as width^(-1/2): halving the sure-stall bound quadruples the crossing width
    assert guaranteed() == pytest.approx(4 * before)


def test_swamping_reads_the_stall_claim(monkeypatch):
    d = derive(block())
    base = {(e.op, e.sum.what): 32 for e in accumulation_errors(d, BF16, "nearest")}

    def swamping():
        return {(e.op, e.sum.what): e.swamping.base for e in accumulation_errors(d, BF16, "nearest", base)
                if e.swamping.base is not None}

    before = swamping()
    patch_claim(monkeypatch, accumulation, "ROUND_NEAREST_STALL",
                replace(ROUND_NEAREST_STALL, constants=(("stall", Fraction(1, 2)), ("move", Fraction(3)))))
    after = swamping()
    assert before and after.keys() == before.keys()
    assert all(after[k] == pytest.approx(3 * before[k]) for k in before)


def test_sr_variance_and_bound_read_the_sr_claim(monkeypatch):
    x = Fraction(1) + 3 * BF16.ulp(Fraction(1)) / 4
    assert sr_variance(BF16, x) == (x - 1) * (1 + BF16.ulp(Fraction(1)) - x)
    record = RoundingNoise("w", BF16, Quantity(Mono(), 1.0), Quantity(Mono(), 1e-3), Quantity(Mono(), 1e-4),
                           Mono(), Mono(), ())
    u = float(BF16.unit_roundoff)
    assert record.variance({}) == pytest.approx(min(2 * u * 1e-3, u ** 2))
    patch_claim(monkeypatch, rounding, "STOCHASTIC_ROUNDING_VARIANCE",
                replace(STOCHASTIC_ROUNDING_VARIANCE, constants=(("linear", Fraction(1, 64)), ("square", Fraction(1))),
                        evaluator=lambda k, magnitude, low, high: 7))
    assert record.variance({}) == pytest.approx(u * 1e-3 / 64)
    assert sr_variance(BF16, x) == 7
