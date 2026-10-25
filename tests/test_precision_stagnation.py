import math
from fractions import Fraction

import pytest
import torch

from tensor_engine import ADAM, MUON, SGD, MultiplierFree, UnitInit, derive, parameterize
from tensor_engine.calculus import Chain, Elementwise
from tensor_engine.exponents import Mono
from tensor_engine.formats import BF16, FP16, FP32
from tensor_engine.model_zoo.models import deep_transformer, mlp
from tensor_engine.precision.stagnation import (fixes, ratio, schedule_tail, stagnation, stays, threshold,
                                                unchanged_fraction)
from tensor_engine.sde import TrainingScale, schedule

DTYPES = {BF16: torch.bfloat16, FP16: torch.float16}
FIXED_ADAM = Chain(Elementwise(memory_class="fixed"), "adam_fixed")
WEAK = TrainingScale.weak_force()
CENTRED = TrainingScale(WEAK.mean_gradient, axis_ranges=WEAK.axis_ranges, mean_noise_ratio=WEAK.mean_noise_ratio,
                        stationary_response="centred")


def _grid_points(fmt):
    """Representable values: zero, subnormals, the lowest normal binade's edge, powers of two and their neighbours."""
    tiny, normal = fmt.min_subnormal, fmt.min_normal
    points = {Fraction(0), tiny, 3 * tiny, normal, normal + fmt.ulp(normal)}
    for e in range(-12, 4):
        edge = Fraction(2) ** e
        points |= {edge, edge + fmt.ulp(edge), edge + 2 * fmt.ulp(edge), 2 * edge - fmt.ulp(edge)}
    return sorted(points | {-p for p in points})


@pytest.mark.parametrize("fmt", [BF16, FP16])
def test_stays_is_torch_round_to_nearest_even(fmt):
    # w + j ulp/16 needs at most t + 6 bits, so float64 -> float32 is exact and only the final cast rounds
    seen = set()
    for w in _grid_points(fmt):
        for j in range(-20, 21):
            delta = j * fmt.ulp(w) / 16
            stored = torch.tensor(float(w + delta), dtype=torch.float64).to(torch.float32).to(DTYPES[fmt])
            torch_stays = Fraction(stored.item()) == w
            assert stays(fmt, w, delta) == torch_stays, (fmt.name, w, delta)
            seen.add((abs(j) in (4, 8), torch_stays))
    # the cases that matter were exercised: ties and binade-edge quarter spacings, both kept and lost
    assert seen == {(True, True), (True, False), (False, True), (False, False)}


def test_stays_rejects_unrepresentable():
    with pytest.raises(ValueError):
        stays(BF16, Fraction(1) + FP32.ulp(Fraction(1)), 0)


def _monte_carlo(fmt, weight_rms, step, n, seed):
    gen = torch.Generator().manual_seed(seed)
    w = (torch.randn(n, generator=gen, dtype=torch.float64) * weight_rms).to(torch.float32).to(DTYPES[fmt])
    sign = torch.randint(0, 2, (n,), generator=gen, dtype=torch.float64) * 2 - 1
    after = (w.double() + sign * step(gen, n)).to(torch.float32).to(DTYPES[fmt])
    return (after == w).double().mean().item()


@pytest.mark.parametrize("fmt", [BF16, FP16])
@pytest.mark.parametrize("ratio_to_u", [0.13, 0.5, 1.37])
def test_unchanged_fraction_matches_monte_carlo(fmt, ratio_to_u):
    # constant-magnitude steps (sign descent, Adam's first step) and Gaussian steps; the magnitudes avoid grid atoms
    weight_rms = 0.0371
    rms = ratio_to_u * float(fmt.unit_roundoff) * weight_rms
    laws = {"constant": (lambda x: float(rms < x), lambda gen, n: torch.full((n,), rms, dtype=torch.float64)),
            "gaussian": (lambda x: math.erf(x / (rms * math.sqrt(2))),
                         lambda gen, n: torch.randn(n, generator=gen, dtype=torch.float64).abs() * rms)}
    n = 400_000
    for cdf, step in laws.values():
        predicted = unchanged_fraction(fmt, weight_rms, cdf)
        measured = _monte_carlo(fmt, weight_rms, step, n, seed=0)
        # 5 binomial standard errors (double rounding through float32 moves a fraction ~2^-16 of the tie band only)
        assert abs(measured - predicted) <= 5 * math.sqrt(predicted * (1 - predicted) / n) + 1 / n


@pytest.mark.parametrize("fmt", [BF16, FP16])
def test_unchanged_fraction_is_the_grid_sum_of_stays(fmt):
    # exact to float error, so it checks the binade-edge term the Monte Carlo cannot resolve: every positive finite
    # value v, weighted by the Gaussian mass rounding to it, kept for +step and -step by `stays`
    bits = torch.arange(1, 2 ** 15, dtype=torch.int32).to(torch.int16).view(DTYPES[fmt])
    values = [Fraction(v) for v in bits.float().tolist() if math.isfinite(v)]
    weight_rms, step = 0.0371, Fraction(0.61) * fmt.unit_roundoff * Fraction(0.0371)
    def mass(lo, hi):
        return math.erf(float(hi) / (weight_rms * math.sqrt(2))) - math.erf(float(lo) / (weight_rms * math.sqrt(2)))
    total = mass(0, fmt.min_subnormal / 2) * float(stays(fmt, 0, step))
    for v in values:
        down, up = fmt.ulp(v - fmt.min_subnormal), fmt.ulp(v)
        total += mass(v - down / 2, v + up / 2) * (stays(fmt, v, step) + stays(fmt, v, -step)) / 2
    assert unchanged_fraction(fmt, weight_rms, lambda x: float(step < x)) == pytest.approx(total, abs=1e-12)


def test_unchanged_fraction_limits():
    assert unchanged_fraction(BF16, 0.02, lambda x: 0.0) == 0.0
    assert unchanged_fraction(BF16, 0.02, lambda x: 1.0) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("graph", [mlp(), deep_transformer()], ids=["mlp", "deep_transformer"])
@pytest.mark.parametrize("gauge", [MultiplierFree(), UnitInit()], ids=["mup", "unit"])
def test_ratio_is_adam_lr_over_stored_init(graph, gauge):
    # Adam's stored step is its lr; the stored weight of a randomly initialised group is its init std (sigma dominates)
    d = derive(graph)
    rules = parameterize(d, ADAM, gauge)
    checked = 0
    for name, (exponent, unknown) in ratio(d, ADAM).items():
        scales = d.scales[name]
        assert unknown is None
        if scales.sigma is not None and scales.grown.le(scales.sigma):
            assert exponent == rules[name].lr - rules[name].init_std, name
            checked += 1
        else:
            assert exponent == Mono(), name     # zero init: the weight is its grown part, one step's scale
    assert checked == sum(r.sigma is not None for r in d.params.values() if r.mu is not None)


def test_hidden_matrix_ratio_falls_as_inverse_sqrt_width():
    exponents = ratio(derive(mlp()), ADAM)
    assert exponents["W_h1"][0] == Mono.of(width="-1/2")
    assert exponents["W_in"][0] == Mono() and exponents["W_out"][0] == Mono()


@pytest.mark.parametrize("optimizer, scale, walk", [(ADAM, WEAK, 1), (SGD, WEAK, 1), (FIXED_ADAM, CENTRED, 2)],
                         ids=["adam_slow", "sgd_slow", "adam_fixed"])
def test_schedule_part_keeps_the_run_displacement(optimizer, scale, walk):
    # iso-horizon: over steps = D/B the accumulated step is O(1), a drift (slow memory: steps x step) or a walk
    # (fixed memory, noise-driven: sqrt(steps) x step)
    d = derive(mlp())
    without, scheduled = ratio(d, optimizer), ratio(d, optimizer, scale)
    steps = schedule(optimizer.rule_data_for(d.params["W_h1"].param, d.params["W_h1"].geometry), scale).steps
    for name, (exponent, unknown) in scheduled.items():
        assert unknown is None
        part = exponent - without[name][0]
        assert part * walk + steps == Mono(), name
        assert not part.axes - {"batch", "tokens"}


def test_undetermined_schedule_keeps_width_and_reports_why():
    d = derive(mlp())
    exponent, unknown = ratio(d, MUON, WEAK)["W_h1"]
    assert unknown is not None and exponent == ratio(d, MUON)["W_h1"][0]
    record = next(r for r in stagnation(d, MUON, BF16, {"W_h1": (0.125, 1e-3)}, {"width": 64, "batch": 32,
                                                                                 "tokens": 1e6}, WEAK)
                  if r.param == "W_h1")
    assert record.crossings["batch"] is None and record.crossings["tokens"] is None
    assert record.crossings["width"] == pytest.approx(64 * (0.008 / float(threshold(BF16))) ** 2)
    assert any(unknown.reason in why for why in record.why)


def test_crossings_at_supplied_base_only():
    d = derive(mlp())
    weight, step = 0.125, 1e-3
    records = {r.param: r for r in stagnation(d, ADAM, BF16, {"W_h1": (weight, step)}, {"width": 64})}
    hidden = records["W_h1"]
    base = step / weight
    for label, level in [("bf16", threshold(BF16)), ("fp32 master weights", threshold(FP32)),
                         ("Kahan-compensated update", BF16.unit_roundoff ** 2 / 2)]:
        size = hidden.crossings["width"] if label == "bf16" else hidden.fix_crossings[label]["width"]
        assert size == pytest.approx(64 * (base / float(level)) ** 2)
        assert hidden.ratio.at({"width": size / 64}) == pytest.approx(float(level))
    # bf16 stalls first, then Kahan (a 2t-bit accumulator), then fp32
    assert hidden.crossings["width"] < hidden.fix_crossings["Kahan-compensated update"]["width"] \
        < hidden.fix_crossings["fp32 master weights"]["width"]
    assert records["W_in"].crossings == {"width": None}       # no base supplied
    assert records["W_in"].why == ("no base weight and step RMS supplied",)


def test_fixes_are_spec_constants():
    by_name = {fix.name: fix for fix in fixes(FP16)}
    assert by_name["fp32 master weights"].threshold == Fraction(1, 2 ** 25)
    assert by_name["Kahan-compensated update"].threshold == Fraction(1, 2 ** 23)
    assert by_name["stochastic rounding"].threshold is None
    assert "0.125" in by_name["Kahan-compensated update"].condition      # fp16 min_normal / u = 2^-14 / 2^-11


@pytest.mark.parametrize("peak, level", [(0.01, 0.002), (0.004, 0.003)])
def test_schedule_tail_closed_forms(peak, level):
    assert schedule_tail(peak, level, lambda t: 1 - t) == pytest.approx(level / peak, abs=1e-9)
    cosine = 1 - math.acos(2 * level / peak - 1) / math.pi
    assert schedule_tail(peak, level, lambda t: (1 + math.cos(math.pi * t)) / 2) == pytest.approx(cosine, abs=1e-9)
    # a warmup below the level does not count: only the final stretch
    warm = lambda t: t / 0.5 if t < 0.5 else 2 * (1 - t)
    assert schedule_tail(peak, level, warm) == pytest.approx(level / (2 * peak), abs=1e-9)


def test_nonpositive_base_is_rejected():
    with pytest.raises(ValueError):
        stagnation(derive(mlp()), ADAM, BF16, {"W_h1": (0.125, 0.0)}, {"width": 64})


def test_schedule_tail_edges():
    assert schedule_tail(0.01, 0.002, lambda t: 1.0) == 0.0
    assert schedule_tail(0.001, 0.002, lambda t: 1.0) == 1.0
