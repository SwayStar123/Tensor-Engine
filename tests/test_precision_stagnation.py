import math
from dataclasses import replace
from fractions import Fraction

import pytest
import torch

from tensor_engine import ADAM, MUON, SGD, MultiplierFree, UnitInit, derive, parameterize
from tensor_engine.calculus import Chain, Elementwise
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import Mono
from tensor_engine.formats import BF16, E4M3, FP16, FP32, FP64
from tensor_engine.intervals import I
from tensor_engine.model_zoo.models import deep_transformer, mlp
from tensor_engine.precision.stagnation import (STEP_SCALE, Arc, SchedulePiece, StepLaw, fixes, guaranteed_fraction,
                                                ratio, schedule_tail, stagnation, stall_ratio, stays,
                                                unchanged_fraction)
from tensor_engine.rules import ParamScales
from tensor_engine.sde import TrainingScale, parameter_schedules, row_premises, schedule
from tests import bands

DTYPES = {BF16: torch.bfloat16, FP16: torch.float16}
FIXED_ADAM = Chain(Elementwise(memory_class="fixed"), "adam_fixed")
WEAK = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))
CENTRED = replace(WEAK, stationary_response="centred")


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


@pytest.mark.parametrize("fmt", [BF16, FP16])
def test_sure_stall_and_sure_move_bounds(fmt):
    u = fmt.unit_roundoff
    # the boundary: at |d| = u|w| a power of two keeps its even significand upward and moves downward
    for e in range(-4, 4):
        edge = Fraction(2) ** e
        assert stays(fmt, edge, u * edge) and not stays(fmt, edge, -u * edge)
    for w in _grid_points(fmt):
        if abs(w) < fmt.min_normal:
            continue
        for k in range(1, 40):
            small, large = abs(w) * u / 2 * k / 40, abs(w) * u * (1 + Fraction(k, 40))
            assert stays(fmt, w, small) and stays(fmt, w, -small)
            assert not stays(fmt, w, large) and not stays(fmt, w, -large)


def _monte_carlo(fmt, weight_rms, step, n, seed):
    gen = torch.Generator().manual_seed(seed)
    w = (torch.randn(n, generator=gen, dtype=torch.float64) * weight_rms).to(torch.float32).to(DTYPES[fmt])
    sign = torch.randint(0, 2, (n,), generator=gen, dtype=torch.float64) * 2 - 1
    after = (w.double() + sign * step(gen, n)).to(torch.float32).to(DTYPES[fmt])
    return (after == w).double().mean().item()


def _steps(law, rms):
    if law is StepLaw.CONSTANT:
        return lambda gen, n: torch.full((n,), rms, dtype=torch.float64)
    return lambda gen, n: torch.randn(n, generator=gen, dtype=torch.float64).abs() * rms


@pytest.mark.parametrize("fmt", [BF16, FP16])
@pytest.mark.parametrize("ratio_to_u", [0.13, 0.5, 1.37])
@pytest.mark.parametrize("law", list(StepLaw))
def test_unchanged_fraction_matches_monte_carlo(fmt, ratio_to_u, law):
    weight_rms = 0.0371
    rms = ratio_to_u * float(fmt.unit_roundoff) * weight_rms    # magnitudes avoid grid atoms
    n = 400_000
    predicted = unchanged_fraction(fmt, weight_rms, lambda x: law.cdf(x / rms))
    measured = _monte_carlo(fmt, weight_rms, _steps(law, rms), n, seed=0)
    # the binomial band (double rounding through float32 moves a fraction ~2^-16 of the tie band only)
    assert abs(measured - predicted) <= bands.proportion(n, predicted) + 1 / n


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


@pytest.mark.parametrize("law", list(StepLaw))
def test_guaranteed_fraction_matches_monte_carlo(law):
    gen = torch.Generator().manual_seed(1)
    n, r, bound = 400_000, 0.7, 0.5
    w = torch.randn(n, generator=gen, dtype=torch.float64)
    d = _steps(law, r)(gen, n)
    measured = (d < bound * w.abs()).double().mean().item()
    predicted = guaranteed_fraction(bound, r, law)
    assert abs(measured - predicted) <= bands.proportion(n, predicted)


@pytest.mark.parametrize("law", list(StepLaw))
@pytest.mark.parametrize("level", [0.1, 0.5, 0.9])
def test_stall_ratio_is_where_the_level_of_entries_stall(law, level):
    # the meaning of a crossing: at the solved ratio at least `level` stall, just above it fewer do, and the
    # sure-stall part (|d| < u|w|/2) never exceeds it
    weight_rms = 0.05
    r = stall_ratio(BF16, weight_rms, law, level)
    fraction = lambda ratio_: unchanged_fraction(
        BF16, weight_rms, lambda x: law.cdf(Fraction(x) / (Fraction(weight_rms) * Fraction(ratio_))))
    assert fraction(r) >= level > fraction(r * (1 + 1e-9))
    assert guaranteed_fraction(float(BF16.unit_roundoff) / 2, r, law) <= fraction(r)
    n = 400_000
    # just below r: a constant step at r sits on a tie, and float32 resolves 2^-16 of a bf16 spacing only
    just_below = r * (1 - 1e-3)
    measured = _monte_carlo(BF16, weight_rms, _steps(law, just_below * weight_rms), n, seed=2)
    assert abs(measured - fraction(just_below)) <= bands.proportion(n, fraction(just_below))


def test_unchanged_fraction_limits():
    assert unchanged_fraction(BF16, 0.02, lambda x: 0.0) == 0.0
    assert unchanged_fraction(BF16, 0.02, lambda x: 1.0) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("graph", [mlp(), deep_transformer()], ids=["mlp", "deep_transformer"])
@pytest.mark.parametrize("gauge", [MultiplierFree(), UnitInit()], ids=["mup", "unit"])
def test_ratio_is_adam_lr_over_stored_weight_scale(graph, gauge):
    # Adam's stored step is its lr; a randomly initialised group's stored weight is its init std (sigma dominates);
    # a zero-init group's weight is its accumulated updates, one step's scale on the derivation's axes (`ParamScales`)
    d = derive(graph)
    rules = parameterize(d, ADAM, gauge)
    checked = 0
    for name, (quantity, assumes) in ratio(d, ADAM).items():
        scales, exponent = d.scales[name], quantity.exponent
        assert quantity.open is None and assumes == ()
        if scales.sigma is not None and scales.grown.le(scales.sigma):
            assert exponent == rules[name].lr - rules[name].init_std, name
            checked += 1
        else:
            assert scales.sigma is None and exponent == Mono(), name
    assert checked == sum(r.sigma is not None for r in d.params.values() if r.mu is not None)


def test_hidden_matrix_ratio_falls_as_inverse_sqrt_width():
    exponents = ratio(derive(mlp()), ADAM)
    assert exponents["W_h1"][0].exponent == Mono.of(width="-1/2")
    assert exponents["W_in"][0].exponent == Mono() and exponents["W_out"][0].exponent == Mono()


def test_incomparable_weight_parts_are_piecewise():
    """Weight parts n^-1/2 (init) and L^-1 (grown) are incomparable: the weight is max(n^-1/2, L^-1), so the ratio to
    the n^-1 step is min(L n^-1, n^-1/2), an envelope with no single crossing (along width alone min(-1, -1/2) = -1,
    along depth min(1, 0) = 0)."""
    d = derive(mlp())
    d.scales["W_h1"] = ParamScales(Mono.of(width="-1/2"), d.scales["W_h1"].mu, Mono.of(depth=-1))
    quantity, _ = ratio(d, ADAM)["W_h1"]
    assert not isinstance(quantity.exponent, Mono) and quantity.exponent.get("width") == -1
    assert quantity.exponent.get("depth") == 0
    assert str(quantity.exponent) == "min(L n^-1, n^(-1/2))"
    record = next(r for r in stagnation(d, ADAM, BF16, StepLaw.CONSTANT, 0.5, {"W_h1": (0.1, 1e-4)},
                                        {"width": 64}) if r.param == "W_h1")
    assert set(record.crossings.values()) == {None} and set(record.guaranteed.values()) == {None}
    assert "the ratio is piecewise (min(L n^-1, n^(-1/2))): no single crossing" in record.why


@pytest.mark.parametrize("optimizer, scale, walk", [(ADAM, WEAK, 1), (SGD, WEAK, 1), (FIXED_ADAM, CENTRED, 2)],
                         ids=["adam_slow", "sgd_slow", "adam_fixed"])
def test_schedule_part_keeps_the_run_displacement(optimizer, scale, walk):
    # iso-horizon: over steps = D/B the accumulated step is O(1), a drift (slow memory: steps x step) or a walk
    # (fixed memory, noise-driven: sqrt(steps) x step)
    d = derive(mlp())
    without, scheduled = ratio(d, optimizer), ratio(d, optimizer, scale)
    steps = schedule(optimizer.rule_data_for(d.params["W_h1"].param, d.params["W_h1"].geometry), scale).steps
    for name, (quantity, assumes) in scheduled.items():
        group = schedule(optimizer.rule_data_for(d.params[name].param, d.params[name].geometry), scale)
        assert quantity.open is None and assumes == group.assumes + row_premises(d, name)
        part = quantity.exponent - without[name][0].exponent
        assert part * walk + steps == Mono(), name
        assert not part.axes - {"batch", "tokens"}


def test_muon_vector_groups_take_its_fixed_memory_adam():
    # Muon's descriptor runs its vectors on a fixed-beta Adam (not ADAM's slow memory): a noise walk, B^(1/2) D^(-1/2)
    d = derive(mlp())
    r = d.params["b_in"]
    assert MUON.rule_data_for(r.param, r.geometry).memory_class == "fixed"
    quantity, _ = ratio(d, MUON, WEAK)["b_in"]
    assert quantity.open is None and quantity.exponent == Mono.of(batch="1/2", tokens="-1/2")


def test_undetermined_schedule_keeps_width_and_reports_why():
    d = derive(mlp())
    quantity, _ = ratio(d, MUON, WEAK)["W_h1"]
    unknown = quantity.open.why
    assert quantity.open.axes == {"batch", "tokens"} and quantity.exponent == ratio(d, MUON)["W_h1"][0].exponent
    record = next(r for r in stagnation(d, MUON, BF16, StepLaw.CONSTANT, 0.5, {"W_h1": (0.125, 1e-3)},
                                        {"width": 64, "batch": 32, "tokens": 1e6}, WEAK) if r.param == "W_h1")
    assert record.crossings["batch"] is None and record.crossings["tokens"] is None
    limit = stall_ratio(BF16, 0.125, StepLaw.CONSTANT, 0.5)
    assert record.crossings["width"] == pytest.approx(64 * (0.008 / limit) ** 2)
    assert any(unknown.reason in why for why in record.why)


@pytest.mark.parametrize("law", list(StepLaw))
def test_crossings_at_supplied_base_only(law):
    d = derive(mlp())
    weight, step, level = 0.125, 1e-3, 0.5
    records = {r.param: r for r in stagnation(d, ADAM, BF16, law, level, {"W_h1": (weight, step)}, {"width": 64})}
    hidden = records["W_h1"]
    base = step / weight
    exact = stall_ratio(BF16, weight, law, level)
    assert hidden.crossings["width"] == pytest.approx(64 * (base / exact) ** 2)
    for size, bound in [(hidden.guaranteed["width"], BF16.unit_roundoff / 2),
                        (hidden.fix_crossings["fp32 master weights"]["width"], FP32.unit_roundoff / 2),
                        (hidden.fix_crossings["Kahan-compensated update"]["width"], BF16.unit_roundoff ** 2 / 4)]:
        at = hidden.ratio.at({"width": size / 64})
        assert guaranteed_fraction(float(bound), at, law) == pytest.approx(level, rel=1e-6)
    # stalls set in first, then surely, then under Kahan (a 2t-bit accumulator), then in fp32
    assert hidden.crossings["width"] < hidden.guaranteed["width"] \
        < hidden.fix_crossings["Kahan-compensated update"]["width"] < hidden.fix_crossings["fp32 master weights"]["width"]
    assert records["W_in"].crossings == {"width": None}       # no base supplied
    assert records["W_in"].why == ("no base weight and step RMS supplied", "batch and tokens: no training scale given")
    assert STEP_SCALE not in hidden.assumes
    trained = next(r for r in stagnation(d, ADAM, BF16, law, level, {"W_h1": (weight, step)}, {"width": 64}, WEAK)
                   if r.param == "W_h1")
    scheduled = schedule(ADAM.rule_data_for(d.params["W_h1"].param, d.params["W_h1"].geometry), WEAK).assumes
    assert STEP_SCALE in trained.assumes and set(scheduled) <= set(trained.assumes)


def test_nonpositive_base_is_rejected():
    with pytest.raises(ValueError):
        stagnation(derive(mlp()), ADAM, BF16, StepLaw.CONSTANT, 0.5, {"W_h1": (0.125, 0.0)}, {"width": 64})


def test_an_unreachable_stall_level_is_refused_not_a_zero_crossing():
    """At weight RMS 400 in E4M3 the overflow mass keeps the stalled fraction below 0.99 at every ratio."""
    assert math.erf(float(E4M3.overflow) / (400 * math.sqrt(2))) < 0.99
    with pytest.raises(ValueError, match="not reached"):
        stagnation(derive(mlp()), ADAM, E4M3, StepLaw.GAUSSIAN, 0.99, {"W_h1": (400, 1)}, {"width": 64})


def _kahan(w, step, steps):
    """Kahan-compensated updates in the storage dtype: every op rounds to it."""
    c = torch.zeros_like(w)
    for _ in range(steps):
        y = step - c
        t = w + y
        c = (t - w) - y
        w = t
    return w


@pytest.mark.parametrize("fmt", [BF16, FP16])
@pytest.mark.parametrize("sign", [1, -1])
def test_kahan_bound_in_torch(fmt, sign):
    # with h the spacing toward the step (below a power of two: ulp(w)/2), no entry ever moves below u h/4 nor below
    # u^2 |w|/4; above u h/2 every entry carries
    gen = torch.Generator().manual_seed(3)
    w0 = torch.cat([torch.rand(4000, generator=gen) * 2 + 0.5, torch.tensor([0.5, 1.0, 2.0] * 50)]).to(DTYPES[fmt])
    assert w0.abs().min() >= float(4 * fmt.min_normal / fmt.unit_roundoff)     # c is normal where it carries
    u = float(fmt.unit_roundoff)
    h = torch.tensor([float(fmt.ulp(Fraction(v) if sign > 0 else Fraction(v) - fmt.min_subnormal))
                      for v in w0.float().tolist()])
    steps = int(4 / u)       # sums to at least h at the bound
    for bound in (u * h / 4, u * u * w0.double().abs() / 4):
        for factor in (0.5, 0.9):
            step = (sign * bound * factor).to(DTYPES[fmt])
            assert torch.equal(_kahan(w0, step, steps), w0)
    step = (sign * u * h * 3 / 4).to(DTYPES[fmt])
    assert torch.equal(w0 + step, w0)       # plain storage stalls
    assert ((_kahan(w0, step, steps) - w0) * sign > 0).all()
    kahan = next(fix for fix in fixes(fmt) if fix.name == "Kahan-compensated update")
    assert kahan.bound == fmt.unit_roundoff ** 2 / 4


def test_kahan_needs_a_normal_compensation_in_fp16():
    # below |w| = 4 min_normal / u the compensation is subnormal where it carries: steps under min_subnormal / 2
    # stall although they exceed u ulp(w)/4
    w = torch.full((8,), 2.0 ** -6, dtype=torch.float16)
    assert 2.0 ** -6 < float(4 * FP16.min_normal / FP16.unit_roundoff)
    step = torch.full((8,), 2.0 ** -26, dtype=torch.float16)       # rounds to 0 in fp16: below min_subnormal / 2
    assert 2.0 ** -26 > float(FP16.unit_roundoff * FP16.ulp(Fraction(2) ** -6)) / 4
    assert torch.equal(_kahan(w, step, 4000), w)
    moving = torch.full((8,), 2.0 ** -24, dtype=torch.float16)      # min_subnormal: registers in c, carries
    assert not torch.equal(_kahan(w, moving, 600), w)


def test_fp32_master_sure_stall_bound():
    # an fp32 master keeps steps far below the bf16 bound; below u_fp32 |w| / 2 it stalls too
    w = torch.tensor([0.75, -1.3, 0.011], dtype=torch.float32)
    master = next(fix for fix in fixes(BF16) if fix.name == "fp32 master weights")
    for factor, moves in ((0.9, False), (2.5, True)):
        step = w.abs() * float(master.bound) * factor
        assert torch.equal(w + step, w) != moves
    assert torch.equal(w.to(torch.bfloat16) + (w.abs() * float(master.bound) * 2.5).to(torch.bfloat16),
                       w.to(torch.bfloat16))


@pytest.mark.parametrize("peak", [0.01, 0.004])
def test_schedule_tail_closed_forms(peak):
    level, weight = 0.5, 0.05
    limit = stall_ratio(BF16, weight, StepLaw.GAUSSIAN, level)
    tail = lambda shape: schedule_tail(BF16, weight, peak, StepLaw.GAUSSIAN, level, shape)
    linear = tail((SchedulePiece(0, 1, 1, 0),))
    assert tuple(map(float, linear)) == pytest.approx((limit / peak,) * 2, abs=1e-9)
    cosine = tail((SchedulePiece(0, 1, 1, 0, "cosine"),))
    expected = 1 - math.acos(2 * limit / peak - 1) / math.pi
    assert tuple(map(float, cosine)) == pytest.approx((expected,) * 2, abs=1e-9)
    # A warmup below the level does not count: only the final stretch.
    warmup = tail((SchedulePiece(0, 0.5, 0, 1), SchedulePiece(0.5, 1, 1, 0)))
    assert tuple(map(float, warmup)) == pytest.approx((limit / (2 * peak),) * 2, abs=1e-9)
    assert float(linear.lo - warmup.hi) > 1e-4


def test_schedule_tail_edges():
    limit = stall_ratio(BF16, 0.05, StepLaw.CONSTANT, 0.5)
    assert schedule_tail(BF16, 0.05, 2 * limit, StepLaw.CONSTANT, 0.5, (SchedulePiece(0, 1, 1, 1),)) == I.of(0)
    assert schedule_tail(BF16, 0.05, limit / 2, StepLaw.CONSTANT, 0.5, (SchedulePiece(0, 1, 1, 1),)) == I.of(1)


def test_gaussian_tail_encloses_a_cutoff_inside_adjacent_float_ratios():
    law = StepLaw.GAUSSIAN

    def fraction(r):
        return unchanged_fraction(FP16, 1, lambda half: law.cdf(half / r))

    lo = 1e-4
    for _ in range(64):
        hi = math.nextafter(lo, math.inf)
        mid = (Fraction(lo) + Fraction(hi)) / 2
        level = fraction(mid)
        if fraction(Fraction(lo)) >= level > fraction(Fraction(hi)):
            break
        lo = hi
    else:
        pytest.fail("no plateau boundary found")
    assert stall_ratio(FP16, 1, law, level) == lo
    arcs = (SchedulePiece(0, 0.5, 1, 1), SchedulePiece(0.5, 1, hi, lo))
    tail = schedule_tail(FP16, 1, 1, law, level, arcs)
    # The midpoint passes, so at least a quarter stalls; both cutoff ends invert to the full half-arc bracket.
    assert tail == I(I.of(0).lo, I.of(Fraction(1, 2)).hi)


def test_constant_schedule_does_not_read_an_exact_rne_tie_as_moving():
    rms = float(FP16.min_subnormal / 16)
    delta = FP16.min_subnormal / 2
    assert stays(FP16, 0, delta) and stays(FP16, 0, -delta)
    assert math.erf(float(FP16.flush) / (rms * math.sqrt(2))) > 0.5
    with pytest.raises(DerivationError, match="undecided round-to-even tie"):
        schedule_tail(FP16, rms, float(delta) / rms, StepLaw.CONSTANT, 0.5, (SchedulePiece(0, 1, 1, 1),))


_SIM_ENTRIES, _SIM_STEPS, _SIM_RMS, _SIM_LEVEL = 1 << 16, 1000, 0.05, 0.5
_SIM_SHAPES = {
    "linear decay": (SchedulePiece(0, 1, 1, 0),),
    "cosine decay": (SchedulePiece(0, 1, 1, 0, "cosine"),),
    "warmup cosine": (SchedulePiece(0, 0.1, 0, 1), SchedulePiece(0.1, 1, 1, 0.1, "cosine")),
    "step decay": (SchedulePiece(0, 0.5, 1, 1), SchedulePiece(0.5, 0.8, 0.3, 0.3), SchedulePiece(0.8, 1, 0.1, 0.1)),
    "warmup stable decay": (SchedulePiece(0, 0.05, 0, 1), SchedulePiece(0.05, 0.8, 1, 1), SchedulePiece(0.8, 1, 1, 0)),
    "constant, moving": (SchedulePiece(0, 1, 1, 1),),
    "constant, stalled": (SchedulePiece(0, 1, 0.1, 0.1),),
    "stall inside a piece": (SchedulePiece(0, 0.6, 1, 1), SchedulePiece(0.6, 1, 1, 0.05)),
    "two stalls": (SchedulePiece(0, 0.4, 1, 0), SchedulePiece(0.4, 0.7, 0, 1), SchedulePiece(0.7, 1, 1, 0.2)),
    "one-step stall": (SchedulePiece(0, 0.999, 1, 1), SchedulePiece(0.999, 1, 0.1, 0.1)),
}
_SIM_DTYPES = {FP32: torch.float32, FP64: torch.float64}


def _schedule_value(shape, tau: float) -> float:
    piece = next(p for p in shape if p.start <= tau < p.end)
    u = (tau - piece.start) / (piece.end - piece.start)
    u = (1 - math.cos(math.pi * u)) / 2 if piece.kind is Arc.COSINE else u
    return piece.first + (piece.last - piece.first) * u


def _simulated_tail(dtype, peak: float, shape) -> float:
    """The stalled tail of Gaussian weights stored in ``dtype`` under Gaussian steps of RMS value(tau) peak weight RMS,
    accumulated by the executed add (`EngineOptimizer`'s in-place step): the steps after the last one at which fewer
    than the level of the entries kept their value, over the run's steps."""
    gen = torch.Generator().manual_seed(0)
    w = (torch.randn(_SIM_ENTRIES, generator=gen, dtype=torch.float64) * _SIM_RMS).to(dtype)
    moving = -1
    for i in range(_SIM_STEPS):
        scale = _schedule_value(shape, (i + 0.5) / _SIM_STEPS) * peak * _SIM_RMS
        step = (torch.randn(_SIM_ENTRIES, generator=gen, dtype=torch.float64) * scale).to(dtype)
        new = w + step
        if (new == w).double().mean().item() < _SIM_LEVEL:
            moving = i
        w = new
    return (_SIM_STEPS - 1 - moving) / _SIM_STEPS


@pytest.mark.parametrize("name", _SIM_SHAPES)
@pytest.mark.parametrize("fmt", [FP32, pytest.param(FP64, marks=pytest.mark.slow)], ids=lambda f: f.name)
def test_schedule_tail_matches_a_step_by_step_simulation(one_thread, fmt, name):
    """Steps of RMS 4 x the stall ratio at peak: each step's kept fraction is a mean of independent entries, within a
    binomial band of the level wherever the model's fraction is beyond it (Bonferroni over every step of every case),
    so the simulated tail lies between the model's at level +- band, give or take one step (steps sit at cell
    middles). The weights drift by a relative variance of at most steps x peak^2 (3e-11 in fp32): no band."""
    shape = _SIM_SHAPES[name]
    peak = 4 * stall_ratio(fmt, _SIM_RMS, StepLaw.GAUSSIAN, _SIM_LEVEL)
    band = bands.proportion(_SIM_ENTRIES, _SIM_LEVEL, tests=_SIM_STEPS * len(_SIM_SHAPES) * len(_SIM_DTYPES))
    low, high = (schedule_tail(fmt, _SIM_RMS, peak, StepLaw.GAUSSIAN, _SIM_LEVEL + side * band, shape)
                 for side in (1, -1))
    assert float(low.lo) - 1 / _SIM_STEPS <= _simulated_tail(_SIM_DTYPES[fmt], peak, shape) <= (
        float(high.hi) + 1 / _SIM_STEPS)


def test_the_trained_weight_moves_with_a_growing_displacement_in_every_precision_reader():
    """A displacement Delta ~ D^(1/4) moves the grown part only: a zero-init group's weight grows by it, a random-init
    one's is the larger of its init n^-1/2 and its grown n^-1 D^(1/4), piecewise; stagnation's step / weight ratio,
    rounding's weight and range's trained weight rows all read that weight."""
    from tensor_engine.exponents import mono_max
    from tensor_engine.precision.range import Kind, Regime, stored_tensors
    from tensor_engine.precision.rounding import rounding_noise
    d, grown = derive(mlp()), replace(WEAK, displacement=Mono.of(tokens="1/4"))
    schedules = parameter_schedules(d, ADAM, grown)
    ratios, rounding = ratio(d, ADAM, grown), rounding_noise(d, ADAM, grown, BF16)
    stored, _ = stored_tensors(d, ADAM, training=grown)
    expected = {"b_in": d.scales["b_in"].grown + Mono.of(tokens="1/4"),
                "W_h1": mono_max([Mono.of(width="-1/2"), Mono.of(width=-1, tokens="1/4")])}
    assert expected["b_in"] == Mono.of(tokens="1/4") + d.scales["b_in"].trained
    for name, weight in expected.items():
        s = schedules[name]
        assert s.displacement == Mono.of(tokens="1/4"), name
        assert ratios[name][0].exponent == d.params[name].mu - weight + s.update, name
        assert rounding[name].weight.exponent == weight, name
        row = next(t for t in stored if t.param == name and t.kind is Kind.EFFECTIVE_WEIGHT
                   and t.regime is Regime.TRAINED)
        assert row.rms == weight, name
