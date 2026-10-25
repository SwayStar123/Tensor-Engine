"""Range rule (`precision.range`): stored-tensor exponents under both gauges, the window arithmetic, and conformance
of the entry law's event fractions with real casts to fp16 / bf16 / fp8 and MX blocks."""
import math

import pytest
import torch

from tensor_engine import Mono, derive, parameterize
from tensor_engine.calculus import ADAM, SGD
from tensor_engine.formats import BF16, E4M3, E5M2, FORMATS, FP16, FP32, MXFP8_E4M3, MXFP8_E5M2
from tensor_engine.model_zoo.models import attention_block, deep_transformer, mlp
from tensor_engine.parameterize import MultiplierFree, UnitInit
from tensor_engine.precision.range import (
    EMPTY, GAUSSIAN_ENTRIES, MEAN_LOSS, Kind, beyond_quantile, Stored, Threshold, block_fractions, block_scale_range, crossings, extreme_rate,
    fixed_scale, fractions, loss_scale, stored_tensors, window)
from tensor_engine.sde import TrainingScale, Undetermined

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16, "e4m3": torch.float8_e4m3fn,
          "e5m2": torch.float8_e5m2}
GRAPHS = {"mlp": mlp(3), "attention": attention_block(), "transformer": deep_transformer()}
N = Mono.of(width=1)


def by_key(tensors):
    return {t.key: t for t in tensors}


# ----- format boundaries ----------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(FORMATS))
def test_rounding_boundaries_match_torch_casts(name):
    fmt, dtype = FORMATS[name], DTYPES[name]
    finfo = torch.finfo(dtype)
    assert (float(fmt.max), float(fmt.min_normal)) == (finfo.max, finfo.tiny)
    source = torch.float64 if name == "fp32" else torch.float32   # torch rounds float64 to bf16 through float32
    nudge = lambda x, k: torch.nextafter(torch.tensor(float(x), dtype=source),  # noqa: E731
                                         torch.tensor(k * math.inf, dtype=source))
    cast = lambda x: x.to(dtype).to(source).abs().item()  # noqa: E731
    assert cast(nudge(fmt.overflow, -1)) == finfo.max
    assert math.isinf(cast(torch.tensor(float(fmt.overflow), dtype=source))) or (
        name == "e4m3" and cast(torch.tensor(float(fmt.overflow), dtype=source)) == finfo.max)   # E4M3 saturates
    assert cast(nudge(fmt.normal, 1)) == finfo.tiny and cast(nudge(fmt.normal, -1)) < finfo.tiny
    assert cast(torch.tensor(float(fmt.flush), dtype=source)) == 0
    assert cast(nudge(fmt.flush, 1)) == float(fmt.min_subnormal)


# ----- exponents from the derivation, both gauges -----------------------------------------------

@pytest.mark.parametrize("graph", sorted(GRAPHS))
def test_stored_exponents_follow_the_gauge(graph):
    d = derive(GRAPHS[graph])
    tensors = {gauge.name: by_key(stored_tensors(d, parameterize(d, ADAM, gauge), ADAM)[0])
               for gauge in (MultiplierFree(), UnitInit())}
    for gauge in (MultiplierFree(), UnitInit()):
        rules = parameterize(d, ADAM, gauge)
        stored = tensors[gauge.name]
        for name, r in d.params.items():
            alpha = rules[name].multiplier
            assert stored[Kind.GRADIENT, name].rms == alpha + r.grad
            # Adam's eps tracks the stored gradient it is added to (`calculus`): an independent derivation of it
            assert rules[name].eps == stored[Kind.GRADIENT, name].rms
            assert stored[Kind.SECOND_MOMENT, name].rms == stored[Kind.GRADIENT, name].rms
            assert stored[Kind.SECOND_MOMENT, name].power == 2
            assert stored[Kind.UPDATE, name].rms == r.mu - alpha
            if r.sigma is None:
                assert (Kind.WEIGHT, name) not in stored
                continue
            assert stored[Kind.EFFECTIVE_WEIGHT, name].rms == r.sigma
            assert stored[Kind.WEIGHT, name].rms == r.sigma - alpha
            # stored weight x gradient and update / weight do not depend on the gauge
            assert stored[Kind.WEIGHT, name].rms + stored[Kind.GRADIENT, name].rms == r.sigma + r.grad
            assert stored[Kind.UPDATE, name].rms - stored[Kind.WEIGHT, name].rms == r.mu - r.sigma
    mup, unit = tensors["mup"], tensors["unit"]
    for key, t in mup.items():
        if t.kind in (Kind.ACTIVATION, Kind.BACKWARD, Kind.EFFECTIVE_WEIGHT):
            assert unit[key].rms == t.rms, key
    # unit scaling makes every stored weight width/depth-free; gradients keep (and here gain) width exponents
    assert all(t.rms == Mono() for t in unit.values() if t.kind is Kind.WEIGHT)
    assert any(t.rms.get("width") != 0 for t in mup.values() if t.kind is Kind.WEIGHT)
    assert any(t.rms.get("width") < 0 for t in unit.values() if t.kind is Kind.GRADIENT)


def test_mlp_exponents_by_hand():
    d = derive(mlp(2))
    mup = by_key(stored_tensors(d, parameterize(d, ADAM), ADAM)[0])
    unit = by_key(stored_tensors(d, parameterize(d, ADAM, UnitInit()), ADAM)[0])
    assert mup[Kind.WEIGHT, "W_h1"].rms == N * "-1/2" and unit[Kind.WEIGHT, "W_h1"].rms == Mono()
    assert mup[Kind.GRADIENT, "W_h1"].rms == -N and unit[Kind.GRADIENT, "W_h1"].rms == N * "-3/2"
    assert mup[Kind.UPDATE, "W_h1"].rms == -N and unit[Kind.UPDATE, "W_h1"].rms == N * "-1/2"
    assert mup[Kind.ACTIVATION, "W_out"].rms == N * "-1/2"      # the readout before its O(1) training growth
    assert mup[Kind.BACKWARD, "h1"].rms == -N
    assert (Kind.BACKWARD, "x") not in mup                     # a data input has no computed gradient
    assert (Kind.WEIGHT, "b_h1") not in mup                    # zero init: exactly representable


def test_second_moment_only_where_the_transform_keeps_one():
    d = derive(mlp(2))
    tensors = stored_tensors(d, parameterize(d, SGD), SGD)[0]
    assert {t.kind for t in tensors if t.param == "W_h1"} == {
        Kind.ACTIVATION, Kind.BACKWARD, Kind.EFFECTIVE_WEIGHT, Kind.WEIGHT, Kind.GRADIENT, Kind.UPDATE}


def test_batch_and_duration_exponents():
    d = derive(mlp(2))
    training = TrainingScale.weak_force()
    rules = parameterize(d, ADAM, training=training)
    tensors, stated = stored_tensors(d, rules, ADAM, training)
    stored = by_key(tensors)
    assert stated[:2] == (GAUSSIAN_ENTRIES, MEAN_LOSS) and stated[2].name == "two-moment dominance"
    assert stored[Kind.BACKWARD, "h1"].rms == -N - Mono.of(batch=1)
    assert stored[Kind.ACTIVATION, "h1"].rms == Mono()
    # noise-dominant minibatch mean: B^-1/2 on the gradient; the update carries the schedule's lr factor
    assert stored[Kind.GRADIENT, "W_h1"].rms == -N + Mono.of(batch="-1/2")
    assert stored[Kind.UPDATE, "W_h1"].rms == d.params["W_h1"].mu + (rules["W_h1"].lr - parameterize(d, ADAM)["W_h1"].lr)
    undetermined = TrainingScale(Mono.of(tokens="-1/2"))     # A/sigma not stated: the dominant moment is open
    tensors, _ = stored_tensors(d, parameterize(d, ADAM, training=TrainingScale.weak_force()), ADAM, undetermined)
    assert isinstance(by_key(tensors)[Kind.GRADIENT, "W_h1"].rms, Undetermined)


# ----- window and crossing arithmetic ----------------------------------------------------------

@pytest.mark.parametrize("power", [1, 2])
@pytest.mark.parametrize("fmt", [FP16, BF16, E4M3, E5M2])
def test_window_bounds_sit_at_the_rates(fmt, power):
    bounds = window(fmt, power, 1e-6, 1e-2)
    assert fractions(fmt, bounds.overflow, power).overflow == pytest.approx(1e-6, rel=1e-9)
    assert fractions(fmt, bounds.subnormal, power).subnormal == pytest.approx(1e-2, rel=1e-9)
    assert fractions(fmt, bounds.flush, power).flush == pytest.approx(1e-2, rel=1e-9)


def test_extreme_rate_is_the_median_maximum():
    n, draws = 1000, 20_000
    gen = torch.Generator().manual_seed(0)
    maxima = torch.randn(draws, n, generator=gen, dtype=torch.float64).abs().amax(dim=1)
    below = (maxima < beyond_quantile(extreme_rate(n))).double().mean().item()
    assert below == pytest.approx(0.5, abs=4 * 0.5 / math.sqrt(draws))


def test_crossings_reach_the_bounds():
    grows = Stored("grows", Kind.UPDATE, Mono.of(width="1/2", tokens="-1"))
    undetermined = Stored("open", Kind.GRADIENT, Undetermined("A/sigma not stated"))
    base, sizes = {grows.key: 2.0}, {"width": 256, "tokens": 1e6, "depth": 4}
    out = crossings((grows, undetermined), FP16, base, sizes, 1e-6, 1e-2)
    bounds = window(FP16, 1, 1e-6, 1e-2)
    found = {(c.tensor.name, c.axis, c.threshold): c for c in out}
    width = found["grows", "width", Threshold.OVERFLOW]
    assert width.size == pytest.approx(256 * (bounds.overflow / 2) ** 2)
    tokens = found["grows", "tokens", Threshold.FLUSH]
    assert tokens.size == pytest.approx(1e6 * 2 / bounds.flush)
    assert ("grows", "depth", Threshold.OVERFLOW) not in found       # no depth exponent: never crosses along it
    assert {c.why for c in out if c.tensor is undetermined} == {"A/sigma not stated"}
    missing = crossings((grows,), FP16, {}, sizes, 1e-6, 1e-2)
    assert {c.size for c in missing} == {None} and {c.why for c in missing} == {"no base RMS supplied"}


def test_fixed_scale_drift_needs_no_base_value():
    d = derive(mlp(2))
    sizes = {"width": 64}
    for gauge, weight_drifts in ((MultiplierFree(), True), (UnitInit(), False)):
        tensors = stored_tensors(d, parameterize(d, ADAM, gauge), ADAM)[0]
        placed = fixed_scale(tensors, E4M3, 0.5, 1e-6, 1e-2)
        out = [c for c in crossings(tensors, E4M3, placed, sizes, 1e-6, 1e-2) if c.tensor.name == "W_h1"]
        assert all((c.size is None) is (c.tensor.kind is Kind.SECOND_MOMENT) for c in out)    # v: empty window
        assert any(c.tensor.kind is Kind.WEIGHT for c in out) is weight_drifts
        assert any(c.tensor.kind is Kind.GRADIENT for c in out)     # unit scaling does not hold gradients still
        bounds = window(E4M3, 1, 1e-6, 1e-2)
        half = math.sqrt(bounds.overflow / bounds.subnormal)
        for c in out:
            if c.tensor.power == 1 and c.threshold is Threshold.SUBNORMAL:
                assert c.size == pytest.approx(64 * half ** (-1 / float(c.tensor.rms.get("width"))))


def test_empty_window_is_reported_not_placed():
    """A squared Gaussian spans more binades than E4M3 holds at these rates: no per-tensor scale fits Adam's v."""
    v = Stored("W", Kind.SECOND_MOMENT, Mono(), "W", power=2)
    g = Stored("W", Kind.GRADIENT, Mono(), "W")
    assert window(E4M3, 2, 1e-4, 1e-2).empty and not window(E4M3, 1, 1e-4, 1e-2).empty
    placed = fixed_scale((v, g), E4M3, 0.5, 1e-4, 1e-2)
    assert set(placed) == {g.key}
    out = crossings((v, g), E4M3, placed, {"width": 64}, 1e-4, 1e-2)
    assert {(c.tensor.kind, c.size, c.why) for c in out} == {(Kind.SECOND_MOMENT, None, EMPTY)}


def test_loss_scale_window_and_closing_size():
    small = Stored("small", Kind.BACKWARD, Mono.of(width=-1), "W")
    large = Stored("large", Kind.GRADIENT, Mono.of(width="1/2"), "W")
    weight = Stored("W", Kind.WEIGHT, Mono.of(width=-1), "W")     # not loss scaled: never constrains S
    base = {small.key: 1e-3, large.key: 10.0, weight.key: 1e-9}
    sizes = {"width": 64}
    bounds = window(FP16, 1, 1e-6, 1e-2)
    scale = loss_scale((small, large, weight), FP16, base, {"width": 1.0}, sizes, 1e-6, 1e-2)
    assert scale.low == pytest.approx(bounds.subnormal / 1e-3) and scale.high == pytest.approx(bounds.overflow / 10)
    (axis, closes), = scale.closes
    # rms_large / rms_small = 1e4 (N/64)^(3/2) reaches overflow / subnormal
    assert closes == pytest.approx(64 * (bounds.overflow / bounds.subnormal / 1e4) ** (2 / 3))
    at = loss_scale((small, large), FP16, base, {"width": closes / 64}, sizes, 1e-6, 1e-2)
    assert at.low == pytest.approx(at.high)
    beyond = loss_scale((small, large), FP16, base, {"width": 2 * closes / 64}, sizes, 1e-6, 1e-2)
    assert beyond.low > beyond.high
    assert loss_scale((small, large), FP16, {small.key: 1e-3}, {"width": 1.0}, sizes, 1e-6, 1e-2).low is None
    with pytest.raises(ValueError, match="no loss-scaled tensor"):
        loss_scale((small, large), FP16, base, {"width": 1.0}, sizes, 1e-6, 1e-2, group="other")


def test_block_scale_range_is_e8m0():
    low, high = block_scale_range(MXFP8_E4M3)
    assert (low, high) == (2.0 ** (-127 + 8), 2.0 ** (127 + 9))


# ----- conformance: the entry law against real casts --------------------------------------------

def _events(x: torch.Tensor, dtype) -> dict[str, float]:
    """Measured from the cast alone: overflow = differs from the same rounding with the exponent range shifted up by
    two binades (|x| >= 1, which stays normal there), subnormal = below torch's smallest normal, flush = a nonzero
    entry cast to zero."""
    cast = x.to(dtype).double()
    ideal = (x / 4).to(dtype).double() * 4
    big = x.abs() >= 1
    tiny = torch.finfo(dtype).tiny
    return {"overflow": (big & (cast != ideal)).double().mean().item(),
            "subnormal": (cast.abs() < tiny).double().mean().item(),
            "flush": ((cast == 0) & (x != 0)).double().mean().item()}


def _agree(measured: float, predicted: float, n: int):
    se = math.sqrt(max(predicted * (1 - predicted), 1 / n) / n)
    assert abs(measured - predicted) <= 5 * se, (measured, predicted, se)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("name", ["fp16", "bf16", "e4m3", "e5m2"])
def test_cast_fractions_follow_the_entry_law_along_a_derived_exponent(name, seed):
    """Entries with the derived RMS of mlp's muP gradient (n^-1) at a base RMS put events inside the sweep."""
    fmt, dtype = FORMATS[name], DTYPES[name]
    d = derive(mlp(2))
    exponent = by_key(stored_tensors(d, parameterize(d, ADAM), ADAM)[0])[Kind.GRADIENT, "W_h1"].rms
    n = 400_000
    gen = torch.Generator().manual_seed(seed)
    bounds = window(fmt, 1, 1e-6, 0.05)
    for base in (bounds.overflow, bounds.subnormal, bounds.flush):     # an event at the base, then its drift
        for ratio in (1.0, 2.0, 8.0):
            rms = base * exponent.value({"width": ratio})
            x = torch.randn(n, generator=gen, dtype=torch.float64) * rms
            measured, predicted = _events(x, dtype), fractions(fmt, rms)
            for event in ("overflow", "subnormal", "flush"):
                _agree(measured[event], getattr(predicted, event), n)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_second_moment_fractions_square_the_law(seed):
    n, gen = 400_000, torch.Generator().manual_seed(seed)
    for rms in (window(FP16, 2, 1e-3, 0.05).overflow, window(FP16, 2, 1e-3, 0.05).subnormal):
        g = torch.randn(n, generator=gen, dtype=torch.float64) * rms
        measured, predicted = _events(g * g, torch.float16), fractions(FP16, rms, power=2)
        for event in ("overflow", "subnormal", "flush"):
            _agree(measured[event], getattr(predicted, event), n)


def test_fp32_null_has_no_events():
    n, gen = 400_000, torch.Generator().manual_seed(0)
    for rms in (1e-3, 1.0, 1e3):
        x = torch.randn(n, generator=gen, dtype=torch.float64) * rms
        assert _events(x, torch.float32) == {"overflow": 0.0, "subnormal": 0.0, "flush": 0.0}
        assert max(vars(fractions(FP32, rms)).values()) < 1e-30


def _mx_events(x: torch.Tensor, fmt, dtype) -> dict[str, float]:
    """Algorithm 1 of arXiv 2310.10537 in torch: X = 2^(floor(log2 amax) - emax_elem), elements V / X cast (torch
    saturates E4M3; E5M2 is clamped at max as the algorithm prescribes)."""
    blocks = x.reshape(-1, fmt.block)
    scale = 2.0 ** (torch.floor(torch.log2(blocks.abs().amax(dim=1, keepdim=True))) - fmt.element.emax)
    scaled = blocks / scale
    big = scaled.abs() >= float(fmt.element.overflow)
    clamped = scaled.clamp(-float(fmt.element.max), float(fmt.element.max))
    cast = clamped.to(dtype).double()
    tiny = torch.finfo(dtype).tiny
    return {"overflow": (big | (cast.abs() < scaled.abs() - float(fmt.element.ulp(fmt.element.max)) / 2)).double()
            .mean().item(),
            "subnormal": (cast.abs() < tiny).double().mean().item(),
            "flush": ((cast == 0) & (scaled != 0)).double().mean().item()}


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("fmt,dtype", [(MXFP8_E4M3, torch.float8_e4m3fn), (MXFP8_E5M2, torch.float8_e5m2)])
def test_mx_block_fractions_match_algorithm_one(fmt, dtype, seed):
    n, gen = 32 * 20_000, torch.Generator().manual_seed(seed)
    for rms in (1e-3, 1.0, 1.37, 300.0):         # block scaling: fractions are periodic in log2 rms, not drifting
        x = torch.randn(n, generator=gen, dtype=torch.float64) * rms
        measured, predicted = _mx_events(x, fmt, dtype), block_fractions(fmt, rms)
        for event in ("overflow", "subnormal", "flush"):
            _agree(measured[event], getattr(predicted, event), n)
