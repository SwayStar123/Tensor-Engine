"""The clock-level half of `sde.BETA_CLOCK_KEPT` (claim `sde_beta_clock_equivalence`) through the shipped ops:
`torch_bridge.param_groups` renders the gap transfer, `EngineOptimizer` executes the filter, and the impulse response
at two transferred scales is checked against the theorem's kernel bounds; the deduplication that bound licenses
(`sde._clock_constants_kept`) fires on slow clocks and not where the convention does not keep the constants."""
import math
from fractions import Fraction

import pytest
import torch

from tensor_engine import ADAM, SGD, Mono, derive_for, parameterize
from tensor_engine.calculus import Chain, Elementwise, Identity, MemoryClocks, transform_rule_data
from tensor_engine.model_zoo.models import mlp
from tensor_engine.sde import (BETA_CLOCK_KEPT, HYBRID_LIMIT, SLOW_MEMORY_RESPONSE, TrainingScale, schedule)
from tensor_engine.torch_bridge import param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tools import assumption_reach as reach

GRAPH = mlp(biases=False)
BASE_STEPS = 8                  # the base scale's horizon D/B, so its h = 1/8 and c = (1 - beta) / h
BASE_BETAS = (0.9, 0.99)
RATIOS = (64, 256)              # tokens relative to the base at a fixed batch: h = 1/512, 1/2048
IMPULSE, READS, DELTA = 0.25, (0.5, 0.75, 1.0), 0.5     # impulse time s, read times t >= DELTA
EPS = 1e6                       # Adam's eps far above |g| <= 1: its first moment is read linearly off the step


def weak(a=Mono.of(tokens="-1/2")):
    return TrainingScale(a, Mono(), axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)), mean_noise_ratio=1)


def response(optimizer, ratio, betas=None):
    """Executed per-step response u_k (before lr) to a unit gradient at time IMPULSE, the steps k at READS, and the
    group's beta1, at ``ratio`` x the base tokens; ``betas``: render these instead of the rule's (a manual group)."""
    rule = parameterize(derive_for(GRAPH, optimizer), optimizer, training=weak())["W_h1"]
    p = torch.nn.Parameter(torch.zeros(2, 2))
    group, = param_groups({"W_h1": p}, {"W_h1": rule}, {"width": 1, "batch": 1, "tokens": ratio}, 1.0,
                          optimizer=optimizer, graph=GRAPH, base_eps=EPS, base_betas=BASE_BETAS,
                          base_weight_decay=0.0)
    if betas is not None:
        group["betas"] = betas
    steps = BASE_STEPS * ratio
    impulse = round(IMPULSE * steps)
    reads = {round(t * steps): t for t in READS}
    opt = EngineOptimizer([group])
    out = {}
    for k in range(1, max(reads) + 1):
        before = p.detach().clone()
        p.grad = torch.full((2, 2), float(k == impulse))
        opt.step()
        if k in reads:
            out[reads[k]] = ((before - p.detach())[0, 0] / opt.param_groups[0]["lr"]).item()
    return out, group["betas"][0], 1 / steps


def c_of(beta):
    return (1 - beta) * BASE_STEPS


def kernel(c, t, s=IMPULSE):
    return c * math.exp(-c * (t - s)) / (1 - math.exp(-c * t))


def bound(c, h):
    m = 1 - math.exp(-c * DELTA)
    assert c * h <= m / 4       # the theorem's hypothesis, at both scales
    return 4 * c ** 2 * (1 / m + 1 / m ** 2) * h


def test_heavy_ball_kernel_of_kept_c_scales_is_within_2ch_of_the_exponential():
    c = c_of(BASE_BETAS[0])
    for ratio in RATIOS:
        u, beta, h = response(SGD, ratio)
        assert 1 - beta == pytest.approx((1 - BASE_BETAS[0]) / ratio)     # the gap transfer, c kept
        for t, value in u.items():
            assert abs(value - math.exp(-c * (t - IMPULSE))) <= 2 * c * h


def test_bias_corrected_ema_kernels_of_kept_c_scales_are_within_the_theorem_bound_of_each_other():
    c = c_of(BASE_BETAS[0])
    scaled = {}
    for ratio in RATIOS:
        u, beta, h = response(ADAM, ratio)
        # m = u (sqrt(v) + EPS) with 0 <= sqrt(v) <= 1: m / h lies in [u EPS, u (EPS + 1)] / h
        scaled[ratio] = {t: (value * EPS / h, value * (EPS + 1) / h) for t, value in u.items()}
        for t, (low, high) in scaled[ratio].items():
            assert low - bound(c, h) <= kernel(c, t) <= high + bound(c, h)
    big, small = RATIOS
    for t in READS:
        gap = abs(scaled[big][t][0] - scaled[small][t][0])
        assert gap <= bound(c, 1 / (BASE_STEPS * big)) + bound(c, 1 / (BASE_STEPS * small)) + sum(scaled[ratio][t][0] / EPS for ratio in RATIOS)


def test_negative_control_keeping_beta_instead_of_the_gap_does_not_keep_the_kernel():
    """The same untransferred beta at both scales forgets within 1/(1 - beta) steps, a vanishing normalised time: the
    heavy-ball response stays far from the kept-c kernel, which the gap transfer matches to 2 c h."""
    c = c_of(BASE_BETAS[0])
    for ratio in RATIOS:
        u, _, h = response(SGD, ratio, betas=BASE_BETAS)
        for t, value in u.items():
            assert abs(value - math.exp(-c * (t - IMPULSE))) > 10 * 2 * c * h


def test_negative_control_a_clock_off_b_over_d_does_not_keep_the_kernel_and_keeps_the_convention_stated():
    """Memory clocks (B/D)^1/2: the gap transfers by r^-1/2, its rate in normalised time grows like h^-1/2, so the
    frozen kernels of two scales stay apart by more than the kept-c bound, and the engine states the convention."""
    half = Mono.of(batch=1, tokens=-1) * Fraction(1, 2)
    off = Chain(Identity(), memory_clocks=MemoryClocks(half, half))
    c = c_of(BASE_BETAS[0])
    hs = [1 / (BASE_STEPS * ratio) for ratio in RATIOS]
    runs = {ratio: response(off, ratio)[0] for ratio in RATIOS}
    for ratio in RATIOS:
        _, beta, _ = response(off, ratio)
        assert 1 - beta == pytest.approx((1 - BASE_BETAS[0]) / math.sqrt(ratio))
    gap = max(abs(runs[RATIOS[0]][t] - runs[RATIOS[1]][t]) for t in READS[:-1])
    assert gap > 10 * 2 * c * sum(hs)
    derived = schedule(transform_rule_data(Identity(), memory_clocks=MemoryClocks(half, half)), weak())
    assert BETA_CLOCK_KEPT in derived.assumes
    assert not any(a.entails for a in derived.assumes)


def _entailing(derived):
    return {a.name: tuple(e.name for e in a.entails) for a in derived.assumes if a.entails}


@pytest.mark.parametrize("transform, limit", [(Identity(), SLOW_MEMORY_RESPONSE), (Elementwise(), SLOW_MEMORY_RESPONSE),
                                              (Elementwise(memory_class="hybrid"), HYBRID_LIMIT)])
@pytest.mark.parametrize("betas", [None, (0.9, 0.99)])
def test_slow_clocks_deduplicate_the_convention_under_the_limit_that_includes_it(transform, limit, betas):
    derived = schedule(transform, weak(), betas=betas)
    assert BETA_CLOCK_KEPT in derived.assumes and limit in derived.assumes
    assert _entailing(derived) == {limit.name: (BETA_CLOCK_KEPT.name,)}
    assert "Includes `BETA_CLOCK_KEPT`" in limit.statement
    assert BETA_CLOCK_KEPT.rung.value == "stated" and not BETA_CLOCK_KEPT.proved


@pytest.mark.parametrize("betas", [(0.9, 1.0), (1.0, 0.99), (-0.1, 0.99)])
def test_a_given_base_beta_outside_zero_one_keeps_the_convention_stated(betas):
    assert not _entailing(schedule(Identity(), weak(), betas=betas))


def test_the_deduplicated_convention_is_reported_apart_from_what_rests_on_a_use():
    for optimizer in ("sgd", "adam"):
        _, rests, deduplicated = reach.analyse(f"grid:mlp2_relu / {optimizer} / default")
        assert BETA_CLOCK_KEPT.name not in rests and BETA_CLOCK_KEPT.name in deduplicated
        assert deduplicated[BETA_CLOCK_KEPT.name]["params"]
        assert SLOW_MEMORY_RESPONSE.name in rests
