"""Seeded escape: a state unstable with per-step log growth lambda, seeded at relative size s, reaches relative size c
after ln(c/s)/lambda steps. Exact arithmetic never seeds a symmetric state (identical copies stay identical under a
deterministic, permutation-equivariant order); reordered reductions (atomics) and stochastic rounding do, at the sizes
derived here. lambda is the product-pair growth factor (`onset.linearized_log_growth_factor`), whose O(1)
cross-gradient derivatives are task statistics; this module gives its exponents and the seed's.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Mapping

from .assumptions import GradientScale, Stated
from .exponents import Mono
from .rules import Channel
from .solve import Derivation, _sweep

ROUNDING_POSITION = Stated(
    "uniform rounding position",
    "Each rounded result sits uniformly within its rounding interval, its significand is log-uniform (Benford), and "
    "the errors of different operations are independent (for two summation orders an upper estimate).",
)
PRODUCT_PAIR = Stated(
    "product-pair saddle",
    "The two parameters' unstable mode is the zero-diagonal two-factor GD Jacobian (`onset`); this is the caller's "
    "statement, not derived from the graph, and its cross-gradient derivatives are fixed in batch and duration.",
)
BENFORD_INVERSE_SQUARE = 3 / (8 * math.log(2))   # E[1/m^2] for a log-uniform significand m in [1, 2)


def escape_steps(log_growth: float, seed: float, threshold: float = 1.0, *, reseeded: bool = False) -> float:
    """Steps for a mode growing by exp(log_growth) per step from relative size ``seed`` to ``threshold``.
    ``reseeded``: an independent seed of the same RMS size enters every step (rounding at each step), so the
    amplitude's RMS is seed exp(lambda t) / sqrt(1 - exp(-2 lambda)) for large t."""
    if not (math.isfinite(log_growth) and log_growth > 0):
        raise ValueError("seeded escape needs a positive finite log growth")
    if not 0 < seed < threshold:
        raise ValueError("seeded escape needs 0 < seed < threshold")
    if reseeded:
        seed /= math.sqrt(-math.expm1(-2 * log_growth))
    return math.log(threshold / seed) / log_growth


def momentum_log_growth(log_growth: float, beta: float) -> float:
    """The GD growth factor 1 + x under heavy ball (m <- beta m + g, step -lr m): the larger root of
    z^2 - (1 + beta + x) z + beta = 0."""
    if not 0 <= beta < 1:
        raise ValueError("heavy-ball momentum needs 0 <= beta < 1")
    s = 1 + beta + math.expm1(log_growth)
    return math.log((s + math.sqrt(s * s - 4 * beta)) / 2)


def reordered_sum_seed(u: float, terms: int, coherent: bool) -> float:
    """Upper estimate of the RMS relative difference between two random orders of a recursive round-to-nearest sum of
    ``terms`` addends, relative to the sum's own scale (K mu if ``coherent``, else its CLT scale sqrt(K) sigma):
    2 kappa u^2 sum_k E S_k^2 / E S_K^2 with kappa = E[1/m^2] / 3, ~0.35 sqrt(K) u and ~0.42 sqrt(K) u. It treats the
    two orders' errors as independent; a term added on the same grid in both orders has the same error, so the
    difference is smaller by an O(1) factor, with the same K^(1/2)."""
    if terms < 2:
        raise ValueError("a reordered sum needs at least two terms")
    k = terms
    partial = (k * (k + 1) * (2 * k + 1) / 6 - 1) / k ** 2 if coherent else (k * (k + 1) / 2 - 1) / k
    return u * math.sqrt(2 * BENFORD_INVERSE_SQUARE / 3 * partial)


def stochastic_rounding_seed(u: float) -> float:
    """RMS relative difference between two independent stochastic roundings of one value: u / sqrt(2 ln 2)."""
    return u / math.sqrt(2 * math.log(2))


def stored_seed(seed: float, u: float) -> float:
    """RMS relative difference after rounding two values a Gaussian relative ``seed`` apart to nearest with unit
    roundoff ``u >> seed``: they differ by one spacing with probability |delta| / spacing, so the seed becomes
    sqrt(sqrt(2 / pi) u seed / ln 2), the geometric mean of the two up to that constant."""
    if not 0 < seed < u:
        raise ValueError("a stored seed needs 0 < seed < u")
    return math.sqrt(math.sqrt(2 / math.pi) * u * seed / math.log(2))


def own_change(d: Derivation, name: str) -> Mono:
    """Change per step of parameter ``name``'s op output caused by its own update (the shared channel with every other
    parameter frozen), relative to that output's trained scale."""
    ops = [op for op in d.graph.ops if op.param is not None and op.param.name == name]
    if len(ops) != 1:
        raise ValueError(f"{name}: a seeded escape needs a parameter with one use, found {len(ops)}")
    if d.scales[name].mu is None:
        raise ValueError(f"{name}: not trained")
    scales = {p: s if p == name else replace(s, mu=None) for p, s in d.scales.items()}
    a = replace(d.assumptions, gradient_scale=GradientScale.TRAINING)
    change = _sweep(d.graph, scales, a, d.evaluated_factors, forward=d.forward)[2][ops[0].output][Channel.SHARED]
    if change is None:
        raise ValueError(f"{name}: its update does not change its output")
    return change - d.trained(ops[0].output.name)


def coupling(d: Derivation, optimizer, left: str, right: str, lr: Mapping[str, Mono] | None = None) -> Mono:
    """Exponent of the pair's relative coupling x = sqrt(r_left r_right) (lambda = ln(1 + x) under GD): each factor's
    own relative output change per step. ``lr``: lr exponents applied on top of the derivation (`sde` schedules'
    ``lr``, batch and duration), by parameter."""
    for name in (left, right):
        r = d.params[name]
        degree = sum(optimizer.transform_for(r.param, r.geometry).output_homogeneity)
        if degree != 1 or optimizer.manifold_for(r.param, r.geometry) is not None:
            raise ValueError(f"{name}: lambda is undetermined: its update is not linear in the gradient (degree "
                             f"{degree}, or a manifold step), so its linearisation depends on gradient statistics")
    lr = lr or {}
    return (own_change(d, left) + own_change(d, right) + lr.get(left, Mono()) + lr.get(right, Mono())) / 2


@dataclass(frozen=True)
class EscapeScaling:
    """t ~ steps * (ln(c / s0) - sum_a seed_a ln a) / lambda0: ``steps`` is 1 / x where the coupling vanishes."""
    steps: Mono
    seed: Mono
    stated: tuple[Stated, ...] = (PRODUCT_PAIR, ROUNDING_POSITION)


def escape_scaling(pair_coupling: Mono, seed: Mono) -> EscapeScaling:
    """Escape-time exponents from the coupling's (`coupling`) and the seed's exponents."""
    growing = [axis for axis, power in pair_coupling.powers if power > 0]
    if growing:
        raise ValueError(f"coupling {pair_coupling} grows along {', '.join(growing)}: the step map itself is unstable")
    return EscapeScaling(-pair_coupling, seed)
