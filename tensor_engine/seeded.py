"""Seeded escape: a state unstable with per-step log growth lambda, seeded at relative size s, reaches relative size c
after ln(c/s)/lambda steps. Exact arithmetic never seeds a symmetric state (identical copies stay identical under a
deterministic, permutation-equivariant order); reordered reductions (atomics) and stochastic rounding do, at the sizes
derived here. lambda is the product-pair growth factor (`onset.linearized_log_growth_factor`), whose O(1)
cross-gradient derivatives are task statistics; this module checks the pair's structure and gives the exponents of its
coupling and of the seed.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

from .assumptions import Stated
from .exponents import Mono
from .graph import Graph, Op
from .primitives import of
from .solve import Derivation, direct_change

ROUNDING_POSITION = Stated(
    "uniform rounding position",
    "Each rounded result sits uniformly within its rounding interval, its significand is log-uniform (Benford), and "
    "the errors of different operations are independent (for two summation orders an upper estimate).",
)
PRODUCT_PAIR = Stated(
    "product-pair saddle",
    "The pair's output is bilinear in its two factors (`product_pair` checks this from the graph); the state is a "
    "saddle whose unstable mode moves the output only through both factors together (copies' zero-sum difference, "
    "or a zero factor), so its GD Jacobian is the zero-diagonal two-factor one (`onset`); the cross-gradient "
    "derivatives are task statistics, fixed in batch and duration.",
)
BENFORD_INVERSE_SQUARE = 3 / (8 * math.log(2))   # E[1/m^2] for a log-uniform significand m in [1, 2)


def escape_steps(log_growth: float, seed: float, threshold: float = 1.0, *, reseeded: bool = False) -> float:
    """Steps for a mode growing by exp(log_growth) per step from relative size ``seed`` to ``threshold``.
    ``reseeded``: an independent seed of the same RMS size enters at step 0 and after every step (rounding at each
    step), so after t steps (t + 1 seeds) the RMS is seed exp(lambda t) / sqrt(1 - exp(-2 lambda)) for large t;
    counting t seeds (none at step 0) it is exp(-lambda) of that, one step later."""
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
    difference is smaller: 0.70-0.97 of this on float32 sums, with the same K^(1/2) (`tests/test_seeded.py`). Open:
    the measured escape-time difference between reduction lengths is 1.4x what K^(1/2) predicts (findings
    2026-10-29, "Rounding-seeded escape")."""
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


def _use(graph: Graph, name: str) -> Op:
    ops = [op for op in graph.ops if op.param is not None and op.param.name == name]
    if len(ops) != 1:
        raise ValueError(f"{name}: a seeded escape needs a parameter with one use, found {len(ops)}")
    return ops[0]


def _between(op: Op, i: int) -> str | None:
    """Why ``op`` cannot sit between a pair's factors on its input ``i`` (None: it can)."""
    if not of(op).affine:
        return "is not affine"
    if of(op).backward_zero(op, [False] * len(op.inputs), None if op.param is None else False)[0][i]:
        return "stops the gradient"
    return "trains" if op.param is not None and op.param.trainable else None


def product_pair(graph: Graph, left: str, right: str) -> None:
    """Raises unless the pair's output is bilinear in the two factors: both ops linear in their parameter and input
    (`Primitive.homogeneous`, `affine`), and ``left``'s output reaching the loss only through ``right``'s input, along
    affine, gradient-passing ops (`backward_zero`) with no trainable parameter (the two uses are consecutive)."""
    first, last = _use(graph, left), _use(graph, right)
    for op in (first, last):
        if not (of(op).affine and "param" in of(op).homogeneous(op)):
            raise ValueError(f"not a product pair: {op.param.name}'s {op.kind} is not linear in its parameter and "
                             "input")
    consumers: dict[str, list[tuple[Op, int]]] = {}
    for op in graph.ops:
        for i, t in enumerate(op.inputs):
            consumers.setdefault(t.name, []).append((op, i))
    loss = {t.name for t in graph.loss_inputs}
    todo, seen, reached = [first.output], set(), False
    while todo:
        t = todo.pop()
        if t.name in loss:
            raise ValueError(f"not a product pair: {left} reaches the loss at {t.name} without passing through {right}")
        for op, i in consumers.get(t.name, []):
            if op is last:
                if i not in of(op).homogeneous(op):
                    raise ValueError(f"not a product pair: {right}'s {op.kind} is not linear in input {i}")
                reached = True
                continue
            why = _between(op, i)
            if why:
                raise ValueError(f"not a product pair: {op.output.name} ({op.kind}) after {left} {why}")
            if op.output.name not in seen:
                seen.add(op.output.name)
                todo.append(op.output)
    if not reached:
        raise ValueError(f"not a product pair: {left}'s output does not reach {right}")


def own_change(d: Derivation, name: str) -> Mono:
    """Change per step of parameter ``name``'s op output that its own update sets (`solve.direct_change`), relative to
    that output's trained scale."""
    op = _use(d.graph, name)
    if d.scales[name].mu is None:
        raise ValueError(f"{name}: not trained")
    change = direct_change(d, name)[op.output.name]
    if change is None:
        raise ValueError(f"{name}: its update does not change its output")
    return change - d.trained(op.output.name)


def coupling(d: Derivation, optimizer, left: str, right: str, lr: Mapping[str, Mono] | None = None) -> Mono:
    """Exponent of the pair's relative coupling x = sqrt(r_left r_right) (lambda = ln(1 + x) under GD): each factor's
    own relative output change per step, for a `product_pair` with ``left`` feeding ``right``. ``lr``: lr exponents
    applied on top of the derivation (`sde` schedules' ``lr``, batch and duration), by parameter."""
    product_pair(d.graph, left, right)
    for name in (left, right):
        r = d.params[name]
        degree = sum(optimizer.transform_for(r.param, r.geometry).output_homogeneity)
        if degree != 1 or optimizer.manifold_for(r.param, r.geometry) is not None:
            raise ValueError(f"{name}: lambda is undetermined: its update is not linear in the gradient (degree "
                             f"{degree}, or a manifold step), so its linearisation depends on gradient statistics")
    lr = lr or {}
    return (own_change(d, left) + own_change(d, right) + lr.get(left, Mono()) + lr.get(right, Mono())) / 2


def reduction_seed(graph: Graph, name: str) -> Mono:
    """Exponent of the seed a reordered forward reduction of parameter ``name``'s op puts on its output:
    `reordered_sum_seed` ~ K^(1/2) u with K its fan-in (`Graph.fans`) and u fixed in every scaling axis. Its other
    reductions (the gradients' over fan-out and over examples) seed at their own lengths."""
    return Graph.fans(_use(graph, name))[0] / 2


@dataclass(frozen=True)
class EscapeScaling:
    """Escape time t = ln(c / s) / ln(1 + x) with coupling x ~ x0 n^coupling and seed s ~ s0 n^seed. Not a power
    law: 1 / ln(1 + x) = Theta(1 / x) for x = O(1) carries n^power; ln(c / s) = ln(c / s0) - sum_a seed_a ln n_a
    carries scale only through a log, which is all of t's scaling where x = Theta(1)."""
    coupling: Mono
    seed: Mono
    stated: tuple[Stated, ...] = (PRODUCT_PAIR, ROUNDING_POSITION)

    @property
    def power(self) -> Mono:
        """Exponent of 1 / lambda, the power-law factor of t."""
        return -self.coupling

    def steps(self, coupling: float, seed: float, ratios: Mapping[str, float], threshold: float = 1.0) -> float:
        """t at axis ratios (`Mono.value`) from the base point's coupling x0 and seed s0 (`escape_steps`)."""
        return escape_steps(math.log1p(coupling * self.coupling.value(ratios)), seed * self.seed.value(ratios),
                            threshold)


def escape_scaling(pair_coupling: Mono, seed: Mono) -> EscapeScaling:
    """From the coupling's (`coupling`) and the seed's (e.g. `reduction_seed`) exponents."""
    growing = [axis for axis, power in pair_coupling.powers if power > 0]
    if growing:
        raise ValueError(f"coupling {pair_coupling} grows along {', '.join(growing)}: the step map itself is unstable")
    return EscapeScaling(pair_coupling, seed)
