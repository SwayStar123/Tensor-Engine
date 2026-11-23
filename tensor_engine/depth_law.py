"""The finite-depth law: a closed-form depth factor on top of the exponent solution (as `sde` sits on top for batch
and duration).

At the horizon write coherence rho (`RUN_DEPTH_COHERENCE`: the Gram ratio of the blocks' accumulated writes) the
writes' Gram sum is Q(L) = L (1 + (L - 1) rho) over the L depth units of the stream (a unit's write is its block's
summed writes, each unit's write norm depth-free), and the maximal-update condition puts the per-block change at
Q(L)^-1/2, exactly on a depth-free makeup (`DEPTH_FREE_MAKEUP`): L^-1/2 at rho = 0, L^-1 / rho^1/2 past
L* = (1 - rho) / rho. The exponent solution has the two ends: the blocks' changes summed independently
(`Coherence.INDEPENDENT`, a sum L^1/2) and coherently (the default, a sum L). Each coefficient's depth exponent is
affine in the sum's exponent (checked at the betas `INTERIOR`), so its factor at depth L is
L^e_ind (Q(L) / L)^(e_coh - e_ind) = L^e_ind (1 + (L - 1) rho)^(e_coh - e_ind): the split between multiplier, init,
lr, eps and decay is the derivation's. The ratio replaces the depth part L^e of a coefficient's transfer, never
multiplies it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from fractions import Fraction

from .assumptions import ASSERTED_DEPTH_COHERENCE, Beta, Coherence, Stated
from .errors import DerivationError
from .exponents import Envelope, Mono
from .parameterization import PRODUCT_COEFFICIENTS, Gauge, MultiplierFree, parameterize
from .rational_power import at_most_one, log_float

OP_FACTOR = "op multiplier"             # the field of a derived op multiplier (`Derivation.factors`), keyed by its op
INTERIOR = (Beta("1/4"), Beta("1/2"), Beta("3/4"))      # the betas the affinity is checked at
ONE, ZERO = Fraction(1), Fraction(0)

RUN_DEPTH_COHERENCE = Stated(
    "run depth coherence",
    "On the target run, at its tuning horizon T, the blocks' accumulated writes U_l (each depth unit's whole write, "
    "init writes included, in the stream metric before the final norm) have the Gram ratio rho_T: Q_T = "
    "sum_l ||U_l||^2 (1 + (L - 1) rho_T), with sum_l ||U_l||^2 proportional to L: each unit's write norm per unit "
    "factor, over the trained embedding norm, depth-free, read at the tuned factor (the factor is exactly "
    "c* = s* ||E_T|| / (d~ Q_T^1/2), d~ the raw per-unit-factor write RMS). rho_T is that ratio, not a mean pair cosine and not a per-step "
    "coherence; it depends on T and is never reused along the duration axis. Along depth rho_T(L) = rho_0 (L / L0)^-g, "
    "with (rho_0, g) asserted and assumed equal on the base run (L0 its depth); for rho_0 > 0 and g >= 0 the sum's "
    "asymptotic exponent is max(1/2, 1 - g/2) (1/2 at rho_0 = 0), and a g < 0 (rho rising with depth) holds only "
    "while rho_T <= 1. It replaces "
    "`trained depth coherence` (the L >> L* limit) in the law's report. A property of the run and of the base "
    "constants (retuning them re-asserts rho_0), not of the graph: supplied, never derived.")

DEPTH_FREE_MAKEUP = Stated(
    "depth-free stream makeup",
    "At the tuned branch factor and the tuning horizon, the trained stream's makeup (norm of the branch part, init and "
    "accumulated writes, over the embedding part of the stream the final norm reads) is the same at every depth. Under "
    "normed reads and a scale-invariant step the factor is then Q_T^-1/2 exactly. It is not implied by rho_T or any "
    "Gram of the writes, and fails in solvable models, pre-norm stacks with a normed read in every block under Adam "
    "included: at one Gram the task sets the factor (L^-1/2 or L^0). A property of the trained run: supplied, never "
    "derived.")


@dataclass(frozen=True)
class RunCoherence:
    """The asserted (rho_0, g) of `RUN_DEPTH_COHERENCE`, exact rationals: rho_0 in [0, 1] at the base depth, the drift
    g of either sign (g = 0 an assertion, not a default)."""
    rho: Fraction
    drift: Fraction

    def __post_init__(self):
        for name in ("rho", "drift"):
            value = getattr(self, name)
            if isinstance(value, (bool, float)) or not isinstance(value, (int, Fraction)):
                raise ValueError(f"{name} must be an exact rational, not {value!r}")
            object.__setattr__(self, name, Fraction(value))
        if not 0 <= self.rho <= 1:
            raise ValueError(f"rho = {self.rho} is outside [0, 1]")

    def at(self, depth: float, base_depth: int) -> float:
        """rho_T at ``depth``, rho_0 (L / L0)^-g decided against 1 rigorously (`rational_power`); ValueError past 1 (a
        positive drift below the base depth, a negative one above it) or where the comparison stays undecided."""
        if not all(d > 0 and not (isinstance(d, float) and math.isinf(d)) for d in (depth, base_depth)):
            raise ValueError("depths must be positive and finite")
        ratio = Fraction(depth) / base_depth
        if self.rho == 0 or self.drift == 0 or ratio == 1:
            return float(self.rho)
        rho = at_most_one(self.rho, ratio, -self.drift)
        if rho is None:
            raise ValueError("rho_T > 1 at the target depth under the asserted rho_0 and drift g")
        return rho


@dataclass(frozen=True)
class DepthFactor:
    """One coefficient's depth factor, target over base: L^e_ind (1 + (L - 1) rho)^(e_coh - e_ind). ``ratio``: its
    value at the asserted rho; None when rho is not asserted. ``bounds``: the smaller and the larger of the rho = 0
    and rho = 1 ratios (L / L0)^e_ind and (L / L0)^e_coh (sorted, not by end), the range of a depth-constant rho on
    both runs. Both rest on `DEPTH_FREE_MAKEUP`; without it the factor is undetermined. A drift g > 1 or g < 0 can
    leave the bounds (the two runs' coherences then differ by more than the ends span)."""
    independent: Fraction       # e_ind, the depth exponent at rho = 0
    coherent: Fraction          # e_coh, the exponent rho > 0 recovers as L -> infinity
    ratio: float | None
    bounds: tuple[float, float]

    def at(self, depth: float, rho: float) -> float:
        """The factor at ``depth`` and coherence ``rho`` there (up to the base constant)."""
        return depth ** float(self.independent) * (1 + (depth - 1) * rho) ** float(self.coherent - self.independent)


@dataclass(frozen=True)
class DepthLaw:
    """Per (parameter, coefficient) and per (op, `OP_FACTOR`) of a derived multiplier, the depth factor; the
    coefficients some end leaves undetermined (no law); what the law rests on: `DEPTH_FREE_MAKEUP` (without it every
    factor, bounds included, is undetermined), the run premise (when rho is asserted) and the premises the re-derived
    ends state beyond the user's derivation; and those ends' issues beyond its own, each labelled by its end. The
    user's `TRAINED_DEPTH_COHERENCE` is replaced (it is the L >> L* limit) and the ends' `ASSERTED_DEPTH_COHERENCE`
    left out (the law, not the user, sets their coherence)."""
    factors: dict[tuple[str, str], DepthFactor]
    undetermined: tuple[tuple[str, str], ...]
    rests_on: tuple[Stated, ...]
    issues: tuple[str, ...]


ABSENT = object()           # a coefficient that does not exist (a zero init, a frozen lr, no eps or decay)


def _solution(derivation, optimizer, gauge: Gauge, how):
    """The derivation re-derived with the blocks' changes summed ``how``, and its depth exponent per existing
    coefficient (None: undetermined)."""
    from .solve import derive
    independent, init = derivation.derived_with
    d = derivation if how == derivation.assumptions.depth_coherence else derive(
        derivation.source, replace(derivation.assumptions, depth_coherence=how), independent, init, optimizer)

    def depth(value):
        return (Fraction(value.get("depth")) if isinstance(value, (Mono, Envelope)) else
                ABSENT if value is None else None)
    exponents = {(name, f): depth(getattr(rule, f))
                 for name, rule in parameterize(d, optimizer, gauge).items() for f in PRODUCT_COEFFICIENTS}
    exponents |= {(name, OP_FACTOR): depth(factor) for name, factor in d.factors.items()}
    return d, {k: e for k, e in exponents.items() if e is not ABSENT}


def _depth_units(graph) -> None:
    """Refuse a graph whose growing streams are not counted in units of the depth axis (L^1)."""
    from .primitives import of
    for op in graph.ops:
        if of(op).stream_role == "start" and of(op).stream_depth(op) not in (Mono(), Mono.of(depth=1)):
            raise DerivationError(f"stream {op.output.name} has depth {of(op).stream_depth(op)}: the law counts "
                                  "depth units L^1")


def _power(ratio: Fraction, log_ratio: float, e: Fraction) -> float:
    """ratio^e: the float power where ratio is a normal float (exact for integer powers), else exp(e ln ratio)."""
    as_float = float(ratio) if 2.0 ** -1022 <= ratio <= 2.0 ** 1023 else None
    return as_float ** float(e) if as_float is not None else math.exp(float(e) * log_ratio)


def _log_sums(coherence: RunCoherence, base_depth: int, target_depth: int) -> tuple[float, float]:
    """ln(1 + (L - 1) rho) at the base and the target depth, each (L - 1) rho one certified log (`rational_power`):
    (L0 - 1) rho_0 at the base, (L - 1) rho_0 (L / L0)^-g at the target, never a float of either depth (no overflow
    at huge depths, no underflow of rho_T, no cancellation of separately rounded logs). ValueError where rho_T > 1."""
    coherence.at(target_depth, base_depth)
    if coherence.rho == 0:
        return 0.0, 0.0

    def log_sum(depth: int, y: Fraction, g: Fraction) -> float:      # ln(1 + e^t), t = ln((L - 1) rho_0 y^g)
        if depth == 1:
            return 0.0
        t = log_float((depth - 1) * coherence.rho, y, g)
        return t + math.log1p(math.exp(-t)) if t > 0 else math.log1p(math.exp(t))
    return log_sum(base_depth, ONE, ZERO), log_sum(target_depth, Fraction(target_depth, base_depth), -coherence.drift)


def depth_factors(derivation, optimizer, base_depth: int, target_depth: int, coherence: RunCoherence | None = None,
                  gauge: Gauge = MultiplierFree()) -> DepthLaw:
    """The depth factors of ``derivation``'s coefficients (under ``gauge``) from ``base_depth`` to ``target_depth``
    depth units."""
    if derivation.assumptions.depth_coherence != Coherence.ALIGNED:
        raise ValueError("the law reads both ends itself: derive with the default depth coherence")
    if min(base_depth, target_depth) < 1:
        raise ValueError(f"depths must be at least 1, not {base_depth}, {target_depth}")
    _depth_units(derivation.graph)
    ratio = Fraction(target_depth, base_depth)
    log_ratio = log_float(ratio, ONE, ZERO)
    log_sums = None if coherence is None else _log_sums(coherence, base_depth, target_depth)
    ends = {how: _solution(derivation, optimizer, gauge, how)
            for how in (Coherence.ALIGNED, Coherence.INDEPENDENT) + INTERIOR}
    exponents = {how: found for how, (_, found) in ends.items()}
    keys = set().union(*exponents.values())
    if partial := sorted(k for k in keys if any(k not in found for found in exponents.values())):
        raise DerivationError(f"coefficients present at some ends of the blocks' change sum only: {partial}")
    undetermined = tuple(sorted(k for k in keys if any(found[k] is None for found in exponents.values())))
    coherent, independent = exponents[Coherence.ALIGNED], exponents[Coherence.INDEPENDENT]

    def affine(key, beta: Beta) -> bool:        # beta's exponent: the ends mixed with weight beta on the independent
        return exponents[beta][key] == (1 - beta.fraction) * coherent[key] + beta.fraction * independent[key]
    if not_affine := sorted(k for k in keys if k not in undetermined and not all(affine(k, b) for b in INTERIOR)):
        raise DerivationError(f"depth exponents not affine in the blocks' change sum, so no finite-depth law: "
                              f"{not_affine}")
    out = {}
    for key in sorted(keys - set(undetermined)):
        e_ind, e_coh = independent[key], coherent[key]
        limits = tuple(_power(ratio, log_ratio, e) for e in (e_ind, e_coh))
        factor = DepthFactor(e_ind, e_coh, None, (min(limits), max(limits)))
        if log_sums is not None:
            factor = replace(factor, ratio=_power(ratio, log_ratio, e_ind)
                             * math.exp(float(e_coh - e_ind) * (log_sums[1] - log_sums[0])))
        out[key] = factor
    own = set(map(str, derivation.issues))
    extra = tuple(dict.fromkeys(s for d, _ in ends.values() for s in d.stated
                                if s not in derivation.stated and s != ASSERTED_DEPTH_COHERENCE))
    issues = tuple(dict.fromkeys(f"at depth coherence {how}: {issue}" for how, (d, _) in ends.items()
                                 for issue in d.issues if str(issue) not in own))
    return DepthLaw(out, undetermined, (DEPTH_FREE_MAKEUP,) + (() if coherence is None else (RUN_DEPTH_COHERENCE,))
                    + extra, issues)
