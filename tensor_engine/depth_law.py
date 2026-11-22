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

from dataclasses import dataclass, replace
from decimal import MAX_EMAX, MIN_EMIN, Context, Decimal
from fractions import Fraction

from .assumptions import ASSERTED_DEPTH_COHERENCE, Beta, Coherence, Stated
from .errors import DerivationError
from .exponents import Envelope, Mono
from .parameterization import PRODUCT_COEFFICIENTS, Gauge, MultiplierFree, parameterize

OP_FACTOR = "op multiplier"             # the field of a derived op multiplier (`Derivation.factors`), keyed by its op
INTERIOR = (Beta("1/4"), Beta("1/2"), Beta("3/4"))      # the betas the affinity is checked at
LOGS = Context(prec=60, Emax=MAX_EMAX, Emin=MIN_EMIN, traps=[])   # rho_T's logs: no caller precision or traps
EXACT_BITS = 10 ** 7        # the largest power, in bits, rho_T's bound is decided at exactly (megabyte integers)
TOP_BITS = 300              # big integers enter the logs as their top TOP_BITS bits times 2^k (error below 2^-299)


def _decimal(n: int) -> Decimal:
    """``n`` in LOGS, from its top bits (no int-to-str limit)."""
    k = max(abs(n).bit_length() - TOP_BITS, 0)
    return LOGS.multiply(Decimal((abs(n) >> k) * (1 if n >= 0 else -1)), LOGS.power(Decimal(2), Decimal(k)))


def _ln(n: int) -> Decimal:
    """ln ``n`` (n >= 1) in LOGS, from its top bits: ln(n >> k) + k ln 2, n's dropped bits below 2^-299 of it."""
    k = max(n.bit_length() - TOP_BITS, 0)
    return LOGS.add(LOGS.ln(Decimal(n >> k)), LOGS.multiply(Decimal(k), LOGS.ln(Decimal(2))))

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
        """rho_T at ``depth``; ValueError past 1 (a positive drift below the base depth, a negative one above it).
        Whether rho_T exceeds 1 is decided exactly, by rho_T^q = rho_0^q (L / L0)^-p (g = p / q), while those powers
        fit EXACT_BITS, else by 60-digit logs outside their rounding bound (refused inside it); the value is the
        logs'."""
        ratio = Fraction(depth) / base_depth
        if self.rho == 0 or self.drift == 0 or ratio == 1:
            return float(self.rho)
        p, q = self.drift.numerator, self.drift.denominator
        logs = [_ln(n) for n in (self.rho.numerator, self.rho.denominator, ratio.numerator, ratio.denominator)]
        g = LOGS.divide(_decimal(p), _decimal(q))
        log_rho = LOGS.subtract(LOGS.subtract(logs[0], logs[1]),
                                LOGS.multiply(g, LOGS.subtract(logs[2], logs[3])))
        bits = q * (self.rho.numerator.bit_length() + self.rho.denominator.bit_length()) + abs(p) * (
            ratio.numerator.bit_length() + ratio.denominator.bit_length())
        if bits <= EXACT_BITS:
            excess = self.rho ** q - ratio ** p             # the sign of rho_T^q - 1, times ratio^p > 0
            if excess > 0:
                raise ValueError(f"rho_T({depth}) > 1 under rho_0 = {self.rho}, g = {self.drift}")
            return 1.0 if excess == 0 else min(float(LOGS.exp(log_rho)), 1.0)
        # the 21 roundings and 4 top-bit truncations each err by at most 5e-60 of a result bounded by these magnitudes
        scale = LOGS.add(LOGS.add(logs[0], logs[1]), LOGS.multiply(LOGS.abs(g), LOGS.add(logs[2], logs[3])))
        if LOGS.abs(log_rho) <= LOGS.multiply(scale, Decimal("1e-57")):
            raise ValueError(f"rho_T({depth}) is too close to 1 to decide in 60-digit logs, and g = {self.drift} is "
                             "too large for exact powers")
        if log_rho > 0:
            raise ValueError(f"rho_T({depth}) > 1 under rho_0 = {self.rho}, g = {self.drift}")
        return float(LOGS.exp(log_rho))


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


def depth_factors(derivation, optimizer, base_depth: int, target_depth: int, coherence: RunCoherence | None = None,
                  gauge: Gauge = MultiplierFree()) -> DepthLaw:
    """The depth factors of ``derivation``'s coefficients (under ``gauge``) from ``base_depth`` to ``target_depth``
    depth units."""
    if derivation.assumptions.depth_coherence != Coherence.ALIGNED:
        raise ValueError("the law reads both ends itself: derive with the default depth coherence")
    if min(base_depth, target_depth) < 1:
        raise ValueError(f"depths must be at least 1, not {base_depth}, {target_depth}")
    _depth_units(derivation.graph)
    target_rho = None if coherence is None else coherence.at(target_depth, base_depth)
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
        limits = tuple(float(Fraction(target_depth, base_depth)) ** float(e) for e in (e_ind, e_coh))
        factor = DepthFactor(e_ind, e_coh, None, (min(limits), max(limits)))
        if coherence is not None:
            factor = replace(factor, ratio=factor.at(target_depth, target_rho) / factor.at(base_depth, coherence.rho))
        out[key] = factor
    own = set(map(str, derivation.issues))
    extra = tuple(dict.fromkeys(s for d, _ in ends.values() for s in d.stated
                                if s not in derivation.stated and s != ASSERTED_DEPTH_COHERENCE))
    issues = tuple(dict.fromkeys(f"at depth coherence {how}: {issue}" for how, (d, _) in ends.items()
                                 for issue in d.issues if str(issue) not in own))
    return DepthLaw(out, undetermined, (DEPTH_FREE_MAKEUP,) + (() if coherence is None else (RUN_DEPTH_COHERENCE,))
                    + extra, issues)
