"""The finite-depth law: a closed-form depth factor on top of the exponent solution (as `sde` sits on top for batch
and duration).

At the horizon write coherence rho (`RUN_DEPTH_COHERENCE`: the Gram ratio of the blocks' accumulated writes) the
writes' Gram sum is S(L) = L (1 + (L - 1) rho) over the L depth units of the stream (a unit's write is its block's
summed writes), and the maximal-update condition puts the per-block change at S(L)^-1/2: L^-1/2 at rho = 0,
L^-1 / rho^1/2 past L* = (1 - rho) / rho. The exponent solution has the two ends: the blocks' changes summed independently
(`Coherence.INDEPENDENT`, a sum L^1/2) and coherently (the default, a sum L). Each coefficient's depth exponent is
affine in the sum's exponent b (checked at b = 3/4, a beta of 1/2), so its factor at depth L is
L^e_ind (S(L) / L)^(e_coh - e_ind) = L^e_ind (1 + (L - 1) rho)^(e_coh - e_ind): the split between multiplier, init,
lr, eps and decay is the derivation's. The ratio replaces the depth part L^e of a coefficient's transfer, never
multiplies it.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

from .assumptions import Beta, Coherence, Stated
from .errors import DerivationError
from .exponents import Envelope, Mono
from .parameterization import Gauge, MultiplierFree, parameterize

FIELDS = ("init_std", "lr", "eps", "weight_decay")

RUN_DEPTH_COHERENCE = Stated(
    "run depth coherence",
    "On the target run, at its tuning horizon T, the blocks' accumulated writes U_l (each depth unit's, in the stream "
    "metric before the final norm) have the Gram ratio rho_T: Q_T = sum_l ||U_l||^2 (1 + (L - 1) rho_T). It is not a "
    "mean cosine and not a per-step coherence; it depends on T and is never reused along the duration axis. Along "
    "depth rho_T(L) = rho_0 (L / L0)^-g, with (rho_0, g) asserted and assumed equal on the base run (L0 its depth); the "
    "asymptotic exponent is 1 - g/2. A property of the run, not of the graph: supplied, never derived.")

DEPTH_FREE_MAKEUP = Stated(
    "depth-free stream makeup",
    "The trained stream's embedding : branch makeup does not change with depth (a heuristic premise): the factor sizes "
    "the branches' sum against an embedding share that the transfer keeps.")


@dataclass(frozen=True)
class RunCoherence:
    """The asserted (rho_0, g) of `RUN_DEPTH_COHERENCE`, exact rationals: rho_0 in [0, 1] at the base depth, the drift
    g in [0, 1] (g = 0 an assertion, not a default)."""
    rho: Fraction
    drift: Fraction

    def __post_init__(self):
        for name in ("rho", "drift"):
            value = getattr(self, name)
            if isinstance(value, (bool, float)) or not isinstance(value, (int, Fraction)):
                raise ValueError(f"{name} must be an exact rational, not {value!r}")
            object.__setattr__(self, name, Fraction(value))
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} = {getattr(self, name)} is outside [0, 1]")

    def at(self, depth: float, base_depth: int) -> float:
        """rho_T at ``depth``; ValueError past 1 (a drift asserted below the base depth can exceed it)."""
        rho = float(self.rho) * (depth / base_depth) ** -float(self.drift)
        if rho > 1:
            raise ValueError(f"rho_T({depth}) = {rho} > 1 under rho_0 = {self.rho}, g = {self.drift}")
        return rho


@dataclass(frozen=True)
class DepthFactor:
    """One coefficient's depth factor, target over base: L^e_ind (1 + (L - 1) rho)^(e_coh - e_ind). ``ratio``: its
    value at the asserted rho; None when rho is not asserted (undetermined), then within ``bounds``, the rho = 0 and
    rho = 1 ratios (L / L0)^e_ind and (L / L0)^e_coh."""
    independent: Fraction       # e_ind, the depth exponent at rho = 0
    coherent: Fraction          # e_coh, the exponent rho > 0 recovers as L -> infinity
    ratio: float | None
    bounds: tuple[float, float]

    def at(self, depth: float, rho: float) -> float:
        """The factor at ``depth`` and coherence ``rho`` there (up to the base constant)."""
        return depth ** float(self.independent) * (1 + (depth - 1) * rho) ** float(self.coherent - self.independent)


@dataclass(frozen=True)
class DepthLaw:
    """Per (parameter, field), and per derived multiplier (its op, "multiplier"), the depth factor; the coefficients
    some solution leaves undetermined (no law); and what the law rests on: the depth-free makeup, the run premise (when
    rho is asserted) and the premises the independent end states beyond the coherent one."""
    factors: dict[tuple[str, str], DepthFactor]
    undetermined: tuple[tuple[str, str], ...]
    rests_on: tuple[Stated, ...]


def _solution(derivation, optimizer, gauge: Gauge, how):
    """The derivation re-derived with the blocks' changes summed ``how``, and its depth exponent per coefficient (None:
    undetermined)."""
    from .solve import derive
    independent, init = derivation.derived_with
    d = derive(derivation.source, replace(derivation.assumptions, depth_coherence=how), independent, init, optimizer)

    def depth(value):
        return Fraction(value.get("depth")) if isinstance(value, (Mono, Envelope)) else (
            Fraction(0) if value is None else None)
    exponents = {(name, f): depth(getattr(rule, f))
                 for name, rule in parameterize(d, optimizer, gauge).items() for f in FIELDS}
    return d, exponents | {(name, "multiplier"): depth(factor) for name, factor in d.factors.items()}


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
    (d_coh, coherent), (d_ind, independent), (_, half) = (
        _solution(derivation, optimizer, gauge, how) for how in (Coherence.ALIGNED, Coherence.INDEPENDENT, Beta("1/2")))
    undetermined = tuple(sorted(k for k in coherent if None in (coherent[k], independent.get(k), half.get(k))))
    if not_affine := sorted(k for k in coherent if k not in undetermined
                            and half[k] != (coherent[k] + independent[k]) / 2):
        raise DerivationError(f"depth exponents not affine in the blocks' change sum, so no finite-depth law: "
                              f"{not_affine}")
    out = {}
    for key, e_coh in coherent.items():
        if key in undetermined:
            continue
        e_ind = independent[key]
        ends = tuple(float(Fraction(target_depth, base_depth)) ** float(e) for e in (e_ind, e_coh))
        factor = DepthFactor(e_ind, e_coh, None, (min(ends), max(ends)))
        if coherence is not None:
            factor = replace(factor, ratio=factor.at(target_depth, coherence.at(target_depth, base_depth))
                             / factor.at(base_depth, coherence.rho))
        out[key] = factor
    extra = tuple(s for s in d_ind.stated if s not in d_coh.stated)
    return DepthLaw(out, undetermined, (DEPTH_FREE_MAKEUP,) + (() if coherence is None else (RUN_DEPTH_COHERENCE,))
                    + extra)
