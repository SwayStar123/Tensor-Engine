"""The finite-depth law: a closed-form depth factor on top of the exponent solution (as `sde` sits on top for batch
and duration).

At a constant cross-block coherence rho the blocks' one-step updates, transported to the logits, have the Gram sum
S(L) = L (1 + (L - 1) rho) over the L depth units of the stream (a unit's update is its block's summed writes), and the
maximal-update condition puts the per-block change at S(L)^-1/2: L^-1/2 at rho = 0, L^-1 / rho^1/2 past
L* = (1 - rho) / rho. The exponent solution has the two ends: the blocks' changes summed independently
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
    "On the target run the blocks' per-step parameter updates (each depth unit's one-step update), transported to the "
    "logits, keep a mean pairwise correlation rho, constant along depth (not their cumulative changes, not their "
    "untransported writes); it is assumed equal on the base run. rho is a property of the run, not of the graph: "
    "supplied, never derived.")


@dataclass(frozen=True)
class RunCoherence:
    """The user-asserted rho of `RUN_DEPTH_COHERENCE`, an exact rational in [0, 1]."""
    rho: Fraction

    def __post_init__(self):
        if isinstance(self.rho, (bool, float)) or not isinstance(self.rho, (int, Fraction)):
            raise ValueError(f"rho must be an exact rational, not {self.rho!r}")
        object.__setattr__(self, "rho", Fraction(self.rho))
        if not 0 <= self.rho <= 1:
            raise ValueError(f"rho = {self.rho} is outside [0, 1]")


@dataclass(frozen=True)
class DepthFactor:
    """One coefficient's depth factor, target over base: L^e_ind (1 + (L - 1) rho)^(e_coh - e_ind). ``ratio``: its
    value at the asserted rho; None when rho is not asserted (undetermined), then within ``bounds``, the rho = 0 and
    rho = 1 ratios (L / L0)^e_ind and (L / L0)^e_coh."""
    independent: Fraction       # e_ind, the depth exponent at rho = 0
    coherent: Fraction          # e_coh, the exponent rho > 0 recovers as L -> infinity
    ratio: float | None
    bounds: tuple[float, float]

    def at(self, depth: float, rho: Fraction) -> float:
        """The factor at ``depth`` (up to the base constant)."""
        return depth ** float(self.independent) * (1 + (depth - 1) * rho) ** float(self.coherent - self.independent)


@dataclass(frozen=True)
class DepthLaw:
    """Per (parameter, field), and per derived multiplier (its op, "multiplier"), the depth factor; the coefficients
    some solution leaves undetermined (no law); and what the law rests on: the run premise (when rho is asserted) and
    the premises the independent end states beyond the coherent one."""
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
            rho = coherence.rho
            factor = replace(factor, ratio=factor.at(target_depth, rho) / factor.at(base_depth, rho))
        out[key] = factor
    extra = tuple(s for s in d_ind.stated if s not in d_coh.stated)
    return DepthLaw(out, undetermined, (() if coherence is None else (RUN_DEPTH_COHERENCE,)) + extra)
